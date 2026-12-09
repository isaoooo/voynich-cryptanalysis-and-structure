#!/usr/bin/env python3
"""
Exp1106 (Layer-4 Direct Audit — "1 Line = Autonomous Record Unit" vs Continuous Text with
Boundary Reset: 3-Layer Mid-Paragraph Line-Break Decomposition vs 6 Real-Language Controls):
Directly tests what resets and what persists across mid-paragraph line breaks (Line_k -> Line_{k+1})
in MS 408 (Stars Q20, Balneo Q13, Herbal-A, Herbal-B) compared against:
  - Continuous prose (9-word wrap): Celsus Latin, Old Italian
  - Line/clause-structured texts: Shanghan Lun clauses, Shennong Bencao clauses,
    Dante Inferno authentic verse lines, Macer Floridus authentic hexameter verse lines
Decomposed into 3 layers:
  Layer 1 (Word-Boundary & Adjacent MI): Within-line (W_i, W_{i+1}) vs mid-paragraph wrap
    (Wlast_k, W0_{k+1}) matched-N permutation-bias-subtracted excess MI on:
      (a) Char boundary (LastChar -> FirstChar),
      (b) Affix boundary (Right-18 -> Left-18 on MS408; 2c suffix -> 2c prefix on ext),
      (c) Top-25 word/stem class adjacency.
  Layer 2 (Affix Continuous Mode AR(1) Across Line Breaks): Within-paragraph adjacent-line
    correlation r(Line_k, Line_{k+1}) for Right-18 Summer/Winter score and Left-18 score
    calibrated against 1,000x within-paragraph line-order shuffles.
  Layer 3 (Within-Paragraph Rare-Word & Peeled-Stem Recurrence Locality): For words/stems
    occurring c=2 times (and all rare pairs freq<=30) inside paragraphs with >=3 lines,
    compares SameLine (dL=0) vs AdjLine (dL=1) vs DistLine (dL>=2) against an exact 500x
    within-paragraph token-permutation baseline (exact line-length & frequency matched).
Zero historical plaintext words are claimed.
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings


def raw_mi(pairs: list[tuple[str, str]]) -> float:
    n = len(pairs)
    if n < 5:
        return 0.0
    cx = Counter(a for a, _ in pairs)
    cy = Counter(b for _, b in pairs)
    cxy = Counter(pairs)
    mi = 0.0
    for (a, b), c in cxy.items():
        mi += (c / n) * math.log2((c * n) / (cx[a] * cy[b]))
    return mi


def matched_n_excess_mi(pairs: list[tuple[str, str]], n_match: int, rng: np.random.Generator, n_shuf: int = 150) -> tuple[float, float, float]:
    """Compute excess MI (obs - perm_null) subsampled to n_match pairs to remove finite-sample bias."""
    if len(pairs) < 20 or n_match < 20:
        return 0.0, 0.0, 1.0
    if len(pairs) > n_match:
        idx = rng.choice(len(pairs), size=n_match, replace=False)
        sub = [pairs[i] for i in idx]
    else:
        sub = list(pairs)
    obs = raw_mi(sub)
    xs = [a for a, _ in sub]
    ys = [b for _, b in sub]
    nulls = []
    for _ in range(n_shuf):
        yp = [ys[i] for i in rng.permutation(len(ys))]
        nulls.append(raw_mi(list(zip(xs, yp))))
    null_m = float(np.mean(nulls))
    null_s = float(np.std(nulls)) + 1e-12
    exc = obs - null_m
    p = (sum(1 for v in nulls if v >= obs - 1e-15) + 1) / (n_shuf + 1)
    z = exc / null_s
    return round(exc, 5), round(z, 2), float(f"{p:.4e}")


def layer2_within_para_ar1(para_line_vals: list[list[float]], rng: np.random.Generator, n_perm: int = 1000) -> dict:
    """Within-paragraph adjacent-line correlation r(L_k, L_{k+1}) vs within-paragraph line-order shuffle."""
    valid = [p for p in para_line_vals if len(p) >= 3]
    if len(valid) < 5:
        return {"n_paras": len(valid), "n_pairs": 0, "r_obs": 0.0, "r_null": 0.0, "delta_r": 0.0, "z": 0.0, "p": 1.0}

    def calc_r(plists):
        a, b = [], []
        for p in plists:
            for k in range(len(p) - 1):
                a.append(p[k]); b.append(p[k + 1])
        xa, xb = np.array(a, dtype=float), np.array(b, dtype=float)
        if np.std(xa) < 1e-12 or np.std(xb) < 1e-12:
            return 0.0
        return float(np.corrcoef(xa, xb)[0, 1])

    r_obs = calc_r(valid)
    nulls = []
    for _ in range(n_perm):
        sh = [list(rng.permutation(p)) for p in valid]
        nulls.append(calc_r(sh))
    nm, ns = float(np.mean(nulls)), float(np.std(nulls)) + 1e-12
    z = (r_obs - nm) / ns
    p = (sum(1 for v in nulls if v >= r_obs - 1e-15) + 1) / (n_perm + 1)
    n_pairs = sum(len(p) - 1 for p in valid)
    return {
        "n_paras": len(valid), "n_pairs": n_pairs,
        "r_obs": round(r_obs, 4), "r_null": round(nm, 4),
        "delta_r": round(r_obs - nm, 4), "z": round(z, 2), "p": float(f"{p:.4e}"),
    }


def layer3_within_para_recurrence(paras: list[list[list[str]]], rare_max_freq: int, rng: np.random.Generator, n_perm: int = 500) -> dict:
    """
    For paragraphs with >= 3 lines, find all rare tokens (corpus freq <= rare_max_freq) that occur
    exactly c=2 times inside the paragraph (and also all rare pairs c>=2), and measure SameLine (dL=0)
    vs AdjLine (dL=1) vs DistLine (dL>=2) rates vs exact within-paragraph token-permutation null.
    """
    all_toks = [w for p in paras for ln in p for w in ln]
    cfreq = Counter(all_toks)
    rare_set = {w for w, c in cfreq.items() if 2 <= c <= rare_max_freq}

    valid_p = [p for p in paras if len(p) >= 3]

    def count_buckets(p_list):
        c2_same = c2_adj = c2_dist = 0
        all_same = all_adj = all_dist = 0
        for p in p_list:
            pos_by_w = defaultdict(list)
            for li, ln in enumerate(p):
                for w in ln:
                    if w in rare_set:
                        pos_by_w[w].append(li)
            for w, lis in pos_by_w.items():
                m = len(lis)
                if m < 2:
                    continue
                if m == 2:
                    d = abs(lis[1] - lis[0])
                    if d == 0:
                        c2_same += 1
                    elif d == 1:
                        c2_adj += 1
                    else:
                        c2_dist += 1
                for i in range(m):
                    for j in range(i + 1, m):
                        d = abs(lis[j] - lis[i])
                        if d == 0:
                            all_same += 1
                        elif d == 1:
                            all_adj += 1
                        else:
                            all_dist += 1
        return (c2_same, c2_adj, c2_dist, all_same, all_adj, all_dist)

    obs = count_buckets(valid_p)
    null_mat = np.zeros((n_perm, 6), dtype=float)
    # Pre-flatten paragraphs for fast exact line-length-preserving permutation
    flat_p = [([w for ln in p for w in ln], [len(ln) for ln in p]) for p in valid_p]
    for k in range(n_perm):
        sh_p = []
        for flat, lens in flat_p:
            perm = [flat[i] for i in rng.permutation(len(flat))]
            lines_k = []
            idx = 0
            for L in lens:
                lines_k.append(perm[idx:idx + L])
                idx += L
            sh_p.append(lines_k)
        null_mat[k] = count_buckets(sh_p)

    def summarize(o_same, o_adj, o_dist, n_s, n_a, n_d):
        tot = o_same + o_adj + o_dist
        if tot == 0:
            return {"n_pairs": 0}
        ns_m, na_m, nd_m = float(n_s.mean()), float(n_a.mean()), float(n_d.mean())
        p_same = (int(np.sum(n_s >= o_same - 1e-12)) + 1) / (n_perm + 1)
        p_adj = (int(np.sum(n_a >= o_adj - 1e-12)) + 1) / (n_perm + 1)
        # Also conditional Adj / (Adj + Dist) given cross-line!
        obs_cross = o_adj + o_dist
        obs_adj_share = o_adj / obs_cross if obs_cross > 0 else 0.0
        null_cross = n_a + n_d
        null_adj_shares = np.where(null_cross > 0, n_a / np.maximum(null_cross, 1), 0.0)
        p_adj_cond = (int(np.sum(null_adj_shares >= obs_adj_share - 1e-12)) + 1) / (n_perm + 1)
        return {
            "n_pairs": int(tot),
            "same_obs": int(o_same), "same_null": round(ns_m, 2),
            "same_ratio": round(o_same / max(ns_m, 1e-9), 3), "p_same": float(f"{p_same:.4e}"),
            "adj_obs": int(o_adj), "adj_null": round(na_m, 2),
            "adj_ratio": round(o_adj / max(na_m, 1e-9), 3), "p_adj": float(f"{p_adj:.4e}"),
            "dist_obs": int(o_dist), "dist_null": round(nd_m, 2),
            "dist_ratio": round(o_dist / max(nd_m, 1e-9), 3),
            "crossline_adj_share_obs": round(obs_adj_share, 4),
            "crossline_adj_share_null": round(float(null_adj_shares.mean()), 4),
            "p_crossline_adj_share": float(f"{p_adj_cond:.4e}"),
        }

    return {
        "n_paras_ge3": len(valid_p),
        "c2_exact_in_para": summarize(obs[0], obs[1], obs[2], null_mat[:, 0], null_mat[:, 1], null_mat[:, 2]),
        "all_rare_pairs_in_para": summarize(obs[3], obs[4], obs[5], null_mat[:, 3], null_mat[:, 4], null_mat[:, 5]),
    }


def load_clause_paras_zh(path: Path, lines_per_para: int = 5, max_paras: int = 260) -> list[list[list[str]]]:
    txt = path.read_text(encoding="utf-8", errors="ignore")
    raw_clauses = re.split(r"[。！？\n]+", txt)
    clauses = []
    for cl in raw_clauses:
        hz = re.findall(r"[\u4e00-\u9fff]", cl)
        if 4 <= len(hz) <= 18:
            clauses.append(hz)
    paras = []
    for i in range(0, len(clauses) - lines_per_para + 1, lines_per_para):
        paras.append(clauses[i:i + lines_per_para])
        if len(paras) >= max_paras:
            break
    return paras


def load_prose_wrap_paras(words: list[str], w_per_line: int = 9, lines_per_para: int = 5, max_paras: int = 260) -> list[list[list[str]]]:
    paras = []
    idx = 0
    step = w_per_line * lines_per_para
    while idx + step <= len(words) and len(paras) < max_paras:
        p = [words[idx + k * w_per_line:idx + (k + 1) * w_per_line] for k in range(lines_per_para)]
        paras.append(p)
        idx += step
    return paras


def load_dante_verse_paras(path: Path, lines_per_para: int = 6, max_paras: int = 260) -> list[list[list[str]]]:
    raw_lines = [ln.strip() for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines()]
    vlines = []
    for ln in raw_lines:
        ws = [w.lower() for w in re.findall(r"[A-Za-zÀ-ÿ]+", ln) if len(w) >= 1]
        if 4 <= len(ws) <= 14:
            vlines.append(ws)
    paras = []
    for i in range(0, len(vlines) - lines_per_para + 1, lines_per_para):
        paras.append(vlines[i:i + lines_per_para])
        if len(paras) >= max_paras:
            break
    return paras


def load_macer_verse_paras(path: Path, lines_per_para: int = 6, max_paras: int = 260) -> list[list[list[str]]]:
    d = json.loads(path.read_text(encoding="utf-8"))
    # Extract Macer Floridus hexameter verse lines
    vlines = []
    macer = d.get("macer_floridus", d.get("Macer_Floridus", {}))
    if isinstance(macer, dict):
        for v in macer.values():
            if isinstance(v, list):
                for ln in v:
                    ws = [w.lower() for w in re.findall(r"[A-Za-z]+", str(ln))]
                    if 4 <= len(ws) <= 12:
                        vlines.append(ws)
            elif isinstance(v, str):
                for ln in v.splitlines():
                    ws = [w.lower() for w in re.findall(r"[A-Za-z]+", ln)]
                    if 4 <= len(ws) <= 12:
                        vlines.append(ws)
    elif isinstance(macer, list):
        for item in macer:
            txt = item.get("text", "") if isinstance(item, dict) else str(item)
            for ln in txt.splitlines():
                ws = [w.lower() for w in re.findall(r"[A-Za-z]+", ln)]
                if 4 <= len(ws) <= 12:
                    vlines.append(ws)
    paras = []
    for i in range(0, len(vlines) - lines_per_para + 1, lines_per_para):
        paras.append(vlines[i:i + lines_per_para])
        if len(paras) >= max_paras:
            break
    return paras


def run_exp1106() -> dict:
    print("=== Exp1106 (Layer-4 Autonomous 1-Line Record Unit Audit): 3-Layer Mid-Paragraph Line-Break Decomposition vs 6 External Controls ===")
    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    cur_lang = {f: (m.get("L", "?") if isinstance(m, dict) else getattr(m, "language", "?")) for f, m in fmeta.items()}
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def v_decomp(w: str):
        pr, st, su = strip_with_rings(w, r1_s, r3_s)
        return (pr or "<NULL>"), (st if st else w), (su or "<NULL>")

    # Group MS 408 prose paragraphs by section
    ms_paras = {"MS408_StarsQ20": [], "MS408_BalneoQ13": [], "MS408_HerbalA": [], "MS408_HerbalB": []}
    cur_sec, cur_fol, cur_p = None, None, []

    def classify_sec(r) -> str | None:
        fnum = int(re.search(r"\d+", r.folio).group())
        if r.section == "S" and r.quire == "T":
            return "MS408_StarsQ20"
        if r.section == "B" and r.quire == "M":
            return "MS408_BalneoQ13"
        if cur_lang.get(r.folio) == "A" and fnum <= 57:
            return "MS408_HerbalA"
        if cur_lang.get(r.folio) == "B" and fnum <= 66 and r.section == "H":
            return "MS408_HerbalB"
        return None

    for r in lines:
        if r.locus_class != "P":
            continue
        sec = classify_sec(r)
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.is_para_start_line or r.folio != cur_fol or sec != cur_sec:
            if cur_p and cur_sec:
                ms_paras[cur_sec].append(cur_p)
            cur_p = [ws] if sec else []
            cur_fol = r.folio
            cur_sec = sec
        else:
            if sec:
                cur_p.append(ws)
    if cur_p and cur_sec:
        ms_paras[cur_sec].append(cur_p)

    # Load 6 external controls (2 continuous prose + 4 line/clause-structured)
    celsus_ws = [w.lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if w.isalpha()]
    ital_ws = [w.lower() for w in (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8").split() if w.isalpha()]
    ext_paras = {
        "Prose_Celsus_Latin_9w": load_prose_wrap_paras(celsus_ws, 9, 5, 260),
        "Prose_OldItalian_9w": load_prose_wrap_paras(ital_ws, 9, 5, 260),
        "Clause_ShanghanLun_ZH": load_clause_paras_zh(ROOT / "local_data/corpora_full/shanghan_lun.txt", 5, 260),
        "Clause_ShennongBencao_ZH": load_clause_paras_zh(ROOT / "local_data/corpora_full/shennong_bencao.txt", 5, 260),
        "Verse_Dante_Inferno_IT": load_dante_verse_paras(ROOT / "data/greshko_naibbe/divina_commedia_excerpt.txt", 6, 260),
        "Verse_Macer_Floridus_LA": load_macer_verse_paras(ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json", 6, 260),
    }

    rng = np.random.default_rng(1106)
    results = {}

    def analyze_corpus(name: str, paras: list[list[list[str]]], is_ms408: bool, is_zh: bool):
        if not paras:
            return
        # Collect within-line and mid-paragraph wrap pairs
        in_char, wr_char = [], []
        in_aff, wr_aff = [], []
        in_wd, wr_wd = [], []
        all_ws = [w for p in paras for ln in p for w in ln]
        top25 = {w for w, _ in Counter(all_ws).most_common(25)}

        def get_aff(w: str):
            if is_ms408:
                pr, _, su = v_decomp(w)
                return pr, su
            if is_zh:
                return w[0], w[-1]
            return w[:2], w[-2:]

        def w_cls(w: str):
            if is_ms408:
                st = v_decomp(w)[1]
                return st if st in top25_st else "OTHER"
            return w if w in top25 else "OTHER"

        top25_st = {s for s, _ in Counter(v_decomp(w)[1] for w in all_ws).most_common(25)} if is_ms408 else set()

        for p in paras:
            for li, ln in enumerate(p):
                for k in range(len(ln) - 1):
                    u, v = ln[k], ln[k + 1]
                    in_char.append((u[-1], v[0]))
                    in_aff.append((get_aff(u)[1], get_aff(v)[0]))
                    in_wd.append((w_cls(u), w_cls(v)))
                if li < len(p) - 1 and p[li] and p[li + 1]:
                    u, v = p[li][-1], p[li + 1][0]
                    wr_char.append((u[-1], v[0]))
                    wr_aff.append((get_aff(u)[1], get_aff(v)[0]))
                    wr_wd.append((w_cls(u), w_cls(v)))

        n_m = min(len(wr_char), len(in_char))
        ch_in = matched_n_excess_mi(in_char, n_m, rng)
        ch_wr = matched_n_excess_mi(wr_char, n_m, rng)
        af_in = matched_n_excess_mi(in_aff, n_m, rng)
        af_wr = matched_n_excess_mi(wr_aff, n_m, rng)
        wd_in = matched_n_excess_mi(in_wd, n_m, rng)
        wd_wr = matched_n_excess_mi(wr_wd, n_m, rng)

        def ret_pct(w_val, i_val):
            return round(100.0 * w_val / i_val, 1) if i_val > 0.005 else None

        # Layer 2: Line-level mode AR(1) within paragraphs
        if is_ms408:
            # Right-18 Summer/Winter score and Left-18 PC1 score per line
            r_scores, l_scores = [], []
            for p in paras:
                rp, lp_v = [], []
                for ln in p:
                    r_vals = []
                    l_vals = []
                    for w in ln:
                        pr, _, su = v_decomp(w)
                        r_vals.append(1.0 if ("a" in su or "i" in su or su in ("r", "ol", "or")) else (-1.0 if ("e" in su or su in ("dy", "y", "ey", "edy")) else 0.0))
                        l_vals.append(1.0 if pr in ("qok", "qo", "ot", "che") else (-1.0 if pr in ("ch", "sh", "da", "<NULL>") else 0.0))
                    rp.append(float(np.mean(r_vals)))
                    lp_v.append(float(np.mean(l_vals)))
                r_scores.append(rp)
                l_scores.append(lp_v)
            l2_right = layer2_within_para_ar1(r_scores, rng)
            l2_left = layer2_within_para_ar1(l_scores, rng)
        else:
            # Compute top-12 suffix & prefix PC1 polarity via SVD on paragraph-level frequencies
            suf_cnt = Counter(get_aff(w)[1] for w in all_ws)
            pre_cnt = Counter(get_aff(w)[0] for w in all_ws)
            top_s = [k for k, _ in suf_cnt.most_common(12)]
            top_p = [k for k, _ in pre_cnt.most_common(12)]
            half_s = set(top_s[:6])
            half_p = set(top_p[:6])
            r_scores, l_scores = [], []
            for p in paras:
                rp, lp_v = [], []
                for ln in p:
                    rp.append(float(np.mean([1.0 if get_aff(w)[1] in half_s else -1.0 for w in ln])))
                    lp_v.append(float(np.mean([1.0 if get_aff(w)[0] in half_p else -1.0 for w in ln])))
                r_scores.append(rp)
                l_scores.append(lp_v)
            l2_right = layer2_within_para_ar1(r_scores, rng)
            l2_left = layer2_within_para_ar1(l_scores, rng)

        # Layer 3: Within-paragraph rare-word & peeled-stem recurrence locality
        l3_raw = layer3_within_para_recurrence(paras, rare_max_freq=25, rng=rng, n_perm=500)
        l3_stem = None
        if is_ms408:
            stem_paras = [[[v_decomp(w)[1] for w in ln] for ln in p] for p in paras]
            l3_stem = layer3_within_para_recurrence(stem_paras, rare_max_freq=25, rng=rng, n_perm=500)

        res = {
            "n_paras": len(paras),
            "n_lines": sum(len(p) for p in paras),
            "n_tokens": len(all_ws),
            "n_wrap_pairs": len(wr_char),
            "layer1_boundary_mi": {
                "n_matched": n_m,
                "char_inline_exc": ch_in[0], "char_wrap_exc": ch_wr[0], "char_wrap_p": ch_wr[2], "char_ret_pct": ret_pct(ch_wr[0], ch_in[0]),
                "affix_inline_exc": af_in[0], "affix_wrap_exc": af_wr[0], "affix_wrap_p": af_wr[2], "affix_ret_pct": ret_pct(af_wr[0], af_in[0]),
                "wordcls_inline_exc": wd_in[0], "wordcls_wrap_exc": wd_wr[0], "wordcls_wrap_p": wd_wr[2], "wordcls_ret_pct": ret_pct(wd_wr[0], wd_in[0]),
            },
            "layer2_within_para_line_ar1": {
                "right_mode": l2_right,
                "left_mode": l2_left,
            },
            "layer3_rare_recurrence_raw": l3_raw,
            "layer3_rare_recurrence_stem": l3_stem,
        }
        results[name] = res
        c2r = l3_raw["c2_exact_in_para"]
        c2s = l3_stem["c2_exact_in_para"] if l3_stem else None
        s_str = f" | Stem c2 Same={c2s.get('same_ratio','NA')}x Adj={c2s.get('adj_ratio','NA')}x Dist={c2s.get('dist_ratio','NA')}x" if c2s and c2s.get("n_pairs", 0) > 0 else ""
        print(
            f"  [{name:24s} P={len(paras):3d} L={res['n_lines']:4d} W={len(wr_char):4d}]\n"
            f"    L1 MI(ret%): Char {ch_in[0]:+.4f}->{ch_wr[0]:+.4f} ({ret_pct(ch_wr[0], ch_in[0])}%) | "
            f"Affix {af_in[0]:+.4f}->{af_wr[0]:+.4f} ({ret_pct(af_wr[0], af_in[0])}%) | "
            f"WdCls {wd_in[0]:+.4f}->{wd_wr[0]:+.4f} ({ret_pct(wd_wr[0], wd_in[0])}%)\n"
            f"    L2 AR(1)   : Right d_r={l2_right['delta_r']:+.4f} (z={l2_right['z']:+.2f}, p={l2_right['p']:.2e}) | "
            f"Left d_r={l2_left['delta_r']:+.4f} (z={l2_left['z']:+.2f}, p={l2_left['p']:.2e})\n"
            f"    L3 Rare c=2: Raw(n={c2r.get('n_pairs',0):3d}) Same={c2r.get('same_ratio','NA')}x (p={c2r.get('p_same',1):.2e}) "
            f"Adj={c2r.get('adj_ratio','NA')}x (p={c2r.get('p_adj',1):.2e}) Dist={c2r.get('dist_ratio','NA')}x "
            f"CrossAdjSh={c2r.get('crossline_adj_share_obs','NA')} vs {c2r.get('crossline_adj_share_null','NA')} (p={c2r.get('p_crossline_adj_share',1):.2e}){s_str}"
        )

    for nm, ps in ms_paras.items():
        analyze_corpus(nm, ps, is_ms408=True, is_zh=False)
    for nm, ps in ext_paras.items():
        analyze_corpus(nm, ps, is_ms408=False, is_zh=("_ZH" in nm))

    out = {
        "experiment": "Exp1106",
        "title": "3-Layer Mid-Paragraph Line-Break Audit (Boundary MI, Affix AR(1), Rare-Word Locality): Autonomous 1-Line Record vs Continuous Text",
        "results_by_corpus": results,
    }
    out_path = ROOT / "results/exp1106_mid_paragraph_linebreak_3layer_autonomous_unit_audit.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path}")
    return out


if __name__ == "__main__":
    run_exp1106()
