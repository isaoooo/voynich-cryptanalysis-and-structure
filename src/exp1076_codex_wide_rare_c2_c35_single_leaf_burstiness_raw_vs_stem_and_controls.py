#!/usr/bin/env python3
"""
Exp1076 (Layer-4 Pivot — Codex-Wide c=2 & c=3..5 Rare-Word Single-Leaf Burstiness:
Raw-Word vs Peeled-Stem, Same-Para vs Cross-Para Decomposition, 100x Matched-N Subsampling
& Multilingual / Cipher / Self-Citation Controls):
Resolves all weaknesses of Exp1075 (single-seed subsampling & asymmetric stripping):
  1) Measures BOTH Raw Surface Words (zero stripping — 100% symmetric across all languages/ciphers)
     AND Peeled Stems side-by-side.
  2) Uses 100x repeated matched-N subsampling (mean + 95% CI) instead of a single seed.
  3) Decomposes c=2 single-leaf clustering into:
       - Same-Paragraph repeat (both occurrences inside 1 paragraph), vs
       - Different-Paragraph Same-Leaf repeat (across distinct paragraphs of the same leaf),
     and evaluates c=3..5 rare types (single-leaf exclusivity & mean distinct leaves vs null).
  4) Compares all 5 MS 408 sections (Stars Q20, Herbal-A, Herbal-B, Balneo Q13, Pharma) against:
       - Repo data/ controls: Latin Celsus, Old Italian, Greshko Naibbe Cipher, Homophonic Celsus,
         Timm-Schinner Local Self-Citation (W=15).
       - Optional local_data/corpora_full/ controls (graceful fallback if absent): Old French,
         Ancient Greek, Classical Chinese.
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings
from exp1068_herbalA_orthogonal_r18_scale_variance_decomp_and_confound_audit import leaf_num


def latin_pseudo_stem(w: str) -> str:
    return w[2:-2] if len(w) >= 6 else (w[:-2] if len(w) >= 4 else w)


def read_conllu_words(path: Path, max_words: int = 25000) -> list[str]:
    ws = []
    if not path.exists():
        return ws
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 2 or "-" in parts[0] or "." in parts[0]:
            continue
        form = parts[1].strip().lower()
        if form and any(ch.isalpha() for ch in form):
            ws.append(form)
            if len(ws) >= max_words:
                break
    return ws


def make_homophonic_celsus(ws: list[str], seed: int = 10761) -> list[str]:
    """2-to-4-way homophonic word-level cipher on Celsus (each word type gets 3 equiprobable homophones)."""
    rng = np.random.default_rng(seed)
    out = []
    for w in ws:
        k = int(rng.integers(0, 3))
        out.append(f"{w}_h{k}")
    return out


def make_timm_schinner_self_citation(n_tokens: int, seed_vocab: list[str], seed: int = 10762) -> list[str]:
    """Local-window self-citation stream (copies from last W=15 tokens with prob 0.45, mutates 1 char with prob 0.45)."""
    rng = np.random.default_rng(seed)
    alphabet = "aeioudklmopqrsty"
    # Zipfian base pool
    pool = seed_vocab[:800] if len(seed_vocab) >= 800 else seed_vocab
    ranks = np.arange(1, len(pool) + 1, dtype=float)
    probs = (1.0 / (ranks ** 1.05))
    probs /= probs.sum()
    stream = []
    for _ in range(n_tokens):
        if len(stream) >= 5 and rng.random() < 0.45:
            win = stream[-15:]
            w = win[int(rng.integers(0, len(win)))]
            if rng.random() < 0.45 and len(w) >= 3:
                pos = int(rng.integers(0, len(w)))
                ch = alphabet[int(rng.integers(0, len(alphabet)))]
                w = w[:pos] + ch + w[pos + 1 :]
            stream.append(w)
        else:
            stream.append(pool[int(rng.choice(len(pool), p=probs))])
    return stream


def burstiness_metrics(toks: list[str], leaves: list[int], paras: list[int], top_k_exclude: int = 50) -> dict:
    """Compute c=2 and c=3..5 single-leaf exclusivity (same-para vs diff-para) on Rank (top_k_exclude+1)+ rare tokens."""
    all_cnt = Counter(toks)
    top_set = {w for w, _ in all_cnt.most_common(top_k_exclude)}
    r_toks, r_lvs, r_prs = [], [], []
    for t, l, p in zip(toks, leaves, paras):
        if t not in top_set:
            r_toks.append(t)
            r_lvs.append(l)
            r_prs.append(p)

    n_r = len(r_toks)
    cnt = Counter(r_toks)
    occ = defaultdict(list)
    for t, l, p in zip(r_toks, r_lvs, r_prs):
        occ[t].append((l, p))

    # Null probabilities for c=2 under random leaf/para assignment
    l_cnt = Counter(r_lvs)
    p_cnt = Counter(r_prs)
    null_c2_leaf = sum((c / max(n_r, 1)) ** 2 for c in l_cnt.values())
    null_c2_para = sum((c / max(n_r, 1)) ** 2 for c in p_cnt.values())
    null_c2_diff_para_same_leaf = max(null_c2_leaf - null_c2_para, 1e-9)

    c2_types = [t for t, c in cnt.items() if c == 2]
    c2_same_leaf = 0
    c2_same_para = 0
    c2_diff_para_same_leaf = 0
    for t in c2_types:
        (l1, p1), (l2, p2) = occ[t]
        if l1 == l2:
            c2_same_leaf += 1
            if p1 == p2:
                c2_same_para += 1
            else:
                c2_diff_para_same_leaf += 1

    n_c2 = len(c2_types)
    c2_leaf_rate = c2_same_leaf / max(n_c2, 1)
    c2_para_rate = c2_same_para / max(n_c2, 1)
    c2_dp_sl_rate = c2_diff_para_same_leaf / max(n_c2, 1)

    # c=3..5 band
    c35_types = [t for t, c in cnt.items() if 3 <= c <= 5]
    n_c35 = len(c35_types)
    c35_single_leaf = sum(1 for t in c35_types if len({l for l, _ in occ[t]}) == 1)
    c35_mean_leaves = float(np.mean([len({l for l, _ in occ[t]}) for t in c35_types])) if n_c35 else 0.0
    # Null expected single-leaf rate for c=3..5 (weighted by observed c in {3,4,5})
    l_probs = np.array([c / max(n_r, 1) for c in l_cnt.values()], dtype=float)
    null_c35_single = float(np.mean([float(np.sum(l_probs ** cnt[t])) for t in c35_types])) if n_c35 else 0.0
    null_c35_mean_leaves = float(np.mean([float(np.sum(1.0 - (1.0 - l_probs) ** cnt[t])) for t in c35_types])) if n_c35 else 0.0

    # Binomial/Fisher-like exact check vs null not needed here; store raw counts for Fisher
    return {
        "n_total_tokens": len(toks),
        "n_leaves": len(set(leaves)),
        "n_paras": len(set(paras)),
        "n_rare_tokens": n_r,
        "rare_token_share": round(n_r / max(len(toks), 1), 4),
        "c2_n_types": n_c2,
        "c2_same_leaf_cnt": c2_same_leaf,
        "c2_same_para_cnt": c2_same_para,
        "c2_diff_para_same_leaf_cnt": c2_diff_para_same_leaf,
        "c2_same_leaf_rate": round(c2_leaf_rate, 4),
        "c2_null_same_leaf_rate": round(null_c2_leaf, 4),
        "c2_same_leaf_enrichment": round(c2_leaf_rate / max(null_c2_leaf, 1e-9), 3),
        "c2_same_para_rate": round(c2_para_rate, 4),
        "c2_same_para_enrichment": round(c2_para_rate / max(null_c2_para, 1e-9), 3),
        "c2_diff_para_same_leaf_rate": round(c2_dp_sl_rate, 4),
        "c2_diff_para_same_leaf_enrichment": round(c2_dp_sl_rate / null_c2_diff_para_same_leaf, 3),
        "c35_n_types": n_c35,
        "c35_single_leaf_cnt": c35_single_leaf,
        "c35_single_leaf_rate": round(c35_single_leaf / max(n_c35, 1), 4),
        "c35_null_single_leaf_rate": round(null_c35_single, 4),
        "c35_single_leaf_enrichment": round((c35_single_leaf / max(n_c35, 1)) / max(null_c35_single, 1e-9), 3),
        "c35_mean_distinct_leaves": round(c35_mean_leaves, 3),
        "c35_null_mean_distinct_leaves": round(null_c35_mean_leaves, 3),
    }


def matched_n_100x(toks: list[str], leaves: list[int], paras: list[int], target_n_rare: int, n_iter: int = 100, seed: int = 10765) -> dict:
    """100x repeated subsampling of rare tokens to exact target_n_rare (mean + 95% CI)."""
    all_cnt = Counter(toks)
    top50 = {w for w, _ in all_cnt.most_common(50)}
    r_idx = [i for i, t in enumerate(toks) if t not in top50]
    if len(r_idx) <= target_n_rare:
        m = burstiness_metrics(toks, leaves, paras, top_k_exclude=50)
        return {
            "subsampled": False,
            "target_n_rare": target_n_rare,
            "actual_n_rare": len(r_idx),
            "c2_same_leaf_rate_mean": m["c2_same_leaf_rate"],
            "c2_same_leaf_rate_ci95": [m["c2_same_leaf_rate"], m["c2_same_leaf_rate"]],
            "c2_enrichment_mean": m["c2_same_leaf_enrichment"],
            "c2_enrichment_ci95": [m["c2_same_leaf_enrichment"], m["c2_same_leaf_enrichment"]],
            "c2_diff_para_same_leaf_enrichment_mean": m["c2_diff_para_same_leaf_enrichment"],
            "c35_single_leaf_enrichment_mean": m["c35_single_leaf_enrichment"],
        }

    rng = np.random.default_rng(seed)
    rates, enrs, dp_enrs, c35_enrs = [], [], [], []
    r_idx_arr = np.array(r_idx, dtype=int)
    for _ in range(n_iter):
        sub = rng.choice(r_idx_arr, size=target_n_rare, replace=False)
        st = [toks[i] for i in sub]
        sl = [leaves[i] for i in sub]
        sp = [paras[i] for i in sub]
        # Pass top_k_exclude=0 since already filtered to Rank 51+
        m = burstiness_metrics(st, sl, sp, top_k_exclude=0)
        rates.append(m["c2_same_leaf_rate"])
        enrs.append(m["c2_same_leaf_enrichment"])
        dp_enrs.append(m["c2_diff_para_same_leaf_enrichment"])
        c35_enrs.append(m["c35_single_leaf_enrichment"])

    return {
        "subsampled": True,
        "n_iter": n_iter,
        "target_n_rare": target_n_rare,
        "c2_same_leaf_rate_mean": round(float(np.mean(rates)), 4),
        "c2_same_leaf_rate_ci95": [round(float(np.percentile(rates, 2.5)), 4), round(float(np.percentile(rates, 97.5)), 4)],
        "c2_enrichment_mean": round(float(np.mean(enrs)), 3),
        "c2_enrichment_ci95": [round(float(np.percentile(enrs, 2.5)), 3), round(float(np.percentile(enrs, 97.5)), 3)],
        "c2_diff_para_same_leaf_enrichment_mean": round(float(np.mean(dp_enrs)), 3),
        "c35_single_leaf_enrichment_mean": round(float(np.mean(c35_enrs)), 3),
    }


def run_exp1076() -> dict:
    print("=== Exp1076 (Layer-4 Pivot): Codex-Wide c=2 & c=3..5 Rare-Word Single-Leaf Burstiness (Raw vs Stem, 100x CI & Controls) ===")
    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([pr for pr in r1_set if pr], key=len, reverse=True)
    r3_s = sorted([sf for sf in r3_set if sf], key=len, reverse=True)

    # Collect paragraphs per section
    sec_paras = defaultdict(list)  # sec -> list of (leaf_id, para_id, words)
    cur_ws, cur_f, cur_sec = [], None, None
    pid = 0
    for rec in lines:
        if rec.locus_class != "P":
            continue
        f = rec.folio
        sec = fmeta[f].get("I", "?")
        lang = fmeta[f].get("L", "?")
        q = fmeta[f].get("Q", "?")
        if sec == "S" and (q == "T" or leaf_num(f) >= 103):
            bucket = "Stars_Q20"
        elif sec == "H" and lang == "A":
            bucket = "Herbal_A"
        elif sec == "H" and lang == "B":
            bucket = "Herbal_B"
        elif sec == "B":
            bucket = "Balneo_Q13"
        elif sec == "P" and lang == "A":
            bucket = "Pharma_A"
        else:
            continue
        if rec.is_para_start_line or f != cur_f:
            if cur_ws and cur_sec is not None:
                sec_paras[cur_sec].append((leaf_num(cur_f), pid, cur_ws))
                pid += 1
            cur_ws = []
            cur_f = f
            cur_sec = bucket
        cur_ws.extend([t.word for t in rec.tokens if re.match(r"^[a-z]+$", t.word)])
    if cur_ws and cur_sec is not None:
        sec_paras[cur_sec].append((leaf_num(cur_f), pid, cur_ws))

    # Build Stars 11-leaf / 277-para template for external controls
    st_leaf_counts = Counter(l for l, _, ws in sec_paras["Stars_Q20"] if len(ws) >= 10)
    valid_st_leaves = sorted(l for l, c in st_leaf_counts.items() if c >= 10)
    st_template = [(l, p, ws) for l, p, ws in sec_paras["Stars_Q20"] if l in valid_st_leaves and len(ws) >= 10]
    tmpl_lens = [(l, p, len(ws)) for l, p, ws in st_template]
    total_tmpl_toks = sum(n for _, _, n in tmpl_lens)

    def eval_stream(name, raw_toks, stem_toks, lvs, prs, target_raw_rare, target_stem_rare, seed_base):
        raw_full = burstiness_metrics(raw_toks, lvs, prs, top_k_exclude=50)
        stem_full = burstiness_metrics(stem_toks, lvs, prs, top_k_exclude=50)
        raw_100 = matched_n_100x(raw_toks, lvs, prs, target_raw_rare, n_iter=100, seed=seed_base)
        stem_100 = matched_n_100x(stem_toks, lvs, prs, target_stem_rare, n_iter=100, seed=seed_base + 1)
        print(
            f"  [{name:22s}] RAW c=2={raw_full['c2_same_leaf_rate']*100:4.1f}% ({raw_full['c2_same_leaf_enrichment']:.2f}x, "
            f"sameP={raw_full['c2_same_para_enrichment']:.2f}x, diffP={raw_full['c2_diff_para_same_leaf_enrichment']:.2f}x, "
            f"match100={raw_100['c2_enrichment_mean']:.2f}x {raw_100['c2_enrichment_ci95']}) | "
            f"STEM c=2={stem_full['c2_same_leaf_rate']*100:4.1f}% ({stem_full['c2_same_leaf_enrichment']:.2f}x, match100={stem_100['c2_enrichment_mean']:.2f}x) | "
            f"c3-5={raw_full['c35_single_leaf_enrichment']:.2f}x"
        )
        return {
            "raw_word_full": raw_full,
            "peeled_stem_full": stem_full,
            "raw_word_matchedN_100x": raw_100,
            "peeled_stem_matchedN_100x": stem_100,
        }

    # Evaluate Stars_Q20 first to set target_n_rare for raw & stem
    st_raw, st_stem, st_lvs, st_prs = [], [], [], []
    for l, p, ws in st_template:
        for w in ws:
            st_raw.append(w)
            _, st, _ = strip_with_rings(w, r1_s, r3_s)
            st_stem.append(st)
            st_lvs.append(l)
            st_prs.append(p)
    st_raw_m0 = burstiness_metrics(st_raw, st_lvs, st_prs, top_k_exclude=50)
    st_stem_m0 = burstiness_metrics(st_stem, st_lvs, st_prs, top_k_exclude=50)
    target_raw_rare = st_raw_m0["n_rare_tokens"]
    target_stem_rare = st_stem_m0["n_rare_tokens"]
    print(f"  Stars Template: {len(valid_st_leaves)} leaves, {len(st_template)} paras, {total_tmpl_toks} toks | target_rare: raw={target_raw_rare}, stem={target_stem_rare}")

    ms408_sections = {}
    ms408_sections["Stars_Q20"] = eval_stream("MS408_Stars_Q20", st_raw, st_stem, st_lvs, st_prs, target_raw_rare, target_stem_rare, 107600)

    for idx_s, sec_name in enumerate(["Herbal_A", "Herbal_B", "Balneo_Q13", "Pharma_A"], start=1):
        r_ws, s_ws, lvs, prs = [], [], [], []
        for l, p, ws in sec_paras[sec_name]:
            for w in ws:
                r_ws.append(w)
                _, st, _ = strip_with_rings(w, r1_s, r3_s)
                s_ws.append(st)
                lvs.append(l)
                prs.append(p)
        ms408_sections[sec_name] = eval_stream(f"MS408_{sec_name}", r_ws, s_ws, lvs, prs, target_raw_rare, target_stem_rare, 107600 + idx_s * 10)

    # External controls sliced to exact Stars 11-leaf x 277-para template
    def slice_to_template(word_stream: list[str], use_voynich_strip: bool = False):
        if len(word_stream) < total_tmpl_toks:
            # Repeat only if slightly short (never happens for main controls)
            reps = (total_tmpl_toks // max(len(word_stream), 1)) + 2
            word_stream = (word_stream * reps)[:total_tmpl_toks]
        else:
            word_stream = word_stream[:total_tmpl_toks]
        raw_t, stem_t, lvs, prs = [], [], [], []
        pos = 0
        for l, p, plen in tmpl_lens:
            chunk = word_stream[pos : pos + plen]
            pos += plen
            for w in chunk:
                raw_t.append(w)
                if use_voynich_strip:
                    _, st, _ = strip_with_rings(w, r1_s, r3_s)
                    stem_t.append(st)
                else:
                    stem_t.append(latin_pseudo_stem(w))
                lvs.append(l)
                prs.append(p)
        return raw_t, stem_t, lvs, prs

    celsus_ws = [w for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").lower().split() if w.isalpha()]
    italian_ws = [w for w in (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8").lower().split() if w.isalpha()]
    naibbe_ws = [w for w in (ROOT / "data/greshko_naibbe/nathist_output_ciphertext_respaced.txt").read_text(encoding="utf-8").lower().split() if w.isalpha()]
    homo_ws = make_homophonic_celsus(celsus_ws[:total_tmpl_toks], seed=10761)
    ts_ws = make_timm_schinner_self_citation(total_tmpl_toks, list(Counter(st_raw).keys()), seed=10762)

    controls = {}
    ctrl_specs = [
        ("Latin_Celsus", celsus_ws, False),
        ("Old_Italian", italian_ws, False),
        ("Greshko_Naibbe", naibbe_ws, True),
        ("Homophonic_Celsus", homo_ws, False),
        ("TimmSchinner_SelfCit", ts_ws, True),
    ]
    # Optional local_data/corpora_full/ controls (graceful fallback if absent)
    local_dir = ROOT / "local_data" / "corpora_full"
    optional_used = []
    if local_dir.exists():
        for cname, fn in [
            ("Old_French_UD", "old_french.conllu"),
            ("Ancient_Greek_UD", "greek_ancient.conllu"),
            ("Classical_Chinese_UD", "classical_chinese.conllu"),
        ]:
            cpath = local_dir / fn
            if cpath.exists():
                cws = read_conllu_words(cpath, max_words=total_tmpl_toks + 500)
                if len(cws) >= total_tmpl_toks:
                    ctrl_specs.append((cname, cws, False))
                    optional_used.append(cname)

    for idx_c, (cname, cws, use_v) in enumerate(ctrl_specs, start=1):
        rt, st_t, lvs, prs = slice_to_template(cws, use_voynich_strip=use_v)
        controls[cname] = eval_stream(cname, rt, st_t, lvs, prs, target_raw_rare, target_stem_rare, 107700 + idx_c * 10)

    # Direct Fisher exact comparisons on Raw Surface Word c=2 single-leaf exclusivity (Stars vs Celsus & Old Italian & Naibbe)
    s_raw = ms408_sections["Stars_Q20"]["raw_word_full"]
    c_raw = controls["Latin_Celsus"]["raw_word_full"]
    i_raw = controls["Old_Italian"]["raw_word_full"]
    n_raw = controls["Greshko_Naibbe"]["raw_word_full"]

    def f_less(a, b):
        return float(f"{fisher_exact([[a['c2_same_leaf_cnt'], a['c2_n_types'] - a['c2_same_leaf_cnt']], [b['c2_same_leaf_cnt'], b['c2_n_types'] - b['c2_same_leaf_cnt']]], alternative='less')[1]:.4e}")

    direct_tests = {
        "fisher_raw_stars_lt_celsus_c2": f_less(s_raw, c_raw),
        "fisher_raw_stars_lt_italian_c2": f_less(s_raw, i_raw),
        "fisher_raw_stars_lt_naibbe_c2": f_less(s_raw, n_raw),
        "fisher_stem_stars_lt_celsus_c2": f_less(ms408_sections["Stars_Q20"]["peeled_stem_full"], controls["Latin_Celsus"]["peeled_stem_full"]),
    }
    print(f"  [Direct Raw-Word c=2 Fisher] Stars < Celsus p={direct_tests['fisher_raw_stars_lt_celsus_c2']:.3e} | Stars < Italian p={direct_tests['fisher_raw_stars_lt_italian_c2']:.3e} | Stars < Naibbe p={direct_tests['fisher_raw_stars_lt_naibbe_c2']:.3e}")

    out = {
        "experiment": "Exp1076",
        "title": "Codex-Wide c=2 & c=3..5 Rare-Word Single-Leaf Burstiness (Raw vs Stem, Same-Para vs Cross-Para, 100x Matched-N CI & Controls)",
        "stars_template": {
            "n_leaves": len(valid_st_leaves),
            "n_paras": len(st_template),
            "n_tokens": total_tmpl_toks,
            "target_n_rare_raw": target_raw_rare,
            "target_n_rare_stem": target_stem_rare,
            "optional_local_corpora_used": optional_used,
        },
        "ms408_sections": ms408_sections,
        "external_controls": controls,
        "direct_fisher_tests": direct_tests,
    }
    out_path = ROOT / "results/exp1076_codex_wide_rare_c2_c35_single_leaf_burstiness_raw_vs_stem_and_controls.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")
    return out


if __name__ == "__main__":
    run_exp1076()
