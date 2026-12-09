#!/usr/bin/env python3
"""
Exp1112: Full Inventory of local_data/corpora_full/ & Multilingual FP8 Double-Paradox Map
(Raw Surface vs UD Lemma vs Opt3b_StemFirst_Coupled across Unified N=5,000 & Q20 N=10,291 Windows).

Protocol:
  Part 1 (Complete Inventory):
    - Audits all files in local_data/corpora_full/ (size, format, status OK vs EMPTY_0_BYTES,
      total tokens, POS/Lemma availability). Explicitly logs 0-byte empty files
      (old_french.conllu, celsus_de_medicina.xml) without fabrication.
  Part 2 (Multilingual FP8 Double-Paradox Map):
    - Evaluates ALL non-empty real historical/multilingual corpora on TWO windows:
        (W1) Unified N=5,000 window (so smaller corpora <10,291 tokens are never excluded)
        (W2) Exact Q20 11-leaf / 277-paragraph N=10,291 window (full 8-fingerprint scorecard)
    - Three conditions per language where applicable:
        1. Raw_Surface (source_class="Real_Corpus")
        2. UD_Lemma (source_class="Real_Corpus_UD_Lemma", all UD CoNLL-U files with lemmas)
        3. Opt3b_Encoded (source_class="Real_Corpus_Opt3b_Encoded", Exp1111 reversible encoder)
    - Checks whether ANY real language, lemmatization, or reversible Opt3b encoding simultaneously
      satisfies the MS 408 FP8 Double Paradox: h2 <= 1.85 AND Hapax >= 60.0% AND Heaps beta >= 0.75.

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
from exp924_bimodal_core_top50_carrier_vs_rare_tail_slot_and_morphology_anatomy import min_lev_to_set
from exp926_rare_lev2plus_compound_decomposition_and_stars_cohesion_survival import is_2part_compound
from exp1095_seven_fingerprint_hard_scorecard_and_15c_human_encoders import (
    calc_h2,
    evaluate_7_fingerprints,
    make_pseudo_affix_decomp,
)

CORP_DIR = ROOT / "local_data" / "corpora_full"
OUT_JSON = ROOT / "results" / "exp1112_corpora_full_inventory_and_multilingual_fp8_map.json"


def _shannon_h(items: list[str]) -> float:
    n = len(items)
    if n == 0:
        return 0.0
    cnt = Counter(items)
    return float(-sum((c / n) * math.log2(c / n) for c in cnt.values()))


def _heaps_and_hapax(words: list[str]) -> dict:
    n = len(words)
    if n == 0:
        return {"n_tokens": 0, "n_types": 0, "ttr": 0.0, "heaps_beta": 0.0, "hapax_type_pct": 0.0, "hapax_token_pct": 0.0}
    cnt = Counter(words)
    v_tot = len(cnt)
    hapax = sum(1 for c in cnt.values() if c == 1)
    pts = np.unique(np.geomspace(max(50, n // 50), n, 20).astype(int))
    seen = set()
    xs, ys = [], []
    p_set = set(pts.tolist())
    for i, w in enumerate(words, 1):
        seen.add(w)
        if i in p_set:
            xs.append(math.log(i))
            ys.append(math.log(max(len(seen), 1)))
    beta = float(np.polyfit(xs, ys, 1)[0]) if len(xs) >= 2 else 0.0
    return {
        "n_tokens": n,
        "n_types": v_tot,
        "ttr": round(v_tot / max(n, 1), 4),
        "heaps_beta": round(beta, 4),
        "hapax_type_pct": round(100.0 * hapax / max(v_tot, 1), 2),
        "hapax_token_pct": round(100.0 * hapax / max(n, 1), 2),
    }


def _basic_fp8_metrics(words: list[str]) -> dict:
    hh = _heaps_and_hapax(words)
    h2 = calc_h2(words)
    h1 = _shannon_h(words)
    mlen = float(np.mean([len(w) for w in words])) if words else 0.0
    fp8_paradox_pass = bool((h2 <= 1.85) and (hh["hapax_type_pct"] >= 60.0) and (hh["heaps_beta"] >= 0.75))
    return {
        "n_tokens": hh["n_tokens"],
        "n_types": hh["n_types"],
        "ttr": hh["ttr"],
        "h1_word_bits": round(h1, 3),
        "h2_char_bits": round(h2, 3),
        "avg_len": round(mlen, 2),
        "heaps_beta": hh["heaps_beta"],
        "hapax_type_pct": hh["hapax_type_pct"],
        "hapax_token_pct": hh["hapax_token_pct"],
        "passes_fp8_double_paradox": fp8_paradox_pass,
    }


def _atomic_rare_leaf_ratio(
    leaf_paras: list[list[list[str]]],
    strip_fn,
    top50: list[str],
    top50_set: set[str],
    top100_ge2: set[str],
) -> dict:
    f_paras: dict[int, list[set[str]]] = defaultdict(list)
    lev_cache: dict[str, bool] = {}

    def is_atomic_rare(st: str) -> bool:
        if st not in lev_cache:
            if st in top50_set:
                lev_cache[st] = False
            else:
                d = min_lev_to_set(st, top50)
                lev_cache[st] = (d >= 2) and (not is_2part_compound(st, top100_ge2, allow_bridge1=True))
        return lev_cache[st]

    for li, lp in enumerate(leaf_paras):
        for p in lp:
            st_set = set()
            for w in p:
                st = strip_fn(w)
                if is_atomic_rare(st):
                    st_set.add(st)
            if st_set:
                f_paras[li].append(st_set)

    f_sets = {li: ps for li, ps in f_paras.items() if len(ps) >= 2}
    fols = sorted(f_sets.keys())
    if len(fols) < 2:
        return {"n_leaves": len(fols), "same": 0.0, "cross": 0.0, "ratio": 1.0}
    same_v = []
    for f in fols:
        ps = f_sets[f]
        for i in range(len(ps)):
            for j in range(i + 1, len(ps)):
                u = len(ps[i] | ps[j])
                same_v.append(len(ps[i] & ps[j]) / u if u else 0.0)
    cross_sum, cross_n = 0.0, 0
    for i in range(len(fols)):
        for j in range(i + 1, len(fols)):
            for a in f_sets[fols[i]]:
                for b in f_sets[fols[j]]:
                    u = len(a | b)
                    cross_sum += (len(a & b) / u) if u else 0.0
                    cross_n += 1
    sm = float(np.mean(same_v)) if same_v else 0.0
    cm = float(cross_sum / max(cross_n, 1))
    return {"n_leaves": len(fols), "same": round(sm, 5), "cross": round(cm, 5), "ratio": round(sm / max(cm, 1e-9), 3)}


def parse_conllu(path: Path, max_keep: int = 20000) -> dict:
    """Stream-parse a CoNLL-U file: count ALL tokens & POS/lemma coverage, keep first max_keep tokens."""
    total_toks = 0
    has_pos = 0
    has_lemma = 0
    forms, lemmas, upos_list = [], [], []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line or line[0] == "#" or line[0] == "\n":
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            tid = parts[0]
            if "-" in tid or "." in tid:
                continue
            upos = parts[3]
            if upos == "PUNCT":
                continue
            form = parts[1].strip().lower()
            if not form or not any(ch.isalpha() for ch in form):
                continue
            total_toks += 1
            if upos and upos != "_":
                has_pos += 1
            lem = parts[2].strip().lower()
            valid_lem = bool(lem and lem != "_" and any(ch.isalpha() for ch in lem))
            if valid_lem:
                has_lemma += 1
            if len(forms) < max_keep:
                forms.append(form)
                lemmas.append(lem if valid_lem else form)
                upos_list.append(upos)
    return {
        "total_tokens": total_toks,
        "pos_coverage_pct": round(100.0 * has_pos / max(total_toks, 1), 2),
        "lemma_coverage_pct": round(100.0 * has_lemma / max(total_toks, 1), 2),
        "forms": forms,
        "lemmas": lemmas,
        "upos": upos_list,
    }


def parse_xml_latin(path: Path, max_keep: int = 20000) -> dict:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    # Remove header/metadata tags if present, keep body text
    m = re.search(r"<text\b[^>]*>(.*)</text>", raw, flags=re.S | re.I)
    body = m.group(1) if m else raw
    clean = re.sub(r"<[^>]+>", " ", body)
    ws = [w.lower() for w in re.findall(r"[A-Za-z]+", clean)]
    return {"total_tokens": len(ws), "forms": ws[:max_keep]}


def parse_zh_text(path: Path, max_keep: int = 20000) -> dict:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    chars = re.findall(r"[\u4e00-\u9fff]", raw)
    return {"total_tokens": len(chars), "forms": chars[:max_keep]}


def run_exp1112() -> dict:
    print("=== Exp1112: local_data/corpora_full/ Full Inventory & Multilingual FP8 Double-Paradox Map ===")
    if not CORP_DIR.exists():
        print(f"  [CI-SAFE SKIP] {CORP_DIR} not found; skipping external corpus scan.")
        return {"experiment": "Exp1112", "status": "skipped_missing_local_data"}

    # --- Load MS 408 Stars Q20 Reference & Opt3b Encoder Tables ---
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    left18_v = ["<NULL>"] + sorted([p for p in r1_set if p])
    right18_v = ["<NULL>"] + sorted([s for s in r3_set if s])

    def v_decomp(w: str):
        pr, st, su = strip_with_rings(w, r1_s, r3_s)
        return (pr or "<NULL>"), (st if st else w), (su or "<NULL>")

    def strip_core(w: str) -> str:
        return v_decomp(w)[1]

    cnt_all = Counter(strip_core(w) for w in all_p_ws)
    v_stem50 = [s for s, _ in cnt_all.most_common(50)]
    top50_set = set(v_stem50)
    top100_ge2 = {s for s, _ in cnt_all.most_common(100) if len(s) >= 2}

    complete_11 = ["f103", "f104", "f105", "f106", "f107", "f108", "f111", "f112", "f113", "f114", "f115"]
    bifolium_pairs = [(1, 10), (2, 9), (3, 8), (4, 7), (5, 6)]
    leaf_to_bif = {0: 0, 1: 1, 10: 1, 2: 2, 9: 2, 3: 3, 8: 3, 4: 4, 7: 4, 5: 5, 6: 5}
    leaf_map = {f: i for i, f in enumerate(complete_11)}

    q20_ll = [[] for _ in complete_11]
    q20_sd = [[] for _ in complete_11]
    cur_l, cur_f, cur_li, cur_s = [], None, None, None
    for r in lines:
        if r.locus_class != "P":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws or not (r.section == "S" and r.quire == "T" and r.folio[:-1] in leaf_map):
            continue
        bf = r.folio[:-1]
        if r.is_para_start_line or r.folio != cur_f:
            if cur_l:
                q20_ll[cur_li].append(cur_l); q20_sd[cur_li].append(cur_s)
            cur_l = [ws]; cur_f = r.folio; cur_li = leaf_map[bf]; cur_s = r.folio[-1]
        else:
            cur_l.append(ws)
    if cur_l:
        q20_ll[cur_li].append(cur_l); q20_sd[cur_li].append(cur_s)

    q20_lp = [[[w for ln in p for w in ln] for p in lp] for lp in q20_ll]
    template_shapes = [[[len(ln) for ln in p] for p in lp] for lp in q20_ll]
    q20_flat = [w for lp in q20_lp for p in lp for w in p]
    q20_n = len(q20_flat)  # 10,291

    # Opt3b coupled tables (exact Exp1111 specification)
    stem_to_words = defaultdict(Counter)
    q20_set_counts = Counter(q20_flat)
    all_set_counts = Counter(all_p_ws)
    for w, cnt in all_set_counts.items():
        wt = cnt + 5 * q20_set_counts.get(w, 0)
        l18, st, r18 = v_decomp(w)
        stem_to_words[st][(l18, r18, w)] += wt
    attested_stems_ranked = [st for st, _ in sorted(stem_to_words.items(), key=lambda kv: -sum(kv[1].values()))]

    l18_p = np.array([sum(1 for w in q20_flat if v_decomp(w)[0] == x) for x in left18_v], dtype=float)
    l18_p = (l18_p + 1) / (l18_p.sum() + len(left18_v))
    r18_p = np.array([sum(1 for w in q20_flat if v_decomp(w)[2] == x) for x in right18_v], dtype=float)
    r18_p = (r18_p + 1) / (r18_p.sum() + len(right18_v))
    seam_pref_counts = defaultdict(Counter)
    for lp_l in q20_ll:
        for l_list in lp_l:
            for ln in l_list:
                for k in range(1, len(ln)):
                    if ln[k - 1]:
                        seam_pref_counts[ln[k - 1][-1]][v_decomp(ln[k])[0]] += 1

    bif_mode = {b: (1.0 if b % 2 == 0 else -1.0) for b in range(6)}
    r_pol = np.array([1.0 if ("a" in s or "i" in s or s in ("r", "ol", "or")) else -1.0 for s in right18_v])
    l_pol = np.array([1.0 if s in ("qok", "qo", "ot", "che") else -0.5 for s in left18_v])
    r_non_m_mask = np.array([0.0 if s.endswith("m") else 1.0 for s in right18_v])
    l18_idx = {x: i for i, x in enumerate(left18_v)}
    r18_idx = {x: i for i, x in enumerate(right18_v)}

    def pack_stream(stream: list[str]):
        ll, lp = [], []
        idx = 0
        for leaf_sh in template_shapes:
            l_p, l_l = [], []
            for p_sh in leaf_sh:
                p_lines, p_flat = [], []
                for ln_len in p_sh:
                    seg = stream[idx:idx + ln_len]
                    idx += ln_len
                    p_lines.append(seg); p_flat.extend(seg)
                l_l.append(p_lines); l_p.append(p_flat)
            ll.append(l_l); lp.append(l_p)
        return lp, ll

    def encode_opt3b_stream(stream_10291: list[str], seed_offset: int) -> dict:
        rng_l = np.random.default_rng(1112 + seed_offset)
        p_cnt = Counter(stream_10291)
        uniq_pt = [w for w, _ in p_cnt.most_common()]
        enc_st = {w: attested_stems_ranked[i % len(attested_stems_ranked)] for i, w in enumerate(uniq_pt)}
        _, plain_ll = pack_stream(stream_10291)
        lp_out, ll_out = [], []
        cw_to_pt = defaultdict(Counter)
        n_tok = 0
        for li, (leaf_sh, p_leaf) in enumerate(zip(template_shapes, plain_ll)):
            b_sign = bif_mode[leaf_to_bif[li]]
            z_l = b_sign * 0.45 * l_pol + rng_l.normal(0, 0.35, size=len(left18_v))
            z_r = b_sign * 0.55 * r_pol + rng_l.normal(0, 0.35, size=len(right18_v))
            l_p, l_l = [], []
            for p_sh, p_src in zip(leaf_sh, p_leaf):
                z_l = 0.72 * z_l + (1 - 0.72) * (b_sign * 0.45 * l_pol) + np.sqrt(1 - 0.72 ** 2) * rng_l.normal(0, 0.65, size=len(left18_v))
                z_r = 0.72 * z_r + (1 - 0.72) * (b_sign * 0.55 * r_pol) + np.sqrt(1 - 0.72 ** 2) * rng_l.normal(0, 0.65, size=len(right18_v))
                pl_base = l18_p * np.exp(np.clip(z_l, -2.2, 2.2)); pl_base /= pl_base.sum()
                pr_base = r18_p * np.exp(np.clip(z_r, -2.2, 2.2)) * r_non_m_mask; pr_base /= pr_base.sum()
                p_lines, p_flat = [], []
                for li_idx, (ln_len, ln_src) in enumerate(zip(p_sh, p_src)):
                    seg = []
                    is_norm = (li_idx < len(p_sh) - 1)
                    for wi, pw in enumerate(ln_src):
                        pl_cur = pl_base.copy()
                        if wi > 0 and seg[-1]:
                            sc = seam_pref_counts.get(seg[-1][-1])
                            if sc:
                                tot_sc = sum(sc.values()) + 1.0
                                boost = np.array([(sc.get(p, 0) + 0.15) / tot_sc for p in left18_v])
                                pl_cur = pl_cur * (boost ** 2.6)
                                pl_cur /= pl_cur.sum()
                        m_flag = (is_norm and wi == ln_len - 1 and rng_l.random() < 0.25)
                        st = enc_st[pw]
                        items = list(stem_to_words[st].items())
                        if m_flag:
                            m_items = [it for it in items if it[0][2].endswith("m")]
                            if m_items:
                                items = m_items
                        wts = np.array([
                            pl_cur[l18_idx[l]] * (pr_base[r18_idx[r]] + 0.01) * (cnt ** 0.35)
                            for (l, r, _), cnt in items
                        ], dtype=float)
                        if wts.sum() <= 0:
                            wts = np.ones(len(items), dtype=float)
                        wts /= wts.sum()
                        w_out = items[int(rng_l.choice(len(items), p=wts))][0][2]
                        seg.append(w_out); p_flat.append(w_out)
                        cw_to_pt[w_out][pw] += 1; n_tok += 1
                    p_lines.append(seg)
                l_l.append(p_lines); l_p.append(p_flat)
            ll_out.append(l_l); lp_out.append(l_p)
        n_dec = sum(c.most_common(1)[0][1] for c in cw_to_pt.values())
        dec_pct = 100.0 * n_dec / max(n_tok, 1)
        sc = evaluate_7_fingerprints(lp_out, ll_out, q20_sd, bifolium_pairs, v_decomp, left18_v, right18_v, v_stem50, np.random.default_rng(1112 + seed_offset))
        flat_enc = [w for lp in lp_out for p in lp for w in p]
        fp8 = _basic_fp8_metrics(flat_enc)
        atomic = _atomic_rare_leaf_ratio(lp_out, strip_core, v_stem50, top50_set, top100_ge2)
        return {
            "source_class": "Real_Corpus_Opt3b_Encoded",
            "decodability_pct": round(dec_pct, 2),
            "score_out_of_7": sc["score_out_of_7"],
            "flags": sc["flags"],
            "fp8": fp8,
            "fp8_atomic_rare_ratio": atomic["ratio"],
            "metrics_7fp": sc["metrics"],
        }

    # --- PART 1: Complete File Inventory ---
    print("\n--- PART 1: FULL INVENTORY OF local_data/corpora_full/ ---")
    inventory = []
    parsed_corpora = {}  # key -> {"label", "format", "forms", "lemmas"(optional), "total_tokens"}
    celsus_combined_forms = []
    celsus_total_tokens = 0

    for fpath in sorted(CORP_DIR.iterdir()):
        if not fpath.is_file():
            continue
        sz = fpath.stat().st_size
        fname = fpath.name
        entry = {
            "filename": fname,
            "size_bytes": sz,
            "size_kb": round(sz / 1024.0, 1),
            "status": "EMPTY_0_BYTES" if sz == 0 else "OK",
        }
        if fname.endswith(".conllu"):
            entry["file_type"] = "UD_CoNLL-U"
            if sz == 0:
                entry.update({"status": "EMPTY_0_BYTES", "total_tokens": 0, "has_pos": False, "has_lemma": False})
            else:
                p = parse_conllu(fpath, max_keep=15000)
                if p["total_tokens"] < 100:
                    entry.update({"status": "EMPTY_OR_STUB", "total_tokens": p["total_tokens"], "has_pos": False, "has_lemma": False})
                else:
                    entry.update({
                        "total_tokens": p["total_tokens"],
                        "has_pos": p["pos_coverage_pct"] > 50.0,
                        "pos_coverage_pct": p["pos_coverage_pct"],
                        "has_lemma": p["lemma_coverage_pct"] > 50.0,
                        "lemma_coverage_pct": p["lemma_coverage_pct"],
                    })
                    lang_key = f"UD_{fname.replace('.conllu', '')}"
                    parsed_corpora[lang_key] = {
                        "format": "UD_CoNLL-U",
                        "total_tokens": p["total_tokens"],
                        "forms": p["forms"],
                        "lemmas": p["lemmas"] if p["lemma_coverage_pct"] > 50.0 else None,
                    }
        elif fname.endswith(".xml"):
            entry["file_type"] = "XML_Latin"
            if sz == 0:
                entry.update({"status": "EMPTY_0_BYTES", "total_tokens": 0, "has_pos": False, "has_lemma": False})
            else:
                p = parse_xml_latin(fpath, max_keep=15000)
                if p["total_tokens"] < 100:
                    entry.update({"status": "EMPTY_OR_STUB", "total_tokens": p["total_tokens"], "has_pos": False, "has_lemma": False})
                else:
                    entry.update({"total_tokens": p["total_tokens"], "has_pos": False, "has_lemma": False})
                    celsus_combined_forms.extend(p["forms"])
                    celsus_total_tokens += p["total_tokens"]
        elif fname in ("bencao_gangmu.txt", "shanghan_lun.txt", "shennong_bencao.txt", "tangtou_gejue.txt"):
            entry["file_type"] = "Classical_ZH_Medical_Text"
            p = parse_zh_text(fpath, max_keep=15000)
            entry.update({"total_tokens": p["total_tokens"], "has_pos": False, "has_lemma": False})
            parsed_corpora[f"ZH_{fname.replace('.txt', '')}"] = {
                "format": "Classical_ZH_Char",
                "total_tokens": p["total_tokens"],
                "forms": p["forms"],
                "lemmas": None,
            }
        else:
            entry["file_type"] = "Reference_Lookup_Table"
            entry.update({"total_tokens": None, "has_pos": False, "has_lemma": False})
        inventory.append(entry)
        print(f"  {fname:28s} | {entry['size_kb']:8.1f} KB | {entry['status']:13s} | toks={str(entry.get('total_tokens')):>8s} | pos={entry['has_pos']} lem={entry['has_lemma']}")

    if celsus_combined_forms:
        parsed_corpora["XML_celsus_latin_4to6"] = {
            "format": "XML_Latin_Books4to6",
            "total_tokens": celsus_total_tokens,
            "forms": celsus_combined_forms[:15000],
            "lemmas": None,
        }

    # --- MS 408 Reference on BOTH N=5,000 and N=10,291 ---
    ms_w5k = _basic_fp8_metrics(q20_flat[:5000])
    ms_w10k = _basic_fp8_metrics(q20_flat)
    ms_sc = evaluate_7_fingerprints(q20_lp, q20_ll, q20_sd, bifolium_pairs, v_decomp, left18_v, right18_v, v_stem50, np.random.default_rng(1112))
    ms_atomic = _atomic_rare_leaf_ratio(q20_lp, strip_core, v_stem50, top50_set, top100_ge2)

    print(f"\n  [MS408_StarsQ20_Real] W5k: h2={ms_w5k['h2_char_bits']:.2f} Heaps={ms_w5k['heaps_beta']:.3f} Hapax={ms_w5k['hapax_type_pct']:.1f}% | "
          f"W10k: h2={ms_w10k['h2_char_bits']:.2f} Heaps={ms_w10k['heaps_beta']:.3f} Hapax={ms_w10k['hapax_type_pct']:.1f}% Atomic={ms_atomic['ratio']:.3f}x 7FP={ms_sc['score_out_of_7']}/7")

    # --- PART 2: Multilingual FP8 Map across ALL non-empty real corpora ---
    print("\n--- PART 2: MULTILINGUAL FP8 MAP (W1: N=5,000 & W2: N=10,291 Q20 TEMPLATE) ---")
    multilingual_map = {}
    any_raw_paradox = []
    any_lem_paradox = []
    any_opt3b_paradox = []

    for idx_c, (ckey, cinfo) in enumerate(sorted(parsed_corpora.items())):
        forms = cinfo["forms"]
        lemmas = cinfo["lemmas"]
        n_avail = len(forms)

        # Window 1: Unified N=5,000 (or full if < 5,000)
        w1_n = min(5000, n_avail)
        w1_raw = _basic_fp8_metrics(forms[:w1_n])
        w1_raw["source_class"] = "Real_Corpus"
        w1_lem = None
        if lemmas is not None:
            w1_lem = _basic_fp8_metrics(lemmas[:w1_n])
            w1_lem["source_class"] = "Real_Corpus_UD_Lemma"

        # Window 2: Exact Q20 N=10,291 (only if >= 10,291 real tokens, ZERO repetition!)
        w2_raw = None
        w2_lem = None
        w2_opt3b = None
        if n_avail >= q20_n:
            s10k = forms[:q20_n]
            w2_raw_fp8 = _basic_fp8_metrics(s10k)
            lp_r, ll_r = pack_stream(s10k)
            d_r, l_r, r_r, st_r = make_pseudo_affix_decomp(s10k)
            sc_r = evaluate_7_fingerprints(lp_r, ll_r, q20_sd, bifolium_pairs, d_r, l_r, r_r, st_r, np.random.default_rng(11120 + idx_c))
            w2_raw = {
                "source_class": "Real_Corpus",
                "score_out_of_7": sc_r["score_out_of_7"],
                "flags": sc_r["flags"],
                "fp8": w2_raw_fp8,
            }
            if w2_raw_fp8["passes_fp8_double_paradox"]:
                any_raw_paradox.append(ckey)

            if lemmas is not None:
                l10k = lemmas[:q20_n]
                w2_lem = _basic_fp8_metrics(l10k)
                w2_lem["source_class"] = "Real_Corpus_UD_Lemma"
                if w2_lem["passes_fp8_double_paradox"]:
                    any_lem_paradox.append(ckey)

            w2_opt3b = encode_opt3b_stream(s10k, seed_offset=idx_c * 31 + 7)
            if w2_opt3b["fp8"]["passes_fp8_double_paradox"]:
                any_opt3b_paradox.append(ckey)
        else:
            if w1_raw["passes_fp8_double_paradox"]:
                any_raw_paradox.append(f"{ckey}(W5k)")
            if w1_lem and w1_lem["passes_fp8_double_paradox"]:
                any_lem_paradox.append(f"{ckey}(W5k)")

        multilingual_map[ckey] = {
            "format": cinfo["format"],
            "total_tokens_in_file": cinfo["total_tokens"],
            "w1_n5000_raw": w1_raw,
            "w1_n5000_ud_lemma": w1_lem,
            "w2_n10291_raw": w2_raw,
            "w2_n10291_ud_lemma": w2_lem,
            "w2_n10291_opt3b": w2_opt3b,
        }
        lem_str = f"Lem(h2={w1_lem['h2_char_bits']:.2f},B={w1_lem['heaps_beta']:.3f},Hpx={w1_lem['hapax_type_pct']:.1f}%)" if w1_lem else "Lem=N/A"
        opt_str = (
            f"Opt3b(7FP={w2_opt3b['score_out_of_7']}/7,Dec={w2_opt3b['decodability_pct']:.1f}%,h2={w2_opt3b['fp8']['h2_char_bits']:.2f},"
            f"B={w2_opt3b['fp8']['heaps_beta']:.3f},Hpx={w2_opt3b['fp8']['hapax_type_pct']:.1f}%,At={w2_opt3b['fp8_atomic_rare_ratio']:.2f}x)"
            if w2_opt3b else "Opt3b=<10291_toks"
        )
        print(
            f"  {ckey:24s} (N={cinfo['total_tokens']:7d}) | Raw5k(h2={w1_raw['h2_char_bits']:.2f},B={w1_raw['heaps_beta']:.3f},Hpx={w1_raw['hapax_type_pct']:.1f}%) | "
            f"{lem_str} | {opt_str}"
        )

    res = {
        "experiment": "Exp1112",
        "title": "Full Inventory of local_data/corpora_full/ & Multilingual FP8 Double-Paradox Map (Raw Surface vs UD Lemma vs Opt3b Across N=5,000 & N=10,291)",
        "inventory_summary": {
            "total_files": len(inventory),
            "empty_or_stub_files": [x["filename"] for x in inventory if x["status"] in ("EMPTY_0_BYTES", "EMPTY_OR_STUB")],
            "non_empty_corpora_evaluated": len(parsed_corpora),
            "corpora_with_ge_10291_tokens": sum(1 for v in multilingual_map.values() if v["w2_n10291_raw"] is not None),
        },
        "part1_full_inventory": inventory,
        "ms408_reference": {
            "source_class": "MS408_GroundTruth",
            "w1_n5000": ms_w5k,
            "w2_n10291": ms_w10k,
            "score_out_of_7": ms_sc["score_out_of_7"],
            "flags": ms_sc["flags"],
            "fp8_atomic_rare_ratio": ms_atomic["ratio"],
        },
        "part2_multilingual_fp8_map": multilingual_map,
        "fp8_double_paradox_verdict": {
            "criteria": "h2 <= 1.85 AND Hapax >= 60.0% AND Heaps_beta >= 0.75",
            "raw_surface_passers": any_raw_paradox,
            "ud_lemma_passers": any_lem_paradox,
            "opt3b_encoded_passers": any_opt3b_paradox,
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n  FP8 Double-Paradox Passers -> Raw: {any_raw_paradox} | UD_Lemma: {any_lem_paradox} | Opt3b: {any_opt3b_paradox}")
    print(f"Saved -> {OUT_JSON.relative_to(ROOT)}")
    return res


if __name__ == "__main__":
    run_exp1112()
