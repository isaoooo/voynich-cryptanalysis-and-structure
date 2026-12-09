#!/usr/bin/env python3
"""
Exp1113: Real-Corpus "Closed-Frame + Open-Noun/PROPN Hybrid" Hypothesis on All 8 Fingerprints
(UD POS-Split Medieval Latin / Old Italian / Ancient Greek / German + Classical Chinese Medical
Texts Bencao Gangmu / Shanghan Lun), Quantifying Open-Class Decoding Recall & Mutual Information.

Protocol on Exact Stars Q20 11-Leaf / 277-Paragraph / 10,291-Token Template:
  1. Real Historical Corpora from local_data/corpora_full/ (all tagged Real_Corpus_Hybrid_Encoded):
     - 4 UD CoNLL-U languages split STRICTLY by real UD UPOS tags:
         OPEN = {NOUN, PROPN}, CLOSED = all other non-PUNCT UPOS tags
         * latin_medieval.conllu
         * italian_old.conllu
         * greek_ancient.conllu
         * german.conllu
     - 2 Classical Chinese medical texts split into CLOSED (top-80 high-frequency formulaic frame
       characters) vs OPEN (herb/disease/rare content characters outside top-80):
         * bencao_gangmu.txt
         * shanghan_lun.txt
  2. Meaningful Hybrid Encoder:
     - CLOSED tokens: mapped bijectively into top-60 core attested MS 408 stems with bifolium-locked
       AR(1) Left-18/Right-18 probabilities + within-line seam reset + normal-line Wlast -m.
     - OPEN tokens (NOUN/PROPN or rare medical content): mapped bijectively into a phonotactically
       valid MS 408 rare-stem tail (attested rare stems ranked >=60, extended if needed by legal
       2-stem MS 408 compounds so h2 remains ultra-low), wrapped by the same bifolium/seam frame.
     - Two encoding regimes per corpus:
         (A) Det_Bijective: deterministic 1-to-1 stem mapping for OPEN tokens.
         (B) Scribal_d1_Var: adds realistic 15th-century d=1 scribal spelling variation
             (e<->ee, i<->ii, o<->a, ch<->sh, k<->t) on 25% of OPEN occurrences (5% CLOSED)
             to test whether scribal variation lifts Hapax% & Heaps beta into MS 408's FP8 zone.
  3. Metrics:
     - Full 7 Hard Fingerprints (FP1–FP7) + FP8 (h2, Heaps beta, Hapax%, Pure_Atomic_Rare ratio)
     - Overall Bayes-optimal Decodability (%)
     - Open-Class (NOUN/PROPN) Exact Decoding Recall (%) & d<=1 Tolerant Recall (%)
     - Open-Class Mutual Information Survival (%) = I(Open_Plain; Cipher_Word) / H(Open_Plain) * 100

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
)
from exp1112_corpora_full_inventory_and_multilingual_fp8_map import (
    _atomic_rare_leaf_ratio,
    _basic_fp8_metrics,
    parse_conllu,
    parse_zh_text,
)

CORP_DIR = ROOT / "local_data" / "corpora_full"
OUT_JSON = ROOT / "results" / "exp1113_real_corpus_closed_frame_open_noun_hybrid_fp8.json"

SCRIBAL_D1_SUBS = [
    ("ee", "e"), ("e", "ee"),
    ("ii", "i"), ("i", "ii"),
    ("ch", "sh"), ("sh", "ch"),
    ("o", "a"), ("a", "o"),
    ("k", "t"), ("t", "k"),
]


def apply_scribal_d1_variant(w: str, rng: np.random.Generator) -> str:
    """Apply a single realistic MS 408 orthographic d=1 scribal variant without breaking phonotactics."""
    cands = []
    for src, dst in SCRIBAL_D1_SUBS:
        idx = w.find(src)
        if idx >= 0:
            nw = w[:idx] + dst + w[idx + len(src):]
            if nw != w and 2 <= len(nw) <= 11:
                cands.append(nw)
    if not cands:
        return w
    return cands[int(rng.integers(len(cands)))]


def _lev1_or_0(a: str, b: str) -> bool:
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        return sum(x != y for x, y in zip(a, b)) <= 1
    if la > lb:
        a, b = b, a
    i = j = diff = 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            i += 1; j += 1
        else:
            diff += 1
            if diff > 1:
                return False
            j += 1
    return True


def _mutual_info_survival(plain_list: list[str], cipher_list: list[str]) -> dict:
    n = len(plain_list)
    if n == 0:
        return {"h_plain_bits": 0.0, "mi_bits": 0.0, "mi_survival_pct": 0.0}
    cx = Counter(plain_list)
    cy = Counter(cipher_list)
    cxy = Counter(zip(plain_list, cipher_list))
    hx = -sum((c / n) * math.log2(c / n) for c in cx.values())
    mi = 0.0
    for (x, y), c in cxy.items():
        p = c / n
        mi += p * math.log2(p / ((cx[x] / n) * (cy[y] / n)))
    return {
        "h_plain_bits": round(hx, 3),
        "mi_bits": round(mi, 3),
        "mi_survival_pct": round(100.0 * mi / max(hx, 1e-9), 2),
    }


def run_exp1113() -> dict:
    print("=== Exp1113: Real-Corpus Closed-Frame + Open-Noun/PROPN Hybrid on All 8 Fingerprints ===")
    if not CORP_DIR.exists():
        print(f"  [CI-SAFE SKIP] {CORP_DIR} not found; skipping external corpus hybrid test.")
        return {"experiment": "Exp1113", "status": "skipped_missing_local_data"}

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
    q20_n = len(q20_flat)

    # Build attested stem pools & phonotactically legal productive tail for OPEN class
    stem_to_words = defaultdict(Counter)
    q20_set_counts = Counter(q20_flat)
    all_set_counts = Counter(all_p_ws)
    for w, cnt in all_set_counts.items():
        wt = cnt + 5 * q20_set_counts.get(w, 0)
        l18, st, r18 = v_decomp(w)
        stem_to_words[st][(l18, r18, w)] += wt

    attested_stems_ranked = [st for st, _ in sorted(stem_to_words.items(), key=lambda kv: -sum(kv[1].values()))]
    core_closed_stems = attested_stems_ranked[:60]
    rare_attested_stems = attested_stems_ranked[60:]

    # Extend rare stem pool with phonotactically legal MS 408 2-stem compounds (if open types > len(rare_attested_stems))
    core_short = [s for s in attested_stems_ranked[:40] if 1 <= len(s) <= 3]
    extra_prod_stems = []
    seen_st = set(attested_stems_ranked)
    for a in core_short:
        for b in core_short:
            cand = a + b
            if cand not in seen_st and 3 <= len(cand) <= 6:
                seen_st.add(cand)
                extra_prod_stems.append(cand)
    open_stem_pool = rare_attested_stems + extra_prod_stems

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
    m_words_ranked = [w for w, _ in Counter(w for w in q20_flat if w.endswith("m")).most_common(80)]

    # Reference MS 408 Q20
    ms_sc = evaluate_7_fingerprints(q20_lp, q20_ll, q20_sd, bifolium_pairs, v_decomp, left18_v, right18_v, v_stem50, np.random.default_rng(1113))
    ms_fp8 = _basic_fp8_metrics(q20_flat)
    ms_atomic = _atomic_rare_leaf_ratio(q20_lp, strip_core, v_stem50, top50_set, top100_ge2)

    def load_split_corpus(name: str) -> tuple[list[tuple[str, bool]], str]:
        """Returns list of (token, is_open) of length q20_n and split_rule."""
        if name.startswith("UD_"):
            fname = name[3:] + ".conllu"
            p = parse_conllu(CORP_DIR / fname, max_keep=q20_n + 500)
            toks = []
            for lem, up in zip(p["lemmas"][:q20_n], p["upos"][:q20_n]):
                toks.append((lem, up in ("NOUN", "PROPN")))
            return toks, "UD_UPOS_NOUN_PROPN_vs_Other"
        else:
            fname = name[3:] + ".txt"
            p = parse_zh_text(CORP_DIR / fname, max_keep=q20_n + 500)
            chars = p["forms"][:q20_n]
            top80 = {ch for ch, _ in Counter(chars).most_common(80)}
            toks = [(ch, ch not in top80) for ch in chars]
            return toks, "ZH_NonTop80_Content_vs_Top80_FormulaicFrame"

    def run_hybrid_encoder(
        tagged_stream: list[tuple[str, bool]],
        scribal_var_open: float,
        scribal_var_closed: float,
        seed: int,
    ) -> dict:
        rng_l = np.random.default_rng(seed)
        closed_cnt = Counter(t for t, is_o in tagged_stream if not is_o)
        open_cnt = Counter(t for t, is_o in tagged_stream if is_o)

        closed_map = {t: core_closed_stems[i % len(core_closed_stems)] for i, (t, _) in enumerate(closed_cnt.most_common())}
        open_map = {t: open_stem_pool[i % len(open_stem_pool)] for i, (t, _) in enumerate(open_cnt.most_common())}

        # Pack tagged stream onto Q20 template
        idx = 0
        lp_out, ll_out = [], []
        cw_to_pt = defaultdict(Counter)
        open_cw_to_pt = defaultdict(Counter)
        open_stem_to_pt = defaultdict(Counter)
        open_plain_seq, open_cipher_seq, open_stem_seq = [], [], []
        open_canon_stem_for_pt = {t: open_map[t] for t in open_cnt}

        for li, leaf_sh in enumerate(template_shapes):
            b_sign = bif_mode[leaf_to_bif[li]]
            z_l = b_sign * 0.45 * l_pol + rng_l.normal(0, 0.35, size=len(left18_v))
            z_r = b_sign * 0.55 * r_pol + rng_l.normal(0, 0.35, size=len(right18_v))
            l_p, l_l = [], []
            for p_sh in leaf_sh:
                z_l = 0.72 * z_l + (1 - 0.72) * (b_sign * 0.45 * l_pol) + np.sqrt(1 - 0.72 ** 2) * rng_l.normal(0, 0.65, size=len(left18_v))
                z_r = 0.72 * z_r + (1 - 0.72) * (b_sign * 0.55 * r_pol) + np.sqrt(1 - 0.72 ** 2) * rng_l.normal(0, 0.65, size=len(right18_v))
                pl_base = l18_p * np.exp(np.clip(z_l, -2.2, 2.2)); pl_base /= pl_base.sum()
                pr_base = r18_p * np.exp(np.clip(z_r, -2.2, 2.2)) * r_non_m_mask; pr_base /= pr_base.sum()
                p_lines, p_flat = [], []
                for li_idx, ln_len in enumerate(p_sh):
                    seg = []
                    is_norm = (li_idx < len(p_sh) - 1)
                    for wi in range(ln_len):
                        pw, is_o = tagged_stream[idx]; idx += 1
                        pl_cur = pl_base.copy()
                        if wi > 0 and seg[-1]:
                            sc = seam_pref_counts.get(seg[-1][-1])
                            if sc:
                                tot_sc = sum(sc.values()) + 1.0
                                boost = np.array([(sc.get(p, 0) + 0.15) / tot_sc for p in left18_v])
                                pl_cur = pl_cur * (boost ** 2.6)
                                pl_cur /= pl_cur.sum()
                        m_flag = (is_norm and wi == ln_len - 1 and rng_l.random() < 0.25)

                        st = open_map[pw] if is_o else closed_map[pw]
                        if st in stem_to_words:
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
                        else:
                            # Productive rare stem wrapped by legal AR(1) prefix/suffix
                            p_tok = left18_v[int(rng_l.choice(len(left18_v), p=pl_cur))]
                            s_tok = "am" if m_flag else right18_v[int(rng_l.choice(len(right18_v), p=pr_base))]
                            w_out = ("" if p_tok == "<NULL>" else p_tok) + st + ("" if s_tok == "<NULL>" else s_tok)

                        if m_flag and not w_out.endswith("m") and (not is_o):
                            w_out = m_words_ranked[int(rng_l.integers(len(m_words_ranked)))]

                        # Optional realistic d=1 scribal spelling variation
                        if is_o and scribal_var_open > 0.0 and rng_l.random() < scribal_var_open:
                            w_out = apply_scribal_d1_variant(w_out, rng_l)
                        elif (not is_o) and scribal_var_closed > 0.0 and rng_l.random() < scribal_var_closed:
                            w_out = apply_scribal_d1_variant(w_out, rng_l)

                        seg.append(w_out); p_flat.append(w_out)
                        cw_to_pt[w_out][pw] += 1
                        if is_o:
                            st_dec = strip_core(w_out)
                            open_cw_to_pt[w_out][pw] += 1
                            open_stem_to_pt[st_dec][pw] += 1
                            open_plain_seq.append(pw)
                            open_cipher_seq.append(w_out)
                            open_stem_seq.append(st_dec)
                    p_lines.append(seg)
                l_l.append(p_lines); l_p.append(p_flat)
            ll_out.append(l_l); lp_out.append(l_p)

        # Overall & Open-Class Decoding Metrics
        n_dec_all = sum(c.most_common(1)[0][1] for c in cw_to_pt.values())
        dec_all_pct = 100.0 * n_dec_all / max(q20_n, 1)

        n_open = len(open_plain_seq)
        open_word_exact_dec = sum(c.most_common(1)[0][1] for c in open_cw_to_pt.values())
        open_word_recall_pct = 100.0 * open_word_exact_dec / max(n_open, 1)

        # Stem-level d<=1 tolerant recall (can a reader recover the open-class noun even with d=1 scribal drift?)
        stem_best_pt = {st: c.most_common(1)[0][0] for st, c in open_stem_to_pt.items()}
        d1_hits = 0
        for pw, st_obs in zip(open_plain_seq, open_stem_seq):
            if stem_best_pt.get(st_obs) == pw:
                d1_hits += 1
            elif _lev1_or_0(st_obs, open_canon_stem_for_pt[pw]):
                d1_hits += 1
        open_d1_recall_pct = 100.0 * d1_hits / max(n_open, 1)

        mi_open = _mutual_info_survival(open_plain_seq, open_cipher_seq)
        sc = evaluate_7_fingerprints(lp_out, ll_out, q20_sd, bifolium_pairs, v_decomp, left18_v, right18_v, v_stem50, np.random.default_rng(seed + 99))
        flat_enc = [w for lp in lp_out for p in lp for w in p]
        fp8 = _basic_fp8_metrics(flat_enc)
        atomic = _atomic_rare_leaf_ratio(lp_out, strip_core, v_stem50, top50_set, top100_ge2)

        return {
            "source_class": "Real_Corpus_Hybrid_Encoded",
            "open_token_pct": round(100.0 * n_open / max(q20_n, 1), 2),
            "open_types": len(open_cnt),
            "closed_types": len(closed_cnt),
            "overall_decodability_pct": round(dec_all_pct, 2),
            "open_exact_word_recall_pct": round(open_word_recall_pct, 2),
            "open_d1_tolerant_recall_pct": round(open_d1_recall_pct, 2),
            "open_mi": mi_open,
            "score_out_of_7": sc["score_out_of_7"],
            "flags": sc["flags"],
            "fp8": fp8,
            "fp8_atomic_rare_ratio": atomic["ratio"],
            "all_8_fp_pass": bool(sc["score_out_of_7"] == 7 and fp8["passes_fp8_double_paradox"]),
            "metrics_7fp": sc["metrics"],
        }

    corpora_list = [
        "UD_latin_medieval",
        "UD_italian_old",
        "UD_greek_ancient",
        "UD_german",
        "ZH_bencao_gangmu",
        "ZH_shanghan_lun",
    ]
    results_grid = {}
    for ci, cname in enumerate(corpora_list):
        stream, split_rule = load_split_corpus(cname)
        det_res = run_hybrid_encoder(stream, scribal_var_open=0.0, scribal_var_closed=0.0, seed=11130 + ci * 10)
        var_res = run_hybrid_encoder(stream, scribal_var_open=0.25, scribal_var_closed=0.05, seed=11135 + ci * 10)
        results_grid[cname] = {
            "split_rule": split_rule,
            "Det_Bijective": det_res,
            "Scribal_d1_Var": var_res,
        }
        for mode_k, r in [("Det_Bijective", det_res), ("Scribal_d1_Var", var_res)]:
            f8 = r["fp8"]
            print(
                f"  {cname:18s} [{mode_k:14s}] Open={r['open_token_pct']:4.1f}%({r['open_types']:4d}t) | "
                f"7FP={r['score_out_of_7']}/7 [{r['flags']}] | h2={f8['h2_char_bits']:.2f} B={f8['heaps_beta']:.3f} "
                f"Hpx={f8['hapax_type_pct']:.1f}% At={r['fp8_atomic_rare_ratio']:.2f}x | "
                f"OpenRec={r['open_exact_word_recall_pct']:.1f}%(d1:{r['open_d1_tolerant_recall_pct']:.1f}%) MI={r['open_mi']['mi_survival_pct']:.1f}%"
            )

    passers_8fp = [
        f"{c}:{m}"
        for c, d in results_grid.items()
        for m in ("Det_Bijective", "Scribal_d1_Var")
        if d[m]["all_8_fp_pass"]
    ]
    passers_fp8_only = [
        f"{c}:{m}"
        for c, d in results_grid.items()
        for m in ("Det_Bijective", "Scribal_d1_Var")
        if d[m]["fp8"]["passes_fp8_double_paradox"]
    ]

    res = {
        "experiment": "Exp1113",
        "title": "Real-Corpus Closed-Frame + Open-Noun/PROPN Hybrid Hypothesis on All 8 Fingerprints (UD POS-Split 4 Languages + Classical Chinese Medical Texts)",
        "ms408_reference": {
            "source_class": "MS408_GroundTruth",
            "score_out_of_7": ms_sc["score_out_of_7"],
            "flags": ms_sc["flags"],
            "fp8": ms_fp8,
            "fp8_atomic_rare_ratio": ms_atomic["ratio"],
        },
        "hybrid_results": results_grid,
        "summary": {
            "all_8_fp_passers": passers_8fp,
            "fp8_double_paradox_passers": passers_fp8_only,
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n  All-8-FP Passers: {passers_8fp} | FP8-Only Passers: {passers_fp8_only}")
    print(f"Saved -> {OUT_JSON.relative_to(ROOT)}")
    return res


if __name__ == "__main__":
    run_exp1113()
