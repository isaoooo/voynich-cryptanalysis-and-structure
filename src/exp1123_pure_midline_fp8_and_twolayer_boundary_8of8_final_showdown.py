#!/usr/bin/env python3
"""
Exp1123: Pure Clean Mid-Line FP8 & Boundary-Boost Decomposition +
Two-Layer Boundary Architecture (Low-h2 Mid-Line Body + Dedicated P0/W0/Wlast Slots)
Final 8/8 (FP1-FP7 + FP8) & Two-Tier Cliff Showdown
====================================================================================
Part 1 — Pure Clean Mid-Line FP8 & Boundary Contribution Decomposition:
  Directly measures FP8 (h2, Heaps beta, Hapax%, C3%, Core/Hapax h2, Pure_Atomic_Rare)
  on Full Q20 (N=10,291), Window-Matched Full Q20 (W=4,919), No-Ambiguity (N=8,730),
  No-Boundary (N=5,830), Pure Clean Mid-Line (N=4,919), and Boundary-Only (N=4,461),
  quantifying exactly how much P0/W0/Wlast boundaries lift Heaps beta, Hapax%, and h2.

Part 2 — Two-Layer Boundary Architecture Final 8/8 + Two-Tier Showdown:
  Implements the empirically discovered Two-Layer Boundary Architecture
  (Low-h2 Mid-Line Core/Body + Dedicated P0/W0/Wlast High-Hapax Boundary Slots)
  equally on:
    (A) Zero-Plaintext WFSA Automata (2 calibrated variants)
    (B) Meaningful Real-Corpus Hybrids (Old Italian, Ancient Greek, Old Slavonic, Finnish)
  and tests simultaneous satisfaction of:
    - All 8 Fingerprints (FP1-FP7 + FP8: h2<=1.85, Heaps beta>=0.75, Hapax>=60.0%)
    - Exp1115 Two-Tier Cliff (Core h2<=1.45, Hapax h2>=2.00, Gap>=+0.60 bits)
  while recording Open-Class Exact Recall%, d<=1 Recall%, Mean Collision, and MI Survival%.

Zero historical plaintext words are claimed.
"""
from __future__ import annotations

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
from exp1095_seven_fingerprint_hard_scorecard_and_15c_human_encoders import evaluate_7_fingerprints
from exp1112_corpora_full_inventory_and_multilingual_fp8_map import _basic_fp8_metrics, parse_conllu
from exp1113_real_corpus_closed_frame_open_noun_hybrid_fp8 import (
    _lev1_or_0,
    _mutual_info_survival,
    apply_scribal_d1_variant,
)
from exp1114_fp8_meaningful_hybrid_vs_zero_plaintext_productive_generator import _compute_hapax_anatomy
from exp1118_twotier_core_hapax_8of8_calibrated_wfsa_vs_high_hapax_hybrids import _twotier_metrics
from exp1120_multilingual_core_hapax_cliff_and_q20_novel_trigram_origins import _parse_q20_with_raw_provenance

CORP_DIR = ROOT / "local_data" / "corpora_full"
OUT_JSON = ROOT / "results/exp1123_pure_midline_fp8_and_twolayer_boundary_8of8_final_showdown.json"


def _subset_lp_for_atomic(recs: list[dict], complete_11: list[str]) -> list[list[list[str]]]:
    leaf_map = {f: i for i, f in enumerate(complete_11)}
    by_leaf_para = [defaultdict(list) for _ in complete_11]
    para_id = -1
    prev_key = None
    for r in recs:
        bf = r["folio"][:-1]
        if bf not in leaf_map:
            continue
        li = leaf_map[bf]
        if r["is_p0_line"] or (r["folio"] != prev_key):
            para_id += 1
        prev_key = r["folio"]
        by_leaf_para[li][para_id].append(r["word"])
    return [[ws for _, ws in sorted(d.items()) if ws] for d in by_leaf_para]


def run_exp1123() -> dict:
    print("=== Exp1123: Pure Clean Mid-Line FP8 Decomposition + Two-Layer Boundary 8/8 Final Showdown ===")

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]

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

    # =========================================================================
    # PART 1: Pure Clean Mid-Line FP8 & Boundary Contribution Decomposition
    # =========================================================================
    print("\n--- PART 1: PURE CLEAN MID-LINE FP8 & BOUNDARY BOOST DECOMPOSITION ---")
    q20_recs = _parse_q20_with_raw_provenance(ROOT / "data/ZL3b-n.txt")
    clean_recs = [r for r in q20_recs if r["is_pure_clean_midline"]]
    n_clean = len(clean_recs)  # 4,919

    subsets = [
        ("Full_Q20_N10291", q20_recs),
        ("Full_Q20_MatchedW4919", q20_recs[:n_clean]),
        ("No_Ambiguity_N8730", [r for r in q20_recs if not r["is_ambiguous"]]),
        ("No_Boundary_N5830", [r for r in q20_recs if not r["is_boundary"]]),
        ("Pure_Clean_MidLine_N4919", clean_recs),
        ("Boundary_Only_N4461", [r for r in q20_recs if r["is_boundary"]]),
    ]
    part1_subsets = {}
    for sname, srecs in subsets:
        ws = [r["word"] for r in srecs]
        fp8 = _basic_fp8_metrics(ws)
        tt = _twotier_metrics(ws)
        lp_sub = _subset_lp_for_atomic(srecs, complete_11)
        anat = _compute_hapax_anatomy(lp_sub, strip_core, v_stem50, top50_set, top100_ge2, sub_map)
        part1_subsets[sname] = {
            "n_tokens": len(ws),
            "n_types": fp8["n_types"],
            "h2_char_bits": fp8["h2_char_bits"],
            "heaps_beta": fp8["heaps_beta"],
            "hapax_type_pct": fp8["hapax_type_pct"],
            "passes_fp8": fp8["passes_fp8_double_paradox"],
            "core_h2": tt["core_h2"],
            "hapax_h2": tt["hapax_h2"],
            "twotier_gap_bits": tt["twotier_gap_bits"],
            "char3_core_closure_pct": tt["char3_core_closure_pct"],
            "pure_atomic_ratio": anat["exp1110_pure_atomic_ratio"],
            "rare_lev3_multicell_ratio": anat["exp1110_multicell_rare_lev3_ratio"],
        }
        r = part1_subsets[sname]
        print(
            f"  {sname:26s} | N={r['n_tokens']:5d} V={r['n_types']:4d} | h2={r['h2_char_bits']:.2f} "
            f"(C={r['core_h2']:.2f}/H={r['hapax_h2']:.2f},d={r['twotier_gap_bits']:+.2f}) | "
            f"B={r['heaps_beta']:.3f} Hpx={r['hapax_type_pct']:5.1f}% FP8={str(r['passes_fp8'])[0]} | "
            f"C3={r['char3_core_closure_pct']:5.1f}% At={r['pure_atomic_ratio']:.2f}x"
        )

    b_delta_beta = round(part1_subsets["Full_Q20_MatchedW4919"]["heaps_beta"] - part1_subsets["Pure_Clean_MidLine_N4919"]["heaps_beta"], 4)
    b_delta_hpx = round(part1_subsets["Full_Q20_MatchedW4919"]["hapax_type_pct"] - part1_subsets["Pure_Clean_MidLine_N4919"]["hapax_type_pct"], 2)
    b_delta_h2 = round(part1_subsets["Full_Q20_MatchedW4919"]["h2_char_bits"] - part1_subsets["Pure_Clean_MidLine_N4919"]["h2_char_bits"], 3)
    print(f"  [Boundary Boost @ W={n_clean}] d_h2={b_delta_h2:+.3f}b | d_beta={b_delta_beta:+.4f} | d_Hapax={b_delta_hpx:+.2f} pp")

    # =========================================================================
    # PART 2: Two-Layer Boundary Architecture Final 8/8 + Two-Tier Showdown
    # =========================================================================
    print("\n--- PART 2: TWO-LAYER BOUNDARY ARCHITECTURE (MID-LINE LOW-h2 + P0/W0/Wlast BOUNDARY) 8/8 + TWO-TIER SHOWDOWN ---")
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
    q20_cnt = Counter(q20_flat)

    # Separate real Q20 Mid-Line Core vs Boundary pools (grounded directly in MS 408 Q20!)
    core_words_ranked = [w for w, c in q20_cnt.most_common() if c >= 5]
    core_word_set = set(core_words_ranked)
    core_w_arr = [w for w in core_words_ranked if not w.endswith("m")]
    core_m_words = [w for w in core_words_ranked if w.endswith("m")]
    if len(core_m_words) < 15:
        core_m_words = [w for w, _ in Counter(w for w in q20_flat if w.endswith("m")).most_common(35)]
    core_m_probs = np.array([q20_cnt[w] for w in core_m_words], dtype=float)
    core_m_probs /= core_m_probs.sum()

    # Build Core 3-gram & Broader Open-Tail WFSA tables
    core_next = defaultdict(Counter)
    core_c3_set = set()
    for w in q20_flat:
        if w in core_word_set:
            s = f"^^{w}$"
            for i in range(2, len(s)):
                core_next[s[i - 2:i]][s[i]] += 1
                core_c3_set.add(s[i - 2:i + 1])

    voy_c2_next = defaultdict(Counter)
    voy_c3_next = defaultdict(Counter)
    for w in all_p_ws:
        s = f"^^{w}$"
        for i in range(2, len(s)):
            voy_c2_next[s[i - 1]][s[i]] += 1
            voy_c3_next[s[i - 2:i]][s[i]] += 1

    wfsa_core_next = {c2: (list(ctr.keys()), np.array(list(ctr.values()), dtype=float) / sum(ctr.values())) for c2, ctr in core_next.items()}
    wfsa_bound_next = {}
    for c2 in set(core_next.keys()) | set(voy_c3_next.keys()):
        merged = Counter()
        c_ctr = core_next.get(c2, {})
        v3_ctr = voy_c3_next.get(c2, {})
        v2_ctr = voy_c2_next.get(c2[-1], {})
        s_c, s_v3, s_v2 = max(sum(c_ctr.values()), 1), max(sum(v3_ctr.values()), 1), max(sum(v2_ctr.values()), 1)
        for ch in set(c_ctr.keys()) | set(v3_ctr.keys()) | set(v2_ctr.keys()):
            p = 0.72 * (c_ctr.get(ch, 0) / s_c) + 0.22 * (v3_ctr.get(ch, 0) / s_v3) + 0.06 * (v2_ctr.get(ch, 0) / s_v2)
            if p > 0:
                merged[ch] = p ** 0.88
        chs = list(merged.keys())
        ps = np.array(list(merged.values()), dtype=float)
        ps /= ps.sum()
        wfsa_bound_next[c2] = (chs, ps)

    def sample_wfsa(table: dict, rng_l: np.random.Generator, min_l: int = 4, max_l: int = 7) -> str:
        for _ in range(30):
            s = "^^"
            ok = True
            while len(s) - 2 < max_l:
                c2 = s[-2:]
                if c2 not in table:
                    ok = False; break
                chs, ps = table[c2]
                ch = chs[int(rng_l.choice(len(chs), p=ps))]
                if ch == "$":
                    if len(s) - 2 >= min_l:
                        w = s[2:]
                        if not w.endswith("m"):
                            return w
                    ok = False; break
                s += ch
            if ok and min_l <= len(s) - 2 <= max_l:
                c2 = s[-2:]
                if c2 in table and "$" in table[c2][0]:
                    w = s[2:]
                    if not w.endswith("m"):
                        return w
        return ""

    # Pre-build two distinct pools:
    # (1) Mid-line strict Core-3-gram pool (low h2 ~ 1.55, L=4..7)
    # (2) Dedicated Boundary open-tail pool (Hapax h2 ~ 2.18, L=4..8, includes decorative P0/W0 prefixes)
    rng_p = np.random.default_rng(112300)
    mid_strict_pool = []
    seen_m = set(core_word_set)
    for _ in range(60000):
        w = sample_wfsa(wfsa_core_next, rng_p, 4, 7)
        if w and w not in seen_m:
            s = f"^^{w}$"
            if all(s[i - 2:i + 1] in core_c3_set for i in range(2, len(s))):
                seen_m.add(w)
                mid_strict_pool.append(w)

    bound_open_pool = []
    seen_b = set(core_word_set) | seen_m
    for _ in range(90000):
        w = sample_wfsa(wfsa_bound_next, rng_p, 4, 8)
        if w and w not in seen_b:
            seen_b.add(w)
            bound_open_pool.append(w)

    # Also organize pools by L18 prefix so affix AR(1) (FP1) and seam coupling (FP6) stay crisp!
    mid_by_l18 = defaultdict(list)
    for w in mid_strict_pool:
        mid_by_l18[v_decomp(w)[0]].append(w)
    bound_by_l18 = defaultdict(list)
    for w in bound_open_pool:
        bound_by_l18[v_decomp(w)[0]].append(w)
    lev3_bound = [w for w in bound_open_pool if min_lev_to_set(strip_core(w), v_stem50) >= 3]

    # Bifolium AR(1) & seam tables (identical to Exp1118)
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

    core_l_idx = np.array([l18_idx[v_decomp(w)[0]] for w in core_w_arr], dtype=int)
    core_r_idx = np.array([r18_idx[v_decomp(w)[2]] for w in core_w_arr], dtype=int)
    core_freq_wt = np.array([q20_cnt[w] for w in core_w_arr], dtype=float)

    def sample_core(pl_cur: np.ndarray, pr_base: np.ndarray, rng_l: np.random.Generator, af_pow: float = 1.15) -> str:
        wts = core_freq_wt * (pl_cur[core_l_idx] ** af_pow) * (pr_base[core_r_idx] ** af_pow)
        s = wts.sum()
        return core_w_arr[int(rng_l.choice(len(core_w_arr), p=wts / s))] if s > 0 else core_w_arr[0]

    def eval_model(name: str, source_class: str, lp_out, ll_out, extra: dict, seed: int) -> dict:
        sc = evaluate_7_fingerprints(lp_out, ll_out, q20_sd, bifolium_pairs, v_decomp, left18_v, right18_v, v_stem50, np.random.default_rng(seed))
        flat = [w for lp in lp_out for p in lp for w in p]
        fp8 = _basic_fp8_metrics(flat)
        anat = _compute_hapax_anatomy(lp_out, strip_core, v_stem50, top50_set, top100_ge2, sub_map)
        tt = _twotier_metrics(flat)
        all_8 = bool(sc["score_out_of_7"] == 7 and fp8["passes_fp8_double_paradox"])
        all_8_and_tt = bool(all_8 and tt["passes_twotier"])
        out = {
            "source_class": source_class,
            "score_out_of_7": sc["score_out_of_7"],
            "flags": sc["flags"],
            "fp8": fp8,
            "all_8_fp_pass": all_8,
            "twotier": tt,
            "all_8_and_twotier_pass": all_8_and_tt,
            "hapax_anatomy": anat,
            "metrics_7fp": sc["metrics"],
        }
        out.update(extra)
        rec_s = ""
        if extra.get("open_exact_recall_pct") is not None:
            rec_s = f" | OpenRec={extra['open_exact_recall_pct']:.1f}%(d1:{extra['open_d1_recall_pct']:.1f}%) Coll={extra['open_collision_mean']:.2f} MI={extra['open_mi_survival_pct']:.1f}%"
        m = sc["metrics"]
        print(
            f"  {name:38s} | 7FP={out['score_out_of_7']}/7 [{out['flags']}] "
            f"(stZ={m['fp1_stZ']:+.2f},afZ={m['fp1_afZ']:+.2f},c2={m['fp3_c2']:.2f},std={m['fp5_std']:.2f}) | "
            f"h2={fp8['h2_char_bits']:.2f} (C={tt['core_h2']:.2f}/H={tt['hapax_h2']:.2f},d={tt['twotier_gap_bits']:+.2f},TT={str(tt['passes_twotier'])[0]}) "
            f"B={fp8['heaps_beta']:.3f} Hpx={fp8['hapax_type_pct']:.1f}% | "
            f"8FP={str(all_8)[0]} 8+TT={str(all_8_and_tt)[0]} | C3={tt['char3_core_closure_pct']:4.1f}%{rec_s}"
        )
        return out

    part2_results = {}
    part2_results["MS408_StarsQ20_Real"] = eval_model("MS408_StarsQ20_Real", "MS408_GroundTruth", q20_lp, q20_ll, {}, seed=11230)

    # --- (A) Zero-Plaintext Two-Layer Boundary WFSA ---
    def run_twolayer_boundary_wfsa(p_mid_novel: float, p_bound_novel: float, p_c2: float, af_pow: float, seed: int):
        rng_l = np.random.default_rng(seed)
        used = set(core_word_set)
        mid_by_l = {k: list(v) for k, v in mid_by_l18.items()}
        bnd_by_l = {k: list(v) for k, v in bound_by_l18.items()}
        mid_flat = list(mid_strict_pool)
        bnd_flat = list(bound_open_pool)
        rare_flat = list(lev3_bound)
        rng_l.shuffle(mid_flat); rng_l.shuffle(bnd_flat); rng_l.shuffle(rare_flat)
        for d in (mid_by_l, bnd_by_l):
            for v in d.values():
                rng_l.shuffle(v)
        m_cur, b_cur = defaultdict(int), defaultdict(int)
        mf_i, bf_i, rf_i = 0, 0, 0

        def pop_from(by_l, cur_map, flat_l, is_bound: bool, req_l18: str) -> str:
            nonlocal mf_i, bf_i
            lst = by_l.get(req_l18, [])
            c = cur_map[req_l18]
            while c < len(lst):
                w = lst[c]; c += 1
                if w not in used:
                    cur_map[req_l18] = c; used.add(w); return w
            cur_map[req_l18] = c
            if is_bound:
                while bf_i < len(flat_l):
                    w = flat_l[bf_i]; bf_i += 1
                    if w not in used:
                        used.add(w); return w
            else:
                while mf_i < len(flat_l):
                    w = flat_l[mf_i]; mf_i += 1
                    if w not in used:
                        used.add(w); return w
            return core_w_arr[0]

        def pop_rare() -> str:
            nonlocal rf_i
            while rf_i < len(rare_flat):
                w = rare_flat[rf_i]; rf_i += 1
                if w not in used:
                    used.add(w); return w
            return pop_from(bnd_by_l, b_cur, bnd_flat, True, "<NULL>")

        global_c2_pending = []
        lp_out, ll_out = [], []
        for li, leaf_sh in enumerate(template_shapes):
            b_sign = bif_mode[leaf_to_bif[li]]
            z_l = b_sign * 0.65 * l_pol + rng_l.normal(0, 0.35, size=len(left18_v))
            z_r = b_sign * 0.75 * r_pol + rng_l.normal(0, 0.35, size=len(right18_v))
            leaf_c2_pending = []
            l_p, l_l = [], []
            for p_sh in leaf_sh:
                z_l = 0.78 * z_l + (1 - 0.78) * (b_sign * 0.65 * l_pol) + np.sqrt(1 - 0.78 ** 2) * rng_l.normal(0, 0.60, size=len(left18_v))
                z_r = 0.78 * z_r + (1 - 0.78) * (b_sign * 0.75 * r_pol) + np.sqrt(1 - 0.78 ** 2) * rng_l.normal(0, 0.60, size=len(right18_v))
                pl_base = l18_p * np.exp(np.clip(z_l, -2.2, 2.2)); pl_base /= pl_base.sum()
                pr_base = r18_p * np.exp(np.clip(z_r, -2.2, 2.2)) * r_non_m_mask; pr_base /= pr_base.sum()
                p_lines, p_flat = [], []
                for li_idx, ln_len in enumerate(p_sh):
                    seg = []
                    is_p0 = (li_idx == 0)
                    is_norm = (li_idx < len(p_sh) - 1)
                    for wi in range(ln_len):
                        is_w0 = (wi == 0)
                        is_wlast = (wi == ln_len - 1)
                        is_bound = bool(is_p0 or is_w0 or is_wlast)
                        pl_cur = pl_base.copy()
                        if wi > 0 and seg[-1]:
                            sc = seam_pref_counts.get(seg[-1][-1])
                            if sc:
                                tot_sc = sum(sc.values()) + 1.0
                                boost = np.array([(sc.get(p, 0) + 0.15) / tot_sc for p in left18_v])
                                pl_cur = pl_cur * (boost ** 2.6); pl_cur /= pl_cur.sum()
                        m_flag = (is_norm and is_wlast and rng_l.random() < 0.27)
                        u = rng_l.random()
                        if m_flag:
                            w_out = core_m_words[int(rng_l.choice(len(core_m_words), p=core_m_probs))]
                        elif u < p_c2:
                            if rng_l.random() < 0.16:
                                if leaf_c2_pending and rng_l.random() < 0.55:
                                    w_out = leaf_c2_pending.pop(int(rng_l.integers(len(leaf_c2_pending))))
                                else:
                                    w_out = pop_rare()
                                    leaf_c2_pending.append(w_out)
                            else:
                                elig = [ig for ig, (_, sli) in enumerate(global_c2_pending) if sli != li]
                                if elig and rng_l.random() < 0.55:
                                    w_out, _ = global_c2_pending.pop(elig[int(rng_l.integers(len(elig)))])
                                else:
                                    req_l = left18_v[int(rng_l.choice(len(left18_v), p=pl_cur))]
                                    w_out = pop_from(bnd_by_l, b_cur, bnd_flat, True, req_l)
                                    global_c2_pending.append((w_out, li))
                        elif is_bound and u < p_c2 + p_bound_novel:
                            req_l = left18_v[int(rng_l.choice(len(left18_v), p=pl_cur))]
                            w_out = pop_from(bnd_by_l, b_cur, bnd_flat, True, req_l)
                        elif (not is_bound) and u < p_c2 + p_mid_novel:
                            req_l = left18_v[int(rng_l.choice(len(left18_v), p=pl_cur))]
                            w_out = pop_from(mid_by_l, m_cur, mid_flat, False, req_l)
                        else:
                            w_out = sample_core(pl_cur, pr_base, rng_l, af_pow=af_pow)
                        seg.append(w_out); p_flat.append(w_out)
                    p_lines.append(seg)
                l_l.append(p_lines); l_p.append(p_flat)
            ll_out.append(l_l); lp_out.append(l_p)
        return lp_out, ll_out

    for wname, params, sd in [
        ("NonLing_TwoLayer_Boundary_WFSA_Std", (0.11, 0.30, 0.024, 1.15), 11231),
        ("NonLing_TwoLayer_Boundary_WFSA_Tight", (0.09, 0.32, 0.022, 1.25), 11232),
    ]:
        lp_w, ll_w = run_twolayer_boundary_wfsa(*params, seed=sd)
        part2_results[wname] = eval_model(wname, "NonLing_TwoLayer_Boundary_WFSA", lp_w, ll_w, {}, seed=sd + 100)

    # --- (B) Meaningful Real-Corpus Hybrids with Two-Layer Boundary Architecture ---
    def run_twolayer_boundary_hybrid(tagged_stream: list[tuple[str, bool]], d1_var_rate: float, seed: int):
        """
        Two-Layer Boundary Meaningful Hybrid:
          - Open-class nouns/proper nouns are split by their primary slot:
            * High-freq / mid-line open types -> 1-to-1 mapped to Mid-Line Strict Core-3-gram pool (low h2!)
            * Rare / boundary-occurring open types -> 1-to-1 mapped to Dedicated Boundary Open-Tail pool (Hapax h2 >= 2.00!)
          - Closed-class tokens -> MS 408 Core carriers modulated by bifolium AR(1) + seam coupling.
          - Line-final -m jump preserved for FP4; every open-class plaintext word retains 1-to-1 decodability!
        """
        rng_l = np.random.default_rng(seed)
        closed_cnt = Counter(t for t, is_o in tagged_stream if not is_o)
        open_cnt = Counter(t for t, is_o in tagged_stream if is_o)
        closed_map = {t: core_w_arr[i % min(140, len(core_w_arr))] for i, (t, _) in enumerate(closed_cnt.most_common())}

        # Assign open-class words: f>=3 -> mid_strict_pool (tight h2), f<=2 -> bound_open_pool (two-tier cliff!)
        m_pool = list(mid_strict_pool)
        b_pool = list(bound_open_pool)
        rng_l.shuffle(b_pool)
        open_map = {}
        mi, bi = 0, 0
        for t, f in open_cnt.most_common():
            if f >= 3 and mi < len(m_pool):
                open_map[t] = m_pool[mi]; mi += 1
            else:
                open_map[t] = b_pool[bi % len(b_pool)]; bi += 1

        idx = 0
        lp_out, ll_out = [], []
        open_plain, open_cipher = [], []
        open_cw_to_pt = defaultdict(Counter)
        canon_cw_to_pt = defaultdict(Counter)

        for li, leaf_sh in enumerate(template_shapes):
            b_sign = bif_mode[leaf_to_bif[li]]
            z_l = b_sign * 0.70 * l_pol + rng_l.normal(0, 0.35, size=len(left18_v))
            z_r = b_sign * 0.80 * r_pol + rng_l.normal(0, 0.35, size=len(right18_v))
            l_p, l_l = [], []
            for p_sh in leaf_sh:
                z_l = 0.80 * z_l + (1 - 0.80) * (b_sign * 0.70 * l_pol) + np.sqrt(1 - 0.80 ** 2) * rng_l.normal(0, 0.65, size=len(left18_v))
                z_r = 0.80 * z_r + (1 - 0.80) * (b_sign * 0.80 * r_pol) + np.sqrt(1 - 0.80 ** 2) * rng_l.normal(0, 0.65, size=len(right18_v))
                pl_base = l18_p * np.exp(np.clip(z_l, -2.2, 2.2)); pl_base /= pl_base.sum()
                pr_base = r18_p * np.exp(np.clip(z_r, -2.2, 2.2)) * r_non_m_mask; pr_base /= pr_base.sum()
                p_lines, p_flat = [], []
                for li_idx, ln_len in enumerate(p_sh):
                    seg = []
                    is_p0 = (li_idx == 0)
                    is_norm = (li_idx < len(p_sh) - 1)
                    for wi in range(ln_len):
                        pw, is_o = tagged_stream[idx]; idx += 1
                        is_w0 = (wi == 0)
                        is_wlast = (wi == ln_len - 1)
                        is_bound = bool(is_p0 or is_w0 or is_wlast)
                        pl_cur = pl_base.copy()
                        if wi > 0 and seg[-1]:
                            sc = seam_pref_counts.get(seg[-1][-1])
                            if sc:
                                tot_sc = sum(sc.values()) + 1.0
                                boost = np.array([(sc.get(p, 0) + 0.15) / tot_sc for p in left18_v])
                                pl_cur = pl_cur * (boost ** 2.6); pl_cur /= pl_cur.sum()
                        m_flag = (is_norm and is_wlast and rng_l.random() < 0.27)

                        if is_o and not m_flag:
                            base_cw = open_map[pw]
                            w_out = base_cw
                            # Apply light scribal d=1 variation mainly at boundaries (matching Exp1120!)
                            eff_d1 = d1_var_rate * (1.4 if is_bound else 0.4)
                            if eff_d1 > 0 and rng_l.random() < eff_d1:
                                nw = apply_scribal_d1_variant(base_cw, rng_l)
                                if nw != base_cw and (not nw.endswith("m")) and (4 <= len(nw) <= 8):
                                    w_out = nw
                            open_plain.append(pw)
                            open_cipher.append(w_out)
                            open_cw_to_pt[w_out][pw] += 1
                            canon_cw_to_pt[base_cw][pw] += 1
                        else:
                            if m_flag:
                                w_out = core_m_words[int(rng_l.choice(len(core_m_words), p=core_m_probs))]
                            else:
                                if rng_l.random() < 0.35:
                                    w_out = closed_map[pw]
                                else:
                                    w_out = sample_core(pl_cur, pr_base, rng_l, af_pow=1.25)
                        seg.append(w_out); p_flat.append(w_out)
                    p_lines.append(seg)
                l_l.append(p_lines); l_p.append(p_flat)
            ll_out.append(l_l); lp_out.append(l_p)

        open_exact = 100.0 * sum(c.most_common(1)[0][1] for c in open_cw_to_pt.values()) / max(len(open_plain), 1)
        canon_top_pt = {cw: ctr.most_common(1)[0][0] for cw, ctr in canon_cw_to_pt.items()}
        canon_by_len = defaultdict(list)
        for cw in canon_top_pt:
            canon_by_len[len(cw)].append(cw)
        d1_hits = 0
        for pw, cw in zip(open_plain, open_cipher):
            if cw in canon_top_pt and canon_top_pt[cw] == pw:
                d1_hits += 1
            else:
                matched = False
                for dl in (-1, 0, 1):
                    for ccw in canon_by_len.get(len(cw) + dl, ()):
                        if _lev1_or_0(cw, ccw) and canon_top_pt[ccw] == pw:
                            matched = True; break
                    if matched:
                        break
                if matched:
                    d1_hits += 1
        open_d1_rec = 100.0 * d1_hits / max(len(open_plain), 1)
        mean_coll = float(np.mean([len(ctr) for ctr in open_cw_to_pt.values()])) if open_cw_to_pt else 1.0
        mi_info = _mutual_info_survival(open_plain, open_cipher)
        return lp_out, ll_out, {
            "open_token_pct": round(100.0 * len(open_plain) / max(q20_n, 1), 2),
            "open_types_plain": len(open_cnt),
            "open_exact_recall_pct": round(open_exact, 2),
            "open_d1_recall_pct": round(open_d1_rec, 2),
            "open_collision_mean": round(mean_coll, 2),
            "open_mi_survival_pct": mi_info["mi_survival_pct"],
        }

    seed_b = 11234
    for lname, fname, open_pos in [
        ("OldItalian", "italian_old.conllu", ("NOUN", "PROPN")),
        ("AncGreek", "greek_ancient.conllu", ("NOUN", "PROPN")),
        ("OldSlav", "slavonic_old.conllu", ("NOUN", "PROPN")),
        ("Finnish", "finnish.conllu", ("NOUN", "PROPN")),
    ]:
        p = parse_conllu(CORP_DIR / fname, max_keep=q20_n + 200)
        strm = [(frm, up in open_pos) for frm, up in zip(p["forms"][:q20_n], p["upos"][:q20_n])]
        hname = f"Hybrid_{lname}_TwoLayer_Bound"
        lp_h, ll_h, ex_h = run_twolayer_boundary_hybrid(strm, d1_var_rate=0.12, seed=seed_b)
        part2_results[hname] = eval_model(hname, "Real_Corpus_TwoLayer_Boundary_Hybrid", lp_h, ll_h, ex_h, seed=seed_b + 100)
        seed_b += 1

    passers_fp8 = [k for k, v in part2_results.items() if k != "MS408_StarsQ20_Real" and v["fp8"]["passes_fp8_double_paradox"]]
    passers_8 = [k for k, v in part2_results.items() if k != "MS408_StarsQ20_Real" and v["all_8_fp_pass"]]
    passers_tt = [k for k, v in part2_results.items() if k != "MS408_StarsQ20_Real" and v["twotier"]["passes_twotier"]]
    passers_8_tt = [k for k, v in part2_results.items() if k != "MS408_StarsQ20_Real" and v["all_8_and_twotier_pass"]]

    print(f"\n  Non-MS408 FP8 Passers: {passers_fp8}")
    print(f"  Non-MS408 All-8-FP Passers: {passers_8}")
    print(f"  Non-MS408 Two-Tier Passers: {passers_tt}")
    print(f"  Non-MS408 All-8-FP + Two-Tier Passers: {passers_8_tt}")

    out = {
        "experiment": "Exp1123",
        "title": "Pure Clean Mid-Line FP8 & Boundary-Boost Decomposition + Two-Layer Boundary Architecture Final 8/8 & Two-Tier Showdown",
        "part1_pure_midline_fp8_decomposition": {
            "subsets": part1_subsets,
            "boundary_boost_at_W4919": {
                "delta_h2_bits": b_delta_h2,
                "delta_heaps_beta": b_delta_beta,
                "delta_hapax_pct_pp": b_delta_hpx,
            },
        },
        "part2_twolayer_boundary_8of8_showdown": part2_results,
        "summary": {
            "pure_clean_midline_fp8_pass": part1_subsets["Pure_Clean_MidLine_N4919"]["passes_fp8"],
            "pure_clean_midline_h2": part1_subsets["Pure_Clean_MidLine_N4919"]["h2_char_bits"],
            "pure_clean_midline_beta": part1_subsets["Pure_Clean_MidLine_N4919"]["heaps_beta"],
            "pure_clean_midline_hapax_pct": part1_subsets["Pure_Clean_MidLine_N4919"]["hapax_type_pct"],
            "boundary_boost_beta_at_W4919": b_delta_beta,
            "boundary_boost_hapax_pp_at_W4919": b_delta_hpx,
            "non_ms408_fp8_passers": passers_fp8,
            "non_ms408_all_8_fp_passers": passers_8,
            "non_ms408_twotier_passers": passers_tt,
            "non_ms408_all_8_and_twotier_passers": passers_8_tt,
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {OUT_JSON.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp1123()
