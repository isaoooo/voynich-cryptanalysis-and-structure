#!/usr/bin/env python3
"""
Exp1213 — 4-Scale Heaps' Law Vocabulary Growth (beta) & Hapax Inflow Audit vs 15th-Century
Latin (CREMMA & Alphita), with R1/R2/R3 Morphological Slot-Saturation & Combinatorial-Product
Decomposition.

Prior-Experiment Content Verification Gate (Delta vs Exp473/1165/1177):
  - Exp473 measured only corpus-wide N=20,000 raw vs margin-unmasked Heaps beta (0.7216);
    Exp1165 measured whole-codex ZL==IT hapax rate; Exp1177 flagged the 68% hapax rate as an
    unsolved structural wall.
  - Exp1213 newly performs:
    1. Part 1 (4-Scale Heaps' Law & New-Word Inflow vs 15c Latin & ZL==IT): corpus-level
       matched-N=10,000 Heaps beta, section-level beta, within-folio & within-paragraph
       new-word inflow curves across MS 408, ZL==IT, Currier A/B, Herbal_A, Balneo_Q13,
       Stars_Q20, CREMMA 15c, and Alphita 15c.
    2. Part 2 (R1/R2/R3 Slot-Saturation & Independent-Slot Combinatorial Counterfactual):
       measures cumulative type growth V(N) and Heaps beta separately for R1 prefixes, R2
       roots, R3 suffixes, and full words, then permutes R1/R2/R3 independently across tokens
       to test whether MS 408's high Heaps beta & 68% hapax wall are driven by an open-ended
       R2 root dictionary OR by combinatorial multiplication of finite slots.

Zero historical plaintext words are claimed.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp1157_clean31_prose_independent_labels_volvelle_dfa_and_reuse_audit import strip_with_rings
from exp1165_full_codex_zl_it_consensus_vocab_hapax_zipf_and_lev1_audit import parse_ivtff_loci_map
from exp1168_zl_it_unanimous_lines_lag1_delta_ring1_and_k108_coverage_audit import parse_zl_prose_lines_ordered
from exp1178_c12_interior_positional_slot_syntax_vs_15c_latin import (
    load_alphita_physical_and_entry_lines,
    load_cremma_physical_and_sentence_lines,
)
from exp1202_stars_q20_h3_folio_y_qot_ot_drop_recto_verso_and_cross_section import classify_section_full
from ivtff_parser import parse_ivtff

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
IT_PATH = ROOT / "data" / "transcriptions" / "IT2a-n.txt"
OUT_PATH = ROOT / "results" / "exp1213_heaps_law_4scale_vocabulary_growth_and_r1_r2_r3_slot_saturation_vs_15c_latin.json"


def fit_heaps_curve(tokens: list[str], n_cap: int | None = None) -> dict:
    if n_cap is not None and len(tokens) > n_cap:
        tokens = tokens[:n_cap]
    N = len(tokens)
    if N < 100:
        return {"n_tokens": N, "vocab_V": len(set(tokens)), "heaps_beta": None}
    # 40 log-spaced checkpoints from max(50, N//50) to N
    pts = sorted(set(int(round(x)) for x in np.geomspace(max(50, N // 100), N, 40)))
    seen = set()
    xs, ys = [], []
    p_idx = 0
    for i, w in enumerate(tokens, 1):
        seen.add(w)
        if p_idx < len(pts) and i == pts[p_idx]:
            xs.append(np.log(i))
            ys.append(np.log(len(seen)))
            p_idx += 1
    slope, intercept = np.polyfit(xs, ys, 1)
    # Hapax stats
    cnt = Counter(tokens)
    V = len(cnt)
    hapax_types = sum(1 for c in cnt.values() if c == 1)
    # Late-quarter new-type inflow rate (fraction of tokens in final 25% that are brand new)
    cut = int(0.75 * N)
    early_vocab = set(tokens[:cut])
    late_new = 0
    seen_late = set(early_vocab)
    for w in tokens[cut:]:
        if w not in seen_late:
            late_new += 1
            seen_late.add(w)
    late_inflow_pct = 100.0 * late_new / max(1, N - cut)
    return {
        "n_tokens": int(N),
        "vocab_V": int(V),
        "ttr": round(V / N, 4),
        "hapax_pct_of_types": round(100.0 * hapax_types / V, 2),
        "hapax_pct_of_tokens": round(100.0 * hapax_types / N, 2),
        "heaps_beta": round(float(slope), 4),
        "heaps_K": round(float(np.exp(intercept)), 3),
        "late_quarter_new_type_inflow_pct": round(late_inflow_pct, 2),
    }


def within_unit_growth(unit_tokens_list: list[list[str]], min_len: int = 80) -> dict:
    """Measures within-folio / within-paragraph Heaps beta and 2nd-half novel-to-unit rate."""
    betas = []
    half2_new_rates = []
    ttrs = []
    for toks in unit_tokens_list:
        if len(toks) < min_len:
            continue
        N = len(toks)
        pts = sorted(set(int(round(x)) for x in np.geomspace(10, N, 15)))
        seen = set()
        xs, ys = [], []
        pi = 0
        for i, w in enumerate(toks, 1):
            seen.add(w)
            if pi < len(pts) and i == pts[pi]:
                xs.append(np.log(i))
                ys.append(np.log(len(seen)))
                pi += 1
        if len(xs) >= 5:
            b, _ = np.polyfit(xs, ys, 1)
            betas.append(float(b))
        h = N // 2
        v1 = set(toks[:h])
        seen2 = set(v1)
        new2 = 0
        for w in toks[h:]:
            if w not in seen2:
                new2 += 1
                seen2.add(w)
        half2_new_rates.append(100.0 * new2 / max(1, N - h))
        ttrs.append(len(seen2) / N)
    return {
        "n_units_ge_min": len(betas),
        "median_heaps_beta": round(float(np.median(betas)), 4) if betas else None,
        "mean_heaps_beta": round(float(np.mean(betas)), 4) if betas else None,
        "median_half2_new_type_pct": round(float(np.median(half2_new_rates)), 2) if half2_new_rates else None,
        "median_ttr": round(float(np.median(ttrs)), 4) if ttrs else None,
    }


def slot_saturation_and_combinatorial_decomp(tokens: list[str], p_set, s_set, rng: np.random.Generator) -> dict:
    r1s, r2s, r3s = [], [], []
    cache = {}
    for w in tokens:
        if w not in cache:
            p, r, s = strip_with_rings(w, p_set, s_set)
            cache[w] = (p or "NONE", r or "NONE", s or "NONE")
        p, r, s = cache[w]
        r1s.append(p)
        r2s.append(r)
        r3s.append(s)

    word_stats = fit_heaps_curve(tokens)
    r1_stats = fit_heaps_curve(r1s)
    r2_stats = fit_heaps_curve(r2s)
    r3_stats = fit_heaps_curve(r3s)

    # Counterfactual 1: Independently shuffle R1, R2, R3 across tokens (tests combinatorial multiplication vs empirical coupling)
    shuf_r1 = list(r1s)
    shuf_r2 = list(r2s)
    shuf_r3 = list(r3s)
    rng.shuffle(shuf_r1)
    rng.shuffle(shuf_r2)
    rng.shuffle(shuf_r3)
    indep_words = [f"{a}|{b}|{c}" for a, b, c in zip(shuf_r1, shuf_r2, shuf_r3)]
    indep_stats = fit_heaps_curve(indep_words)

    # Counterfactual 2: Freeze R2 to Top-200 roots (replace rare R2 with random Top-200) while keeping real R1, R3
    # -> isolates how much of Heaps beta comes from open-ended R2 roots vs R1/R3 combinatorics!
    r2_cnt = Counter(r2s)
    top200_r2 = [k for k, _ in r2_cnt.most_common(200)]
    top200_set = set(top200_r2)
    top200_probs = np.array([r2_cnt[k] for k in top200_r2], dtype=float)
    top200_probs /= top200_probs.sum()
    capped_r2_words = []
    for p, r, s in zip(r1s, r2s, r3s):
        rr = r if r in top200_set else top200_r2[int(rng.choice(len(top200_r2), p=top200_probs))]
        capped_r2_words.append(f"{p}|{rr}|{s}")
    capped_r2_stats = fit_heaps_curve(capped_r2_words)

    # Fraction of word hapaxes whose R2 root is ITSELF a hapax (root-novelty vs affix-recombination of known root)
    w_cnt = Counter(tokens)
    r2_singleton_among_word_hapax = 0
    r2_known_among_word_hapax = 0
    for w, c in w_cnt.items():
        if c == 1:
            _, r, _ = cache[w]
            if r2_cnt[r] == 1:
                r2_singleton_among_word_hapax += 1
            else:
                r2_known_among_word_hapax += 1
    tot_wh = max(1, r2_singleton_among_word_hapax + r2_known_among_word_hapax)

    return {
        "full_word": word_stats,
        "R1_prefix_slot": r1_stats,
        "R2_root_slot": r2_stats,
        "R3_suffix_slot": r3_stats,
        "counterfactual_indep_R1xR2xR3": indep_stats,
        "counterfactual_capped_top200_R2_real_R1R3": capped_r2_stats,
        "word_hapax_anatomy": {
            "n_word_hapaxes": int(r2_singleton_among_word_hapax + r2_known_among_word_hapax),
            "r2_root_is_also_hapax_n": int(r2_singleton_among_word_hapax),
            "r2_root_is_also_hapax_pct": round(100.0 * r2_singleton_among_word_hapax / tot_wh, 2),
            "r2_root_reused_affix_recomb_n": int(r2_known_among_word_hapax),
            "r2_root_reused_affix_recomb_pct": round(100.0 * r2_known_among_word_hapax / tot_wh, 2),
        },
    }


def run_exp1213() -> dict:
    _, _, zl_meta = parse_ivtff(str(ZL_PATH), exclude_uncertain=True)
    lines = parse_zl_prose_lines_ordered(ZL_PATH)
    it_map = parse_ivtff_loci_map(IT_PATH)
    unanimous = [ln for ln in lines if (ln["folio"], ln["lid"]) in it_map and it_map[(ln["folio"], ln["lid"])]["tokens"] == ln["tokens"]]

    cremma_phys, _ = load_cremma_physical_and_sentence_lines()
    alphita_phys, _ = load_alphita_physical_and_entry_lines()

    all_toks = [w for ln in lines for w in ln["tokens"]]
    r1_raw, _, r3_raw, _ = extract_volvelle_108(all_toks, 18, 72, 18)
    p_set = sorted(r1_raw, key=len, reverse=True)
    s_set = sorted(r3_raw, key=len, reverse=True)

    def flatten(ls):
        return [w for ln in ls for w in ln["tokens"]]

    def by_folio(ls):
        d = defaultdict(list)
        for ln in ls:
            d[ln["folio"]].extend(ln["tokens"])
        return list(d.values())

    def by_para(ls):
        d = defaultdict(list)
        for ln in ls:
            d[(ln["folio"], ln["para_id"])].extend(ln["tokens"])
        return list(d.values())

    def _sec(ln):
        m = zl_meta.get(ln["folio"], {})
        return classify_section_full(m.get("L", "?"), m.get("I", "?"))

    ms_groups = {
        "MS408_Full_Prose": lines,
        "ZL_IT_Unanimous": unanimous,
        "Currier_A": [ln for ln in lines if zl_meta.get(ln["folio"], {}).get("L") == "A"],
        "Currier_B": [ln for ln in lines if zl_meta.get(ln["folio"], {}).get("L") == "B"],
        "Herbal_A": [ln for ln in lines if _sec(ln) == "Herbal_A"],
        "Balneo_Q13": [ln for ln in lines if _sec(ln) == "Balneo_Q13"],
        "Stars_Q20": [ln for ln in lines if _sec(ln) == "Stars_Q20"],
    }

    part1_full = {}
    part1_matched_5k = {}
    part1_scales = {}
    for gname, glines in ms_groups.items():
        toks = flatten(glines)
        part1_full[gname] = fit_heaps_curve(toks)
        part1_matched_5k[gname] = fit_heaps_curve(toks, n_cap=5000)
        part1_scales[gname] = {
            "within_folio_ge80": within_unit_growth(by_folio(glines), min_len=80),
            "within_para_ge80": within_unit_growth(by_para(glines), min_len=80),
        }

    # Latin corpora
    for lname, llines in [("CREMMA_15c", cremma_phys), ("Alphita_15c", alphita_phys)]:
        toks = [w for t in llines for w in t]
        part1_full[lname] = fit_heaps_curve(toks)
        part1_matched_5k[lname] = fit_heaps_curve(toks, n_cap=5000)
        # Pseudo-folios (~250 words) and pseudo-paragraphs (~120 words) for matched-scale comparison
        p_fol = [toks[i:i + 250] for i in range(0, len(toks) - 249, 250)]
        p_par = [toks[i:i + 120] for i in range(0, len(toks) - 119, 120)]
        part1_scales[lname] = {
            "within_250w_block": within_unit_growth(p_fol, min_len=80),
            "within_120w_block": within_unit_growth(p_par, min_len=80),
        }

    rng = np.random.default_rng(1213)
    part2_slots = {}
    for gname in ["MS408_Full_Prose", "ZL_IT_Unanimous", "Currier_A", "Currier_B", "Herbal_A", "Balneo_Q13", "Stars_Q20"]:
        part2_slots[gname] = slot_saturation_and_combinatorial_decomp(flatten(ms_groups[gname]), p_set, s_set, rng)

    ms_slot = part2_slots["MS408_Full_Prose"]
    res = {
        "experiment": "Exp1213",
        "title": "4-Scale Heaps' Law Vocabulary Growth (beta) & Hapax Inflow vs 15th-Century Latin, with R1/R2/R3 Slot-Saturation & Combinatorial-Product Decomposition",
        "delta_vs_prior_exp473_1165_1177": (
            "Exp473 measured only corpus-wide N=20k raw vs margin-unmasked Heaps beta (0.7216) and Exp1165 "
            "measured whole-codex ZL==IT hapax rate; Exp1213 newly maps 4-scale Heaps beta vs 15c Latin "
            "(CREMMA/Alphita) and decomposes the 68% hapax wall into R1/R2/R3 slot saturation vs combinatorial product."
        ),
        "part1_full_length_heaps": part1_full,
        "part1_matched_5k_heaps": part1_matched_5k,
        "part1_within_unit_scales": part1_scales,
        "part2_r1_r2_r3_slot_saturation_and_counterfactuals": part2_slots,
        "summary": {
            "matched_5k_heaps_beta_ms_vs_zlit_vs_latin": {
                "MS408_Full": part1_matched_5k["MS408_Full_Prose"]["heaps_beta"],
                "ZL_IT_Unanimous": part1_matched_5k["ZL_IT_Unanimous"]["heaps_beta"],
                "Currier_A": part1_matched_5k["Currier_A"]["heaps_beta"],
                "Currier_B": part1_matched_5k["Currier_B"]["heaps_beta"],
                "Herbal_A": part1_matched_5k["Herbal_A"]["heaps_beta"],
                "Balneo_Q13": part1_matched_5k["Balneo_Q13"]["heaps_beta"],
                "Stars_Q20": part1_matched_5k["Stars_Q20"]["heaps_beta"],
                "CREMMA_15c": part1_matched_5k["CREMMA_15c"]["heaps_beta"],
                "Alphita_15c": part1_matched_5k["Alphita_15c"]["heaps_beta"],
            },
            "ms408_slot_betas_word_R1_R2_R3": [
                ms_slot["full_word"]["heaps_beta"],
                ms_slot["R1_prefix_slot"]["heaps_beta"],
                ms_slot["R2_root_slot"]["heaps_beta"],
                ms_slot["R3_suffix_slot"]["heaps_beta"],
            ],
            "ms408_slot_vocab_V_word_R1_R2_R3": [
                ms_slot["full_word"]["vocab_V"],
                ms_slot["R1_prefix_slot"]["vocab_V"],
                ms_slot["R2_root_slot"]["vocab_V"],
                ms_slot["R3_suffix_slot"]["vocab_V"],
            ],
            "ms408_counterfactual_betas_real_vs_indep_vs_cappedTop200R2": [
                ms_slot["full_word"]["heaps_beta"],
                ms_slot["counterfactual_indep_R1xR2xR3"]["heaps_beta"],
                ms_slot["counterfactual_capped_top200_R2_real_R1R3"]["heaps_beta"],
            ],
            "ms408_word_hapax_r2_novel_vs_affix_recomb_pct": [
                ms_slot["word_hapax_anatomy"]["r2_root_is_also_hapax_pct"],
                ms_slot["word_hapax_anatomy"]["r2_root_reused_affix_recomb_pct"],
            ],
            "zlit_word_hapax_r2_novel_vs_affix_recomb_pct": [
                part2_slots["ZL_IT_Unanimous"]["word_hapax_anatomy"]["r2_root_is_also_hapax_pct"],
                part2_slots["ZL_IT_Unanimous"]["word_hapax_anatomy"]["r2_root_reused_affix_recomb_pct"],
            ],
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_PATH.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
    return res


if __name__ == "__main__":
    out = run_exp1213()
    print(json.dumps(out["summary"], indent=2, ensure_ascii=False))
