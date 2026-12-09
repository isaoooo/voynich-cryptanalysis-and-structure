#!/usr/bin/env python3
"""
Exp1208 — Root Cause of A-A vs A-B-A Lexical Divergence:
1st-Order Markov Transition Expectations, Intervening Word B Morphological Role & 15th-Century Latin Comparison.

Prior-Experiment Content Verification Gate (Delta vs Exp1178/1179/1197/1200/1203/1206):
  - Exp1197/1200/1203 cataloged A-B-A and A-A separately; Exp1206 proved A-A and A-B-A share the same
    paragraphs (OR=3.19) and flanking X/Y frames (r=0.83/0.79) yet diverge lexically (freq-ctrl O/E r=+0.138 NS:
    A-A favors longer cho-/qok-, A-B-A favors shorter NONE/she-/che-).
  - Exp1208 newly tests:
    1. Part 1 (1st-Order Markov Transition Prediction): compares empirical A-A and A-B-A counts against
       1st-order Markov expectations E_M[A-A] = sum_lines C(A)*P(A|A) and E_M[A-B-A] = C(A)*sum_{B!=A} P(B|A)P(A|B),
       testing whether 2-step bigram return loops explain why NONE/she-/che- dominate A-B-A while cho-/qok-
       dominate A-A, and whether A-B-A still exceeds 1st-order Markov expectation.
    2. Part 2 (Intervening Word B Role in MS 408 A-B-A): dissects B's R1/R3 morphology, positional-gradient
       contrast between A and B (front vs back R1 slot alternation), and top A-B-A triples.
    3. Part 3 (15th-Century Latin CREMMA & Alphita A-B-A Profile): compares len(A) vs len(B) vs bg,
       top-10 A words, and function-word concentration in real 15c Latin vs MS 408.

Zero historical plaintext words are claimed.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp1157_clean31_prose_independent_labels_volvelle_dfa_and_reuse_audit import strip_with_rings
from exp1168_zl_it_unanimous_lines_lag1_delta_ring1_and_k108_coverage_audit import parse_zl_prose_lines_ordered
from exp1178_c12_interior_positional_slot_syntax_vs_15c_latin import (
    load_alphita_physical_and_entry_lines,
    load_cremma_physical_and_sentence_lines,
)

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
OUT_JSON = ROOT / "results" / "exp1208_aa_vs_aba_lexical_divergence_markov_intervening_b_and_15c_latin.json"


def analyze_latin_aba(lines: list[list[str]], name: str) -> dict:
    all_w = [w for ln in lines for w in ln]
    bg_len = float(np.mean([len(w) for w in all_w])) if all_w else 0.0
    a_words, b_words = [], []
    triples = Counter()
    n_win = 0
    for ln in lines:
        L = len(ln)
        if L < 3:
            continue
        n_win += (L - 2)
        for i in range(L - 2):
            if ln[i] == ln[i + 2] and ln[i] != ln[i + 1]:
                a_words.append(ln[i])
                b_words.append(ln[i + 1])
                triples[f"{ln[i]} {ln[i+1]} {ln[i]}"] += 1
    a_cnt = Counter(a_words)
    top10_share = 100.0 * sum(c for _, c in a_cnt.most_common(10)) / max(1, len(a_words))
    mw = mannwhitneyu([len(w) for w in a_words], [len(w) for w in b_words], alternative="two-sided") if a_words else None
    return {
        "corpus": name,
        "n_windows": n_win,
        "n_aba": len(a_words),
        "rate_per_1k": round(1000.0 * len(a_words) / max(1, n_win), 3),
        "unique_A_types": len(a_cnt),
        "top10_A_share_pct": round(top10_share, 2),
        "mean_len_A": round(float(np.mean([len(w) for w in a_words])), 3) if a_words else 0.0,
        "mean_len_B": round(float(np.mean([len(w) for w in b_words])), 3) if b_words else 0.0,
        "bg_mean_len": round(bg_len, 3),
        "len_A_vs_B_mw_p": float(mw.pvalue) if mw else 1.0,
        "top10_A_words": a_cnt.most_common(10),
        "top8_triples": triples.most_common(8),
    }


def run_exp1208() -> dict:
    prose = parse_zl_prose_lines_ordered(ZL_PATH)
    ms_lines = [r["tokens"] for r in prose if r["tokens"]]
    all_toks = [w for ln in ms_lines for w in ln]
    r1_raw, _, r3_raw, _ = extract_volvelle_108(all_toks, 18, 72, 18)
    ring1_list = sorted(r1_raw, key=len, reverse=True)
    ring3_list = sorted(r3_raw, key=len, reverse=True)

    # Compute mean relative interior position for each R1 prefix (for Part 2 slot-alternation test)
    r1_pos_lists = defaultdict(list)
    for ln in ms_lines:
        L = len(ln)
        if L < 5:
            continue
        for i in range(1, L - 1):
            r1, _, _ = strip_with_rings(ln[i], ring1_list, ring3_list)
            r1_pos_lists[r1 if r1 else "NONE"].append(i / (L - 1))
    r1_mean_pos = {k: float(np.mean(v)) for k, v in r1_pos_lists.items()}

    # Part 1: 1st-Order Markov Transition Matrix on MS 408 lines
    word_freq = Counter(all_toks)
    bigram_cnt = Counter()
    out_cnt = Counter()
    trigram_start_cnt = Counter()  # number of times word w appears at index i <= L-3 (can start an A-B-A window)

    aa_obs = Counter()
    aba_obs = Counter()
    aba_events = []

    for ln in ms_lines:
        L = len(ln)
        for i in range(L - 1):
            u, v = ln[i], ln[i + 1]
            bigram_cnt[(u, v)] += 1
            out_cnt[u] += 1
            if u == v:
                aa_obs[u] += 1
        for i in range(L - 2):
            trigram_start_cnt[ln[i]] += 1
            if ln[i] == ln[i + 2] and ln[i] != ln[i + 1]:
                aba_obs[ln[i]] += 1
                aba_events.append((ln[i], ln[i + 1]))

    # Build outgoing distribution per word for Markov 2-step loop: sum_{B != A} P(B|A) * P(A|B)
    out_map = defaultdict(dict)
    for (u, v), c in bigram_cnt.items():
        out_map[u][v] = c / out_cnt[u]

    markov_aba_exp = {}
    markov_total_aba = 0.0
    for w, n_start in trigram_start_cnt.items():
        if w not in out_map:
            markov_aba_exp[w] = 0.0
            continue
        p_return = 0.0
        for b, p_ab in out_map[w].items():
            if b == w:
                continue
            p_ba = out_map.get(b, {}).get(w, 0.0)
            if p_ba > 0.0:
                p_return += p_ab * p_ba
        exp_c = n_start * p_return
        markov_aba_exp[w] = exp_c
        markov_total_aba += exp_c

    # Also compute unigram-null expected A-B-A (same-line independence) for Top-100
    top100 = [w for w, _ in word_freq.most_common(100)]
    obs_aba_100 = np.array([aba_obs[w] for w in top100], dtype=float)
    exp_aba_100 = np.array([markov_aba_exp.get(w, 0.0) for w in top100], dtype=float)
    obs_aa_100 = np.array([aa_obs[w] for w in top100], dtype=float)

    # Test if Markov 2-step loop predicts A-B-A counts AND the (A-B-A minus A-A) divergence!
    sr_markov_aba = spearmanr(obs_aba_100, exp_aba_100)
    # Markov preference index: log((exp_aba + 0.5) / (obs_aa_expected_unigram + 0.5))
    total_toks = sum(word_freq.values())
    uni_aa_100 = np.array([out_cnt[w] * (word_freq[w] / total_toks) for w in top100], dtype=float)
    markov_aba_boost_100 = (exp_aba_100 + 0.2) / (uni_aa_100 + 0.2)
    obs_aba_vs_aa_ratio_100 = (obs_aba_100 + 0.2) / (obs_aa_100 + 0.2)
    sr_div_pred = spearmanr(markov_aba_boost_100, obs_aba_vs_aa_ratio_100)

    # Check A-B-A residual above 1st-order Markov across key words
    key_words = ["daiin", "shedy", "chedy", "chey", "shey", "chol", "qokeedy", "qokedy", "qokeey", "ol"]
    key_table = []
    for w in key_words:
        em = markov_aba_exp.get(w, 0.0)
        eu = out_cnt[w] * (word_freq[w] / total_toks)
        key_table.append({
            "word": w,
            "freq": word_freq[w],
            "obs_aa": aa_obs[w],
            "unigram_exp_aa": round(eu, 2),
            "obs_aba": aba_obs[w],
            "markov1_exp_aba": round(em, 2),
            "aba_oe_vs_markov1": round(aba_obs[w] / max(0.05, em), 2),
        })

    # Part 2: Intervening Word B Role in MS 408 A-B-A
    b_r1 = Counter()
    a_r1 = Counter()
    b_r3 = Counter()
    a_r3 = Counter()
    r1_pair_ab = Counter()
    triples_ms = Counter()
    same_r1_ab = 0
    front_to_back = 0
    back_to_front = 0
    pos_diffs_abs = []

    for a, b in aba_events:
        ra, _, sa = strip_with_rings(a, ring1_list, ring3_list)
        rb, _, sb = strip_with_rings(b, ring1_list, ring3_list)
        ra = ra if ra else "NONE"
        rb = rb if rb else "NONE"
        sa = sa if sa else "NONE"
        sb = sb if sb else "NONE"
        a_r1[ra] += 1
        b_r1[rb] += 1
        a_r3[sa] += 1
        b_r3[sb] += 1
        r1_pair_ab[f"{ra}->{rb}->{ra}"] += 1
        triples_ms[f"{a} {b} {a}"] += 1
        if ra == rb:
            same_r1_ab += 1
        pa = r1_mean_pos.get(ra, 0.5)
        pb = r1_mean_pos.get(rb, 0.5)
        pos_diffs_abs.append(abs(pb - pa))
        if pb > pa + 0.02:
            front_to_back += 1
        elif pa > pb + 0.02:
            back_to_front += 1

    # Compare |pos(B) - pos(A)| against random adjacent pair background
    rng = np.random.default_rng(1208)
    bg_pos_diffs = []
    bg_same_r1 = 0
    n_bg = 0
    for ln in ms_lines:
        for i in range(len(ln) - 1):
            r1a, _, _ = strip_with_rings(ln[i], ring1_list, ring3_list)
            r1b, _, _ = strip_with_rings(ln[i + 1], ring1_list, ring3_list)
            r1a = r1a if r1a else "NONE"
            r1b = r1b if r1b else "NONE"
            bg_pos_diffs.append(abs(r1_mean_pos.get(r1b, 0.5) - r1_mean_pos.get(r1a, 0.5)))
            if r1a == r1b:
                bg_same_r1 += 1
            n_bg += 1
    mw_pos_diff = mannwhitneyu(pos_diffs_abs, bg_pos_diffs, alternative="two-sided")

    # Part 3: 15th-Century Latin CREMMA & Alphita A-B-A Profile
    cremma_phys, _ = load_cremma_physical_and_sentence_lines()
    alphita_phys, _ = load_alphita_physical_and_entry_lines()
    ms_aba_prof = analyze_latin_aba(ms_lines, "MS408_Full_Prose")
    cremma_prof = analyze_latin_aba(cremma_phys, "CREMMA_15c_Physical")
    alphita_prof = analyze_latin_aba(alphita_phys, "Alphita_15c_Physical")

    res = {
        "experiment": "Exp1208",
        "title": "Root Cause of A-A vs A-B-A Lexical Divergence: 1st-Order Markov Loop Expectations, Intervening Word B Role & 15th-Century Latin Comparison",
        "delta_vs_prior_exp1178_1206": (
            "Exp1197/1200/1206 cataloged A-B-A and proved A-A vs A-B-A share paragraphs/flanking frames yet diverge lexically; "
            "Exp1208 newly tests 1st-order Markov 2-step return loops (P(B|A)P(A|B)), dissects B's R1 slot-alternation role, "
            "and benchmarks A-B-A word-length & lexical profiles against 15c Latin (CREMMA & Alphita)."
        ),
        "part1_markov1_transition_test": {
            "ms408_obs_total_aba": len(aba_events),
            "ms408_markov1_expected_total_aba": round(markov_total_aba, 2),
            "ms408_aba_oe_vs_markov1": round(len(aba_events) / max(1e-6, markov_total_aba), 3),
            "top100_obs_aba_vs_markov1_exp_spearman_r_p": [round(float(sr_markov_aba.statistic), 4), float(sr_markov_aba.pvalue)],
            "top100_markov_boost_vs_obs_aba_over_aa_spearman_r_p": [round(float(sr_div_pred.statistic), 4), float(sr_div_pred.pvalue)],
            "key_words_markov_table": key_table,
        },
        "part2_intervening_b_morphology_and_slot_role": {
            "n_aba": len(aba_events),
            "top8_B_r1": b_r1.most_common(8),
            "top8_A_r1": a_r1.most_common(8),
            "top10_r1_triples": r1_pair_ab.most_common(10),
            "top10_word_triples": triples_ms.most_common(10),
            "same_r1_AB_pct_vs_bg_pct": [round(100.0 * same_r1_ab / len(aba_events), 2), round(100.0 * bg_same_r1 / n_bg, 2)],
            "mean_abs_r1_pos_diff_AB_vs_bg_p": [round(float(np.mean(pos_diffs_abs)), 4), round(float(np.mean(bg_pos_diffs)), 4), float(mw_pos_diff.pvalue)],
            "front_A_back_B_vs_back_A_front_B": [front_to_back, back_to_front],
        },
        "part3_15c_latin_aba_profiles": {
            "MS408": ms_aba_prof,
            "CREMMA_15c": cremma_prof,
            "Alphita_15c": alphita_prof,
        },
        "summary": {
            "aba_obs_vs_markov1_exp_and_oe": [len(aba_events), round(markov_total_aba, 2), round(len(aba_events) / max(1e-6, markov_total_aba), 3)],
            "markov1_predicts_aba_counts_r_p": [round(float(sr_markov_aba.statistic), 4), float(sr_markov_aba.pvalue)],
            "markov1_predicts_aba_vs_aa_divergence_r_p": [round(float(sr_div_pred.statistic), 4), float(sr_div_pred.pvalue)],
            "front_A_back_B_vs_back_A_front_B": [front_to_back, back_to_front],
            "latin_vs_ms_len_A_vs_B": {
                "MS408": [ms_aba_prof["mean_len_A"], ms_aba_prof["mean_len_B"], ms_aba_prof["bg_mean_len"]],
                "CREMMA_15c": [cremma_prof["mean_len_A"], cremma_prof["mean_len_B"], cremma_prof["bg_mean_len"]],
                "Alphita_15c": [alphita_prof["mean_len_A"], alphita_prof["mean_len_B"], alphita_prof["bg_mean_len"]],
            },
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return res


if __name__ == "__main__":
    out = run_exp1208()
    print(json.dumps(out["summary"], ensure_ascii=False, indent=2))
