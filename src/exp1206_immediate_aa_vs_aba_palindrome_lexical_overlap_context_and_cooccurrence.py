#!/usr/bin/env python3
"""
Exp1206 — Direct Head-to-Head Dissection of Immediate Repeats (A-A, n=293) vs 3-Word Palindromes (A-B-A, n=293):
Vocabulary Overlap (Frequency-Controlled), Same-Paragraph/Folio Co-occurrence & Flanking Context Comparison.

Prior-Experiment Content Verification Gate (Delta vs Exp1156/1158/1179/1197/1200/1203):
  - Exp1156/1158 analyzed general lag 1..5 decay and Lev=1 repeats; Exp1197/1200 cataloged A-B-A (n=293)
    and Exp1203 cataloged A-A (n=293) separately.
  - Exp1206 directly compares A-A vs A-B-A head-to-head to test whether they stem from a single
    short-range rebound continuum or distinct mechanisms:
    1. Part 1 (Vocabulary Overlap & Frequency-Controlled Enrichment): Jaccard, token overlap, Spearman
       rank correlation of A-counts AND corpus-frequency-normalized O/E enrichment across shared types,
       plus word-length & R1/R3 profile contrast between A(in A-A) and A(in A-B-A).
    2. Part 2 (Same-Paragraph & Same-Folio Co-occurrence): tests whether paragraphs/folios with A-A
       excessively co-occur with A-B-A controlling for paragraph/folio length (Fisher OR, Spearman r,
       and section/scribe distribution correlation).
    3. Part 3 (Flanking Context X [A A] Y vs X [A B A] Y): compares left-neighbor X and right-neighbor Y
       R1/R3 distributions, word lengths, and line-relative placement.

Zero historical plaintext words are claimed.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp1157_clean31_prose_independent_labels_volvelle_dfa_and_reuse_audit import strip_with_rings
from exp1168_zl_it_unanimous_lines_lag1_delta_ring1_and_k108_coverage_audit import parse_zl_prose_lines_ordered
from exp1202_stars_q20_h3_folio_y_qot_ot_drop_recto_verso_and_cross_section import classify_section_full
from ivtff_parser import parse_ivtff

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
OUT_JSON = ROOT / "results" / "exp1206_immediate_aa_vs_aba_palindrome_lexical_overlap_context_and_cooccurrence.json"


def run_exp1206() -> dict:
    _, _, zl_meta = parse_ivtff(str(ZL_PATH), exclude_uncertain=True)
    prose = parse_zl_prose_lines_ordered(ZL_PATH)
    all_toks = [w for r in prose for w in r['tokens']]
    r1_raw, _, r3_raw, _ = extract_volvelle_108(all_toks, 18, 72, 18)
    ring1_list = sorted(r1_raw, key=len, reverse=True)
    ring3_list = sorted(r3_raw, key=len, reverse=True)

    word_freq = Counter()
    aa_events = []
    aba_events = []

    para_stats = defaultdict(lambda: {"n_words": 0, "n_lines": 0, "aa": 0, "aba": 0, "sec": ""})
    folio_stats = defaultdict(lambda: {"n_words": 0, "n_lines": 0, "aa": 0, "aba": 0, "sec": ""})

    para_id = 0
    prev_folio = None
    for rec in prose:
        fid = rec["folio"]
        if fid != prev_folio or (rec["tag"] == "@P0"):
            para_id += 1
            prev_folio = fid
        ws = rec["tokens"]
        L = len(ws)
        meta = zl_meta.get(fid, {})
        sec = classify_section_full(meta.get("L", "?"), meta.get("I", "?"))
        pid = f"{fid}_P{para_id}"
        para_stats[pid]["n_words"] += L
        para_stats[pid]["n_lines"] += 1
        para_stats[pid]["sec"] = sec
        folio_stats[fid]["n_words"] += L
        folio_stats[fid]["n_lines"] += 1
        folio_stats[fid]["sec"] = sec

        for w in ws:
            word_freq[w] += 1

        # Extract A-A (lag=1)
        for i in range(L - 1):
            if ws[i] == ws[i + 1]:
                aa_events.append({
                    "A": ws[i],
                    "X": ws[i - 1] if i > 0 else None,
                    "Y": ws[i + 2] if i + 2 < L else None,
                    "rel_pos": (i + 0.5) / max(1, L - 1),
                    "folio": fid,
                    "pid": pid,
                    "sec": sec,
                })
                para_stats[pid]["aa"] += 1
                folio_stats[fid]["aa"] += 1

        # Extract A-B-A (lag=2, A != B)
        for i in range(L - 2):
            if ws[i] == ws[i + 2] and ws[i] != ws[i + 1]:
                aba_events.append({
                    "A": ws[i],
                    "B": ws[i + 1],
                    "X": ws[i - 1] if i > 0 else None,
                    "Y": ws[i + 3] if i + 3 < L else None,
                    "rel_pos": (i + 1.0) / max(1, L - 1),
                    "folio": fid,
                    "pid": pid,
                    "sec": sec,
                })
                para_stats[pid]["aba"] += 1
                folio_stats[fid]["aba"] += 1

    # Part 1: Vocabulary overlap & frequency-controlled enrichment
    aa_A_cnt = Counter(e["A"] for e in aa_events)
    aba_A_cnt = Counter(e["A"] for e in aba_events)
    aa_types = set(aa_A_cnt.keys())
    aba_types = set(aba_A_cnt.keys())
    shared_types = aa_types & aba_types
    union_types = aa_types | aba_types
    jaccard = len(shared_types) / max(1, len(union_types))
    aa_tok_in_shared = sum(aa_A_cnt[w] for w in shared_types) / max(1, len(aa_events))
    aba_tok_in_shared = sum(aba_A_cnt[w] for w in shared_types) / max(1, len(aba_events))

    # Top-100 most frequent corpus words: compare A-A count, A-B-A count, and O/E (count / freq^2)
    top100_words = [w for w, _ in word_freq.most_common(100)]
    total_tokens = sum(word_freq.values())
    aa_vec_100 = np.array([aa_A_cnt[w] for w in top100_words], dtype=float)
    aba_vec_100 = np.array([aba_A_cnt[w] for w in top100_words], dtype=float)
    exp_weight = np.array([(word_freq[w] / total_tokens) ** 2 for w in top100_words], dtype=float)
    aa_oe_100 = (aa_vec_100 / max(1, len(aa_events))) / np.maximum(1e-12, exp_weight / np.sum(exp_weight))
    aba_oe_100 = (aba_vec_100 / max(1, len(aba_events))) / np.maximum(1e-12, exp_weight / np.sum(exp_weight))

    sr_raw_100 = spearmanr(aa_vec_100, aba_vec_100)
    sr_oe_100 = spearmanr(aa_oe_100, aba_oe_100)

    # Top A-A-specific vs A-B-A-specific divergences among top-50 corpus words
    divergences = []
    for w in top100_words[:60]:
        c_aa = aa_A_cnt[w]
        c_aba = aba_A_cnt[w]
        if c_aa + c_aba >= 4:
            divergences.append({
                "word": w,
                "len": len(w),
                "corpus_freq": word_freq[w],
                "aa_n": c_aa,
                "aba_n": c_aba,
                "diff_aa_minus_aba": c_aa - c_aba,
            })
    aa_favored = sorted(divergences, key=lambda x: x["diff_aa_minus_aba"], reverse=True)[:8]
    aba_favored = sorted(divergences, key=lambda x: x["diff_aa_minus_aba"])[:8]

    # Morphology contrast: A in A-A vs A in A-B-A
    aa_lens = [len(e["A"]) for e in aa_events]
    aba_lens = [len(e["A"]) for e in aba_events]
    mw_len = mannwhitneyu(aa_lens, aba_lens, alternative="two-sided")

    def r1_r3_dist(words: list[str]) -> tuple[Counter, Counter]:
        c1, c3 = Counter(), Counter()
        for w in words:
            r1, _, r3 = strip_with_rings(w, ring1_list, ring3_list)
            c1[r1 if r1 else "NONE"] += 1
            c3[r3 if r3 else "NONE"] += 1
        return c1, c3

    aa_r1, aa_r3 = r1_r3_dist([e["A"] for e in aa_events])
    aba_r1, aba_r3 = r1_r3_dist([e["A"] for e in aba_events])
    all_r1 = sorted(set(aa_r1) | set(aba_r1))
    r1_contrast = []
    for k in all_r1:
        p_aa = 100.0 * aa_r1[k] / len(aa_events)
        p_aba = 100.0 * aba_r1[k] / len(aba_events)
        if aa_r1[k] + aba_r1[k] >= 10:
            _, fp = fisher_exact([[aa_r1[k], len(aa_events) - aa_r1[k]], [aba_r1[k], len(aba_events) - aba_r1[k]]])
            r1_contrast.append({"r1": k, "aa_pct": round(p_aa, 2), "aba_pct": round(p_aba, 2), "diff_pp": round(p_aa - p_aba, 2), "fisher_p": float(fp)})
    r1_contrast.sort(key=lambda x: abs(x["diff_pp"]), reverse=True)

    # Part 2: Same-Paragraph & Same-Folio Co-occurrence (controlling for length)
    # Only paragraphs with >= 25 words
    long_paras = [v for v in para_stats.values() if v["n_words"] >= 25]
    p_both = sum(1 for v in long_paras if v["aa"] > 0 and v["aba"] > 0)
    p_aa_only = sum(1 for v in long_paras if v["aa"] > 0 and v["aba"] == 0)
    p_aba_only = sum(1 for v in long_paras if v["aa"] == 0 and v["aba"] > 0)
    p_none = sum(1 for v in long_paras if v["aa"] == 0 and v["aba"] == 0)
    or_para, fp_para = fisher_exact([[p_both, p_aa_only], [p_aba_only, p_none]])

    # Rate per 100 words correlation across paragraphs (>=25w) and folios (>=50w)
    aa_p_rate = np.array([100.0 * v["aa"] / v["n_words"] for v in long_paras])
    aba_p_rate = np.array([100.0 * v["aba"] / v["n_words"] for v in long_paras])
    sr_para_rate = spearmanr(aa_p_rate, aba_p_rate)

    long_folios = [v for v in folio_stats.values() if v["n_words"] >= 50]
    aa_f_rate = np.array([100.0 * v["aa"] / v["n_words"] for v in long_folios])
    aba_f_rate = np.array([100.0 * v["aba"] / v["n_words"] for v in long_folios])
    sr_folio_rate = spearmanr(aa_f_rate, aba_f_rate)

    # Exact same-line co-occurrence (excluding A-A-A)
    # Section-level profile correlation
    sec_aa = Counter(e["sec"] for e in aa_events)
    sec_aba = Counter(e["sec"] for e in aba_events)
    sec_w = Counter()
    for v in folio_stats.values():
        sec_w[v["sec"]] += v["n_words"]
    major_secs = [s for s, nw in sec_w.items() if nw >= 1000]
    sec_profile = {}
    for s in major_secs:
        sec_profile[s] = {
            "n_words": sec_w[s],
            "aa_per_1k_w": round(1000.0 * sec_aa[s] / sec_w[s], 2),
            "aba_per_1k_w": round(1000.0 * sec_aba[s] / sec_w[s], 2),
        }

    # Part 3: Flanking Context X [A A] Y vs X [A B A] Y
    aa_X = [e["X"] for e in aa_events if e["X"] is not None]
    aa_Y = [e["Y"] for e in aa_events if e["Y"] is not None]
    aba_X = [e["X"] for e in aba_events if e["X"] is not None]
    aba_Y = [e["Y"] for e in aba_events if e["Y"] is not None]

    mw_X_len = mannwhitneyu([len(w) for w in aa_X], [len(w) for w in aba_X], alternative="two-sided")
    mw_Y_len = mannwhitneyu([len(w) for w in aa_Y], [len(w) for w in aba_Y], alternative="two-sided")
    mw_pos = mannwhitneyu([e["rel_pos"] for e in aa_events], [e["rel_pos"] for e in aba_events], alternative="two-sided")

    aa_X_r1, _ = r1_r3_dist(aa_X)
    aba_X_r1, _ = r1_r3_dist(aba_X)
    aa_Y_r1, _ = r1_r3_dist(aa_Y)
    aba_Y_r1, _ = r1_r3_dist(aba_Y)

    r1_keys_ctx = list(ring1_list) + ["NONE"]
    sr_X_r1 = spearmanr([aa_X_r1[k] / len(aa_X) for k in r1_keys_ctx], [aba_X_r1[k] / len(aba_X) for k in r1_keys_ctx])
    sr_Y_r1 = spearmanr([aa_Y_r1[k] / len(aa_Y) for k in r1_keys_ctx], [aba_Y_r1[k] / len(aba_Y) for k in r1_keys_ctx])

    # Check if X or Y equals B or A (extended local burst)
    aa_X_is_A = sum(1 for e in aa_events if e["X"] == e["A"])
    aba_X_is_B = sum(1 for e in aba_events if e["X"] == e["B"])
    aba_Y_is_B = sum(1 for e in aba_events if e["Y"] == e["B"])

    res = {
        "experiment": "Exp1206",
        "title": "Head-to-Head Comparison of Immediate Repeats (A-A, n=293) vs 3-Word Palindromes (A-B-A, n=293): Lexical Overlap, Co-occurrence & Flanking Context",
        "delta_vs_prior_exp1156_1158_1197_1200_1203": (
            "Exp1156/1158/1197/1200/1203 analyzed lag-1 A-A and lag-2 A-B-A separately; Exp1206 directly tests "
            "whether A-A and A-B-A share the same frequency-controlled repeating vocabulary, co-occur in the same "
            "paragraphs/folios, and sit inside identical flanking X [...] Y slot frames."
        ),
        "part1_lexical_overlap_and_morphology": {
            "n_aa": len(aa_events),
            "n_aba": len(aba_events),
            "unique_aa_types": len(aa_types),
            "unique_aba_types": len(aba_types),
            "shared_types": len(shared_types),
            "type_jaccard": round(jaccard, 4),
            "aa_tokens_in_shared_types_pct": round(100.0 * aa_tok_in_shared, 2),
            "aba_tokens_in_shared_types_pct": round(100.0 * aba_tok_in_shared, 2),
            "top100_raw_count_spearman_r_p": [round(float(sr_raw_100.statistic), 4), float(sr_raw_100.pvalue)],
            "top100_freq_controlled_oe_spearman_r_p": [round(float(sr_oe_100.statistic), 4), float(sr_oe_100.pvalue)],
            "mean_len_A_aa_vs_aba": [round(float(np.mean(aa_lens)), 3), round(float(np.mean(aba_lens)), 3)],
            "len_A_mw_p": float(mw_len.pvalue),
            "aa_favored_words": aa_favored,
            "aba_favored_words": aba_favored,
            "top_r1_contrasts_aa_vs_aba": r1_contrast[:8],
        },
        "part2_cooccurrence_and_sections": {
            "paragraphs_ge25w_n": len(long_paras),
            "para_2x2_both_aaOnly_abaOnly_none": [p_both, p_aa_only, p_aba_only, p_none],
            "para_cooccurrence_or_p": [round(float(or_para), 3), float(fp_para)],
            "para_rate_spearman_r_p": [round(float(sr_para_rate.statistic), 4), float(sr_para_rate.pvalue)],
            "folios_ge50w_n": len(long_folios),
            "folio_rate_spearman_r_p": [round(float(sr_folio_rate.statistic), 4), float(sr_folio_rate.pvalue)],
            "section_rates_per_1k_words": sec_profile,
        },
        "part3_flanking_context": {
            "mean_len_X_aa_vs_aba_p": [round(float(np.mean([len(w) for w in aa_X])), 3), round(float(np.mean([len(w) for w in aba_X])), 3), float(mw_X_len.pvalue)],
            "mean_len_Y_aa_vs_aba_p": [round(float(np.mean([len(w) for w in aa_Y])), 3), round(float(np.mean([len(w) for w in aba_Y])), 3), float(mw_Y_len.pvalue)],
            "mean_rel_pos_aa_vs_aba_p": [round(float(np.mean([e["rel_pos"] for e in aa_events])), 4), round(float(np.mean([e["rel_pos"] for e in aba_events])), 4), float(mw_pos.pvalue)],
            "left_X_r1_profile_spearman_r_p": [round(float(sr_X_r1.statistic), 4), float(sr_X_r1.pvalue)],
            "right_Y_r1_profile_spearman_r_p": [round(float(sr_Y_r1.statistic), 4), float(sr_Y_r1.pvalue)],
            "extended_burst_counts": {"aa_X_eq_A_triple": aa_X_is_A, "aba_X_eq_B": aba_X_is_B, "aba_Y_eq_B": aba_Y_is_B},
        },
        "summary": {
            "type_jaccard_and_token_overlap_pct": [round(jaccard, 4), round(100.0 * aa_tok_in_shared, 2), round(100.0 * aba_tok_in_shared, 2)],
            "top100_raw_vs_freq_ctrl_oe_r": [round(float(sr_raw_100.statistic), 4), round(float(sr_oe_100.statistic), 4)],
            "len_A_aa_vs_aba_mw_p": [round(float(np.mean(aa_lens)), 3), round(float(np.mean(aba_lens)), 3), float(mw_len.pvalue)],
            "para_rate_r_p_and_folio_rate_r_p": [
                round(float(sr_para_rate.statistic), 4), float(sr_para_rate.pvalue),
                round(float(sr_folio_rate.statistic), 4), float(sr_folio_rate.pvalue),
            ],
            "flanking_X_Y_r1_profile_r": [round(float(sr_X_r1.statistic), 4), round(float(sr_Y_r1.statistic), 4)],
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return res


if __name__ == "__main__":
    out = run_exp1206()
    print(json.dumps(out["summary"], ensure_ascii=False, indent=2))
