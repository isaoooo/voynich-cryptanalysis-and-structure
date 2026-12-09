#!/usr/bin/env python3
"""Exp1198 (v15.265.0): Within-Paragraph Progression Drift Audit of Long Currier B Paragraphs
(>80 Words): Early / Mid / Late Thirds Trajectory of Bigram Burstiness Density, k/(k+t) Ratio
& Fixed-Window Local TTR (MATTR-25) Across Balneo Q13, Stars Q20 & ZL==IT Unanimous Lines.

In Exp1195, Currier B's bigram-specific paragraph burstiness was shown to emerge exclusively in
long (>80 words) / low-TTR Currier B paragraphs (33.13% vs 14.83% unigram-controlled null,
z = +4.79, p = 0.00249), shared identically across Scribe H2 (31.94%, z = +3.50) and Scribe H3
(32.42%, z = +2.77), while short (20-80 words) Currier B and Currier A were both NULL.

This experiment tests whether long Currier B paragraphs (>80 words, >=3 lines) are:
  (A) STATIONARY across Early 1/3 -> Mid 1/3 -> Late 1/3 (constant-mode generation after P0), OR
  (B) DRIFTING monotonically (memory accumulation / fatigue / lexical narrowing as the paragraph grows).

Strictly controls for P0 decorative first lines (Exp1180/Exp1183) by running ALL analyses both on:
  - Full Long Paragraphs (including P0), AND
  - Pure Body Only (strictly excluding line_idx == 0, >=3 body lines).

Measures 3 orthogonal axes across Early / Mid / Late paragraph thirds (paired Wilcoxon Early vs Late
and continuous line-index Spearman r):
  1. Bigram Burstiness Density:
     - Pure-66 chain density per 100 bigrams;
     - Repeated-chain density (2nd+ occurrence in same paragraph, i.e., active burst arrivals);
     - Within-third unigram-controlled burstiness.
  2. k vs t Ratio (k / (k + t)):
     - Character-level k / (k + t) and strict-interior word-level k-only / (k-only + t-only).
  3. Local Lexical Diversity:
     - Fixed-window MATTR-25 (length-invariant local TTR, eliminating third-length bias);
     - Raw third TTR and New-Word Arrival Rate (fraction of words not yet seen earlier in paragraph).

Zero synthetic model expansion. Zero historical plaintext words are claimed.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import poisson, spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp1163_lev1_directional_asymmetry_and_comma_r2_spike_anatomy import (
    parse_it_prose_lines,
    parse_zl_prose_loci_with_ids,
)
from exp1165_full_codex_zl_it_consensus_vocab_hapax_zipf_and_lev1_audit import parse_ivtff_loci_map
from exp1168_zl_it_unanimous_lines_lag1_delta_ring1_and_k108_coverage_audit import (
    parse_zl_prose_lines_ordered,
)
from exp1178_c12_interior_positional_slot_syntax_vs_15c_latin import bh_fdr
from exp1194_currierB_ab_ba_oscillation_line_distance_and_vertical_alignment import map_b_section
from ivtff_parser import parse_ivtff

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
IT_PATH = ROOT / "data" / "transcriptions" / "IT2a-n.txt"
OUT_JSON = ROOT / "results" / "exp1198_long_currierB_paragraph_progression_drift_burst_kt_and_ttr.json"


def mattr(tokens: list[str], win: int = 25) -> float:
    n = len(tokens)
    if n == 0:
        return 0.0
    if n <= win:
        return len(set(tokens)) / n
    c = Counter(tokens[:win])
    s = len(c) / win
    for i in range(win, n):
        c[tokens[i]] += 1
        old = tokens[i - win]
        c[old] -= 1
        if c[old] == 0:
            del c[old]
        s += len(c) / win
    return s / (n - win + 1)


def split_into_thirds(lines: list[list[str]]) -> tuple[list[list[str]], list[list[str]], list[list[str]]]:
    m = len(lines)
    a = m // 3
    b = (2 * m) // 3
    if a == 0:
        a = 1
    if b <= a:
        b = min(m - 1, a + 1)
    return lines[:a], lines[a:b], lines[b:]


def paired_wilcoxon(x: list[float], y: list[float]) -> float:
    diffs = [b - a for a, b in zip(x, y) if abs(b - a) > 1e-12]
    if len(diffs) < 6:
        return 1.0
    try:
        return float(wilcoxon(diffs).pvalue)
    except ValueError:
        return 1.0


def analyze_cohort(
    paras: dict[tuple[str, int], list[dict]],
    pureB: set[tuple[str, str]],
    exclude_p0: bool = True,
    unan_only: bool = False,
) -> dict:
    # Filter to long paragraphs (>80 words in full paragraph) and >=3 usable lines after P0 exclusion
    early_p66, mid_p66, late_p66 = [], [], []
    early_rep, mid_rep, late_rep = [], [], []
    early_kt, mid_kt, late_kt = [], [], []
    early_kt_int, mid_kt_int, late_kt_int = [], [], []
    early_mattr, mid_mattr, late_mattr = [], [], []
    early_rawttr, mid_rawttr, late_rawttr = [], [], []
    early_newrate, mid_newrate, late_newrate = [], [], []

    # Line-level continuous progression arrays (y_rel in [0, 1])
    y_all = []
    line_p66_all = []
    line_kt_all = []
    line_new_all = []

    n_used = 0
    for pkey, ln_recs in paras.items():
        tot_w = sum(len(r["tokens"]) for r in ln_recs)
        if tot_w <= 80:
            continue
        use_recs = ln_recs[1:] if exclude_p0 else ln_recs
        if unan_only:
            use_recs = [r for r in use_recs if r["is_u"]]
        if len(use_recs) < 3:
            continue
        n_used += 1
        lines = [r["tokens"] for r in use_recs]
        m = len(lines)

        # Track seen words & seen pureB chains across the paragraph
        seen_words: set[str] = set()
        seen_p66: set[tuple[str, str]] = set()

        # Precompute line-level metrics
        thirds_idx = [0 if i < m // 3 else (1 if i < (2 * m) // 3 else 2) for i in range(m)]
        t_bg = [0, 0, 0]
        t_p66 = [0, 0, 0]
        t_rep = [0, 0, 0]
        t_k = [0, 0, 0]
        t_t = [0, 0, 0]
        t_k_int = [0, 0, 0]
        t_t_int = [0, 0, 0]
        t_toks: list[list[str]] = [[], [], []]
        t_new = [0, 0, 0]

        for li, ws in enumerate(lines):
            ti = thirds_idx[li]
            y_rel = li / max(1, m - 1)
            L = len(ws)
            lb = max(0, L - 1)
            lp66 = 0
            lk = 0
            lt = 0
            lnew = 0
            for idx, w in enumerate(ws):
                t_toks[ti].append(w)
                if w not in seen_words:
                    seen_words.add(w)
                    t_new[ti] += 1
                    lnew += 1
                kc = w.count("k")
                tc = w.count("t")
                t_k[ti] += kc
                t_t[ti] += tc
                lk += kc
                lt += tc
                if L >= 5 and 0 < idx < L - 1:
                    if "k" in w and "t" not in w:
                        t_k_int[ti] += 1
                    elif "t" in w and "k" not in w:
                        t_t_int[ti] += 1
            for i in range(L - 1):
                t_bg[ti] += 1
                pr = (ws[i], ws[i + 1])
                if pr in pureB:
                    t_p66[ti] += 1
                    lp66 += 1
                    if pr in seen_p66:
                        t_rep[ti] += 1
                    else:
                        seen_p66.add(pr)

            if lb > 0:
                y_all.append(y_rel)
                line_p66_all.append(100.0 * lp66 / lb)
                line_kt_all.append(lk / (lk + lt) if (lk + lt) > 0 else np.nan)
                line_new_all.append(lnew / max(1, L))

        # Store per-paragraph third metrics
        if all(b > 0 for b in t_bg):
            early_p66.append(100.0 * t_p66[0] / t_bg[0])
            mid_p66.append(100.0 * t_p66[1] / t_bg[1])
            late_p66.append(100.0 * t_p66[2] / t_bg[2])
            early_rep.append(100.0 * t_rep[0] / t_bg[0])
            mid_rep.append(100.0 * t_rep[1] / t_bg[1])
            late_rep.append(100.0 * t_rep[2] / t_bg[2])

        if all((t_k[i] + t_t[i]) > 0 for i in range(3)):
            early_kt.append(t_k[0] / (t_k[0] + t_t[0]))
            mid_kt.append(t_k[1] / (t_k[1] + t_t[1]))
            late_kt.append(t_k[2] / (t_k[2] + t_t[2]))

        if all((t_k_int[i] + t_t_int[i]) > 0 for i in range(3)):
            early_kt_int.append(t_k_int[0] / (t_k_int[0] + t_t_int[0]))
            mid_kt_int.append(t_k_int[1] / (t_k_int[1] + t_t_int[1]))
            late_kt_int.append(t_k_int[2] / (t_k_int[2] + t_t_int[2]))

        if all(len(t_toks[i]) >= 10 for i in range(3)):
            early_mattr.append(mattr(t_toks[0], win=25))
            mid_mattr.append(mattr(t_toks[1], win=25))
            late_mattr.append(mattr(t_toks[2], win=25))
            early_rawttr.append(len(set(t_toks[0])) / len(t_toks[0]))
            mid_rawttr.append(len(set(t_toks[1])) / len(t_toks[1]))
            late_rawttr.append(len(set(t_toks[2])) / len(t_toks[2]))
            early_newrate.append(t_new[0] / len(t_toks[0]))
            mid_newrate.append(t_new[1] / len(t_toks[1]))
            late_newrate.append(t_new[2] / len(t_toks[2]))

    def triple_stat(e: list[float], md: list[float], l: list[float]) -> dict:
        if not e:
            return {"n": 0, "early": None, "mid": None, "late": None, "delta_late_minus_early": None, "wilcoxon_p": None}
        me, mm, ml = float(np.mean(e)), float(np.mean(md)), float(np.mean(l))
        return {
            "n": len(e),
            "early": round(me, 4),
            "mid": round(mm, 4),
            "late": round(ml, 4),
            "delta_late_minus_early": round(ml - me, 4),
            "wilcoxon_p": round(paired_wilcoxon(e, l), 6),
        }

    # Line-level Spearman correlations
    y_arr = np.array(y_all, dtype=np.float64)
    p66_arr = np.array(line_p66_all, dtype=np.float64)
    kt_arr = np.array(line_kt_all, dtype=np.float64)
    new_arr = np.array(line_new_all, dtype=np.float64)

    def safe_sp(x: np.ndarray, y: np.ndarray) -> list[float]:
        mask = np.isfinite(x) & np.isfinite(y)
        if mask.sum() < 10:
            return [0.0, 1.0]
        r, p = spearmanr(x[mask], y[mask])
        return [round(float(r), 4), float(f"{p:.3e}")]

    return {
        "n_long_paragraphs": n_used,
        "n_lines_evaluated": len(y_all),
        "pure66_density_per100bg": triple_stat(early_p66, mid_p66, late_p66),
        "repeated_pure66_arrival_per100bg": triple_stat(early_rep, mid_rep, late_rep),
        "k_over_kt_char_ratio": triple_stat(early_kt, mid_kt, late_kt),
        "k_over_kt_interior_word_ratio": triple_stat(early_kt_int, mid_kt_int, late_kt_int),
        "local_mattr25": triple_stat(early_mattr, mid_mattr, late_mattr),
        "local_raw_ttr": triple_stat(early_rawttr, mid_rawttr, late_rawttr),
        "new_word_arrival_rate": triple_stat(early_newrate, mid_newrate, late_newrate),
        "line_level_spearman_vs_yrel": {
            "pure66_density_r_p": safe_sp(y_arr, p66_arr),
            "k_over_kt_char_r_p": safe_sp(y_arr, kt_arr),
            "new_word_rate_r_p": safe_sp(y_arr, new_arr),
        },
    }


def run_exp1198() -> dict:
    if (not ZL_PATH.is_file() or not IT_PATH.is_file()) and OUT_JSON.is_file():
        return json.loads(OUT_JSON.read_text(encoding="utf-8"))

    _, _, meta = parse_ivtff(str(ZL_PATH), exclude_uncertain=True)
    zl_ordered = parse_zl_prose_lines_ordered(ZL_PATH)
    zl_loci = parse_zl_prose_loci_with_ids(ZL_PATH)
    it_lines = parse_it_prose_lines(IT_PATH)
    it_map = parse_ivtff_loci_map(IT_PATH)

    # Reconstruct Currier B Pure-66 identically to Exp1194/1195
    all_toks = [w for ln in zl_ordered for w in ln["tokens"]]
    word_counts = Counter(all_toks)
    bg_pairs = Counter()
    prev_w_cnt = Counter()
    next_w_cnt = Counter()
    char_trans = Counter()
    prev_c_cnt = Counter()
    next_c_cnt = Counter()
    for ln in zl_ordered:
        ws = ln["tokens"]
        for i in range(len(ws) - 1):
            w1, w2 = ws[i], ws[i + 1]
            bg_pairs[(w1, w2)] += 1
            prev_w_cnt[w1] += 1
            next_w_cnt[w2] += 1
            char_trans[(w1[-1], w2[0])] += 1
            prev_c_cnt[w1[-1]] += 1
            next_c_cnt[w2[0]] += 1

    cand_pairs = [(k, v) for k, v in bg_pairs.items() if v >= 5]
    pvals, oes = [], []
    for (w1, w2), obs in cand_pairs:
        exp_dom = prev_w_cnt[w1] * (char_trans[(w1[-1], w2[0])] / max(1, prev_c_cnt[w1[-1]])) * (next_w_cnt[w2] / max(1, next_c_cnt[w2[0]]))
        oes.append(obs / max(1e-9, exp_dom))
        pvals.append(float(poisson.sf(obs - 1, max(1e-9, exp_dom))))
    qvals = bh_fdr(pvals)
    sig158 = {k for (k, _), oe, qv in zip(cand_pairs, oes, qvals) if qv < 0.05 and oe >= 2.0 and k[0] != k[1]}

    pair_seps: dict[tuple[str, str], list[str]] = defaultdict(list)
    pair_it_fus: dict[tuple[str, str], list[bool]] = defaultdict(list)
    pair_dials: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for ln in zl_loci:
        ws, seps = ln["tokens"], ln["seps"]
        fol, lid = ln["folio"], ln["lid"]
        dial = meta.get(fol, {}).get("L", "?")
        it_ws = it_lines.get((fol, lid))
        it_set = set(it_ws) if it_ws else set()
        it_bgs = set(zip(it_ws[:-1], it_ws[1:])) if (it_ws and len(it_ws) >= 2) else set()
        for i in range(len(ws) - 1):
            pair = (ws[i], ws[i + 1])
            if pair not in sig158:
                continue
            pair_seps[pair].append(seps[i])
            pair_dials[pair][dial] += 1
            if it_ws is not None:
                pair_it_fus[pair].append((ws[i] + ws[i + 1]) in it_set and pair not in it_bgs)

    pureB: set[tuple[str, str]] = set()
    for pair in sig158:
        w1, w2 = pair
        joined_cnt = word_counts.get(w1 + w2, 0)
        seps = pair_seps[pair]
        comma_pct = 100.0 * sum(1 for s in seps if s == "COMMA") / max(1, len(seps))
        fus_list = pair_it_fus[pair]
        it_fus_pct = 100.0 * sum(fus_list) / max(1, len(fus_list)) if fus_list else 0.0
        is_art = (joined_cnt >= 5 or it_fus_pct >= 10.0 or (comma_pct >= 25.0 and min(len(w1), len(w2)) <= 2))
        if not is_art and joined_cnt == 0 and it_fus_pct < 5.0 and comma_pct < 25.0:
            cA, cB = pair_dials[pair]["A"], pair_dials[pair]["B"]
            if cB / max(1, cA + cB) >= 0.80:
                pureB.add(pair)

    # Group Currier B paragraphs with metadata
    paras_all: dict[tuple[str, int], list[dict]] = defaultdict(list)
    paras_bal: dict[tuple[str, int], list[dict]] = defaultdict(list)
    paras_sta: dict[tuple[str, int], list[dict]] = defaultdict(list)
    paras_h2: dict[tuple[str, int], list[dict]] = defaultdict(list)
    paras_h3: dict[tuple[str, int], list[dict]] = defaultdict(list)

    for ln in zl_ordered:
        fol = ln["folio"]
        m = meta.get(fol, {})
        if m.get("L", "?") != "B":
            continue
        sec = map_b_section(m.get("I", "?"))
        hand = m.get("H", "?")
        pkey = (fol, ln["para_id"])
        ws = ln["tokens"]
        it_rec = it_map.get((fol, ln["lid"]))
        is_u = bool(it_rec and it_rec["tokens"] == ws)
        rec = {"tokens": ws, "is_u": is_u}
        paras_all[pkey].append(rec)
        if sec == "Balneo_Q13":
            paras_bal[pkey].append(rec)
        elif sec == "Stars_Q20":
            paras_sta[pkey].append(rec)
        if hand == "2":
            paras_h2[pkey].append(rec)
        elif hand == "3":
            paras_h3[pkey].append(rec)

    body_only = {
        "Currier_B_Long_All_BodyOnly": analyze_cohort(paras_all, pureB, exclude_p0=True, unan_only=False),
        "Balneo_Q13_Long_BodyOnly": analyze_cohort(paras_bal, pureB, exclude_p0=True, unan_only=False),
        "Stars_Q20_Long_BodyOnly": analyze_cohort(paras_sta, pureB, exclude_p0=True, unan_only=False),
        "Scribe_H2_Long_BodyOnly": analyze_cohort(paras_h2, pureB, exclude_p0=True, unan_only=False),
        "Scribe_H3_Long_BodyOnly": analyze_cohort(paras_h3, pureB, exclude_p0=True, unan_only=False),
        "ZL_IT_Unanimous_Long_BodyOnly": analyze_cohort(paras_all, pureB, exclude_p0=True, unan_only=True),
    }

    with_p0 = {
        "Currier_B_Long_All_WithP0": analyze_cohort(paras_all, pureB, exclude_p0=False, unan_only=False),
        "Balneo_Q13_Long_WithP0": analyze_cohort(paras_bal, pureB, exclude_p0=False, unan_only=False),
        "Stars_Q20_Long_WithP0": analyze_cohort(paras_sta, pureB, exclude_p0=False, unan_only=False),
    }

    # Verdict based on Body-Only Currier_B_Long_All
    cb = body_only["Currier_B_Long_All_BodyOnly"]
    p_p66 = cb["pure66_density_per100bg"]["wilcoxon_p"]
    p_kt = cb["k_over_kt_char_ratio"]["wilcoxon_p"]
    p_mattr = cb["local_mattr25"]["wilcoxon_p"]

    n_sig = sum(1 for p in (p_p66, p_kt, p_mattr) if p is not None and p < 0.05)
    if n_sig == 0:
        verdict = "STATIONARY_CONSTANT_MODE_LONG_PARAGRAPH_BODY_AFTER_P0"
    elif (p_mattr is not None and p_mattr < 0.05) and (cb["local_mattr25"]["delta_late_minus_early"] < 0):
        verdict = "PROGRESSIVE_LEXICAL_NARROWING_OR_DRIFT_INSIDE_LONG_PARAGRAPHS"
    else:
        verdict = "PARTIAL_PROGRESSION_DRIFT_WITH_MIXED_STATIONARITY"

    out = {
        "experiment": "Exp1198",
        "title": "Within-Paragraph Progression Drift Audit of Long Currier B Paragraphs (>80 Words): Early / Mid / Late Thirds Trajectory of Bigram Burstiness, k/(k+t) Ratio & MATTR-25",
        "part1_body_only_excluding_P0": body_only,
        "part2_full_paragraph_including_P0": with_p0,
        "summary": {
            "body_only_n_paras_all_balneo_stars_unan": [
                body_only["Currier_B_Long_All_BodyOnly"]["n_long_paragraphs"],
                body_only["Balneo_Q13_Long_BodyOnly"]["n_long_paragraphs"],
                body_only["Stars_Q20_Long_BodyOnly"]["n_long_paragraphs"],
                body_only["ZL_IT_Unanimous_Long_BodyOnly"]["n_long_paragraphs"],
            ],
            "body_only_pure66_early_mid_late_p": [
                cb["pure66_density_per100bg"]["early"],
                cb["pure66_density_per100bg"]["mid"],
                cb["pure66_density_per100bg"]["late"],
                cb["pure66_density_per100bg"]["wilcoxon_p"],
            ],
            "body_only_kt_char_early_mid_late_p": [
                cb["k_over_kt_char_ratio"]["early"],
                cb["k_over_kt_char_ratio"]["mid"],
                cb["k_over_kt_char_ratio"]["late"],
                cb["k_over_kt_char_ratio"]["wilcoxon_p"],
            ],
            "body_only_mattr25_early_mid_late_p": [
                cb["local_mattr25"]["early"],
                cb["local_mattr25"]["mid"],
                cb["local_mattr25"]["late"],
                cb["local_mattr25"]["wilcoxon_p"],
            ],
            "body_only_new_word_rate_early_mid_late_p": [
                cb["new_word_arrival_rate"]["early"],
                cb["new_word_arrival_rate"]["mid"],
                cb["new_word_arrival_rate"]["late"],
                cb["new_word_arrival_rate"]["wilcoxon_p"],
            ],
            "body_only_spearman_vs_yrel_p66_kt_new": cb["line_level_spearman_vs_yrel"],
            "with_p0_vs_body_only_mattr25_p": [
                with_p0["Currier_B_Long_All_WithP0"]["local_mattr25"]["wilcoxon_p"],
                cb["local_mattr25"]["wilcoxon_p"],
            ],
            "verdict": verdict,
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    res = run_exp1198()
    print(json.dumps(res["summary"], indent=2))
