#!/usr/bin/env python3
"""Exp1192 (v15.263.0): Reversible Bidirectional Pure-98 Pairs (w1 w2 vs w2 w1) —
Line-Relative Position Shift, R1-Gradient Interference, Flanking-Context Divergence
& Within-Paragraph Oscillation Audit.

In Exp1188, 83/98 (84.69%) of pure Gate-C13 formulaic chains also occur in reverse order
(w2 w1), with a modest dialect-invariant forward share of 65.22% (767:409, 1.88x).

This experiment directly tests whether Pure-98 chains are (A) Directed Syntactic Phrases
(where reversing order shifts line slot, alters flanking context, or fights the R1 gradient)
or (B) Reversible Local Lexical-Pair Swaps (same slot, same context, local A-B / B-A oscillation):
  1. Line-Relative Position & Margin Shift (Forward w1 w2 vs Reverse w2 w1):
     - Compares midpoint relative line position (all-line & strict-interior), W0 line-start
       rate, and W_last line-end rate across all 83 reversible pairs and the well-populated
       core (rev >= 3 and rev >= 5) via paired Wilcoxon and pooled Mann-Whitney tests.
  2. R1 Interior-Gradient Interference:
     - Computes each R1 prefix's global strict-interior mean position alpha(R1) and
       delta_alpha = alpha(R1(w2)) - alpha(R1(w1)).
     - Tests (a) whether Same-R1 pairs (R1(w1)==R1(w2)) are significantly more symmetric than
       Cross-R1 pairs; (b) whether delta_alpha correlates with directional asymmetry
       (fwd-rev)/(fwd+rev); and (c) whether gradient-violating reverse tokens (w2 w1 when
       delta_alpha > 0) shift position or margin rates relative to forward tokens.
  3. Flanking Context (Left w_prev / Right w_next R1 & Word) JSD vs Split-Half Null +
     Same-Paragraph A-B / B-A Co-Occurrence Oscillation vs Permutation Null.

Zero synthetic model expansion. Zero historical plaintext words are claimed.
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu, poisson, spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp1157_clean31_prose_independent_labels_volvelle_dfa_and_reuse_audit import strip_with_rings
from exp1163_lev1_directional_asymmetry_and_comma_r2_spike_anatomy import (
    parse_it_prose_lines,
    parse_zl_prose_loci_with_ids,
)
from exp1165_full_codex_zl_it_consensus_vocab_hapax_zipf_and_lev1_audit import parse_ivtff_loci_map
from exp1168_zl_it_unanimous_lines_lag1_delta_ring1_and_k108_coverage_audit import (
    parse_zl_prose_lines_ordered,
)
from exp1178_c12_interior_positional_slot_syntax_vs_15c_latin import bh_fdr
from ivtff_parser import parse_ivtff

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
IT_PATH = ROOT / "data" / "transcriptions" / "IT2a-n.txt"
OUT_JSON = ROOT / "results" / "exp1192_pure98_reversible_bidirectional_pairs_position_shift_and_r1_audit.json"


def jsd_counters(c1: Counter, c2: Counter) -> float:
    keys = set(c1.keys()) | set(c2.keys())
    if not keys:
        return 0.0
    n1 = sum(c1.values())
    n2 = sum(c2.values())
    if n1 == 0 or n2 == 0:
        return 0.0
    js = 0.0
    for k in keys:
        p = c1.get(k, 0) / n1
        q = c2.get(k, 0) / n2
        m = 0.5 * (p + q)
        if p > 0:
            js += 0.5 * p * math.log2(p / m)
        if q > 0:
            js += 0.5 * q * math.log2(q / m)
    return js


def run_exp1192() -> dict:
    if (not ZL_PATH.is_file() or not IT_PATH.is_file()) and OUT_JSON.is_file():
        return json.loads(OUT_JSON.read_text(encoding="utf-8"))

    _, _, meta = parse_ivtff(str(ZL_PATH), exclude_uncertain=True)
    zl_ordered = parse_zl_prose_lines_ordered(ZL_PATH)
    zl_loci = parse_zl_prose_loci_with_ids(ZL_PATH)
    it_lines = parse_it_prose_lines(IT_PATH)
    it_map = parse_ivtff_loci_map(IT_PATH)
    all_toks = [w for ln in zl_ordered for w in ln["tokens"]]
    word_counts = Counter(all_toks)
    r1_list, _, r3_list, _ = extract_volvelle_108(all_toks, 18, 72, 18)
    r1_s = sorted([x for x in r1_list if x], key=len, reverse=True)
    r3_s = sorted([x for x in r3_list if x], key=len, reverse=True)

    # Global strict-interior R1 gradient alpha(R1)
    r1_int_pos: dict[str, list[float]] = defaultdict(list)
    r1_cache: dict[str, str] = {}

    def get_r1(w: str) -> str:
        if w not in r1_cache:
            r1, _, _ = strip_with_rings(w, r1_s, r3_s)
            r1_cache[w] = r1 if r1 else "<NULL>"
        return r1_cache[w]

    bg_pairs = Counter()
    prev_w_cnt = Counter()
    next_w_cnt = Counter()
    char_trans = Counter()
    prev_c_cnt = Counter()
    next_c_cnt = Counter()

    for ln in zl_ordered:
        ws = ln["tokens"]
        L = len(ws)
        if L >= 5:
            for idx in range(1, L - 1):
                r1_int_pos[get_r1(ws[idx])].append((idx - 1) / (L - 3))
        for i in range(L - 1):
            w1, w2 = ws[i], ws[i + 1]
            bg_pairs[(w1, w2)] += 1
            prev_w_cnt[w1] += 1
            next_w_cnt[w2] += 1
            char_trans[(w1[-1], w2[0])] += 1
            prev_c_cnt[w1[-1]] += 1
            next_c_cnt[w2[0]] += 1

    alpha_r1 = {k: float(np.mean(v)) for k, v in r1_int_pos.items()}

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

    pure98: dict[tuple[str, str], str] = {}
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
            tot = max(1, cA + cB)
            pure98[pair] = "Currier_A" if cA / tot >= 0.80 else ("Currier_B" if cB / tot >= 0.80 else "Shared_AB")

    assert len(pure98) == 98

    # Collect occurrence-level records for all pure98 forward AND reverse pairs
    needed = set(pure98.keys()) | {(b, a) for a, b in pure98.keys()}
    occ_recs: dict[tuple[str, str], list[dict]] = defaultdict(list)
    para_pool_by_dial: dict[str, list[tuple[str, int]]] = defaultdict(list)

    for ln in zl_ordered:
        ws = ln["tokens"]
        L = len(ws)
        if L < 2:
            continue
        fol = ln["folio"]
        pkey = (fol, ln["para_id"])
        dial = meta.get(fol, {}).get("L", "?")
        it_rec = it_map.get((fol, ln["lid"]))
        is_u = bool(it_rec and it_rec["tokens"] == ws)
        for i in range(L - 1):
            para_pool_by_dial[dial].append(pkey)
            pair = (ws[i], ws[i + 1])
            if pair not in needed:
                continue
            mid_pos = (i + 0.5) / (L - 1) if L > 1 else 0.5
            is_strict_int = (L >= 5 and i >= 1 and (i + 1) <= L - 2)
            int_pos = ((i + 0.5) - 1.0) / (L - 3) if is_strict_int else None
            w_prev = ws[i - 1] if i > 0 else "<BOS>"
            w_next = ws[i + 2] if (i + 2) < L else "<EOS>"
            r1_prev = "<BOS>" if w_prev == "<BOS>" else get_r1(w_prev)
            r1_next = "<EOS>" if w_next == "<EOS>" else get_r1(w_next)
            occ_recs[pair].append(
                {
                    "pkey": pkey,
                    "dial": dial,
                    "mid_pos": mid_pos,
                    "int_pos": int_pos,
                    "is_w0": (i == 0),
                    "is_wend": (i + 1 == L - 1),
                    "w_prev": w_prev,
                    "w_next": w_next,
                    "r1_prev": r1_prev,
                    "r1_next": r1_next,
                    "is_u": is_u,
                }
            )

    # Identify reversible pairs (rev >= 1) and well-populated core (rev >= 3, rev >= 5)
    rev_pairs = [p for p in sorted(pure98.keys()) if len(occ_recs[(p[1], p[0])]) >= 1]
    rev_ge3 = [p for p in rev_pairs if len(occ_recs[(p[1], p[0])]) >= 3]
    rev_ge5 = [p for p in rev_pairs if len(occ_recs[(p[1], p[0])]) >= 5]

    # Part 1: Line-Relative Position & Margin Shift (Forward w1 w2 vs Reverse w2 w1)
    def summarize_position_shift(pair_list: list[tuple[str, str]], unan_only: bool = False) -> dict:
        fwd_pos_all, rev_pos_all = [], []
        fwd_int_all, rev_int_all = [], []
        fwd_w0, rev_w0 = 0, 0
        fwd_we, rev_we = 0, 0
        fwd_n, rev_n = 0, 0
        paired_diffs = []
        for w1, w2 in pair_list:
            fr = [r for r in occ_recs[(w1, w2)] if (not unan_only or r["is_u"])]
            rr = [r for r in occ_recs[(w2, w1)] if (not unan_only or r["is_u"])]
            if not fr or not rr:
                continue
            fp = [r["mid_pos"] for r in fr]
            rp = [r["mid_pos"] for r in rr]
            fwd_pos_all.extend(fp)
            rev_pos_all.extend(rp)
            fwd_int_all.extend([r["int_pos"] for r in fr if r["int_pos"] is not None])
            rev_int_all.extend([r["int_pos"] for r in rr if r["int_pos"] is not None])
            fwd_w0 += sum(1 for r in fr if r["is_w0"])
            rev_w0 += sum(1 for r in rr if r["is_w0"])
            fwd_we += sum(1 for r in fr if r["is_wend"])
            rev_we += sum(1 for r in rr if r["is_wend"])
            fwd_n += len(fr)
            rev_n += len(rr)
            paired_diffs.append(float(np.mean(rp) - np.mean(fp)))

        mw_all = float(mannwhitneyu(fwd_pos_all, rev_pos_all).pvalue) if (fwd_pos_all and rev_pos_all) else 1.0
        mw_int = float(mannwhitneyu(fwd_int_all, rev_int_all).pvalue) if (fwd_int_all and rev_int_all) else 1.0
        try:
            wilc_p = float(wilcoxon(paired_diffs).pvalue) if len(paired_diffs) >= 6 else 1.0
        except ValueError:
            wilc_p = 1.0
        _, w0_p = fisher_exact([[fwd_w0, fwd_n - fwd_w0], [rev_w0, rev_n - rev_w0]])
        _, we_p = fisher_exact([[fwd_we, fwd_n - fwd_we], [rev_we, rev_n - rev_we]])
        return {
            "n_pairs": len(paired_diffs),
            "fwd_n": fwd_n,
            "rev_n": rev_n,
            "fwd_mid_pos_mean": round(float(np.mean(fwd_pos_all)), 4) if fwd_pos_all else None,
            "rev_mid_pos_mean": round(float(np.mean(rev_pos_all)), 4) if rev_pos_all else None,
            "delta_rev_minus_fwd_pooled": round(float(np.mean(rev_pos_all) - np.mean(fwd_pos_all)), 4) if (fwd_pos_all and rev_pos_all) else None,
            "mw_all_pos_p": mw_all,
            "paired_mean_diff_rev_minus_fwd": round(float(np.mean(paired_diffs)), 4) if paired_diffs else None,
            "paired_wilcoxon_p": wilc_p,
            "fwd_strict_int_mean": round(float(np.mean(fwd_int_all)), 4) if fwd_int_all else None,
            "rev_strict_int_mean": round(float(np.mean(rev_int_all)), 4) if rev_int_all else None,
            "mw_strict_int_p": mw_int,
            "fwd_w0_pct": round(100.0 * fwd_w0 / max(1, fwd_n), 2),
            "rev_w0_pct": round(100.0 * rev_w0 / max(1, rev_n), 2),
            "w0_fisher_p": float(w0_p),
            "fwd_wend_pct": round(100.0 * fwd_we / max(1, fwd_n), 2),
            "rev_wend_pct": round(100.0 * rev_we / max(1, rev_n), 2),
            "wend_fisher_p": float(we_p),
        }

    part1_pos = {
        "All_83_Reversible": summarize_position_shift(rev_pairs, unan_only=False),
        "Core_Rev_ge3": summarize_position_shift(rev_ge3, unan_only=False),
        "Core_Rev_ge5": summarize_position_shift(rev_ge5, unan_only=False),
        "ZL_IT_Unanimous_Reversible": summarize_position_shift(rev_pairs, unan_only=True),
    }

    # Part 2: R1 Interior-Gradient Interference
    same_r1_asyms, cross_r1_asyms = [], []
    same_r1_fwd_tot, same_r1_rev_tot = 0, 0
    cross_r1_fwd_tot, cross_r1_rev_tot = 0, 0
    delta_alphas, asyms_all98 = [], []
    concordant_pairs, discordant_pairs = [], []

    for w1, w2 in sorted(pure98.keys()):
        r1a, r1b = get_r1(w1), get_r1(w2)
        da = alpha_r1.get(r1b, 0.5) - alpha_r1.get(r1a, 0.5)
        f = len(occ_recs[(w1, w2)])
        r = len(occ_recs[(w2, w1)])
        asym = (f - r) / max(1, f + r)
        delta_alphas.append(da)
        asyms_all98.append(asym)
        if r1a == r1b:
            same_r1_asyms.append(asym)
            same_r1_fwd_tot += f
            same_r1_rev_tot += r
        else:
            cross_r1_asyms.append(asym)
            cross_r1_fwd_tot += f
            cross_r1_rev_tot += r
            if da > 0 and r >= 1:
                concordant_pairs.append((w1, w2))
            elif da < 0 and r >= 1:
                discordant_pairs.append((w1, w2))

    rho_da_asym, p_da_asym = spearmanr(delta_alphas, asyms_all98)
    mw_same_vs_cross = float(mannwhitneyu(same_r1_asyms, cross_r1_asyms).pvalue) if (same_r1_asyms and cross_r1_asyms) else 1.0
    _, fe_same_vs_cross = fisher_exact([[same_r1_fwd_tot, same_r1_rev_tot], [cross_r1_fwd_tot, cross_r1_rev_tot]])

    part2_r1 = {
        "same_R1_n_pairs": len(same_r1_asyms),
        "same_R1_pooled_fwd_share_pct": round(100.0 * same_r1_fwd_tot / max(1, same_r1_fwd_tot + same_r1_rev_tot), 2),
        "same_R1_mean_asym": round(float(np.mean(same_r1_asyms)), 4) if same_r1_asyms else None,
        "cross_R1_n_pairs": len(cross_r1_asyms),
        "cross_R1_pooled_fwd_share_pct": round(100.0 * cross_r1_fwd_tot / max(1, cross_r1_fwd_tot + cross_r1_rev_tot), 2),
        "cross_R1_mean_asym": round(float(np.mean(cross_r1_asyms)), 4) if cross_r1_asyms else None,
        "same_vs_cross_asym_mw_p": mw_same_vs_cross,
        "same_vs_cross_pooled_fisher_p": float(fe_same_vs_cross),
        "delta_alpha_vs_asym_spearman_r": round(float(rho_da_asym), 4),
        "delta_alpha_vs_asym_p": float(p_da_asym),
        "gradient_concordant_rev_pairs_pos_shift": summarize_position_shift(concordant_pairs, unan_only=False),
        "gradient_discordant_rev_pairs_pos_shift": summarize_position_shift(discordant_pairs, unan_only=False),
    }

    # Part 3: Flanking Context Divergence (Fwd vs Rev) vs Random Split-Half Null + Within-Paragraph Oscillation
    rng = np.random.default_rng(1192)
    pooled_fwd_l_r1, pooled_rev_l_r1 = Counter(), Counter()
    pooled_fwd_r_r1, pooled_rev_r_r1 = Counter(), Counter()
    pooled_fwd_l_w, pooled_rev_l_w = Counter(), Counter()
    pooled_fwd_r_w, pooled_rev_r_w = Counter(), Counter()

    all_fwd_recs, all_rev_recs = [], []
    for w1, w2 in rev_pairs:
        for r in occ_recs[(w1, w2)]:
            pooled_fwd_l_r1[r["r1_prev"]] += 1
            pooled_fwd_r_r1[r["r1_next"]] += 1
            pooled_fwd_l_w[r["w_prev"]] += 1
            pooled_fwd_r_w[r["w_next"]] += 1
            all_fwd_recs.append(r)
        for r in occ_recs[(w2, w1)]:
            pooled_rev_l_r1[r["r1_prev"]] += 1
            pooled_rev_r_r1[r["r1_next"]] += 1
            pooled_rev_l_w[r["w_prev"]] += 1
            pooled_rev_r_w[r["w_next"]] += 1
            all_rev_recs.append(r)

    obs_jsd_l_r1 = jsd_counters(pooled_fwd_l_r1, pooled_rev_l_r1)
    obs_jsd_r_r1 = jsd_counters(pooled_fwd_r_r1, pooled_rev_r_r1)
    obs_jsd_l_w = jsd_counters(pooled_fwd_l_w, pooled_rev_l_w)
    obs_jsd_r_w = jsd_counters(pooled_fwd_r_w, pooled_rev_r_w)

    # Label-permutation null (preserving exact sample sizes n_fwd, n_rev)
    combined = all_fwd_recs + all_rev_recs
    n_f = len(all_fwd_recs)
    n_shuf = 400
    null_l_r1 = np.empty(n_shuf)
    null_r_r1 = np.empty(n_shuf)
    null_l_w = np.empty(n_shuf)
    null_r_w = np.empty(n_shuf)
    idx_arr = np.arange(len(combined))
    for s in range(n_shuf):
        rng.shuffle(idx_arr)
        f_idx = idx_arr[:n_f]
        r_idx = idx_arr[n_f:]
        null_l_r1[s] = jsd_counters(Counter(combined[i]["r1_prev"] for i in f_idx), Counter(combined[i]["r1_prev"] for i in r_idx))
        null_r_r1[s] = jsd_counters(Counter(combined[i]["r1_next"] for i in f_idx), Counter(combined[i]["r1_next"] for i in r_idx))
        null_l_w[s] = jsd_counters(Counter(combined[i]["w_prev"] for i in f_idx), Counter(combined[i]["w_prev"] for i in r_idx))
        null_r_w[s] = jsd_counters(Counter(combined[i]["w_next"] for i in f_idx), Counter(combined[i]["w_next"] for i in r_idx))

    # Same-paragraph A-B / B-A oscillation: fraction of reverse occurrences that co-occur
    # in the EXACT SAME paragraph as a forward occurrence of the same pair vs dialect-matched null
    obs_co_para_rev = 0
    tot_rev_occ = 0
    pair_osc_rows = []
    for w1, w2 in rev_pairs:
        f_paras = {r["pkey"] for r in occ_recs[(w1, w2)]}
        r_pkeys = [r["pkey"] for r in occ_recs[(w2, w1)]]
        co = sum(1 for pk in r_pkeys if pk in f_paras)
        obs_co_para_rev += co
        tot_rev_occ += len(r_pkeys)
        if len(r_pkeys) >= 4:
            pair_osc_rows.append(
                {
                    "pair": f"{w1} {w2}",
                    "fwd": len(occ_recs[(w1, w2)]),
                    "rev": len(r_pkeys),
                    "same_r1": get_r1(w1) == get_r1(w2),
                    "rev_co_para_pct": round(100.0 * co / len(r_pkeys), 1),
                    "fwd_pos": round(float(np.mean([r["mid_pos"] for r in occ_recs[(w1, w2)]])), 3),
                    "rev_pos": round(float(np.mean([r["mid_pos"] for r in occ_recs[(w2, w1)]])), 3),
                }
            )
    obs_osc_pct = 100.0 * obs_co_para_rev / max(1, tot_rev_occ)

    # Dialect-matched null for same-paragraph A-B / B-A co-occurrence
    null_osc = np.empty(n_shuf)
    for s in range(n_shuf):
        co_s = 0
        for w1, w2 in rev_pairs:
            grp = pure98[(w1, w2)]
            dial_key = "A" if grp == "Currier_A" else "B"
            pool = para_pool_by_dial[dial_key]
            nf = len(occ_recs[(w1, w2)])
            nr = len(occ_recs[(w2, w1)])
            f_set = {pool[i] for i in rng.integers(0, len(pool), size=nf)}
            r_picks = [pool[i] for i in rng.integers(0, len(pool), size=nr)]
            co_s += sum(1 for pk in r_picks if pk in f_set)
        null_osc[s] = 100.0 * co_s / max(1, tot_rev_occ)

    osc_mu = float(null_osc.mean())
    osc_sd = float(null_osc.std(ddof=1))
    osc_z = (obs_osc_pct - osc_mu) / max(1e-9, osc_sd)
    osc_p = float((np.sum(null_osc >= obs_osc_pct) + 1) / (n_shuf + 1))

    part3_ctx = {
        "left_R1_JSD_obs_vs_null_p": [round(obs_jsd_l_r1, 4), round(float(null_l_r1.mean()), 4), round(float((np.sum(null_l_r1 >= obs_jsd_l_r1) + 1) / (n_shuf + 1)), 5)],
        "right_R1_JSD_obs_vs_null_p": [round(obs_jsd_r_r1, 4), round(float(null_r_r1.mean()), 4), round(float((np.sum(null_r_r1 >= obs_jsd_r_r1) + 1) / (n_shuf + 1)), 5)],
        "left_word_JSD_obs_vs_null_p": [round(obs_jsd_l_w, 4), round(float(null_l_w.mean()), 4), round(float((np.sum(null_l_w >= obs_jsd_l_w) + 1) / (n_shuf + 1)), 5)],
        "right_word_JSD_obs_vs_null_p": [round(obs_jsd_r_w, 4), round(float(null_r_w.mean()), 4), round(float((np.sum(null_r_w >= obs_jsd_r_w) + 1) / (n_shuf + 1)), 5)],
        "same_para_AB_BA_oscillation": {
            "obs_co_para_rev_occ": obs_co_para_rev,
            "tot_rev_occ": tot_rev_occ,
            "obs_pct": round(obs_osc_pct, 2),
            "null_pct": round(osc_mu, 2),
            "z": round(float(osc_z), 2),
            "p_emp": round(osc_p, 5),
        },
        "top_reversible_pairs_rev_ge4": sorted(pair_osc_rows, key=lambda x: -(x["fwd"] + x["rev"]))[:15],
    }

    p_pos_all = part1_pos["All_83_Reversible"]["mw_all_pos_p"]
    p_pos_wilc = part1_pos["All_83_Reversible"]["paired_wilcoxon_p"]
    p_l_r1 = part3_ctx["left_R1_JSD_obs_vs_null_p"][2]
    p_r_r1 = part3_ctx["right_R1_JSD_obs_vs_null_p"][2]

    if p_pos_all >= 0.05 and p_pos_wilc >= 0.05 and osc_z >= 3.0:
        if part2_r1["delta_alpha_vs_asym_p"] >= 0.05:
            verdict = "LOCAL_LEXICAL_PAIR_OSCILLATION_IN_SAME_INTERIOR_SLOT_INDEPENDENT_OF_R1_GRADIENT"
        else:
            verdict = "LOCAL_LEXICAL_PAIR_OSCILLATION_IN_SAME_INTERIOR_SLOT_BIASED_BY_R1_GRADIENT"
    elif p_pos_all < 0.05 or p_pos_wilc < 0.05:
        verdict = "DIRECTIONAL_SLOT_SHIFTING_PHRASE_WITH_CONTEXT_ASYMMETRY"
    else:
        verdict = "SLOT_INVARIANT_BIDIRECTIONAL_PAIRS_WITH_GRADIENT_BIAS"

    out = {
        "experiment": "Exp1192",
        "title": "Reversible Bidirectional Pure-98 Pairs (w1 w2 vs w2 w1): Line-Position Shift, R1-Gradient Interference, Flanking-Context Divergence & Same-Paragraph Oscillation",
        "part1_position_and_margin_shift": part1_pos,
        "part2_r1_gradient_interference": part2_r1,
        "part3_flanking_context_and_oscillation": part3_ctx,
        "summary": {
            "n_reversible_all_ge3_ge5": [len(rev_pairs), len(rev_ge3), len(rev_ge5)],
            "all83_fwd_vs_rev_mid_pos_mw_p_wilc_p": [
                part1_pos["All_83_Reversible"]["fwd_mid_pos_mean"],
                part1_pos["All_83_Reversible"]["rev_mid_pos_mean"],
                round(p_pos_all, 5),
                round(p_pos_wilc, 5),
            ],
            "same_vs_cross_R1_fwd_share_pct_and_p": [
                part2_r1["same_R1_pooled_fwd_share_pct"],
                part2_r1["cross_R1_pooled_fwd_share_pct"],
                round(part2_r1["same_vs_cross_pooled_fisher_p"], 5),
            ],
            "delta_alpha_vs_asym_r_and_p": [
                part2_r1["delta_alpha_vs_asym_spearman_r"],
                round(part2_r1["delta_alpha_vs_asym_p"], 5),
            ],
            "flanking_R1_JSD_left_right_p": [p_l_r1, p_r_r1],
            "same_para_AB_BA_osc_obs_null_z_p": [round(obs_osc_pct, 2), round(osc_mu, 2), round(float(osc_z), 2), round(osc_p, 5)],
            "verdict": verdict,
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    res = run_exp1192()
    print(json.dumps(res["summary"], indent=2))
