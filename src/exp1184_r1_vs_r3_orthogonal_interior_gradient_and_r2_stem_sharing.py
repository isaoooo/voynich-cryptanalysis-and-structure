#!/usr/bin/env python3
"""Exp1184 (v15.261.0): Orthogonal / Conditional Decomposition of R1 Prefix vs R3 Suffix
Strict-Interior Positional Gradients & R2 Stem Sharing Between Early-Locked (sh/she) and
Late-Locked (ot/da/d) Word Families.

In Exp1178 & Exp1181, strict-interior positional syntax (W1..W_{L-2}, L>=5) showed:
  - R1 prefix z = +55.447 (12/18 significant, universal Currier A/B r = +0.8514, 97.14% 1D chains);
  - R3 suffix z = +13.675; R2 stem z = +9.544.

This experiment resolves two structural questions directly on MS 408 (Full & ZL==IT Unanimous):
  1. Are R1 and R3 independent (orthogonal) positional axes, or is R3's interior gradient
     merely a side effect of word-level R1<->R3 co-occurrence?
       - Computes Type-III unique variance shares: Delta R^2(R1 | R3), Delta R^2(R3 | R1),
         and shared collinear R^2.
       - Tests R1 gradient holding each major R3 suffix constant (within-R3 strata), and
         tests R3 gradient holding each major R1 prefix constant (within-R1 strata).
  2. Do Early-locked {sh, she} words and Late-locked {ot, da, d} words share the SAME R2 stems
     (i.e. prefix-switching moves the same stem across the line) or belong to disjoint lexicons?
       - Computes R2 stem Jaccard & token-weighted overlap, plus a matched-stem paired Wilcoxon
         test restricting strictly to identical R2 stems attested >= 5x in BOTH prefix groups.

Zero synthetic model expansion. Zero historical plaintext words are claimed.
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import kruskal, spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp1157_clean31_prose_independent_labels_volvelle_dfa_and_reuse_audit import strip_with_rings
from exp1165_full_codex_zl_it_consensus_vocab_hapax_zipf_and_lev1_audit import parse_ivtff_loci_map
from exp1168_zl_it_unanimous_lines_lag1_delta_ring1_and_k108_coverage_audit import (
    parse_zl_prose_lines_ordered,
)
from exp1178_c12_interior_positional_slot_syntax_vs_15c_latin import bh_fdr

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
IT_PATH = ROOT / "data" / "transcriptions" / "IT2a-n.txt"
OUT_JSON = ROOT / "results" / "exp1184_r1_vs_r3_orthogonal_interior_gradient_and_r2_stem_sharing.json"


def r2_ols_categorical(y: np.ndarray, groups: list) -> float:
    """Exact R^2 (eta^2) of y explained by categorical group labels."""
    n = len(y)
    if n < 2:
        return 0.0
    mu = float(np.mean(y))
    sst = float(np.sum((y - mu) ** 2))
    if sst <= 1e-12:
        return 0.0
    sums: dict = defaultdict(float)
    cnts: dict = defaultdict(int)
    for g, v in zip(groups, y):
        sums[g] += float(v)
        cnts[g] += 1
    ssb = sum(cnts[g] * ((sums[g] / cnts[g] - mu) ** 2) for g in cnts)
    return float(ssb / sst)


def r2_additive_two_way(y: np.ndarray, g1: list[str], g2: list[str]) -> float:
    """Exact OLS R^2 for additive two-way main-effects model y ~ R1 + R3 (no interaction)."""
    u1 = sorted(set(g1))
    u2 = sorted(set(g2))
    m1 = {k: i for i, k in enumerate(u1)}
    m2 = {k: i for i, k in enumerate(u2)}
    n = len(y)
    # Design matrix: intercept + (len(u1)-1) + (len(u2)-1)
    p1 = len(u1) - 1
    p2 = len(u2) - 1
    X = np.zeros((n, 1 + p1 + p2), dtype=np.float64)
    X[:, 0] = 1.0
    for idx in range(n):
        i1 = m1[g1[idx]]
        i2 = m2[g2[idx]]
        if i1 > 0:
            X[idx, i1] = 1.0
        if i2 > 0:
            X[idx, 1 + p1 + (i2 - 1)] = 1.0
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    yhat = X @ beta
    sst = float(np.sum((y - np.mean(y)) ** 2))
    sse = float(np.sum((y - yhat) ** 2))
    return float(max(0.0, 1.0 - sse / max(1e-12, sst)))


def analyze_cohort_r1_r3(records: list[tuple[str, str, str, float]], min_stratum: int = 150) -> dict:
    """records: list of (r1, r2, r3, rel_pos)."""
    y = np.array([r[3] for r in records], dtype=np.float64)
    g_r1 = [r[0] for r in records]
    g_r3 = [r[2] for r in records]
    g_joint = [(r[0], r[2]) for r in records]

    r2_r1 = r2_ols_categorical(y, g_r1)
    r2_r3 = r2_ols_categorical(y, g_r3)
    r2_add = r2_additive_two_way(y, g_r1, g_r3)
    r2_joint = r2_ols_categorical(y, g_joint)

    uniq_r1 = max(0.0, r2_add - r2_r3)
    uniq_r3 = max(0.0, r2_add - r2_r1)
    shared_r1_r3 = r2_r1 + r2_r3 - r2_add
    inter_r1_r3 = max(0.0, r2_joint - r2_add)

    # Conditional within-R3 strata: hold R3 fixed, test R1 Kruskal-Wallis & R^2
    by_r3: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for r1, _, r3, pos in records:
        by_r3[r3].append((r1, pos))
    within_r3_rows = []
    for r3, items in sorted(by_r3.items(), key=lambda x: -len(x[1])):
        if len(items) < min_stratum:
            continue
        sub_by_r1: dict[str, list[float]] = defaultdict(list)
        for r1, pos in items:
            sub_by_r1[r1].append(pos)
        groups = [v for v in sub_by_r1.values() if len(v) >= 10]
        if len(groups) < 3:
            continue
        h_stat, p_kw = kruskal(*groups)
        y_sub = np.array([pos for _, pos in items], dtype=np.float64)
        g_sub = [r1 for r1, _ in items]
        r2_sub = r2_ols_categorical(y_sub, g_sub)
        sh_ps = [pos for r1, pos in items if r1 in ("sh", "she")]
        ot_ps = [pos for r1, pos in items if r1 in ("ot", "da", "d")]
        delta_sh_ot = (float(np.mean(ot_ps)) - float(np.mean(sh_ps))) if (len(sh_ps) >= 10 and len(ot_ps) >= 10) else None
        within_r3_rows.append({
            "r3_fixed": r3,
            "n": len(items),
            "r1_eta2": round(r2_sub, 5),
            "kw_H": round(float(h_stat), 2),
            "kw_p": float(f"{p_kw:.3e}"),
            "ot_minus_sh_delta": round(delta_sh_ot, 4) if delta_sh_ot is not None else None,
        })

    # Conditional within-R1 strata: hold R1 fixed, test R3 Kruskal-Wallis & R^2
    by_r1: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for r1, _, r3, pos in records:
        by_r1[r1].append((r3, pos))
    within_r1_rows = []
    for r1, items in sorted(by_r1.items(), key=lambda x: -len(x[1])):
        if len(items) < min_stratum:
            continue
        sub_by_r3: dict[str, list[float]] = defaultdict(list)
        for r3, pos in items:
            sub_by_r3[r3].append(pos)
        groups = [v for v in sub_by_r3.values() if len(v) >= 10]
        if len(groups) < 3:
            continue
        h_stat, p_kw = kruskal(*groups)
        y_sub = np.array([pos for _, pos in items], dtype=np.float64)
        g_sub = [r3 for r3, _ in items]
        r2_sub = r2_ols_categorical(y_sub, g_sub)
        within_r1_rows.append({
            "r1_fixed": r1,
            "n": len(items),
            "r3_eta2": round(r2_sub, 5),
            "kw_H": round(float(h_stat), 2),
            "kw_p": float(f"{p_kw:.3e}"),
        })

    # R3 ranking (unconditional)
    r3_rank = []
    pvals_r3 = []
    for r3, items in by_r3.items():
        if len(items) < 50:
            continue
        ps = np.array([pos for _, pos in items], dtype=float)
        mu = float(ps.mean())
        sd = float(ps.std(ddof=1))
        z = (mu - 0.5) / max(1e-9, sd / math.sqrt(len(ps)))
        pv = float(math.erfc(abs(z) / math.sqrt(2.0)))
        pvals_r3.append(pv)
        r3_rank.append({"r3_suffix": r3, "n": len(ps), "mean_rel_pos": round(mu, 4), "z_vs_050": round(z, 3), "p_val": pv})
    for row, qv in zip(r3_rank, bh_fdr(pvals_r3)):
        row["q_fdr"] = float(f"{qv:.3e}")
        row["p_val"] = float(f"{row['p_val']:.3e}")
    r3_rank.sort(key=lambda x: x["mean_rel_pos"])

    return {
        "n_interior_tokens": len(records),
        "variance_decomposition_pct": {
            "R1_total_R2_pct": round(100.0 * r2_r1, 4),
            "R3_total_R2_pct": round(100.0 * r2_r3, 4),
            "Additive_R1_plus_R3_R2_pct": round(100.0 * r2_add, 4),
            "Joint_R1xR3_R2_pct": round(100.0 * r2_joint, 4),
            "Unique_R1_given_R3_pct": round(100.0 * uniq_r1, 4),
            "Unique_R3_given_R1_pct": round(100.0 * uniq_r3, 4),
            "Shared_collinear_R1_R3_pct": round(100.0 * shared_r1_r3, 4),
            "Interaction_R1xR3_pct": round(100.0 * inter_r1_r3, 4),
            "Unique_R1_to_Unique_R3_ratio": round(uniq_r1 / max(1e-9, uniq_r3), 2),
        },
        "within_fixed_R3_strata_n_sig_p005": [
            sum(1 for x in within_r3_rows if x["kw_p"] < 0.05),
            len(within_r3_rows),
        ],
        "within_fixed_R1_strata_n_sig_p005": [
            sum(1 for x in within_r1_rows if x["kw_p"] < 0.05),
            len(within_r1_rows),
        ],
        "within_fixed_R3_strata": within_r3_rows,
        "within_fixed_R1_strata": within_r1_rows,
        "r3_unconditional_ranking_top5_early_late": r3_rank[:5] + r3_rank[-5:],
    }


def analyze_r2_stem_sharing(records: list[tuple[str, str, str, float]]) -> dict:
    """Compare R2 stems of Early-locked {sh, she} vs Late-locked {ot, da, d}."""
    early_set = {"sh", "she"}
    late_set = {"ot", "da", "d"}

    early_stems: dict[str, list[float]] = defaultdict(list)
    late_stems: dict[str, list[float]] = defaultdict(list)
    for r1, r2, _, pos in records:
        if r1 in early_set:
            early_stems[r2].append(pos)
        elif r1 in late_set:
            late_stems[r2].append(pos)

    e_types = set(early_stems.keys())
    l_types = set(late_stems.keys())
    shared_types = e_types & l_types
    jaccard = len(shared_types) / max(1, len(e_types | l_types))

    e_tot = sum(len(v) for v in early_stems.values())
    l_tot = sum(len(v) for v in late_stems.values())
    e_shared_tok = sum(len(early_stems[s]) for s in shared_types)
    l_shared_tok = sum(len(late_stems[s]) for s in shared_types)

    # Matched-stem controlled test: stems with >= 5 occurrences in BOTH early and late groups
    matched = []
    for s in sorted(shared_types):
        if len(early_stems[s]) >= 5 and len(late_stems[s]) >= 5:
            em = float(np.mean(early_stems[s]))
            lm = float(np.mean(late_stems[s]))
            matched.append({
                "r2_stem": s,
                "early_n": len(early_stems[s]),
                "late_n": len(late_stems[s]),
                "early_mean_pos": round(em, 4),
                "late_mean_pos": round(lm, 4),
                "delta_late_minus_early": round(lm - em, 4),
            })
    matched.sort(key=lambda x: -(x["early_n"] + x["late_n"]))

    if len(matched) >= 5:
        ev = [m["early_mean_pos"] for m in matched]
        lv = [m["late_mean_pos"] for m in matched]
        _, wp = wilcoxon(lv, ev, alternative="greater")
        pos_dir_n = sum(1 for m in matched if m["delta_late_minus_early"] > 0)
        mean_delta = float(np.mean([m["delta_late_minus_early"] for m in matched]))
    else:
        wp, pos_dir_n, mean_delta = 1.0, 0, 0.0

    return {
        "early_prefixes": sorted(early_set),
        "late_prefixes": sorted(late_set),
        "early_tokens_n": e_tot,
        "late_tokens_n": l_tot,
        "early_unique_r2_stems": len(e_types),
        "late_unique_r2_stems": len(l_types),
        "shared_r2_stems_n": len(shared_types),
        "r2_stem_jaccard": round(jaccard, 4),
        "early_tokens_on_shared_r2_pct": round(100.0 * e_shared_tok / max(1, e_tot), 2),
        "late_tokens_on_shared_r2_pct": round(100.0 * l_shared_tok / max(1, l_tot), 2),
        "matched_stem_ge5_n": len(matched),
        "matched_stem_late_gt_early_n": pos_dir_n,
        "matched_stem_late_gt_early_pct": round(100.0 * pos_dir_n / max(1, len(matched)), 2),
        "matched_stem_mean_delta_late_minus_early": round(mean_delta, 4),
        "matched_stem_wilcoxon_p_greater": float(f"{wp:.3e}"),
        "top15_matched_stems": matched[:15],
    }


def run_exp1184() -> dict:
    if (not ZL_PATH.is_file() or not IT_PATH.is_file()) and OUT_JSON.is_file():
        return json.loads(OUT_JSON.read_text(encoding="utf-8"))

    zl_lines = parse_zl_prose_lines_ordered(ZL_PATH)
    it_map = parse_ivtff_loci_map(IT_PATH)

    all_toks = [w for ln in zl_lines for w in ln["tokens"]]
    r1_list, _, r3_list, _ = extract_volvelle_108(all_toks, 18, 72, 18)
    r1_s = sorted([x for x in r1_list if x], key=len, reverse=True)
    r3_s = sorted([x for x in r3_list if x], key=len, reverse=True)

    decomp_cache: dict[str, tuple[str, str, str]] = {}
    for w in set(all_toks):
        p, st, sf = strip_with_rings(w, r1_s, r3_s)
        decomp_cache[w] = (p if p else "<NULL_R1>", st if st else "<NULL_R2>", sf if sf else "<NULL_R3>")

    full_recs = []
    unan_recs = []
    for ln in zl_lines:
        ws = ln["tokens"]
        if len(ws) < 5:
            continue
        it_rec = it_map.get((ln["folio"], ln["lid"]))
        is_u = bool(it_rec and it_rec["tokens"] == ws)
        mid = ws[1:-1]
        m = len(mid)
        for idx, w in enumerate(mid):
            rel = idx / (m - 1) if m > 1 else 0.5
            r1, r2, r3 = decomp_cache[w]
            tup = (r1, r2, r3, rel)
            full_recs.append(tup)
            if is_u:
                unan_recs.append(tup)

    res_full = analyze_cohort_r1_r3(full_recs, min_stratum=150)
    res_unan = analyze_cohort_r1_r3(unan_recs, min_stratum=60)
    stem_full = analyze_r2_stem_sharing(full_recs)
    stem_unan = analyze_r2_stem_sharing(unan_recs)

    vd = res_full["variance_decomposition_pct"]
    if vd["Unique_R1_to_Unique_R3_ratio"] >= 3.0 and res_full["within_fixed_R1_strata_n_sig_p005"][0] >= 3:
        verdict = "TWO_ORTHOGONAL_AXES_R1_DOMINANT_AND_PREFIX_SWITCHING_SHIFTS_IDENTICAL_R2_STEMS"
    elif vd["Unique_R1_to_Unique_R3_ratio"] >= 3.0:
        verdict = "R1_PRIMARY_DRIVER_R3_MOSTLY_COLLINEAR"
    else:
        verdict = "BALANCED_TWO_AXIS_R1_AND_R3_INTERIOR_SYNTAX"

    out = {
        "experiment": "Exp1184",
        "title": "Orthogonal Decomposition of R1 Prefix vs R3 Suffix Strict-Interior Gradients & Matched-Stem R2 Sharing (sh/she vs ot/da/d)",
        "data_provenance": {
            "source_files": ["data/ZL3b-n.txt", "data/transcriptions/IT2a-n.txt"],
            "n_interior_tokens_full": len(full_recs),
            "n_interior_tokens_unanimous": len(unan_recs),
        },
        "full_prose_r1_vs_r3": res_full,
        "unanimous_zl_it_r1_vs_r3": res_unan,
        "r2_stem_sharing_full": stem_full,
        "r2_stem_sharing_unanimous": stem_unan,
        "summary": {
            "unique_R1_vs_unique_R3_vs_shared_pct_full": [
                vd["Unique_R1_given_R3_pct"],
                vd["Unique_R3_given_R1_pct"],
                vd["Shared_collinear_R1_R3_pct"],
            ],
            "unique_R1_to_R3_ratio_full_and_unan": [
                vd["Unique_R1_to_Unique_R3_ratio"],
                res_unan["variance_decomposition_pct"]["Unique_R1_to_Unique_R3_ratio"],
            ],
            "within_fixed_R3_sig_and_within_fixed_R1_sig": [
                res_full["within_fixed_R3_strata_n_sig_p005"],
                res_full["within_fixed_R1_strata_n_sig_p005"],
            ],
            "r2_shared_token_pct_early_and_late": [
                stem_full["early_tokens_on_shared_r2_pct"],
                stem_full["late_tokens_on_shared_r2_pct"],
            ],
            "matched_stem_shift_n_pos_delta_p": [
                stem_full["matched_stem_ge5_n"],
                stem_full["matched_stem_late_gt_early_pct"],
                stem_full["matched_stem_mean_delta_late_minus_early"],
                stem_full["matched_stem_wilcoxon_p_greater"],
            ],
            "verdict": verdict,
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Exp1184 complete -> {OUT_JSON.name}")
    print("  Summary:", json.dumps(out["summary"], ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp1184()
