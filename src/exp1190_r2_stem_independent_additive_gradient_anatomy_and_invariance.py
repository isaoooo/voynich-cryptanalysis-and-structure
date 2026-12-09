#!/usr/bin/env python3
"""Exp1190 (v15.263.0): Independent Additive Gradient gamma(R2) of Shared Stems —
Strict-Interior Position Ranking, Length/Glyph Proxy vs True Lexical Slot Control,
and Cross-Dialect (Currier A/B), Scribe (H1/H2/H3) & ZL==IT Unanimous Invariance.

In Exp1187, strict-interior positional syntax (W1..W_{L-2}, L>=5) proved that the 3D
pure additive model pos ~ mu + alpha(R1) + beta(R3) + gamma(R2) captures 81.55% of
full-interaction variance with best OOS CV5 R^2 (2.1782%), 0 BH-FDR R1xR3 nonlinear locks,
and a highly significant independent R2 contribution gamma(R2) given R1+R3
(partial F = 2.792, p = 4.802e-18).

This experiment directly dissects gamma(R2):
  1. Exact R2 ranking (all stems n >= 20): weighted-centered gamma(R2), SE, t-stat,
     BH-FDR q < 0.05, identifying the strongest Front-locked (early) and Back-locked (late)
     stems once R1 and R3 are controlled.
  2. Length / Glyph-Feature Proxy vs True Lexical-Identity Control:
     - Tests whether gamma(R2) is merely a proxy for stem length len(R2) or specific glyph
       features (k, t, e, ee, o, a, c, l, r, i, n, ch, <EMPTY>, log_freq).
     - Runs a nested token-level partial F-test & 5-fold CV comparing:
         M_R1R3      : R1 + R3
         M_R1R3_FEAT : R1 + R3 + stem_len + 13 glyph/structural indicators
         M_R1R3_FULL : R1 + R3 + stem_len + 13 glyph indicators + R2_identity
       to quantify what share of gamma(R2) is morphological proxy vs irreducible stem identity.
  3. Cross-Dialect (Currier A vs B), Cross-Scribe (H1 vs H2 vs H3), and ZL==IT Unanimous
     Invariance of gamma(R2) across shared stems.

Zero synthetic model expansion. Zero historical plaintext words are claimed.
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import f as f_dist
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp1157_clean31_prose_independent_labels_volvelle_dfa_and_reuse_audit import strip_with_rings
from exp1165_full_codex_zl_it_consensus_vocab_hapax_zipf_and_lev1_audit import parse_ivtff_loci_map
from exp1168_zl_it_unanimous_lines_lag1_delta_ring1_and_k108_coverage_audit import (
    parse_zl_prose_lines_ordered,
)
from exp1178_c12_interior_positional_slot_syntax_vs_15c_latin import bh_fdr
from ivtff_parser import parse_ivtff

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
IT_PATH = ROOT / "data" / "transcriptions" / "IT2a-n.txt"
OUT_JSON = ROOT / "results" / "exp1190_r2_stem_independent_additive_gradient_anatomy_and_invariance.json"

FEAT_NAMES = [
    "len_r2",
    "is_empty_r2",
    "has_k",
    "has_t",
    "has_e",
    "has_ee",
    "has_o",
    "has_a",
    "has_c",
    "has_l",
    "has_r",
    "has_i",
    "has_n",
    "has_ch",
]


def stem_features(r2: str) -> list[float]:
    s = "" if r2 == "<EMPTY>" else r2
    return [
        float(len(s)),
        1.0 if len(s) == 0 else 0.0,
        1.0 if "k" in s else 0.0,
        1.0 if "t" in s else 0.0,
        1.0 if "e" in s else 0.0,
        1.0 if "ee" in s else 0.0,
        1.0 if "o" in s else 0.0,
        1.0 if "a" in s else 0.0,
        1.0 if "c" in s else 0.0,
        1.0 if "l" in s else 0.0,
        1.0 if "r" in s else 0.0,
        1.0 if "i" in s else 0.0,
        1.0 if "n" in s else 0.0,
        1.0 if "ch" in s else 0.0,
    ]


def fit_ols(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float, float, int]:
    beta, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    rss = float(np.dot(resid, resid))
    tss = float(np.dot(y - y.mean(), y - y.mean()))
    r2 = 1.0 - rss / max(1e-12, tss)
    return beta, rss, r2, int(rank)


def cv5_r2(X: np.ndarray, y: np.ndarray) -> float:
    n = len(y)
    fold_ids = np.arange(n) % 5
    preds = np.zeros(n, dtype=np.float64)
    for k in range(5):
        tr = fold_ids != k
        te = ~tr
        beta, _, _, _ = np.linalg.lstsq(X[tr], y[tr], rcond=None)
        preds[te] = X[te] @ beta
    rss = float(np.dot(y - preds, y - preds))
    tss = float(np.dot(y - y.mean(), y - y.mean()))
    return 1.0 - rss / max(1e-12, tss)


def fit_gamma_r2_cohort(
    records: list[tuple[str, str, str, float]],
    min_r2_n: int = 20,
) -> dict:
    """Fit pos ~ mu + alpha(R1) + beta(R3) + gamma(R2) and return centered gamma(R2) + stats."""
    n = len(records)
    r1_cnt = Counter(r[0] for r in records)
    r3_cnt = Counter(r[1] for r in records)
    r2_cnt = Counter(r[2] for r in records)

    r1_levels = [k for k, _ in r1_cnt.most_common()]
    r3_levels = [k for k, _ in r3_cnt.most_common()]
    freq_r2 = [k for k, v in r2_cnt.most_common() if v >= min_r2_n]
    r2_levels = freq_r2 + ["<RARE_R2>"]
    r2_set = set(freq_r2)

    m1 = {k: i for i, k in enumerate(r1_levels[1:])}
    m3 = {k: i for i, k in enumerate(r3_levels[1:])}
    m2 = {k: i for i, k in enumerate(r2_levels[1:])}

    off1 = 1
    off3 = off1 + len(m1)
    off2 = off3 + len(m3)
    p = off2 + len(m2)

    X = np.zeros((n, p), dtype=np.float64)
    X[:, 0] = 1.0
    y = np.empty(n, dtype=np.float64)

    r2_mapped = []
    for idx, (r1, r3, r2, pos) in enumerate(records):
        y[idx] = pos
        if r1 in m1:
            X[idx, off1 + m1[r1]] = 1.0
        if r3 in m3:
            X[idx, off3 + m3[r3]] = 1.0
        r2m = r2 if r2 in r2_set else "<RARE_R2>"
        r2_mapped.append(r2m)
        if r2m in m2:
            X[idx, off2 + m2[r2m]] = 1.0

    beta, rss, r2_val, rank = fit_ols(X, y)
    sigma2 = rss / max(1, n - rank)
    XtX_pinv = np.linalg.pinv(X.T @ X)
    cov = sigma2 * XtX_pinv

    # Extract raw gamma for each r2_level (reference level r2_levels[0] has raw=0)
    raw_gamma = {r2_levels[0]: 0.0}
    raw_se = {r2_levels[0]: 0.0}
    for k, j in m2.items():
        col = off2 + j
        raw_gamma[k] = float(beta[col])
        raw_se[k] = float(math.sqrt(max(0.0, cov[col, col])))

    # Weighted-mean center gamma across frequent R2 stems
    tot_w = sum(r2_cnt[k] for k in freq_r2)
    w_mean = sum(r2_cnt[k] * raw_gamma[k] for k in freq_r2) / max(1, tot_w)

    # Also compute R1+R3-only residuals so reference stem gets exact SE too
    X_13 = X[:, :off2]
    b13, _, _, _ = fit_ols(X_13, y)
    resid_13 = y - X_13 @ b13
    resid_by_r2: dict[str, list[float]] = defaultdict(list)
    pos_by_r2: dict[str, list[float]] = defaultdict(list)
    for (r1, r3, r2, pos), res in zip(records, resid_13):
        if r2 in r2_set:
            resid_by_r2[r2].append(float(res))
            pos_by_r2[r2].append(float(pos))

    rows = []
    pvals = []
    for k in freq_r2:
        g = raw_gamma[k] - w_mean
        arr_r = np.array(resid_by_r2[k], dtype=np.float64)
        se_emp = float(arr_r.std(ddof=1) / math.sqrt(len(arr_r))) if len(arr_r) > 1 else 1.0
        # Use OLS SE for non-ref, empirical residual SE for ref (nearly identical)
        se = raw_se[k] if k != r2_levels[0] and raw_se[k] > 0 else se_emp
        t_stat = g / max(1e-12, se)
        # Normal approx p-value (df > 10000)
        p_val = float(math.erfc(abs(t_stat) / math.sqrt(2.0)))
        pvals.append(p_val)
        rows.append(
            {
                "r2": k,
                "n": int(r2_cnt[k]),
                "len": 0 if k == "<EMPTY>" else len(k),
                "raw_pos_mean": round(float(np.mean(pos_by_r2[k])), 4),
                "resid_r1r3_mean": round(float(arr_r.mean()), 4),
                "gamma": round(g, 5),
                "se": round(se, 5),
                "t_stat": round(t_stat, 3),
                "p_val": p_val,
            }
        )
    qvals = bh_fdr(pvals)
    for row, q in zip(rows, qvals):
        row["q_val"] = float(q)
    rows.sort(key=lambda r: r["gamma"])
    return {
        "n_tokens": n,
        "n_freq_r2": len(freq_r2),
        "r2_3d_pct": round(100.0 * r2_val, 4),
        "gamma_map": {r["r2"]: r["gamma"] for r in rows},
        "n_bh_fdr_sig": sum(1 for r in rows if r["q_val"] < 0.05),
        "n_early_sig": sum(1 for r in rows if r["q_val"] < 0.05 and r["gamma"] < 0),
        "n_late_sig": sum(1 for r in rows if r["q_val"] < 0.05 and r["gamma"] > 0),
        "rows": rows,
    }


def run_exp1190() -> dict:
    if (not ZL_PATH.is_file() or not IT_PATH.is_file()) and OUT_JSON.is_file():
        return json.loads(OUT_JSON.read_text(encoding="utf-8"))

    _, _, meta = parse_ivtff(str(ZL_PATH), exclude_uncertain=True)
    zl_ordered = parse_zl_prose_lines_ordered(ZL_PATH)
    it_map = parse_ivtff_loci_map(IT_PATH)
    all_toks = [w for ln in zl_ordered for w in ln["tokens"]]
    r1_list, _, r3_list, _ = extract_volvelle_108(all_toks, 18, 72, 18)
    r1_s = sorted([x for x in r1_list if x], key=len, reverse=True)
    r3_s = sorted([x for x in r3_list if x], key=len, reverse=True)

    full_recs: list[tuple[str, str, str, float]] = []
    unan_recs: list[tuple[str, str, str, float]] = []
    curA_recs: list[tuple[str, str, str, float]] = []
    curB_recs: list[tuple[str, str, str, float]] = []
    scribe_recs: dict[str, list[tuple[str, str, str, float]]] = defaultdict(list)

    for ln in zl_ordered:
        ws = ln["tokens"]
        L = len(ws)
        if L < 5:
            continue
        fol = ln["folio"]
        m = meta.get(fol, {})
        dial = m.get("L", "?")
        hand = m.get("H", "?")
        it_rec = it_map.get((fol, ln["lid"]))
        is_u = bool(it_rec and it_rec["tokens"] == ws)

        for idx in range(1, L - 1):
            w = ws[idx]
            r1, r2, r3 = strip_with_rings(w, r1_s, r3_s)
            r1_k = r1 if r1 else "<NULL>"
            r3_k = r3 if r3 else "<NULL>"
            r2_k = r2 if r2 else "<EMPTY>"
            rel = (idx - 1) / (L - 3)
            rec = (r1_k, r3_k, r2_k, rel)
            full_recs.append(rec)
            if is_u:
                unan_recs.append(rec)
            if dial == "A":
                curA_recs.append(rec)
            elif dial == "B":
                curB_recs.append(rec)
            if hand in {"1", "2", "3"}:
                scribe_recs[f"H{hand}"].append(rec)

    # Part 1: Full-prose gamma(R2) ranking (n >= 20)
    full_fit = fit_gamma_r2_cohort(full_recs, min_r2_n=20)
    rows = full_fit["rows"]

    # Part 2: Morphological / Length / Glyph Proxy vs True Lexical-Identity Control
    # 2A. Stem-level correlations of gamma(R2) with length, log_freq, and glyph features
    gammas_arr = np.array([r["gamma"] for r in rows], dtype=np.float64)
    feat_mat_stems = np.array([stem_features(r["r2"]) for r in rows], dtype=np.float64)
    log_freq_stems = np.array([math.log(r["n"]) for r in rows], dtype=np.float64)

    stem_level_corrs = {}
    for j, fname in enumerate(FEAT_NAMES):
        col = feat_mat_stems[:, j]
        if np.std(col) < 1e-12:
            continue
        rho, pv = spearmanr(col, gammas_arr)
        stem_level_corrs[fname] = {
            "spearman_r": round(float(rho), 4),
            "p_val": float(pv),
        }
    rho_lf, pv_lf = spearmanr(log_freq_stems, gammas_arr)
    stem_level_corrs["log_freq"] = {"spearman_r": round(float(rho_lf), 4), "p_val": float(pv_lf)}

    # Stem-level OLS: gamma(R2) ~ stem_features (weighted by stem frequency)
    w_sqrt = np.sqrt(np.array([r["n"] for r in rows], dtype=np.float64))
    X_sf = np.column_stack([np.ones(len(rows)), feat_mat_stems])
    _, _, r2_stem_feats_unw, _ = fit_ols(X_sf, gammas_arr)
    _, _, r2_stem_feats_w, _ = fit_ols(X_sf * w_sqrt[:, None], gammas_arr * w_sqrt)

    # 2B. Token-level nested partial F-test & 5-fold CV:
    #     M_R1R3 vs M_R1R3_LEN vs M_R1R3_FEAT vs M_R1R3_FEAT_PLUS_R2 vs M_R1R3_R2
    n = len(full_recs)
    r1_cnt = Counter(r[0] for r in full_recs)
    r3_cnt = Counter(r[1] for r in full_recs)
    r2_cnt = Counter(r[2] for r in full_recs)
    r1_levels = [k for k, _ in r1_cnt.most_common()]
    r3_levels = [k for k, _ in r3_cnt.most_common()]
    freq_r2 = [k for k, v in r2_cnt.most_common() if v >= 20]
    r2_levels = freq_r2 + ["<RARE_R2>"]
    r2_set = set(freq_r2)

    m1 = {k: i for i, k in enumerate(r1_levels[1:])}
    m3 = {k: i for i, k in enumerate(r3_levels[1:])}
    m2 = {k: i for i, k in enumerate(r2_levels[1:])}

    X_13 = np.zeros((n, 1 + len(m1) + len(m3)), dtype=np.float64)
    X_13[:, 0] = 1.0
    X_feat = np.zeros((n, len(FEAT_NAMES)), dtype=np.float64)
    X_r2 = np.zeros((n, len(m2)), dtype=np.float64)
    y = np.empty(n, dtype=np.float64)

    feat_cache = {}
    for idx, (r1, r3, r2, pos) in enumerate(full_recs):
        y[idx] = pos
        if r1 in m1:
            X_13[idx, 1 + m1[r1]] = 1.0
        if r3 in m3:
            X_13[idx, 1 + len(m1) + m3[r3]] = 1.0
        if r2 not in feat_cache:
            feat_cache[r2] = stem_features(r2)
        X_feat[idx, :] = feat_cache[r2]
        r2m = r2 if r2 in r2_set else "<RARE_R2>"
        if r2m in m2:
            X_r2[idx, m2[r2m]] = 1.0

    X_13_len = np.hstack([X_13, X_feat[:, :2]])
    X_13_feat = np.hstack([X_13, X_feat])
    X_13_r2 = np.hstack([X_13, X_r2])
    X_13_feat_r2 = np.hstack([X_13, X_feat, X_r2])

    _, rss_13, r2_13, rk_13 = fit_ols(X_13, y)
    _, rss_len, r2_len, rk_len = fit_ols(X_13_len, y)
    _, rss_feat, r2_feat, rk_feat = fit_ols(X_13_feat, y)
    _, rss_r2, r2_r2, rk_r2 = fit_ols(X_13_r2, y)
    _, rss_fr2, r2_fr2, rk_fr2 = fit_ols(X_13_feat_r2, y)

    cv_13 = cv5_r2(X_13, y)
    cv_len = cv5_r2(X_13_len, y)
    cv_feat = cv5_r2(X_13_feat, y)
    cv_r2 = cv5_r2(X_13_r2, y)
    cv_fr2 = cv5_r2(X_13_feat_r2, y)

    # Partial F-test: R2 identity GIVEN (R1 + R3 + 14 length/glyph features)
    df_num_lex = max(1, rk_fr2 - rk_feat)
    df_den_lex = max(1, n - rk_fr2)
    f_lex = ((rss_feat - rss_fr2) / df_num_lex) / max(1e-12, rss_fr2 / df_den_lex)
    p_lex = float(f_dist.sf(f_lex, df_num_lex, df_den_lex))

    # Partial F-test: 14 length/glyph features GIVEN (R1 + R3)
    df_num_ft = max(1, rk_feat - rk_13)
    df_den_ft = max(1, n - rk_feat)
    f_ft = ((rss_13 - rss_feat) / df_num_ft) / max(1e-12, rss_feat / df_den_ft)
    p_ft = float(f_dist.sf(f_ft, df_num_ft, df_den_ft))

    delta_r2_total_r2 = max(1e-12, r2_fr2 - r2_13)
    proxy_share_of_r2_pct = 100.0 * (r2_feat - r2_13) / delta_r2_total_r2
    irreducible_lex_share_pct = 100.0 * (r2_fr2 - r2_feat) / delta_r2_total_r2

    # Part 3: Cross-Dialect (Currier A vs B), Cross-Scribe (H1/H2/H3), and ZL==IT Unanimous Invariance
    unan_fit = fit_gamma_r2_cohort(unan_recs, min_r2_n=10)
    curA_fit = fit_gamma_r2_cohort(curA_recs, min_r2_n=10)
    curB_fit = fit_gamma_r2_cohort(curB_recs, min_r2_n=10)
    h1_fit = fit_gamma_r2_cohort(scribe_recs["H1"], min_r2_n=10)
    h2_fit = fit_gamma_r2_cohort(scribe_recs["H2"], min_r2_n=10)
    h3_fit = fit_gamma_r2_cohort(scribe_recs["H3"], min_r2_n=10)

    def compare_gamma(map_a: dict[str, float], map_b: dict[str, float]) -> dict:
        shared = sorted(set(map_a.keys()) & set(map_b.keys()))
        if len(shared) < 4:
            return {"n_shared": len(shared), "spearman_r": None, "p_val": None, "sign_agree_pct": None}
        va = np.array([map_a[k] for k in shared], dtype=np.float64)
        vb = np.array([map_b[k] for k in shared], dtype=np.float64)
        rho, pv = spearmanr(va, vb)
        agree = sum(1 for a, b in zip(va, vb) if (a >= 0 and b >= 0) or (a < 0 and b < 0))
        return {
            "n_shared": len(shared),
            "spearman_r": round(float(rho), 4),
            "p_val": float(pv),
            "sign_agree_pct": round(100.0 * agree / len(shared), 2),
        }

    invariance = {
        "Full_vs_ZL_IT_Unanimous": compare_gamma(full_fit["gamma_map"], unan_fit["gamma_map"]),
        "Currier_A_vs_Currier_B": compare_gamma(curA_fit["gamma_map"], curB_fit["gamma_map"]),
        "Full_vs_Currier_A": compare_gamma(full_fit["gamma_map"], curA_fit["gamma_map"]),
        "Full_vs_Currier_B": compare_gamma(full_fit["gamma_map"], curB_fit["gamma_map"]),
        "H1_vs_H2": compare_gamma(h1_fit["gamma_map"], h2_fit["gamma_map"]),
        "H1_vs_H3": compare_gamma(h1_fit["gamma_map"], h3_fit["gamma_map"]),
        "H2_vs_H3": compare_gamma(h2_fit["gamma_map"], h3_fit["gamma_map"]),
    }

    ab_r = invariance["Currier_A_vs_Currier_B"]["spearman_r"]
    ab_p = invariance["Currier_A_vs_Currier_B"]["p_val"]
    if p_lex < 1e-6 and irreducible_lex_share_pct >= 50.0 and (ab_r is not None and ab_p < 0.05 and ab_r > 0.3):
        verdict = "GENUINE_LEXICAL_R2_SLOT_GRADIENT_CROSS_DIALECT_INVARIANT"
    elif p_lex < 1e-6 and irreducible_lex_share_pct >= 50.0:
        verdict = "GENUINE_LEXICAL_R2_SLOT_GRADIENT_DIALECT_SPECIFIC"
    elif proxy_share_of_r2_pct >= 50.0:
        verdict = "PREDOMINANTLY_MORPHOLOGICAL_LENGTH_GLYPH_PROXY"
    else:
        verdict = "MIXED_MORPHOLOGICAL_AND_LEXICAL_R2_GRADIENT"

    out = {
        "experiment": "Exp1190",
        "title": "Independent Additive Gradient gamma(R2) of Shared Stems: Ranking, Length/Glyph Proxy Control & Cross-Dialect/Scribe/ZL==IT Invariance",
        "data_provenance": {
            "full_strict_interior_tokens": len(full_recs),
            "unan_strict_interior_tokens": len(unan_recs),
            "currier_A_tokens": len(curA_recs),
            "currier_B_tokens": len(curB_recs),
            "scribe_tokens": {k: len(v) for k, v in scribe_recs.items()},
        },
        "part1_gamma_r2_ranking": {
            "n_freq_r2_ge20": full_fit["n_freq_r2"],
            "n_bh_fdr_sig": full_fit["n_bh_fdr_sig"],
            "n_early_sig": full_fit["n_early_sig"],
            "n_late_sig": full_fit["n_late_sig"],
            "top15_earliest_front_locked": rows[:15],
            "top15_latest_back_locked": list(reversed(rows[-15:])),
        },
        "part2_proxy_vs_lexical_identity": {
            "stem_level_feature_spearman": stem_level_corrs,
            "stem_level_14feat_r2_unweighted_pct": round(100.0 * r2_stem_feats_unw, 2),
            "stem_level_14feat_r2_freq_weighted_pct": round(100.0 * r2_stem_feats_w, 2),
            "token_level_nested_models": {
                "M_R1R3": {"r2_pct": round(100.0 * r2_13, 4), "cv5_r2_pct": round(100.0 * cv_13, 4), "rank": rk_13},
                "M_R1R3_LEN": {"r2_pct": round(100.0 * r2_len, 4), "cv5_r2_pct": round(100.0 * cv_len, 4), "rank": rk_len},
                "M_R1R3_14FEAT": {"r2_pct": round(100.0 * r2_feat, 4), "cv5_r2_pct": round(100.0 * cv_feat, 4), "rank": rk_feat},
                "M_R1R3_R2_ID": {"r2_pct": round(100.0 * r2_r2, 4), "cv5_r2_pct": round(100.0 * cv_r2, 4), "rank": rk_r2},
                "M_R1R3_14FEAT_PLUS_R2_ID": {"r2_pct": round(100.0 * r2_fr2, 4), "cv5_r2_pct": round(100.0 * cv_fr2, 4), "rank": rk_fr2},
            },
            "partial_F_14feat_given_R1R3": {
                "df_num": df_num_ft,
                "df_den": df_den_ft,
                "F": round(float(f_ft), 4),
                "p": p_ft,
                "delta_r2_pct": round(100.0 * (r2_feat - r2_13), 4),
                "delta_cv5_pct": round(100.0 * (cv_feat - cv_13), 4),
            },
            "partial_F_R2_identity_given_R1R3_and_14feat": {
                "df_num": df_num_lex,
                "df_den": df_den_lex,
                "F": round(float(f_lex), 4),
                "p": p_lex,
                "delta_r2_pct": round(100.0 * (r2_fr2 - r2_feat), 4),
                "delta_cv5_pct": round(100.0 * (cv_fr2 - cv_feat), 4),
            },
            "proxy_share_of_total_r2_gain_pct": round(proxy_share_of_r2_pct, 2),
            "irreducible_lexical_share_of_total_r2_gain_pct": round(irreducible_lex_share_pct, 2),
        },
        "part3_invariance": invariance,
        "summary": {
            "n_freq_r2_and_bh_sig": [full_fit["n_freq_r2"], full_fit["n_bh_fdr_sig"], full_fit["n_early_sig"], full_fit["n_late_sig"]],
            "proxy_vs_lexical_share_pct": [round(proxy_share_of_r2_pct, 2), round(irreducible_lex_share_pct, 2)],
            "partial_F_lexical_given_14feat_p": p_lex,
            "cv5_r2_pct_13_feat_r2id": [round(100.0 * cv_13, 4), round(100.0 * cv_feat, 4), round(100.0 * cv_r2, 4)],
            "full_vs_unan_r_and_p": [invariance["Full_vs_ZL_IT_Unanimous"]["spearman_r"], invariance["Full_vs_ZL_IT_Unanimous"]["p_val"]],
            "currier_A_vs_B_r_and_p": [invariance["Currier_A_vs_Currier_B"]["spearman_r"], invariance["Currier_A_vs_Currier_B"]["p_val"]],
            "verdict": verdict,
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    res = run_exp1190()
    print(json.dumps(res["summary"], indent=2))
