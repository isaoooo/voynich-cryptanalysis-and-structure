#!/usr/bin/env python3
"""Exp1187 (v15.262.0): Full 18-R1 x Shared-R2 x R3 3D Additive Interior-Position Shift Matrix
& R1xR3 Nonlinear Interaction Audit on MS 408 (Full Prose & ZL==IT Unanimous).

In Exp1184, strict-interior positional syntax (W1..W_{L-2}, L>=5) showed that R1 and R3 are
strictly orthogonal axes (Unique R1 = 1.8851%, Unique R3 = 0.4129%, Shared = -0.0313%) and
that switching Early {sh, she} -> Late {ot, da, d} on identical R2 stems shifts 11/12 stems
rightward (mean +0.1989, p = 0.0007324; ZL==IT 6/6 = 100%, p = 0.01562).

This experiment extends that result to the full 3D morphological lattice (all 18 R1 prefixes x
all shared R2 stems x all 18 R3 suffixes):
  1. Nested OLS & 5-fold cross-validated R^2 hierarchy:
       M1: R1 alone
       M2: R3 alone
       M3: R2 alone (stems n >= 20 + <RARE_R2>)
       M4: R1 + R3 (2D additive)
       M5: R1 + R3 + R2 (3D additive: pos ~ mu + alpha(R1) + beta(R3) + gamma(R2))
       M6: R1 + R3 + R2 + R1xR3 (with interaction cells n >= 20)
     with exact partial F-tests for R2 given (R1+R3) and for R1xR3 given (R1+R3+R2).
  2. Full 18-R1 pairwise matched-R2 concordance: across ALL ordered prefix pairs (r1_a, r1_b)
     sharing >= 3 common R2 stems (each >= 5x in both prefixes), measures how accurately the
     global additive alpha(R1) predicts empirical stem-controlled shifts.
  3. Nonlinear R1xR3 position-lock scan: for every (r1, r3) cell with n >= 30, computes
     obs_mean - additive_pred, z-score, and BH-FDR q < 0.05 to isolate any genuine nonlinear
     R1+R3 slot locks beyond pure additivity.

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

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
IT_PATH = ROOT / "data" / "transcriptions" / "IT2a-n.txt"
OUT_JSON = ROOT / "results" / "exp1187_r1_r2_r3_3d_additive_position_matrix_and_interaction_audit.json"


def build_design_matrix(
    records: list[tuple[str, str, str, float]],
    use_r1: bool,
    use_r3: bool,
    use_r2: bool,
    use_inter: bool,
    r1_levels: list[str],
    r3_levels: list[str],
    r2_levels: list[str],
    inter_levels: list[tuple[str, str]],
) -> tuple[np.ndarray, list[str]]:
    n = len(records)
    cols = ["INTERCEPT"]
    m1 = {k: i for i, k in enumerate(r1_levels[1:])} if use_r1 else {}
    m3 = {k: i for i, k in enumerate(r3_levels[1:])} if use_r3 else {}
    m2 = {k: i for i, k in enumerate(r2_levels[1:])} if use_r2 else {}
    mi = {k: i for i, k in enumerate(inter_levels)} if use_inter else {}

    off_r1 = 1
    off_r3 = off_r1 + len(m1)
    off_r2 = off_r3 + len(m3)
    off_i = off_r2 + len(m2)
    p = off_i + len(mi)

    if use_r1:
        cols.extend([f"R1:{k}" for k in r1_levels[1:]])
    if use_r3:
        cols.extend([f"R3:{k}" for k in r3_levels[1:]])
    if use_r2:
        cols.extend([f"R2:{k}" for k in r2_levels[1:]])
    if use_inter:
        cols.extend([f"INT:{a}+{b}" for a, b in inter_levels])

    X = np.zeros((n, p), dtype=np.float64)
    X[:, 0] = 1.0
    for idx, (r1, r2, r3, _) in enumerate(records):
        if use_r1 and r1 in m1:
            X[idx, off_r1 + m1[r1]] = 1.0
        if use_r3 and r3 in m3:
            X[idx, off_r3 + m3[r3]] = 1.0
        if use_r2 and r2 in m2:
            X[idx, off_r2 + m2[r2]] = 1.0
        if use_inter and (r1, r3) in mi:
            X[idx, off_i + mi[(r1, r3)]] = 1.0
    return X, cols


def fit_ols_and_cv(X: np.ndarray, y: np.ndarray, fold_ids: np.ndarray, n_folds: int = 5) -> dict:
    n, p = X.shape
    mu = float(np.mean(y))
    sst = float(np.sum((y - mu) ** 2))
    beta, _, rank, _ = np.linalg.lstsq(X, y, rcond=1e-10)
    yhat = X @ beta
    sse = float(np.sum((y - yhat) ** 2))
    r2 = max(0.0, 1.0 - sse / max(1e-12, sst))
    df_res = max(1, n - int(rank))
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / df_res

    # 5-fold CV R^2 (deterministic fold assignment)
    sse_cv = 0.0
    for k in range(n_folds):
        tr = fold_ids != k
        te = ~tr
        b_k, _, _, _ = np.linalg.lstsq(X[tr], y[tr], rcond=1e-10)
        pred_k = X[te] @ b_k
        sse_cv += float(np.sum((y[te] - pred_k) ** 2))
    cv_r2 = 1.0 - sse_cv / max(1e-12, sst)
    return {
        "n": n,
        "p_cols": p,
        "rank": int(rank),
        "sse": sse,
        "sst": sst,
        "r2_pct": round(100.0 * r2, 4),
        "adj_r2_pct": round(100.0 * adj_r2, 4),
        "cv5_r2_pct": round(100.0 * cv_r2, 4),
        "beta": beta,
        "yhat": yhat,
    }


def partial_f_test(res_small: dict, res_big: dict) -> dict:
    df1 = max(1, res_big["rank"] - res_small["rank"])
    df2 = max(1, res_big["n"] - res_big["rank"])
    num = max(0.0, res_small["sse"] - res_big["sse"]) / df1
    den = max(1e-12, res_big["sse"] / df2)
    f_stat = num / den
    p_val = float(f_dist.sf(f_stat, df1, df2))
    delta_r2_pct = round(res_big["r2_pct"] - res_small["r2_pct"], 4)
    delta_cv_pct = round(res_big["cv5_r2_pct"] - res_small["cv5_r2_pct"], 4)
    return {
        "df1": df1,
        "df2": df2,
        "F_stat": round(float(f_stat), 3),
        "p_val": float(f"{p_val:.3e}"),
        "delta_r2_pct": delta_r2_pct,
        "delta_cv5_r2_pct": delta_cv_pct,
    }


def analyze_cohort(records: list[tuple[str, str, str, float]], min_r2: int = 20, min_inter: int = 20, min_cell_scan: int = 30) -> dict:
    r2_cnts = Counter(r[1] for r in records)
    norm_recs = [
        (r1, r2 if r2_cnts[r2] >= min_r2 else "<RARE_R2>", r3, pos)
        for r1, r2, r3, pos in records
    ]
    r1_levels = sorted({r[0] for r in norm_recs})
    r3_levels = sorted({r[2] for r in norm_recs})
    r2_levels = sorted({r[1] for r in norm_recs})
    inter_cnts = Counter((r[0], r[2]) for r in norm_recs)
    inter_levels = sorted([k for k, v in inter_cnts.items() if v >= min_inter and k[0] != r1_levels[0] and k[1] != r3_levels[0]])

    y = np.array([r[3] for r in norm_recs], dtype=np.float64)
    rng = np.random.default_rng(1187)
    fold_ids = rng.integers(0, 5, size=len(norm_recs))

    models = {}
    specs = [
        ("M1_R1_only", True, False, False, False),
        ("M2_R3_only", False, True, False, False),
        ("M3_R2_only", False, False, True, False),
        ("M4_Additive_R1_R3", True, True, False, False),
        ("M5_Additive_3D_R1_R3_R2", True, True, True, False),
        ("M6_Full_3D_plus_R1xR3", True, True, True, True),
    ]
    fit_objs = {}
    for name, u1, u3, u2, ui in specs:
        X, _ = build_design_matrix(norm_recs, u1, u3, u2, ui, r1_levels, r3_levels, r2_levels, inter_levels)
        fo = fit_ols_and_cv(X, y, fold_ids)
        fit_objs[name] = fo
        models[name] = {
            "rank": fo["rank"],
            "r2_pct": fo["r2_pct"],
            "adj_r2_pct": fo["adj_r2_pct"],
            "cv5_r2_pct": fo["cv5_r2_pct"],
        }

    f_r2_given_r1r3 = partial_f_test(fit_objs["M4_Additive_R1_R3"], fit_objs["M5_Additive_3D_R1_R3_R2"])
    f_inter_given_3d = partial_f_test(fit_objs["M5_Additive_3D_R1_R3_R2"], fit_objs["M6_Full_3D_plus_R1xR3"])
    additive_share_of_full_r2_pct = round(
        100.0 * fit_objs["M5_Additive_3D_R1_R3_R2"]["r2_pct"] / max(1e-9, fit_objs["M6_Full_3D_plus_R1xR3"]["r2_pct"]),
        2,
    )

    # Extract centered additive alpha(R1) from M5
    m5_beta = fit_objs["M5_Additive_3D_R1_R3_R2"]["beta"]
    alpha_raw = {r1_levels[0]: 0.0}
    for i, k in enumerate(r1_levels[1:]):
        alpha_raw[k] = float(m5_beta[1 + i])
    # Center by token frequency
    r1_freq = Counter(r[0] for r in norm_recs)
    mean_a = sum(alpha_raw[k] * r1_freq[k] for k in r1_levels) / len(norm_recs)
    alpha_r1 = {k: round(alpha_raw[k] - mean_a, 4) for k in r1_levels}

    # Full 18-R1 pairwise matched-R2 concordance (raw R2 stems, each >= 5x in both prefixes)
    by_r1_r2: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r1, r2, _, pos in records:
        by_r1_r2[r1][r2].append(pos)

    pred_deltas = []
    emp_deltas = []
    agree_n = 0
    pair_rows = []
    r1_sorted = sorted(alpha_r1.keys(), key=lambda k: alpha_r1[k])
    for i in range(len(r1_sorted)):
        for j in range(i + 1, len(r1_sorted)):
            a, b = r1_sorted[i], r1_sorted[j]
            da = alpha_r1[b] - alpha_r1[a]
            if da < 0.02:
                continue
            shared_stems = [
                s for s in (set(by_r1_r2[a].keys()) & set(by_r1_r2[b].keys()))
                if len(by_r1_r2[a][s]) >= 5 and len(by_r1_r2[b][s]) >= 5
            ]
            if len(shared_stems) < 3:
                continue
            shifts = [float(np.mean(by_r1_r2[b][s]) - np.mean(by_r1_r2[a][s])) for s in shared_stems]
            emp_d = float(np.mean(shifts))
            pred_deltas.append(da)
            emp_deltas.append(emp_d)
            if emp_d > 0:
                agree_n += 1
            pair_rows.append({
                "pair": f"{a} -> {b}",
                "n_shared_r2": len(shared_stems),
                "pred_alpha_delta": round(da, 4),
                "emp_matched_r2_delta": round(emp_d, 4),
            })

    if len(pred_deltas) >= 5:
        sp_r, sp_p = spearmanr(pred_deltas, emp_deltas)
    else:
        sp_r, sp_p = 0.0, 1.0

    # Nonlinear R1xR3 position-lock scan against M4 additive predictions
    yhat_m4 = fit_objs["M4_Additive_R1_R3"]["yhat"]
    cell_obs: dict[tuple[str, str], list[float]] = defaultdict(list)
    cell_pred: dict[tuple[str, str], list[float]] = defaultdict(list)
    for idx, (r1, _, r3, pos) in enumerate(norm_recs):
        cell_obs[(r1, r3)].append(pos)
        cell_pred[(r1, r3)].append(float(yhat_m4[idx]))

    scan_rows = []
    pvals = []
    for (r1, r3), obs_list in cell_obs.items():
        if len(obs_list) < min_cell_scan:
            continue
        arr = np.array(obs_list, dtype=float)
        obs_m = float(arr.mean())
        pred_m = float(np.mean(cell_pred[(r1, r3)]))
        resid = obs_m - pred_m
        se = float(arr.std(ddof=1)) / math.sqrt(len(arr))
        z = resid / max(1e-9, se)
        pv = float(math.erfc(abs(z) / math.sqrt(2.0)))
        pvals.append(pv)
        scan_rows.append({
            "cell": f"{r1}+{r3}",
            "n": len(arr),
            "obs_mean": round(obs_m, 4),
            "add_pred": round(pred_m, 4),
            "resid": round(resid, 4),
            "z": round(z, 2),
            "p_val": pv,
        })
    for row, qv in zip(scan_rows, bh_fdr(pvals)):
        row["q_fdr"] = float(f"{qv:.3e}")
        row["p_val"] = float(f"{row['p_val']:.3e}")
    sig_locks = sorted([r for r in scan_rows if r["q_fdr"] < 0.05], key=lambda x: -abs(x["z"]))

    return {
        "n_tokens": len(norm_recs),
        "n_r1_levels": len(r1_levels),
        "n_r3_levels": len(r3_levels),
        "n_r2_levels_ge_min": len(r2_levels) - 1,
        "n_inter_cells_ge_min": len(inter_levels),
        "nested_models": models,
        "additive_share_of_full_r2_pct": additive_share_of_full_r2_pct,
        "partial_F_R2_given_R1_R3": f_r2_given_r1r3,
        "partial_F_R1xR3_given_3D_additive": f_inter_given_3d,
        "alpha_r1_centered": dict(sorted(alpha_r1.items(), key=lambda x: x[1])),
        "all_18_r1_matched_r2_concordance": {
            "n_prefix_pairs_tested": len(pair_rows),
            "concordant_pairs_n": agree_n,
            "concordant_pairs_pct": round(100.0 * agree_n / max(1, len(pair_rows)), 2),
            "pred_vs_emp_spearman_r": round(float(sp_r), 4),
            "pred_vs_emp_spearman_p": float(f"{sp_p:.3e}"),
            "top10_largest_shifts": sorted(pair_rows, key=lambda x: -x["emp_matched_r2_delta"])[:10],
        },
        "r1xr3_nonlinear_lock_scan": {
            "n_cells_ge_min": len(scan_rows),
            "n_sig_fdr_005": len(sig_locks),
            "sig_fdr_share_pct": round(100.0 * len(sig_locks) / max(1, len(scan_rows)), 2),
            "top12_nonlinear_locks": sig_locks[:12],
        },
    }


def run_exp1187() -> dict:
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

    res_full = analyze_cohort(full_recs, min_r2=20, min_inter=20, min_cell_scan=30)
    res_unan = analyze_cohort(unan_recs, min_r2=10, min_inter=15, min_cell_scan=20)

    cv_add = res_full["nested_models"]["M5_Additive_3D_R1_R3_R2"]["cv5_r2_pct"]
    cv_full = res_full["nested_models"]["M6_Full_3D_plus_R1xR3"]["cv5_r2_pct"]
    delta_cv_inter = round(cv_full - cv_add, 4)
    if delta_cv_inter <= 0.15 and res_full["all_18_r1_matched_r2_concordance"]["concordant_pairs_pct"] >= 80.0:
        verdict = "PREDOMINANTLY_ADDITIVE_3D_SLOT_GRADIENT_WITH_SPARSE_R1xR3_NONLINEAR_LOCKS"
    else:
        verdict = "SUBSTANTIAL_NONLINEAR_R1xR3_INTERACTION_BEYOND_3D_ADDITIVE_GRADIENT"

    out = {
        "experiment": "Exp1187",
        "title": "Full 18-R1 x Shared-R2 x R3 3D Additive Interior-Position Shift Matrix & R1xR3 Nonlinear Interaction Audit",
        "data_provenance": {
            "source_files": ["data/ZL3b-n.txt", "data/transcriptions/IT2a-n.txt"],
            "n_interior_full": len(full_recs),
            "n_interior_unanimous": len(unan_recs),
        },
        "full_prose": res_full,
        "unanimous_zl_it": res_unan,
        "summary": {
            "r2_hierarchy_pct_R1_R3_2Dadd_3Dadd_Full": [
                res_full["nested_models"]["M1_R1_only"]["r2_pct"],
                res_full["nested_models"]["M2_R3_only"]["r2_pct"],
                res_full["nested_models"]["M4_Additive_R1_R3"]["r2_pct"],
                res_full["nested_models"]["M5_Additive_3D_R1_R3_R2"]["r2_pct"],
                res_full["nested_models"]["M6_Full_3D_plus_R1xR3"]["r2_pct"],
            ],
            "cv5_r2_pct_2Dadd_3Dadd_Full": [
                res_full["nested_models"]["M4_Additive_R1_R3"]["cv5_r2_pct"],
                cv_add,
                cv_full,
            ],
            "additive_share_of_full_r2_pct": res_full["additive_share_of_full_r2_pct"],
            "partial_F_inter_p_and_delta_cv5": [
                res_full["partial_F_R1xR3_given_3D_additive"]["p_val"],
                delta_cv_inter,
            ],
            "all18_matched_r2_concordance_pct_and_r": [
                res_full["all_18_r1_matched_r2_concordance"]["concordant_pairs_pct"],
                res_full["all_18_r1_matched_r2_concordance"]["pred_vs_emp_spearman_r"],
            ],
            "n_sig_r1xr3_locks_full_and_unan": [
                res_full["r1xr3_nonlinear_lock_scan"]["n_sig_fdr_005"],
                res_unan["r1xr3_nonlinear_lock_scan"]["n_sig_fdr_005"],
            ],
            "verdict": verdict,
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Exp1187 complete -> {OUT_JSON.name}")
    print("  Summary:", json.dumps(out["summary"], ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp1187()
