#!/usr/bin/env python3
"""
Exp965 ([Hole L2-1]): Final Confound Check on Pharma @Lf (Plant-Part) ->
W_last — Joint Multivariate Logistic Regression (Length + LogFreq + Vowel +
Ending) & Stem-Level Non-Pseudoreplicated Mann-Whitney U
===========================================================================
Exp962 showed that Pharma @Lf -> W_last was the ONLY dissociation surviving
(Stem Vowel x Surface Ending) CMH control (CMH OR=2.49, p=0.0405).

Here we apply two even stricter controls:
  1. Multivariate Logistic Regression predicting `is_wlast` from
     `is_Lf + stem_len + log_freq + has_e + ends_y + ends_rl + ends_nm`
     (Wald z & p-value via exact Hessian).
  2. Stem-Level Mann-Whitney U (each distinct stem weighted equally, n=57
     Lf_only vs n=7 Lc_only, eliminating token-level pseudoreplication).

Honest verdict reported whether it survives or collapses to NULL.
Zero historical plaintext words are claimed.
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import mannwhitneyu, norm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)


def fit_logistic_wald(X: np.ndarray, y: np.ndarray) -> dict:
    n, k = X.shape
    Xd = np.column_stack([np.ones(n), X])

    def neg_ll(beta: np.ndarray) -> float:
        z = np.clip(Xd @ beta, -30, 30)
        return float(np.sum(np.log1p(np.exp(z)) - y * z) + 1e-4 * np.sum(beta[1:] ** 2))

    def grad(beta: np.ndarray) -> np.ndarray:
        z = np.clip(Xd @ beta, -30, 30)
        p = 1.0 / (1.0 + np.exp(-z))
        g = Xd.T @ (p - y)
        g[1:] += 2e-4 * beta[1:]
        return g

    res = minimize(neg_ll, np.zeros(k + 1), jac=grad, method="BFGS")
    beta = res.x
    z = np.clip(Xd @ beta, -30, 30)
    p = 1.0 / (1.0 + np.exp(-z))
    W = p * (1.0 - p)
    H = (Xd.T * W) @ Xd + np.diag([0.0] + [2e-4] * k)
    cov = np.linalg.inv(H)
    se = np.sqrt(np.diag(cov))
    # Index 1 is is_Lf
    b_lf = float(beta[1])
    se_lf = float(se[1])
    wald_z = b_lf / max(se_lf, 1e-9)
    wald_p = float(2.0 * norm.sf(abs(wald_z)))
    return {
        "beta_is_Lf": round(b_lf, 4),
        "se_is_Lf": round(se_lf, 4),
        "adjusted_or": round(float(math.exp(b_lf)), 3),
        "wald_z": round(wald_z, 3),
        "wald_p": round(wald_p, 5),
        "converged": bool(res.success),
    }


def run_exp965() -> dict:
    print("=== Exp965 ([Hole L2-1]): Final Joint Confound Check on Pharma @Lf -> W_last ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def strip_core(w: str) -> str:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        return rem if rem else w

    prose_cnt = Counter(strip_core(w) for w in all_p_ws)
    top50 = {s for s, _ in prose_cnt.most_common(50)}

    lf_set, lc_set = set(), set()
    for r in lines:
        if r.section == "P" and r.locus_class == "L" and r.tokens:
            for t in r.tokens:
                if not re.match(r"^[a-z]+$", t.word):
                    continue
                st = strip_core(t.word)
                if st in top50:
                    continue
                if (r.locus_type or "").endswith("Lf"):
                    lf_set.add(st)
                elif (r.locus_type or "").endswith("Lc"):
                    lc_set.add(st)

    lf_only = lf_set - lc_set
    lc_only = lc_set - lf_set

    rows_X = []
    rows_y = []
    stem_wl = defaultdict(lambda: [0, 0])  # [wlast, total]
    for r in lines:
        if r.locus_class != "P" or not r.tokens:
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        nw = len(ws)
        for wi, w in enumerate(ws):
            st = strip_core(w)
            if st not in lf_only and st not in lc_only:
                continue
            is_lf = 1.0 if st in lf_only else 0.0
            is_wl = 1.0 if wi == nw - 1 else 0.0
            stem_wl[st][0] += int(is_wl)
            stem_wl[st][1] += 1
            rows_X.append([
                is_lf,
                float(len(st)),
                math.log1p(prose_cnt[st]),
                1.0 if "e" in st else 0.0,
                1.0 if w.endswith("y") else 0.0,
                1.0 if w[-1] in ("r", "l") else 0.0,
                1.0 if w[-1] in ("n", "m") else 0.0,
            ])
            rows_y.append(is_wl)

    X = np.array(rows_X, dtype=float)
    y = np.array(rows_y, dtype=float)
    lr = fit_logistic_wald(X, y)

    # Stem-level Mann-Whitney U (eliminating token pseudoreplication)
    lf_rates = [stem_wl[s][0] / stem_wl[s][1] * 100.0 for s in lf_only if stem_wl[s][1] >= 1]
    lc_rates = [stem_wl[s][0] / stem_wl[s][1] * 100.0 for s in lc_only if stem_wl[s][1] >= 1]
    _, p_stem_mw = mannwhitneyu(lf_rates, lc_rates, alternative="two-sided")

    lf_len = float(np.mean([len(s) for s in lf_only if stem_wl[s][1] >= 1]))
    lc_len = float(np.mean([len(s) for s in lc_only if stem_wl[s][1] >= 1]))
    lf_med_f = float(np.median([prose_cnt[s] for s in lf_only if stem_wl[s][1] >= 1]))
    lc_med_f = float(np.median([prose_cnt[s] for s in lc_only if stem_wl[s][1] >= 1]))

    print(f"  [Multivariate Logistic] Adjusted OR={lr['adjusted_or']:.3f} (beta={lr['beta_is_Lf']:+.4f}, z={lr['wald_z']:+.3f}, p={lr['wald_p']:.5f})")
    print(f"  [Stem-Level MW U]       Lf (n={len(lf_rates)}) mean W_last={np.mean(lf_rates):.2f}% (med={np.median(lf_rates):.2f}%) vs Lc (n={len(lc_rates)}) mean={np.mean(lc_rates):.2f}% (med={np.median(lc_rates):.2f}%), MW p={p_stem_mw:.5f}")
    print(f"  [Covariates]            Mean len: Lf={lf_len:.2f} vs Lc={lc_len:.2f} | Med freq: Lf={lf_med_f:.1f} vs Lc={lc_med_f:.1f}")

    out = {
        "experiment": "Exp965_Pharma_Lf_Wlast_Joint_Multivariate_and_StemLevel_Confound_Check",
        "n_tokens": len(rows_y),
        "multivariate_logistic_regression": lr,
        "stem_level_test": {
            "n_lf_stems": len(lf_rates),
            "n_lc_stems": len(lc_rates),
            "lf_mean_wlast_pct": round(float(np.mean(lf_rates)), 2),
            "lf_median_wlast_pct": round(float(np.median(lf_rates)), 2),
            "lc_mean_wlast_pct": round(float(np.mean(lc_rates)), 2),
            "lc_median_wlast_pct": round(float(np.median(lc_rates)), 2),
            "mannwhitney_p": round(float(p_stem_mw), 5),
        },
        "covariate_balance": {
            "lf_mean_stem_len": round(lf_len, 2),
            "lc_mean_stem_len": round(lc_len, 2),
            "lf_median_prose_freq": round(lf_med_f, 1),
            "lc_median_prose_freq": round(lc_med_f, 1),
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp965_pharma_lf_wlast_joint_multivariate_and_stemlevel_confound_check.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp965()
