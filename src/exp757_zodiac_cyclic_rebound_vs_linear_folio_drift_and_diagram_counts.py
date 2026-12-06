#!/usr/bin/env python3
"""
Exp757 (Core Bet): Zodiac 12-Month Cyclic Rebound vs Monotonic Linear Folio
Drift (f70v2 -> f73v), 45N Daylight Hours & Diagram Element Counts
===========================================================================
Directly confronts the strongest confound for Exp754's Solar Declination
signal (r=+0.800, p=0.0018): Could a simple monotonic linear scribal drift
across the 12 Zodiac folios (m = 0..11) explain V:a, OR does the cyclic
winter-to-spring rebound (Sagittarius/Capricorn -> Aquarius/Pisces/Aries)
refute linear folio drift?
Compares 5 models via R^2, AICc (small-sample AIC), and partial correlation
controlling for linear folio order m:
  M0: Linear Folio Drift (m = 0..11)
  M1: Solar Declination (0-param)
  M2: Daylight Hours at 45N (Northern Italy / Central Europe, 0-param)
  M3: Full 1st-Order Cyclic Harmonic (cos + sin)
  M4: Physical Diagram Counts (nymph count & ring word count)
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp739_unified_2x2_elemental_humoral_axis_test_across_4_sections import axis_scores


def ols_r2_aicc(y: np.ndarray, X_cols: list[np.ndarray]) -> tuple[float, float, np.ndarray]:
    n = len(y)
    X = np.column_stack([np.ones(n)] + X_cols)
    k = X.shape[1] + 1  # parameters including residual variance
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ beta
    rss = float(np.sum((y - pred) ** 2))
    tss = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - rss / max(tss, 1e-12)
    aic = n * np.log(max(rss / n, 1e-12)) + 2 * k
    aicc = aic + (2 * k * (k + 1)) / max(n - k - 1, 1)
    return float(r2), float(aicc), pred


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[float, float]:
    """Partial Spearman r(x, y | z) via rank residualization."""
    from scipy.stats import rankdata

    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    X = np.column_stack([np.ones(len(z)), rz])
    ex = rx - X @ np.linalg.lstsq(X, rx, rcond=None)[0]
    ey = ry - X @ np.linalg.lstsq(X, ry, rcond=None)[0]
    r, p = spearmanr(ex, ey)
    return float(r), float(p)


def run_exp757() -> dict:
    print("=== Exp757 (Core Bet): Zodiac Cyclic Rebound vs Linear Folio Drift & 45N Daylight ===")
    meta_lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    zod_info = [
        ("f70v2", "Pisces", 0),
        ("f70v1", "Aries", 1),
        ("f71r", "Taurus", 2),
        ("f71v", "Gemini", 3),
        ("f72r1", "Cancer", 4),
        ("f72r2", "Leo", 5),
        ("f72r3", "Virgo", 6),
        ("f72v3", "Libra", 7),
        ("f72v2", "Scorpio", 8),
        ("f72v1", "Sagittarius", 9),
        ("f73r", "Capricorn", 10),
        ("f73v", "Aquarius", 11),
    ]
    lz_words, rc_words = defaultdict(list), defaultdict(list)
    lz_nymphs = defaultdict(int)
    for r in meta_lines:
        if r.locus_type.endswith("Lz"):
            lz_words[r.folio].extend(t.word for t in r.tokens)
            lz_nymphs[r.folio] += 1
        elif r.locus_type.endswith("Cc"):
            rc_words[r.folio].extend(t.word for t in r.tokens)

    m_arr, va_arr, decl_arr, day45_arr, nym_arr, rcw_arr = [], [], [], [], [], []
    lat = np.deg2rad(45.0)
    for fol, sign, idx in zod_info:
        ecl = ((idx - 1) % 12) * 30.0 + 15.0
        d_rad = np.deg2rad(23.44 * np.sin(np.deg2rad(ecl)))
        cos_h0 = np.clip(-np.tan(lat) * np.tan(d_rad), -1.0, 1.0)
        day_hrs = float((2.0 / 15.0) * np.rad2deg(np.arccos(cos_h0)))
        m_arr.append(float(idx))
        va_arr.append(axis_scores(lz_words[fol])[0])
        decl_arr.append(float(np.rad2deg(d_rad)))
        day45_arr.append(day_hrs)
        nym_arr.append(float(lz_nymphs[fol]))
        rcw_arr.append(float(len(rc_words[fol])))

    m_arr = np.array(m_arr)
    va_arr = np.array(va_arr)
    decl_arr = np.array(decl_arr)
    day45_arr = np.array(day45_arr)
    nym_arr = np.array(nym_arr)
    rcw_arr = np.array(rcw_arr)

    models = {}
    for name, cols in [
        ("M0_Linear_Folio_Drift", [m_arr]),
        ("M1_Solar_Declination_0param", [decl_arr]),
        ("M2_Daylight_45N_0param", [day45_arr]),
        ("M3_Full_Cyclic_Harmonic", [np.cos(2 * np.pi * m_arr / 12.0), np.sin(2 * np.pi * m_arr / 12.0)]),
        ("M4_Diagram_Nymph_Count", [nym_arr]),
        ("M5_Diagram_Ring_Words", [rcw_arr]),
    ]:
        r2, aicc, _ = ols_r2_aicc(va_arr, cols)
        r_sp, p_sp = spearmanr(va_arr, cols[0]) if len(cols) == 1 else (0.0, 1.0)
        models[name] = {
            "r2": round(r2, 4),
            "aicc": round(aicc, 2),
            "spearman_r": round(float(r_sp), 4) if len(cols) == 1 else None,
            "spearman_p": float(p_sp) if len(cols) == 1 else None,
        }
        print(f"  {name:30s}: R^2={r2:.3f} | AICc={aicc:6.2f}" + (f" | r={r_sp:+.3f} (p={p_sp:.4f})" if len(cols) == 1 else ""))

    # Crucial Partial Correlation: Solar Declination controlling for Linear Folio Drift m!
    pr_decl_given_m, pp_decl_given_m = partial_spearman(va_arr, decl_arr, m_arr)
    pr_m_given_decl, pp_m_given_decl = partial_spearman(va_arr, m_arr, decl_arr)
    # Exact Delta-AICc: Solar Declination vs Linear Drift
    daicc_sol_vs_lin = models["M0_Linear_Folio_Drift"]["aicc"] - models["M1_Solar_Declination_0param"]["aicc"]

    # Check winter-to-spring cyclic rebound explicitly:
    # Autumn/Winter trough (Virgo..Capricorn, m=6..10) vs Late-Winter/Spring (Aquarius..Gemini, m=11,0..3)
    trough_mean = float(np.mean(va_arr[6:11]))
    aq_val = float(va_arr[11])
    spring_mean = float(np.mean(va_arr[0:4]))

    print(f"  Partial r(V:a, SolarDecl | LinearFolioOrder): r={pr_decl_given_m:+.4f} (p={pp_decl_given_m:.4f})")
    print(f"  Partial r(V:a, LinearOrder | SolarDecl)     : r={pr_m_given_decl:+.4f} (p={pp_m_given_decl:.4f})")
    print(f"  Delta-AICc (Linear - SolarDecl): {daicc_sol_vs_lin:+.2f} (positive = SolarDecl wins!)")
    print(f"  Cyclic Rebound: Trough(Vir-Cap)={trough_mean:.1f}% -> Aquarius(f73v)={aq_val:.1f}% -> Spring(Pis-Gem)={spring_mean:.1f}%")

    out = {
        "experiment": "Exp757_Zodiac_Cyclic_Rebound_vs_Linear_Folio_Drift_and_Diagram_Counts",
        "models": models,
        "partial_controls": {
            "solar_decl_given_linear_r": round(pr_decl_given_m, 4),
            "solar_decl_given_linear_p": float(pp_decl_given_m),
            "linear_given_solar_decl_r": round(pr_m_given_decl, 4),
            "linear_given_solar_decl_p": float(pp_m_given_decl),
            "delta_aicc_linear_minus_solardecl": round(daicc_sol_vs_lin, 2),
        },
        "cyclic_rebound": {
            "trough_virgo_capricorn_mean": round(trough_mean, 2),
            "aquarius_f73v_va": round(aq_val, 2),
            "spring_pisces_gemini_mean": round(spring_mean, 2),
        },
        "summary": {
            "linear_r2": models["M0_Linear_Folio_Drift"]["r2"],
            "solar_decl_r2": models["M1_Solar_Declination_0param"]["r2"],
            "daylight_45n_r2": models["M2_Daylight_45N_0param"]["r2"],
            "delta_aicc": round(daicc_sol_vs_lin, 2),
            "partial_decl_given_lin_r": round(pr_decl_given_m, 4),
            "partial_decl_given_lin_p": float(pp_decl_given_m),
            "partial_lin_given_decl_p": float(pp_m_given_decl),
        },
        "historical_plaintext_words_claimed": 0,
    }
    (ROOT / "results/exp757_zodiac_cyclic_rebound_vs_linear_folio_drift_and_diagram_counts.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp757()
