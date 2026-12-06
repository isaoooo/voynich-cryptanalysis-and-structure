#!/usr/bin/env python3
"""
Exp754 (Core Bet): Zodiac 12-Month Leave-One-Month-Out (LOMO) Circular Phase
Prediction — Physical Solar Declination vs Medieval 4-Element Humoral Grid
============================================================================
Exp751 Wall U1 found a strong 12-month cyclic sinusoid on Zodiac @Lz V:a
(R^2=0.778, perm p=0.0040). Here we test strictly OUT-OF-SAMPLE:
  Part A: Leave-One-Month-Out (LOMO) harmonic prediction across all 12 months
          (fit cos/sin on 11 months -> predict held-out month's V:a).
  Part B: Head-to-Head Competing Physical/Medieval Models on the 12 Zodiac folios:
          M1. Physical Solar Declination / Daylight Hours (continuous sinusoid)
          M2. Medieval 4-Element Humoral 2D Grid (Fire=Hot+Dry, Earth=Cold+Dry,
              Air=Hot+Wet, Water=Cold+Wet — period-4 cycle across the 12 signs!)
          M3. Binary Pre/Post-Solstice Step (Pisces..Gemini vs Cancer..Aquarius)
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import f_oneway, mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp739_unified_2x2_elemental_humoral_axis_test_across_4_sections import axis_scores


def fit_lomo_harmonic(y: np.ndarray) -> tuple[float, float, float, float]:
    """Leave-One-Month-Out 1st-order cyclic harmonic prediction."""
    n = len(y)
    m = np.arange(n, dtype=float)
    X = np.column_stack([np.ones(n), np.cos(2.0 * np.pi * m / 12.0), np.sin(2.0 * np.pi * m / 12.0)])
    preds = np.zeros(n)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        beta, *_ = np.linalg.lstsq(X[mask], y[mask], rcond=None)
        preds[i] = float(X[i] @ beta)
    ss_res = float(np.sum((y - preds) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    lomo_r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    r_sp, p_sp = spearmanr(y, preds)
    # Exact permutation p for LOMO R^2
    rng = np.random.default_rng(7540)
    ge = 0
    for _ in range(2000):
        yp = rng.permutation(y)
        pp = np.zeros(n)
        for i in range(n):
            mask = np.ones(n, dtype=bool)
            mask[i] = False
            b, *_ = np.linalg.lstsq(X[mask], yp[mask], rcond=None)
            pp[i] = float(X[i] @ b)
        r2p = 1.0 - float(np.sum((yp - pp) ** 2)) / max(ss_tot, 1e-12)
        if r2p >= lomo_r2 - 1e-12:
            ge += 1
    return float(lomo_r2), float((ge + 1) / 2001.0), float(r_sp), float(p_sp)


def run_exp754() -> dict:
    print("=== Exp754 (Core Bet): Zodiac 12-Month LOMO Phase vs Solar Declination vs Medieval 4-Element Grid ===")
    meta_lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    # 12 chronological Zodiac folios with medieval element (Fire/Earth/Air/Water) and month index (0=Pisces..11=Aquarius)
    zod_info = [
        ("f70v2", "Pisces", "Water", "Cold", "Wet", 0),
        ("f70v1", "Aries", "Fire", "Hot", "Dry", 1),
        ("f71r", "Taurus", "Earth", "Cold", "Dry", 2),
        ("f71v", "Gemini", "Air", "Hot", "Wet", 3),
        ("f72r1", "Cancer", "Water", "Cold", "Wet", 4),
        ("f72r2", "Leo", "Fire", "Hot", "Dry", 5),
        ("f72r3", "Virgo", "Earth", "Cold", "Dry", 6),
        ("f72v3", "Libra", "Air", "Hot", "Wet", 7),
        ("f72v2", "Scorpio", "Water", "Cold", "Wet", 8),
        ("f72v1", "Sagittarius", "Fire", "Hot", "Dry", 9),
        ("f73r", "Capricorn", "Earth", "Cold", "Dry", 10),
        ("f73v", "Aquarius", "Air", "Hot", "Wet", 11),
    ]
    zod_words = defaultdict(list)
    for r in meta_lines:
        if r.locus_type.endswith("Lz"):
            zod_words[r.folio].extend(t.word for t in r.tokens)

    rows = []
    for fol, sign, elem, temp, moist, idx in zod_info:
        ws = zod_words[fol]
        va, vl, na, nl = axis_scores(ws)
        edy = sum(1 for w in ws if w.endswith("edy") or w.endswith("ey")) / max(len(ws), 1)
        # Approximate solar declination (degrees) for each zodiac sign center (Aries=0deg -> +5.7, Cancer=+22.5, Capricorn=-22.5)
        ecl_lon = ((idx - 1) % 12) * 30.0 + 15.0
        decl = float(23.44 * np.sin(np.deg2rad(ecl_lon)))
        rows.append({
            "folio": fol,
            "sign": sign,
            "element": elem,
            "temp": temp,
            "moist": moist,
            "m": idx,
            "va": round(va, 4),
            "vl": round(vl, 4),
            "edy": round(edy, 4),
            "solar_decl_deg": round(decl, 2),
        })

    va_arr = np.array([r["va"] for r in rows])
    vl_arr = np.array([r["vl"] for r in rows])
    decl_arr = np.array([r["solar_decl_deg"] for r in rows])

    # Part A: Strictly Out-of-Sample LOMO Harmonic Prediction
    lomo_r2_va, lomo_p_va, lomo_sp_va, _ = fit_lomo_harmonic(va_arr)
    lomo_r2_vl, lomo_p_vl, lomo_sp_vl, _ = fit_lomo_harmonic(vl_arr)
    print(f"  Part A (Strict LOMO Out-of-Sample Harmonic):")
    print(f"    Axis 1 (V:a): LOMO R^2={lomo_r2_va:+.3f} (perm p={lomo_p_va:.4f}) | LOMO Spearman r={lomo_sp_va:+.3f}")
    print(f"    Axis 2 (-l) : LOMO R^2={lomo_r2_vl:+.3f} (perm p={lomo_p_vl:.4f}) | LOMO Spearman r={lomo_sp_vl:+.3f}")

    # Part B — Model 1: Physical Solar Declination (exact astronomical phase, ZERO free phase params!)
    r_decl_va, p_decl_va = spearmanr(va_arr, decl_arr)
    r_decl_vl, p_decl_vl = spearmanr(vl_arr, decl_arr)
    # Also find the optimal empirical peak month of the V:a sinusoid
    m_arr = np.arange(12, dtype=float)
    X_har = np.column_stack([np.ones(12), np.cos(2.0 * np.pi * m_arr / 12.0), np.sin(2.0 * np.pi * m_arr / 12.0)])
    beta_va, *_ = np.linalg.lstsq(X_har, va_arr, rcond=None)
    peak_rad = float(np.arctan2(beta_va[2], beta_va[1]))
    peak_month = (peak_rad / (2.0 * np.pi) * 12.0) % 12.0
    peak_sign = zod_info[int(round(peak_month)) % 12][1]

    # Part B — Model 2: Medieval 4-Element Humoral Grid (Fire/Earth/Air/Water; Hot/Cold; Wet/Dry)
    elem_groups_va = [[r["va"] for r in rows if r["element"] == el] for el in ("Fire", "Earth", "Air", "Water")]
    elem_groups_vl = [[r["vl"] for r in rows if r["element"] == el] for el in ("Fire", "Earth", "Air", "Water")]
    f_el_va, p_el_va = f_oneway(*elem_groups_va)
    f_el_vl, p_el_vl = f_oneway(*elem_groups_vl)
    _, p_hot_va = mannwhitneyu([r["va"] for r in rows if r["temp"] == "Hot"], [r["va"] for r in rows if r["temp"] == "Cold"])
    _, p_wet_va = mannwhitneyu([r["va"] for r in rows if r["moist"] == "Wet"], [r["va"] for r in rows if r["moist"] == "Dry"])
    _, p_hot_vl = mannwhitneyu([r["vl"] for r in rows if r["temp"] == "Hot"], [r["vl"] for r in rows if r["temp"] == "Cold"])
    _, p_wet_vl = mannwhitneyu([r["vl"] for r in rows if r["moist"] == "Wet"], [r["vl"] for r in rows if r["moist"] == "Dry"])

    # Part B — Model 3: Binary Pre/Post-Solstice Step (Pisces..Gemini [0..3] vs Cancer..Aquarius [4..11])
    pre_va = [r["va"] for r in rows if r["m"] <= 3]
    post_va = [r["va"] for r in rows if r["m"] >= 4]
    _, p_step_va = mannwhitneyu(pre_va, post_va, alternative="greater")
    step_pred = np.array([np.mean(pre_va) if r["m"] <= 3 else np.mean(post_va) for r in rows])
    step_r2 = float(1.0 - np.sum((va_arr - step_pred) ** 2) / np.sum((va_arr - va_arr.mean()) ** 2))

    print(f"  Part B (Competing Physical/Medieval Models on V:a):")
    print(f"    M1 Solar Declination (0-param): r={r_decl_va:+.3f} (p={p_decl_va:.4f}) | Empirical sinusoid peak at m={peak_month:.2f} (~{peak_sign})")
    print(f"    M2 Medieval 4-Element ANOVA   : V:a F={f_el_va:.2f} (p={p_el_va:.3f}), Hot/Cold p={p_hot_va:.3f}, Wet/Dry p={p_wet_va:.3f} | -l F={f_el_vl:.2f} (p={p_el_vl:.3f})")
    print(f"    M3 Binary Solstice Step       : R^2={step_r2:.3f} (MW p={p_step_va:.4f}) | Pre={np.mean(pre_va):.3f} vs Post={np.mean(post_va):.3f}")

    out = {
        "experiment": "Exp754_Zodiac_12Month_LOMO_Phase_vs_Solar_Declination_and_4Elements",
        "months": rows,
        "partA_lomo_harmonic": {
            "va_lomo_r2": round(lomo_r2_va, 4),
            "va_lomo_perm_p": float(lomo_p_va),
            "va_lomo_spearman_r": round(lomo_sp_va, 4),
            "vl_lomo_r2": round(lomo_r2_vl, 4),
            "vl_lomo_perm_p": float(lomo_p_vl),
        },
        "partB_competing_models": {
            "M1_Solar_Declination": {
                "va_spearman_r": round(float(r_decl_va), 4),
                "va_p": float(p_decl_va),
                "vl_spearman_r": round(float(r_decl_vl), 4),
                "vl_p": float(p_decl_vl),
                "empirical_peak_month_idx": round(peak_month, 2),
                "empirical_peak_sign": peak_sign,
            },
            "M2_Medieval_4Elements": {
                "va_anova_F": round(float(f_el_va), 3),
                "va_anova_p": float(p_el_va),
                "va_hot_cold_p": float(p_hot_va),
                "va_wet_dry_p": float(p_wet_va),
                "vl_anova_F": round(float(f_el_vl), 3),
                "vl_anova_p": float(p_el_vl),
                "vl_hot_cold_p": float(p_hot_vl),
                "vl_wet_dry_p": float(p_wet_vl),
            },
            "M3_Binary_Solstice_Step": {
                "va_step_r2": round(step_r2, 4),
                "va_step_mw_p": float(p_step_va),
                "pre_mean": round(float(np.mean(pre_va)), 4),
                "post_mean": round(float(np.mean(post_va)), 4),
            },
        },
        "summary": {
            "va_lomo_r2": round(lomo_r2_va, 4),
            "va_lomo_perm_p": float(lomo_p_va),
            "solar_decl_r": round(float(r_decl_va), 4),
            "solar_decl_p": float(p_decl_va),
            "four_elem_va_p": float(p_el_va),
            "step_r2": round(step_r2, 4),
            "peak_sign": peak_sign,
        },
        "historical_plaintext_words_claimed": 0,
    }
    (ROOT / "results/exp754_zodiac_12month_lomo_phase_vs_solar_declination_and_4elements.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp754()
