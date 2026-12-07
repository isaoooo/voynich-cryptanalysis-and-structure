#!/usr/bin/env python3
"""
Exp797 (Solid 1 — Track A): Exact Medieval Astronomical, Calendrical &
Galenic Temperament Models vs Zodiac @Lz's Two BH-FDR Surviving Dials
======================================================================
Exp763-Exp764 established that ONLY 2/24 dial x domain cells survive BH-FDR,
both in Zodiac @Lz: D1 (V:a/(V:a+V:e), zero-edy too) and D6 (-edy/(-edy+-ey)).
Exp754 noted the harmonic peak sat near Gemini (m~3.3) rather than exact
Cancer Solstice.

Here we pit 9 concrete, historically attested medieval astronomical,
calendrical, and Galenic medical models directly against BOTH D1 and D6:
  M1: True Solar Declination (peaks at Summer Solstice, ecl=90 deg)
  M2: Daylight Duration at 45 deg N (Northern Italy: Padua/Venice/Milan)
  M3: Daylight Duration at 50 deg N (Central Europe: Prague/Germany)
  M4: Julian Calendar Month Days (31,30,31,30,31,31,30,31,30,31,28,31)
  M5: Equinox Cosine cos(ecl) (orthogonal 90-deg negative control)
  M6: Medieval Galenic Seasonal Heat (Spring+Summer=+1, Autumn+Winter=-1;
      continuous peak at ecl=45..60 deg, Gemini/Taurus!)
  M7: Medieval Galenic Seasonal Moisture (Winter+Spring=+1, Summer+Autumn=-1)
  M8: Ambient Air Temperature (Solstice + 30 deg lag, peaks in Leo/July)
  M9: Free Circular Harmonic (estimates exact empirical peak angle phi* in deg)

Evaluates Spearman r, LOO R^2, AICc, and BH-FDR across all 16 model x dial tests!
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
from exp796_demutated_r2_herbalA_folio_signature_vs_16d_visuals import bh_fdr


def daylight_hours(decl_deg: float, lat_deg: float) -> float:
    lat = np.deg2rad(lat_deg)
    dec = np.deg2rad(decl_deg)
    cos_h = np.clip(-np.tan(lat) * np.tan(dec), -1.0, 1.0)
    return float((24.0 / np.pi) * np.arccos(cos_h))


def loo_r2_and_aicc(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    n = len(y)
    # Full OLS R^2 & AICc (k=2: intercept + slope)
    X = np.column_stack([np.ones(n), x])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta
    rss = float(np.sum(resid ** 2))
    tss = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - rss / max(tss, 1e-12)
    k = 3  # intercept, slope, sigma^2
    aicc = n * np.log(max(rss / n, 1e-12)) + 2 * k + (2 * k * (k + 1)) / max(n - k - 1, 1)

    # Strict LOO R^2
    preds = []
    for i in range(n):
        mask = np.arange(n) != i
        bm = np.linalg.lstsq(X[mask], y[mask], rcond=None)[0]
        preds.append(float(X[i] @ bm))
    loo_rss = float(np.sum((y - np.array(preds)) ** 2))
    loo_r2 = 1.0 - loo_rss / max(tss, 1e-12)
    return round(r2, 4), round(loo_r2, 4), round(float(aicc), 2)


def run_exp797() -> dict:
    print("=== Exp797 (Solid 1 — Track A): Medieval Astronomical & Galenic Models vs Zodiac @Lz ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    zod_info = [
        ("f70v2", "Pisces", 0, 28),      # Feb/Mar (Pisces: ecl 345 deg)
        ("f70v1", "Aries", 1, 31),       # Mar (Aries: ecl 15 deg)
        ("f71r", "Taurus", 2, 30),       # Apr (Taurus: ecl 45 deg)
        ("f71v", "Gemini", 3, 31),       # May (Gemini: ecl 75 deg)
        ("f72r1", "Cancer", 4, 30),      # Jun (Cancer: ecl 105 deg)
        ("f72r2", "Leo", 5, 31),         # Jul (Leo: ecl 135 deg)
        ("f72r3", "Virgo", 6, 31),       # Aug (Virgo: ecl 165 deg)
        ("f72v3", "Libra", 7, 30),       # Sep (Libra: ecl 195 deg)
        ("f72v2", "Scorpio", 8, 31),     # Oct (Scorpio: ecl 225 deg)
        ("f72v1", "Sagittarius", 9, 30), # Nov (Sagittarius: ecl 255 deg)
        ("f73r", "Capricorn", 10, 31),   # Dec (Capricorn: ecl 285 deg)
        ("f73v", "Aquarius", 11, 31),    # Jan (Aquarius: ecl 315 deg)
    ]

    lz_by_fol = defaultdict(list)
    for r in lines:
        if r.locus_type.endswith("Lz"):
            lz_by_fol[r.folio].extend(t.word for t in r.tokens)

    ecls, decls, day45, day50, jdays = [], [], [], [], []
    gal_heat, gal_moist, amb_temp, eq_cos = [], [], [], []
    d1_va, d6_edy = [], []

    for fol, sign, idx, jul_d in zod_info:
        ecl = ((idx - 1) % 12) * 30.0 + 15.0  # Aries=15, Taurus=45, Gemini=75, Cancer=105...
        dec = float(23.44 * np.sin(np.deg2rad(ecl)))
        ecls.append(ecl)
        decls.append(dec)
        day45.append(daylight_hours(dec, 45.0))
        day50.append(daylight_hours(dec, 50.0))
        jdays.append(float(jul_d))
        eq_cos.append(float(np.cos(np.deg2rad(ecl))))
        # Galenic seasonal temperament:
        # Spring (Aries/Taurus/Gemini: 0..90) = Hot & Wet
        # Summer (Cancer/Leo/Virgo: 90..180) = Hot & Dry
        # Autumn (Libra/Scorpio/Sag: 180..270) = Cold & Dry
        # Winter (Cap/Aqu/Pisces: 270..360) = Cold & Wet
        gal_heat.append(1.0 if 0.0 <= ecl < 180.0 else -1.0)
        gal_moist.append(1.0 if (ecl < 90.0 or ecl >= 270.0) else -1.0)
        # Ambient air temperature lags Solstice (90 deg) by +30 deg -> peaks at 120 deg (Cancer/Leo)
        amb_temp.append(float(np.sin(np.deg2rad(ecl - 30.0))))

        ws = lz_by_fol[fol]
        na = sum(1 for w in ws if ("al" in w or "ar" in w or "aiin" in w or "ain" in w) and not ("ey" in w or "ee" in w or "edy" in w))
        ne = sum(1 for w in ws if ("ey" in w or "ee" in w or "edy" in w) and not ("al" in w or "ar" in w or "aiin" in w or "ain" in w))
        n_edy = sum(1 for w in ws if "edy" in w)
        n_ey = sum(1 for w in ws if ("ey" in w or "ee" in w) and "edy" not in w)
        d1_va.append(100.0 * na / max(na + ne, 1))
        d6_edy.append(100.0 * n_edy / max(n_edy + n_ey, 1))

    ecls = np.array(ecls)
    d1_va = np.array(d1_va)
    d6_edy = np.array(d6_edy)

    # Estimate exact circular phase peak phi* (degrees ecliptic longitude) for D1 and D6
    def fit_phase(y: np.ndarray) -> dict:
        X = np.column_stack([np.ones(12), np.sin(np.deg2rad(ecls)), np.cos(np.deg2rad(ecls))])
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        # y = b0 + A * sin(ecl + delta) -> peak at ecl* = 90 - atan2(b2, b1)
        phi_peak = (90.0 - float(np.rad2deg(np.arctan2(b[2], b[1])))) % 360.0
        phi_trough = (phi_peak + 180.0) % 360.0
        amp = float(np.hypot(b[1], b[2]))
        rss = float(np.sum((y - X @ b) ** 2))
        tss = float(np.sum((y - y.mean()) ** 2))
        return {
            "peak_ecl_deg": round(phi_peak, 1),
            "trough_ecl_deg": round(phi_trough, 1),
            "offset_from_solstice_90deg": round(((phi_peak - 90.0 + 180.0) % 360.0) - 180.0, 1),
            "harmonic_r2": round(1.0 - rss / max(tss, 1e-12), 4),
            "amplitude_pp": round(amp, 2),
        }

    ph_d1 = fit_phase(d1_va)
    ph_d6 = fit_phase(-d6_edy)  # invert D6 so peak = Summer (low -edy)
    print(f"  Exact Circular Peak: D1 (V:a) peak={ph_d1['peak_ecl_deg']} deg (offset from 90 deg Solstice={ph_d1['offset_from_solstice_90deg']:+.1f} deg, R^2={ph_d1['harmonic_r2']})")
    print(f"                       D6 (-edy inv) peak={ph_d6['peak_ecl_deg']} deg (offset from 90 deg Solstice={ph_d6['offset_from_solstice_90deg']:+.1f} deg, R^2={ph_d6['harmonic_r2']})")

    models = {
        "M1_Solar_Declination": np.array(decls),
        "M2_Daylight_45N_NItaly": np.array(day45),
        "M3_Daylight_50N_CEurope": np.array(day50),
        "M4_Julian_Month_Days": np.array(jdays),
        "M5_Equinox_Cos_Ctrl": np.array(eq_cos),
        "M6_Galenic_Heat_Binary": np.array(gal_heat),
        "M7_Galenic_Moisture": np.array(gal_moist),
        "M8_Ambient_Temp_Lag30": np.array(amb_temp),
    }

    rows = []
    for dname, yv in [("D1_Va_vs_Ve", d1_va), ("D6_Edy_vs_Ey", d6_edy)]:
        for mname, xv in models.items():
            sr, sp = spearmanr(xv, yv)
            r2, loo_r2, aicc = loo_r2_and_aicc(xv, yv)
            rows.append({
                "dial": dname,
                "model": mname,
                "spearman_r": round(float(sr), 4),
                "p": float(sp),
                "ols_r2": r2,
                "loo_r2": loo_r2,
                "aicc": aicc,
            })

    qs = bh_fdr([r["p"] for r in rows])
    for r, qv in zip(rows, qs):
        r["q_fdr"] = round(qv, 4)
        r["sig_fdr_005"] = bool(qv < 0.05)

    for dname in ("D1_Va_vs_Ve", "D6_Edy_vs_Ey"):
        print(f"  --- {dname} (ranked by LOO R^2) ---")
        sub = sorted([r for r in rows if r["dial"] == dname], key=lambda x: x["loo_r2"], reverse=True)
        for r in sub:
            mark = "*" if r["sig_fdr_005"] else " "
            print(f"   {mark} {r['model']:24s}: r={r['spearman_r']:+.4f} (p={r['p']:.4f}, q={r['q_fdr']:.4f}) | LOO_R2={r['loo_r2']:+.4f} | AICc={r['aicc']:6.2f}")

    # Test 2-param Galenic Heat + Moisture vs 1-param Solar Declination on D1
    Xg = np.column_stack([np.ones(12), np.array(gal_heat), np.array(gal_moist)])
    bg = np.linalg.lstsq(Xg, d1_va, rcond=None)[0]
    rss_g = float(np.sum((d1_va - Xg @ bg) ** 2))
    r2_g = 1.0 - rss_g / float(np.sum((d1_va - d1_va.mean()) ** 2))
    print(f"  Galenic 2D (Heat+Moisture) OLS R^2 on D1 = {r2_g:.4f} (vs 1-param Solar Decl OLS R^2 = {next(r['ols_r2'] for r in rows if r['dial']=='D1_Va_vs_Ve' and r['model']=='M1_Solar_Declination'):.4f})")

    res = {
        "experiment": "Exp797_Zodiac_12Month_Exact_Medieval_Astronomical_and_Galenic_Models",
        "circular_phase": {"D1_Va_vs_Ve": ph_d1, "D6_Edy_inv": ph_d6},
        "model_x_dial_results": rows,
        "galenic_2d_d1_ols_r2": round(r2_g, 4),
    }
    out_p = ROOT / "results/exp797_zodiac_12month_exact_medieval_astronomical_and_galenic_models.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp797()
