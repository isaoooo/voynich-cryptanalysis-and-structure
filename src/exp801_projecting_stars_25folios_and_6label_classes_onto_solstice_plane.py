#!/usr/bin/env python3
"""
Exp801 (Solid 2 — Track A): Projecting All 25 Stars Folios & All 6 Diagram
Label Classes onto the Calibrated Zodiac Solstice Plane (D1 V:a x D6 -edy)
==========================================================================
Exp797-Exp798 established that Zodiac @Lz's two dials (D1 V:a & D6 -edy)
jointly trace astronomical Solar Declination (peaking at 84.3-84.8 deg)
and that Quire 20 Stars locks BOTH dials at the folio level (ANOVA F=7.08).

Here we project:
  1. All 12 Zodiac folios (calibrating the 1D Solstice Axis S_sol = z(D1) - z(D6)),
  2. All 25 Stars folios (testing whether Quire 20 splits into 2 distinct
     Summer-like vs Winter-like recipe clusters via Ashman's D & 1D GMM BIC,
     or forms a single unimodal continuum!),
  3. All 6 Diagram Label Classes (@Lz, @Lf, @Lc, @Lt, @Ln, @Ls) and all 5
     Prose Sections onto the exact same (D1 V:a%, D6 -edy%) Solstice Plane!
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section
from exp798_stars_w4_signature_folios_vs_zodiac_solar_dial_and_q20_structure import va_and_edy_rates


def gmm_1d_2comp_bic(x: np.ndarray) -> dict:
    """Simple 1D EM Gaussian Mixture (K=1 vs K=2) BIC + Ashman's D bimodality check."""
    n = len(x)
    mu0, s0 = float(x.mean()), max(float(x.std(ddof=0)), 1e-6)
    ll1 = float(np.sum(-0.5 * np.log(2 * np.pi * s0 * s0) - 0.5 * ((x - mu0) / s0) ** 2))
    bic1 = -2.0 * ll1 + 2 * np.log(n)

    # K=2 EM initialized at 25th and 75th percentiles
    m1, m2 = float(np.percentile(x, 25)), float(np.percentile(x, 75))
    sd1 = sd2 = max(s0 * 0.6, 0.1)
    pi1 = 0.5
    for _ in range(100):
        p1 = pi1 * np.exp(-0.5 * ((x - m1) / sd1) ** 2) / (np.sqrt(2 * np.pi) * sd1)
        p2 = (1 - pi1) * np.exp(-0.5 * ((x - m2) / sd2) ** 2) / (np.sqrt(2 * np.pi) * sd2)
        tot = np.maximum(p1 + p2, 1e-12)
        g1 = p1 / tot
        g2 = 1.0 - g1
        n1, n2 = float(g1.sum()), float(g2.sum())
        if n1 < 2.0 or n2 < 2.0:
            break
        pi1 = n1 / n
        m1 = float(np.sum(g1 * x) / n1)
        m2 = float(np.sum(g2 * x) / n2)
        sd1 = max(float(np.sqrt(np.sum(g1 * (x - m1) ** 2) / n1)), 0.15)
        sd2 = max(float(np.sqrt(np.sum(g2 * (x - m2) ** 2) / n2)), 0.15)

    p1 = pi1 * np.exp(-0.5 * ((x - m1) / sd1) ** 2) / (np.sqrt(2 * np.pi) * sd1)
    p2 = (1 - pi1) * np.exp(-0.5 * ((x - m2) / sd2) ** 2) / (np.sqrt(2 * np.pi) * sd2)
    ll2 = float(np.sum(np.log(np.maximum(p1 + p2, 1e-12))))
    bic2 = -2.0 * ll2 + 5 * np.log(n)
    ashman_d = float(np.sqrt(2.0) * abs(m2 - m1) / np.sqrt(sd1 ** 2 + sd2 ** 2))
    return {
        "bic_k1": round(bic1, 2),
        "bic_k2": round(bic2, 2),
        "delta_bic_k1_minus_k2": round(bic1 - bic2, 2),
        "ashman_d": round(ashman_d, 3),
        "means": [round(min(m1, m2), 2), round(max(m1, m2), 2)],
        "bimodal_supported": bool((bic1 - bic2) >= 2.0 and ashman_d >= 2.0),
    }


def run_exp801() -> dict:
    print("=== Exp801 (Solid 2 — Track A): Projecting Stars 25 Folios & 6 Label Classes onto Solstice Plane ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    zod_fols = ["f70v2", "f70v1", "f71r", "f71v", "f72r1", "f72r2", "f72r3", "f72v3", "f72v2", "f72v1", "f73r", "f73v"]
    lz_f = defaultdict(list)
    lbl_cls = defaultdict(list)
    prose_sec = defaultdict(list)
    stars_fol = defaultdict(list)
    stars_order = []

    for r in lines:
        if not r.tokens:
            continue
        ws = [t.word for t in r.tokens]
        sec = map_section(r.section, r.language)
        if r.locus_class == "L":
            lc = re.sub(r'^[@+*=~&]+', '', r.locus_type)
            lbl_cls[lc].extend(ws)
            if r.locus_type.endswith("Lz"):
                lz_f[r.folio].extend(ws)
        elif r.locus_class == "P" and sec in ("Herbal_A", "Herbal_B", "Balneo", "Pharma", "Stars"):
            prose_sec[sec].extend(ws)
            if sec == "Stars":
                if r.folio not in stars_fol:
                    stars_order.append(r.folio)
                stars_fol[r.folio].extend(ws)

    # 1. Calibrate Zodiac Solstice Axis (z(D1) - z(D6))
    z_d1, z_d6 = [], []
    for f in zod_fols:
        d1, d6 = va_and_edy_rates(lz_f[f])
        z_d1.append(d1); z_d6.append(d6)
    z_d1, z_d6 = np.array(z_d1), np.array(z_d6)
    m1, s1 = float(z_d1.mean()), float(z_d1.std(ddof=0))
    m6, s6 = float(z_d6.mean()), float(z_d6.std(ddof=0))

    def s_sol(d1_val: float, d6_val: float) -> float:
        return round(float(((d1_val - m1) / s1) - ((d6_val - m6) / s6)), 3)

    ecls = np.array([((idx - 1) % 12) * 30.0 + 15.0 for idx in range(12)])
    decl = 23.44 * np.sin(np.deg2rad(ecls))
    z_ssol = np.array([s_sol(a, b) for a, b in zip(z_d1, z_d6)])
    r_z_cal, p_z_cal = spearmanr(z_ssol, decl)
    print(f"  1. Zodiac Calibrated 1D Solstice Axis (z(D1)-z(D6)) vs Solar Decl: r={r_z_cal:+.4f} (p={p_z_cal:.2e})")
    print(f"     Zodiac Summer (Gemini/Cancer): S_sol={z_ssol[3]:+.2f}/{z_ssol[4]:+.2f} | Winter (Cap/Aqu): S_sol={z_ssol[10]:+.2f}/{z_ssol[11]:+.2f}")

    # 2. Project all 25 Stars folios onto Solstice Axis & test bimodality
    stars_proj = []
    for f in stars_order:
        if len(stars_fol[f]) < 40:
            continue
        d1, d6 = va_and_edy_rates(stars_fol[f])
        stars_proj.append({"folio": f, "D1_va": round(d1, 1), "D6_edy": round(d6, 1), "S_sol": s_sol(d1, d6)})
    st_arr = np.array([x["S_sol"] for x in stars_proj])
    bimod = gmm_1d_2comp_bic(st_arr)
    print(f"  2. Stars 25 Folios on Solstice Axis: range=[{st_arr.min():+.2f}, {st_arr.max():+.2f}], mean={st_arr.mean():+.2f}, std={st_arr.std():.2f}")
    print(f"     Bimodality Test (K=2 vs K=1): Ashman D={bimod['ashman_d']:.3f}, dBIC(K1-K2)={bimod['delta_bic_k1_minus_k2']:+.2f} -> {'BIMODAL' if bimod['bimodal_supported'] else 'UNIMODAL_CONTINUUM'}")

    # 3. Project all 6 Diagram Label Classes & 5 Prose Sections onto Solstice Plane
    lbl_proj = {}
    print("  3. Diagram Label Classes on Solstice Plane (Summer=+ / Winter=-):")
    for lc in ("Lz", "Lf", "Lc", "Lt", "Ln", "Ls"):
        d1, d6 = va_and_edy_rates(lbl_cls[lc])
        ss = s_sol(d1, d6)
        lbl_proj[lc] = {"D1_va": round(d1, 1), "D6_edy": round(d6, 1), "S_sol": ss}
        print(f"     @{lc:2s}: D1(V:a)={d1:5.1f}% | D6(-edy)={d6:5.1f}% | S_sol={ss:+.2f}")

    sec_proj = {}
    print("  4. 5 Prose Sections on Solstice Plane:")
    for sec in ("Herbal_A", "Herbal_B", "Balneo", "Pharma", "Stars"):
        d1, d6 = va_and_edy_rates(prose_sec[sec])
        ss = s_sol(d1, d6)
        sec_proj[sec] = {"D1_va": round(d1, 1), "D6_edy": round(d6, 1), "S_sol": ss}
        print(f"     {sec:8s}: D1(V:a)={d1:5.1f}% | D6(-edy)={d6:5.1f}% | S_sol={ss:+.2f}")

    res = {
        "experiment": "Exp801_Projecting_Stars_25Folios_and_6Label_Classes_onto_Solstice_Plane",
        "zodiac_calibration": {"spearman_r": round(float(r_z_cal), 4), "p": float(p_z_cal)},
        "stars_25_folios": {
            "n": len(stars_proj),
            "min_s_sol": round(float(st_arr.min()), 2),
            "max_s_sol": round(float(st_arr.max()), 2),
            "mean_s_sol": round(float(st_arr.mean()), 2),
            "bimodality": bimod,
            "folios": stars_proj,
        },
        "diagram_labels_projection": lbl_proj,
        "prose_sections_projection": sec_proj,
    }
    out_p = ROOT / "results/exp801_projecting_stars_25folios_and_6label_classes_onto_solstice_plane.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp801()
