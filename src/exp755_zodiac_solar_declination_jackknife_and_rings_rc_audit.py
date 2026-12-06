#!/usr/bin/env python3
"""
Exp755 (Solid 1): Zodiac 12-Month Solar Declination Jackknife Robustness
& Concentric Circular Rings (@RC) Phase Comparison
========================================================================
Exp754 found that Zodiac @Lz V:a tracks 0-parameter Solar Declination at
r=+0.800 (p=0.0018, LOMO R^2=+0.605). Here we:
  1. Run a 12-fold leave-one-month-out jackknife to verify the signal is not
     driven by any 1 outlier folio (min r, max p across all 12 omissions).
  2. Test Zodiac concentric circular rings (@RC) on the exact same 0-param
     Solar Declination for both Axis 1 (V:a) and Axis 2 (-l).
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


def run_exp755() -> dict:
    print("=== Exp755: Zodiac Solar Declination 12-Fold Jackknife & Concentric Rings (@RC) ===")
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
    for r in meta_lines:
        if r.locus_type.endswith("Lz"):
            lz_words[r.folio].extend(t.word for t in r.tokens)
        elif r.locus_type.endswith("Cc"):
            rc_words[r.folio].extend(t.word for t in r.tokens)

    decl, lz_va, rc_va, rc_vl = [], [], [], []
    for fol, sign, idx in zod_info:
        ecl = ((idx - 1) % 12) * 30.0 + 15.0
        decl.append(float(23.44 * np.sin(np.deg2rad(ecl))))
        lz_va.append(axis_scores(lz_words[fol])[0])
        v_a, v_l, _, _ = axis_scores(rc_words[fol])
        rc_va.append(v_a)
        rc_vl.append(v_l)

    decl = np.array(decl)
    lz_va = np.array(lz_va)
    rc_va = np.array(rc_va)
    rc_vl = np.array(rc_vl)

    # 12-fold jackknife on @Lz V:a vs Solar Declination
    jk = []
    for i in range(12):
        m = np.ones(12, dtype=bool)
        m[i] = False
        r_i, p_i = spearmanr(lz_va[m], decl[m])
        jk.append({"omitted": zod_info[i][1], "r": round(float(r_i), 4), "p": float(p_i)})

    min_r = min(x["r"] for x in jk)
    max_r = max(x["r"] for x in jk)
    max_p = max(x["p"] for x in jk)
    n_sig = sum(1 for x in jk if x["p"] < 0.05)

    # Concentric rings @RC vs Solar Declination & vs @Lz
    r_rc_va, p_rc_va = spearmanr(rc_va, decl)
    r_rc_vl, p_rc_vl = spearmanr(rc_vl, decl)
    r_lz_rc, p_lz_rc = spearmanr(lz_va, rc_va)

    print(f"  @Lz 12-Fold Jackknife: {n_sig}/12 p<0.05 | r range [{min_r:+.4f}, {max_r:+.4f}] | max p={max_p:.4f}")
    print(f"  @RC Rings vs Solar Decl: V:a r={r_rc_va:+.4f} (p={p_rc_va:.4f}) | -l r={r_rc_vl:+.4f} (p={p_rc_vl:.4f})")
    print(f"  @Lz vs @RC V:a correlation across 12 months: r={r_lz_rc:+.4f} (p={p_lz_rc:.4f})")

    out = {
        "experiment": "Exp755_Zodiac_Solar_Declination_Jackknife_and_Rings_RC_Audit",
        "jackknife_12fold": jk,
        "jackknife_summary": {
            "n_sig_05_of_12": n_sig,
            "min_r": min_r,
            "max_r": max_r,
            "max_p": max_p,
        },
        "rings_rc": {
            "va_vs_solar_decl_r": round(float(r_rc_va), 4),
            "va_vs_solar_decl_p": float(p_rc_va),
            "vl_vs_solar_decl_r": round(float(r_rc_vl), 4),
            "vl_vs_solar_decl_p": float(p_rc_vl),
            "lz_vs_rc_va_r": round(float(r_lz_rc), 4),
            "lz_vs_rc_va_p": float(p_lz_rc),
        },
        "summary": {
            "jk_n_sig_of_12": n_sig,
            "jk_min_r": min_r,
            "jk_max_p": max_p,
            "rc_va_decl_r": round(float(r_rc_va), 4),
            "rc_va_decl_p": float(p_rc_va),
        },
        "historical_plaintext_words_claimed": 0,
    }
    (ROOT / "results/exp755_zodiac_solar_declination_jackknife_and_rings_rc_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp755()
