#!/usr/bin/env python3
"""
Exp767 (Solid 1): Decoupling Exp766's n=12 Collinearity Catch —
Latin Signs (r=-0.890 Inverted) & Hebrew Months (+0.761) vs Solar Declination
=============================================================================
Exp766 found that against Zodiac @Lz V:a% (n=12), Latin_Signs a/(a+e) fired
with an INVERTED sign (r=-0.890, q=0.0018) and Hebrew_Months fired at r=+0.761
(q=0.017) alongside 0-param Solar Declination (r=+0.837, q=0.0059).

Here we test directly whether those linguistic hits are an n=12 seasonal
collinearity mirage:
  1. Partial Spearman correlations controlling Solar Declination (and vice versa).
  2. Independent non-a/e lexical features (word length, syllable/vowel count,
     r/(r+l) ratio) of Latin_Signs & Hebrew_Months vs Zodiac @Lz!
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
from exp760_760exp_milestone_zodiac_va_dial_cross_section_semantic_vs_phonetic_test import partial_spearman
from exp766_zodiac_12month_declination_vs_6lang_months_and_medieval_astrology import vowel_ae_ratio


def run_exp767() -> dict:
    print("=== Exp767 (Solid 1): Decoupling Latin Signs & Hebrew Months vs Solar Declination ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    zod_info = [
        ("f70v2", "Pisces", 0), ("f70v1", "Aries", 1), ("f71r", "Taurus", 2),
        ("f71v", "Gemini", 3), ("f72r1", "Cancer", 4), ("f72r2", "Leo", 5),
        ("f72r3", "Virgo", 6), ("f72v3", "Libra", 7), ("f72v2", "Scorpio", 8),
        ("f72v1", "Sagittarius", 9), ("f73r", "Capricorn", 10), ("f73v", "Aquarius", 11),
    ]
    lz_by_fol = defaultdict(list)
    for r in lines:
        if r.locus_type.endswith("Lz"):
            lz_by_fol[r.folio].extend(t.word for t in r.tokens)

    y_va = np.array([axis_scores(lz_by_fol[fol])[0] for fol, _, _ in zod_info], dtype=float)
    y_len = np.array([float(np.mean([len(w) for w in lz_by_fol[fol]])) for fol, _, _ in zod_info], dtype=float)
    y_vl = np.array([axis_scores(lz_by_fol[fol])[1] for fol, _, _ in zod_info], dtype=float)
    ecl = np.array([((idx - 1) % 12) * 30.0 + 15.0 for _, _, idx in zod_info])
    decl = 23.44 * np.sin(np.deg2rad(ecl))

    latin_signs = ["pisces", "aries", "taurus", "gemini", "cancer", "leo", "virgo", "libra", "scorpius", "sagittarius", "capricornus", "aquarius"]
    hebrew_months = ["adar", "nisan", "iyar", "sivan", "tammuz", "av", "elul", "tishrei", "cheshvan", "kislev", "tevet", "shevat"]

    lat_ae = vowel_ae_ratio(latin_signs)
    heb_ae = vowel_ae_ratio(hebrew_months)

    # Raw collinearity with Solar Declination
    r_lat_decl, p_lat_decl = spearmanr(lat_ae, decl)
    r_heb_decl, p_heb_decl = spearmanr(heb_ae, decl)

    # Partial correlations
    rp_decl_given_lat, pp_decl_given_lat = partial_spearman(y_va, decl, lat_ae)
    rp_lat_given_decl, pp_lat_given_decl = partial_spearman(y_va, lat_ae, decl)
    rp_decl_given_heb, pp_decl_given_heb = partial_spearman(y_va, decl, heb_ae)
    rp_heb_given_decl, pp_heb_given_decl = partial_spearman(y_va, heb_ae, decl)

    # Non-a/e lexical features (length & l/(l+r))
    def len_vec(ws):
        return np.array([len(w) for w in ws], dtype=float)

    def lr_vec(ws):
        return np.array([w.count("l") / max(w.count("l") + w.count("r"), 1) if (w.count("l") + w.count("r")) > 0 else 0.5 for w in ws], dtype=float)

    r_lat_len, p_lat_len = spearmanr(y_len, len_vec(latin_signs))
    r_lat_lr, p_lat_lr = spearmanr(y_vl, lr_vec(latin_signs))
    r_heb_len, p_heb_len = spearmanr(y_len, len_vec(hebrew_months))
    r_heb_lr, p_heb_lr = spearmanr(y_vl, lr_vec(hebrew_months))

    print(f"  Collinearity with Solar Decl: Latin_Signs r={r_lat_decl:+.4f} (p={p_lat_decl:.4f}) | Hebrew_Months r={r_heb_decl:+.4f} (p={p_heb_decl:.4f})")
    print(f"  Partial vs Latin_Signs:   r(V:a, Decl | Lat)={rp_decl_given_lat:+.4f} (p={pp_decl_given_lat:.4f}) | r(V:a, Lat | Decl)={rp_lat_given_decl:+.4f} (p={pp_lat_given_decl:.4f})")
    print(f"  Partial vs Hebrew_Months: r(V:a, Decl | Heb)={rp_decl_given_heb:+.4f} (p={pp_decl_given_heb:.4f}) | r(V:a, Heb | Decl)={rp_heb_given_decl:+.4f} (p={pp_heb_given_decl:.4f})")
    print(f"  Non-a/e Controls — Latin_Signs: len r={r_lat_len:+.4f} (p={p_lat_len:.3f}), l/r r={r_lat_lr:+.4f} (p={p_lat_lr:.3f})")
    print(f"  Non-a/e Controls — Hebrew_Mo:   len r={r_heb_len:+.4f} (p={p_heb_len:.3f}), l/r r={r_heb_lr:+.4f} (p={p_heb_lr:.3f})")

    res = {
        "experiment": "Exp767_Zodiac_Decouple_LatinSigns_Hebrew_vs_SolarDeclination",
        "collinearity_with_solar_decl": {
            "latin_signs_r": round(float(r_lat_decl), 4), "latin_signs_p": float(p_lat_decl),
            "hebrew_months_r": round(float(r_heb_decl), 4), "hebrew_months_p": float(p_heb_decl),
        },
        "partial_correlations": {
            "decl_given_latin": {"r": round(rp_decl_given_lat, 4), "p": pp_decl_given_lat},
            "latin_given_decl": {"r": round(rp_lat_given_decl, 4), "p": pp_lat_given_decl},
            "decl_given_hebrew": {"r": round(rp_decl_given_heb, 4), "p": pp_decl_given_heb},
            "hebrew_given_decl": {"r": round(rp_heb_given_decl, 4), "p": pp_heb_given_decl},
        },
        "non_ae_lexical_controls": {
            "latin_len": {"r": round(float(r_lat_len), 4), "p": float(p_lat_len)},
            "latin_lr": {"r": round(float(r_lat_lr), 4), "p": float(p_lat_lr)},
            "hebrew_len": {"r": round(float(r_heb_len), 4), "p": float(p_heb_len)},
            "hebrew_lr": {"r": round(float(r_heb_lr), 4), "p": float(p_heb_lr)},
        },
        "summary": {
            "latin_decl_collin_r": round(float(r_lat_decl), 4),
            "hebrew_decl_collin_r": round(float(r_heb_decl), 4),
            "decl_given_hebrew_p": pp_decl_given_heb,
            "hebrew_given_decl_p": pp_heb_given_decl,
            "latin_len_p": float(p_lat_len),
            "latin_lr_p": float(p_lat_lr),
            "hebrew_len_p": float(p_heb_len),
            "hebrew_lr_p": float(p_heb_lr),
        },
    }
    out = ROOT / "results/exp767_zodiac_decouple_latin_signs_hebrew_vs_solar_declination.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved -> {out.relative_to(ROOT)}")
    return res


if __name__ == "__main__":
    run_exp767()
