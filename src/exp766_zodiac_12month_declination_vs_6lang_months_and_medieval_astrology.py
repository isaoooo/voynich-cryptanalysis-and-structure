#!/usr/bin/env python3
"""
Exp766 (Core Bet — Layer 3 vs Layer 4 Fork): Zodiac @Lz 12-Month Wave vs
Astronomical Scalars, Medieval Astrological Tables & 6-Language Month/Sign Vowels
=================================================================================
Exp763's 24-cell BH-FDR census isolated Zodiac @Lz as MS 408's singular
physical-world parameter lock. Here we pit 18 candidate explanations directly
against Zodiac @Lz 12-month V:a% (Pisces..Aquarius) under strict BH-FDR:
  Group A — Astronomical Scalars (Layer 3):
    A1_Solar_Declination_0param, A2_Daylight_45N_0param
  Group B — Medieval Astrological Tables (Layer 3/4):
    B1_Diurnal_vs_Nocturnal (alternating Masculine/Feminine)
    B2_Ptolemaic_Planetary_Sphere_Height (Saturn=7..Moon=1; Sun/Moon vs Saturn)
    B3_Northern_vs_Southern_Hemisphere (Aries-Virgo=+1 vs Libra-Pisces=-1)
  Group C — Historical Natural-Language 12-Month & 12-Sign Vowel Ratios a/(a+e) (Layer 4):
    Latin, Italian, German, French/Occitan, Spanish, Hebrew (12 vectors total)
    + Calibrated Positive Control: Latin Months vs Italian Months a/(a+e)!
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
from exp745_745exp_milestone_herbalA_folio_2d_coordinate_vs_16d_botanical_visuals import bh_fdr


def vowel_ae_ratio(words: list[str]) -> np.ndarray:
    vals = []
    for w in words:
        s = w.lower()
        na = s.count("a")
        ne = s.count("e")
        vals.append(na / (na + ne) if (na + ne) > 0 else 0.5)
    return np.array(vals, dtype=float)


def run_exp766() -> dict:
    print("=== Exp766 (Core Bet): Zodiac 12-Month Wave vs Astronomical, Astrological & 6-Language Vowel Profiles ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    # Order: Pisces (Mar), Aries (Apr), Taurus (May), Gemini (Jun), Cancer (Jul), Leo (Aug),
    #        Virgo (Sep), Libra (Oct), Scorpio (Nov), Sagittarius (Dec), Capricorn (Jan), Aquarius (Feb)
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

    # Group A: Astronomical Scalars (0-param)
    ecl = np.array([((idx - 1) % 12) * 30.0 + 15.0 for _, _, idx in zod_info])
    decl = 23.44 * np.sin(np.deg2rad(ecl))
    lat = np.deg2rad(45.0)
    cos_h = np.clip(-np.tan(lat) * np.tan(np.deg2rad(decl)), -1.0, 1.0)
    daylight_45n = (2.0 / 15.0) * np.rad2deg(np.arccos(cos_h))

    # Group B: Medieval Astrological Tables
    # Pisces(F=0), Aries(M=1), Taurus(0), Gemini(1), Cancer(0), Leo(1), Virgo(0), Libra(1), Scorpio(0), Sag(1), Cap(0), Aq(1)
    diurnal = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1], dtype=float)
    # Ptolemaic Chaldean sphere height of domicile ruler (Moon=1, Merc=2, Venus=3, Sun=4, Mars=5, Jup=6, Sat=7)
    # Pisces=Jup(6), Aries=Mars(5), Taurus=Ven(3), Gemini=Merc(2), Cancer=Moon(1), Leo=Sun(4),
    # Virgo=Merc(2), Libra=Ven(3), Scorpio=Mars(5), Sag=Jup(6), Cap=Sat(7), Aq=Sat(7)
    ptolemy_sphere = np.array([6, 5, 3, 2, 1, 4, 2, 3, 5, 6, 7, 7], dtype=float)
    northern_hemi = np.array([-1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1], dtype=float)

    # Group C: 6 Historical Languages (Months aligned Mar..Feb & Zodiac Signs Pisces..Aquarius)
    lang_lists = {
        "C1_Latin_Months": ["martius", "aprilis", "maius", "iunius", "iulius", "augustus", "september", "october", "november", "december", "ianuarius", "februarius"],
        "C2_Italian_Months": ["marzo", "aprile", "maggio", "giugno", "luglio", "agosto", "settembre", "ottobre", "novembre", "dicembre", "gennaio", "febbraio"],
        "C3_German_Months": ["maerz", "april", "mai", "juni", "juli", "august", "september", "oktober", "november", "dezember", "januar", "februar"],
        "C4_French_Months": ["mars", "avril", "mai", "juin", "juillet", "aout", "septembre", "octobre", "novembre", "decembre", "janvier", "fevrier"],
        "C5_Spanish_Months": ["marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre", "enero", "febrero"],
        "C6_Hebrew_Months": ["adar", "nisan", "iyar", "sivan", "tammuz", "av", "elul", "tishrei", "cheshvan", "kislev", "tevet", "shevat"],
        "C7_Latin_Signs": ["pisces", "aries", "taurus", "gemini", "cancer", "leo", "virgo", "libra", "scorpius", "sagittarius", "capricornus", "aquarius"],
        "C8_Italian_Signs": ["pesci", "ariete", "toro", "gemelli", "cancro", "leone", "vergine", "bilancia", "scorpione", "sagittario", "capricorno", "acquario"],
        "C9_German_Signs": ["fische", "widder", "stier", "zwillinge", "krebs", "loewe", "jungfrau", "waage", "skorpion", "schuetze", "steinbock", "wassermann"],
        "C10_French_Signs": ["poissons", "belier", "taureau", "gemeaux", "cancer", "lion", "vierge", "balance", "scorpion", "sagittaire", "capricorne", "verseau"],
        "C11_Spanish_Signs": ["piscis", "aries", "tauro", "geminis", "cancer", "leo", "virgo", "libra", "escorpio", "sagitario", "capricornio", "acuario"],
        "C12_Hebrew_Signs": ["dagim", "taleh", "shor", "teomim", "sartan", "aryeh", "betulah", "moznayim", "akrav", "keshet", "gedi", "deli"],
    }

    # Positive Control: Latin Months vs Italian Months a/(a+e)
    r_pos, p_pos = spearmanr(vowel_ae_ratio(lang_lists["C1_Latin_Months"]), vowel_ae_ratio(lang_lists["C2_Italian_Months"]))

    candidates = [
        ("A1_Solar_Declination_0param", "Astronomical", decl),
        ("A2_Daylight_45N_0param", "Astronomical", daylight_45n),
        ("B1_Diurnal_vs_Nocturnal", "Astrological", diurnal),
        ("B2_Ptolemaic_Planetary_Sphere", "Astrological", ptolemy_sphere),
        ("B3_Northern_vs_Southern_Hemi", "Astrological", northern_hemi),
    ]
    for name, wlist in lang_lists.items():
        candidates.append((name, "Linguistic_6Lang", vowel_ae_ratio(wlist)))

    rows = []
    for name, grp, vec in candidates:
        r_v, p_v = spearmanr(y_va, vec)
        if np.isnan(r_v):
            r_v, p_v = 0.0, 1.0
        rows.append({"model": name, "group": grp, "r": round(float(r_v), 4), "abs_r": round(abs(float(r_v)), 4), "p": float(p_v)})

    qs = bh_fdr([row["p"] for row in rows])
    for row, qv in zip(rows, qs):
        row["q_fdr"] = round(qv, 6) if qv >= 1e-6 else float(f"{qv:.3e}")
        row["survives_fdr_005"] = bool(qv < 0.05)

    rows_sorted = sorted(rows, key=lambda x: x["p"])
    n_ling_sig = sum(1 for r in rows if r["group"] == "Linguistic_6Lang" and r["survives_fdr_005"])
    n_astro_sig = sum(1 for r in rows if r["group"] == "Astrological" and r["survives_fdr_005"])
    n_phys_sig = sum(1 for r in rows if r["group"] == "Astronomical" and r["survives_fdr_005"])

    print(f"  Positive Control (Latin vs Italian Months a/(a+e)): r={r_pos:+.4f} (p={p_pos:.4f})")
    print(f"  BH-FDR Survivors: Astronomical {n_phys_sig}/2 | Astrological {n_astro_sig}/3 | Linguistic 6-Lang {n_ling_sig}/12")
    for r in rows_sorted[:8]:
        mark = "PASS*" if r["survives_fdr_005"] else "null"
        print(f"    [{mark:5s}] {r['model']:30s} ({r['group']:16s}) | r={r['r']:+.4f} | p={r['p']:.2e} | q={r['q_fdr']:.4f}")

    res = {
        "experiment": "Exp766_Zodiac_12Month_Declination_vs_6Lang_Months_and_Medieval_Astrology",
        "positive_control_latin_vs_italian_months": {"r": round(float(r_pos), 4), "p": float(p_pos)},
        "ranked_models": rows_sorted,
        "summary": {
            "posctrl_r": round(float(r_pos), 4),
            "posctrl_p": float(p_pos),
            "n_astronomical_fdr": n_phys_sig,
            "n_astrological_fdr": n_astro_sig,
            "n_linguistic_fdr": n_ling_sig,
            "top_model": rows_sorted[0]["model"],
            "top_model_r": rows_sorted[0]["r"],
            "top_model_p": rows_sorted[0]["p"],
            "best_linguistic_model": min([r for r in rows if r["group"] == "Linguistic_6Lang"], key=lambda x: x["p"])["model"],
            "best_linguistic_p": min([r for r in rows if r["group"] == "Linguistic_6Lang"], key=lambda x: x["p"])["p"],
        },
    }
    out = ROOT / "results/exp766_zodiac_12month_declination_vs_6lang_months_and_medieval_astrology.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved -> {out.relative_to(ROOT)}")
    return res


if __name__ == "__main__":
    run_exp766()
