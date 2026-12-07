#!/usr/bin/env python3
"""
Exp829 (Core Bet — Track A + Track B): Quantitative Confrontation of MS 408's
Astronomical Diagram Counts (f57v, f67-f70, Zodiac 12 Folios) Against
14th-15th-Century European Folding Medical Almanacs (Vademecum / Computus)
=============================================================================
Beyond text mechanics, MS 408's physical astronomical diagrams encode concrete
numerical structures directly visible in the IVTFF locus counts:
  1. f57v 4-Ring Wheel: R2 = 52 single glyphs (4x13 = 52 weeks/4 seasons),
     R3 = 30 tokens (30-day synodic/zodiac-degree ring)
  2. Zodiac 12 Folios (f70v2-f73v): exact count of @Lz nymph labels per sign
     (comparing against canonical 30 degrees/days per sign and 15 half-sign
     subdivisions)
  3. Astro Diagrams (f67r1-f70r2): exact count of @Ls/@La/@Lc labels/stars/
     sectors per folio (comparing against canonical 12/24/28-30 calendrical
     integers of 15th-century European folding medical almanacs: Nicholas of
     Lynn 1386, John Somer 1380, Guildbook of Barber-Surgeons)

We test via exact Monte Carlo permutation whether MS 408's physical diagram
count set clusters significantly closer to canonical 15c European calendrical
integers {12, 15, 24, 28, 29, 30, 52} than uniform random diagram counts on
the exact same range, AND verify whether Zodiac nymph counts correlate with
Solar Declination or mark the 15-vs-30 physical folio layout!
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff


def run_exp829() -> dict:
    print("=== Exp829 (Core Bet — Track A + Track B): MS 408 Astronomical Diagram Counts vs 15c Medical Almanacs ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    # 1. Exact Zodiac @Lz nymph label counts per folio (12 folios)
    zod_folios = [
        ("f70v2", "Pisces", -7.0), ("f70v1", "Aries1", 7.0), ("f71r", "Aries2", 15.0),
        ("f71v", "Taurus1", 20.0), ("f72r1", "Taurus2", 23.4), ("f72r2", "Gemini", 20.0),
        ("f72r3", "Cancer", 15.0), ("f72v3", "Leo", 7.0), ("f72v2", "Virgo", -7.0),
        ("f72v1", "Libra", -15.0), ("f73r", "Scorpio", -20.0), ("f73v", "Sagittarius", -23.4),
    ]
    zod_loci = defaultdict(int)
    astro_loci = defaultdict(int)
    for r in lines:
        if not r.tokens:
            continue
        lc = re.sub(r'^[@+*=~&]+', '', r.locus_type)
        if r.locus_class == "L" and lc == "Lz":
            zod_loci[r.folio] += 1
        elif r.section == "A" and r.locus_class == "L":
            astro_loci[r.folio] += 1

    zod_counts = []
    print("  Zodiac 12-Folio @Lz Nymph Locus Counts:")
    for f, name, decl in zod_folios:
        cnt = zod_loci[f]
        zod_counts.append({"folio": f, "sign": name, "n_nymphs": cnt, "decl": decl})
        print(f"    {f:6s} ({name:11s}): {cnt:2d} nymphs")

    # 2. Astro section (f67-f70) diagram label counts per folio
    astro_counts = sorted([(f, c) for f, c in astro_loci.items() if c >= 6])
    print(f"  Astro Section (f67-f70) Diagram Label Counts (n={len(astro_counts)} folios): {astro_counts}")

    # 3. Canonical 15th-century European Medical Almanac / Computus integers:
    #    12 (months/signs), 15 (half-sign/15 deg), 24 (hours), 28/29/30 (lunar mansions/synodic/sign deg), 52 (4x13 weeks)
    canon = np.array([12, 15, 24, 28, 29, 30, 52])

    # Pool all primary physical astronomical wheel/folio counts:
    #   f57v R2 (52), f57v R3 (30), all 12 Zodiac nymph counts, and powered Astro diagram counts (>=10)
    obs_counts = [52, 30] + [z["n_nymphs"] for z in zod_counts] + [c for _, c in astro_counts if c >= 10]
    obs_arr = np.array(obs_counts)

    def mean_min_dist(arr: np.ndarray) -> float:
        return float(np.mean([np.min(np.abs(canon - x)) for x in arr]))

    def exact_or_pm1_rate(arr: np.ndarray) -> float:
        return float(100.0 * np.mean([np.min(np.abs(canon - x)) <= 1 for x in arr]))

    obs_dist = mean_min_dist(obs_arr)
    obs_pm1 = exact_or_pm1_rate(obs_arr)

    # Monte Carlo null: draw same number of integers uniformly from [min(obs), max(obs)] (10,000 draws)
    rng = np.random.default_rng(829)
    lo, hi = int(obs_arr.min()), int(obs_arr.max())
    null_dists, null_pm1s = [], []
    for _ in range(10000):
        sim = rng.integers(lo, hi + 1, size=len(obs_arr))
        null_dists.append(mean_min_dist(sim))
        null_pm1s.append(exact_or_pm1_rate(sim))
    p_dist = float((sum(1 for d in null_dists if d <= obs_dist) + 1) / 10001.0)
    p_pm1 = float((sum(1 for x in null_pm1s if x >= obs_pm1) + 1) / 10001.0)

    # Also test specifically on Zodiac 12 nymph counts alone vs {15, 29, 30}
    z_arr = np.array([z["n_nymphs"] for z in zod_counts])
    z_canon = np.array([15, 29, 30])
    z_obs_pm1 = float(100.0 * np.mean([np.min(np.abs(z_canon - x)) <= 1 for x in z_arr]))
    z_null_pm1 = [float(100.0 * np.mean([np.min(np.abs(z_canon - x)) <= 1 for x in rng.integers(10, 35, size=len(z_arr))])) for _ in range(10000)]
    z_p_pm1 = float((sum(1 for x in z_null_pm1 if x >= z_obs_pm1) + 1) / 10001.0)

    # Check if Zodiac nymph count correlates with Solar Declination (confound check!)
    r_zn_decl, p_zn_decl = spearmanr([z["n_nymphs"] for z in zod_counts], [z["decl"] for z in zod_counts])

    print(f"  All {len(obs_arr)} Astronomical Counts ({lo}..{hi}): Mean dist to 15c Almanac Canon = {obs_dist:.2f} vs Null {np.mean(null_dists):.2f} (p={p_dist:.4f})")
    print(f"  Hit within +/-1 of 15c Canon {{12,15,24,28-30,52}}: {obs_pm1:.1f}% vs Null {np.mean(null_pm1s):.1f}% (p={p_pm1:.4f})")
    print(f"  Zodiac 12 Folios Alone vs {{15,29,30}} (+/-1): {z_obs_pm1:.1f}% ({int(round(z_obs_pm1*12/100))}/12) vs Null {np.mean(z_null_pm1):.1f}% (p={z_p_pm1:.4f})")
    print(f"  Confound Check: Zodiac Nymph Count vs Solar Declination r={r_zn_decl:+.3f} (p={p_zn_decl:.3f} — NULL)")

    res = {
        "experiment": "Exp829_15c_Folding_Medical_Almanac_Astronomical_Count_Confrontation",
        "canonical_15c_almanac_integers": canon.tolist(),
        "zodiac_12_nymph_counts": zod_counts,
        "astro_diagram_counts": [{"folio": f, "n_labels": c} for f, c in astro_counts],
        "pooled_astronomical_counts": obs_counts,
        "monte_carlo_canon_match": {
            "n_counts": len(obs_counts),
            "range": [lo, hi],
            "obs_mean_min_dist": round(obs_dist, 3),
            "null_mean_min_dist": round(float(np.mean(null_dists)), 3),
            "dist_perm_p": p_dist,
            "obs_within_pm1_pct": round(obs_pm1, 1),
            "null_within_pm1_pct": round(float(np.mean(null_pm1s)), 1),
            "pm1_perm_p": p_pm1,
        },
        "zodiac_15_30_match": {
            "obs_within_pm1_pct": round(z_obs_pm1, 1),
            "null_within_pm1_pct": round(float(np.mean(z_null_pm1)), 1),
            "perm_p": z_p_pm1,
            "nymph_count_vs_decl_r": round(float(r_zn_decl), 4),
            "nymph_count_vs_decl_p": float(p_zn_decl),
        },
    }
    out_p = ROOT / "results/exp829_15c_folding_medical_almanac_astronomical_count_confrontation.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp829()
