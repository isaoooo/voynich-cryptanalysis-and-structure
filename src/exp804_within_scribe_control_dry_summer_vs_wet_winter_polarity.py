#!/usr/bin/env python3
"""
Exp804 (Solid 2 — Track A): Strict Within-Scribe Confound Control of the
Dry/Summer (V:a, 0% -edy) vs Wet/Winter (V:e, high -edy) Polarity
========================================================================
Exp801 revealed a clean polarity along the Zodiac Solstice Axis S_sol:
  Dry Pharma @Lc/@Lf (+1.38/+1.36) > Celestial @Lz/@Ls (-0.64/-0.69) >
  Wet Balneo @Lt/@Ln (-4.13/-5.86).

CRITICAL CONFOUND AUDIT: Because @Lf/@Lc are written by Hand-1, @Lz/@Ls by
Hand-4, and @Lt/@Ln by Hand-2, could this polarity be 100% a SCRIBE effect?

Here we test EVERY strictly within-scribe multi-domain contrast in MS 408
(holding scribe H 100% constant):
  1. Within Hand-1 (Currier A): Dry Pharma Labels (@Lf+@Lc) vs Herbal_A Prose
     vs Pharma Prose.
  2. Within Hand-2 (Currier B): Dry Plants (Herbal_B) vs Wet Baths (Balneo
     Prose) vs Water Labels (Balneo @Lt+@Ln) vs Cosmo.
  3. Within Hand-3 (Currier B): Herbal_B vs Stars (Recipes).
  4. Within Hand-4 (Zodiac/Astro): Summer Zodiac @Lz vs Winter Zodiac @Lz
     vs Celestial Stars @Ls vs Zodiac @Cc Rings.
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section


def counts_d1_d6(words: list[str]) -> dict:
    na = sum(1 for w in words if ("al" in w or "ar" in w or "aiin" in w or "ain" in w) and not ("ey" in w or "ee" in w or "edy" in w))
    ne = sum(1 for w in words if ("ey" in w or "ee" in w or "edy" in w) and not ("al" in w or "ar" in w or "aiin" in w or "ain" in w))
    ned = sum(1 for w in words if "edy" in w)
    ney = sum(1 for w in words if ("ey" in w or "ee" in w) and "edy" not in w)
    return {
        "n_tok": len(words),
        "na": na, "ne": ne,
        "D1_va_pct": round(100.0 * na / max(na + ne, 1), 1),
        "ned": ned, "ney": ney,
        "D6_edy_pct": round(100.0 * ned / max(ned + ney, 1), 1),
    }


def run_exp804() -> dict:
    print("=== Exp804 (Solid 2 — Track A): Strict Within-Scribe Control of Dry/Summer vs Wet/Winter Polarity ===")
    lines, _, meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    buckets = defaultdict(list)
    summer_zod = {"f70v1", "f71r", "f71v", "f72r1", "f72r2", "f72r3"}  # Aries..Virgo (decl > 0)
    winter_zod = {"f72v3", "f72v2", "f72v1", "f73r", "f73v", "f70v2"}  # Libra..Pisces (decl < 0)

    for r in lines:
        if not r.tokens:
            continue
        h = meta.get(r.folio, {}).get("H", "?")
        sec = map_section(r.section, r.language)
        ws = [t.word for t in r.tokens]
        lc = re.sub(r'^[@+*=~&]+', '', r.locus_type)

        if h == "1":
            if r.locus_class == "L" and lc in ("Lf", "Lc"):
                buckets["H1_Pharma_Labels_LfLc"].extend(ws)
            elif r.locus_class == "P" and sec == "Herbal_A":
                buckets["H1_HerbalA_Prose"].extend(ws)
            elif r.locus_class == "P" and sec == "Pharma":
                buckets["H1_Pharma_Prose"].extend(ws)
        elif h == "2":
            if r.locus_class == "P" and sec == "Herbal_B":
                buckets["H2_HerbalB_DryPlants"].extend(ws)
            elif r.locus_class == "P" and sec == "Balneo":
                buckets["H2_Balneo_WetProse"].extend(ws)
            elif r.locus_class == "L" and lc in ("Lt", "Ln"):
                buckets["H2_Balneo_WaterLabels"].extend(ws)
            elif r.locus_class == "P" and sec == "Cosmo":
                buckets["H2_Cosmo_Prose"].extend(ws)
        elif h == "3":
            if r.locus_class == "P" and sec == "Herbal_B":
                buckets["H3_HerbalB_DryPlants"].extend(ws)
            elif r.locus_class == "P" and sec == "Stars":
                buckets["H3_Stars_Recipes"].extend(ws)
        elif h == "4":
            if r.locus_type.endswith("Lz") and r.folio in summer_zod:
                buckets["H4_Zodiac_Summer_Lz"].extend(ws)
            elif r.locus_type.endswith("Lz") and r.folio in winter_zod:
                buckets["H4_Zodiac_Winter_Lz"].extend(ws)
            elif r.locus_class == "L" and lc == "Ls":
                buckets["H4_Astro_Stars_Ls"].extend(ws)
            elif r.locus_type.endswith("Cc"):
                buckets["H4_Zodiac_Rings_Cc"].extend(ws)

    stats = {k: counts_d1_d6(v) for k, v in buckets.items()}

    def contrast(name: str, k_dry: str, k_wet: str) -> dict:
        a, b = stats[k_dry], stats[k_wet]
        or_d1, p_d1 = fisher_exact([[a["na"], a["ne"]], [b["na"], b["ne"]]])
        or_d6, p_d6 = fisher_exact([[a["ned"], a["ney"]], [b["ned"], b["ney"]]])
        # Polarity matches if Dry/Summer has HIGHER D1 (OR>1) and LOWER D6 (OR<1)
        d1_ok = bool(or_d1 > 1.0 and p_d1 < 0.05)
        d6_ok = bool(or_d6 < 1.0 and p_d6 < 0.05)
        print(
            f"  [{name:34s}] D1(V:a): {a['D1_va_pct']:5.1f}% vs {b['D1_va_pct']:5.1f}% (OR={or_d1:5.2f}, p={p_d1:.2e}) | "
            f"D6(-edy): {a['D6_edy_pct']:5.1f}% vs {b['D6_edy_pct']:5.1f}% (OR={or_d6:4.2f}, p={p_d6:.2e})"
        )
        return {
            "dry_or_summer": k_dry, "wet_or_winter": k_wet,
            "dry_d1_pct": a["D1_va_pct"], "wet_d1_pct": b["D1_va_pct"],
            "d1_or": round(float(or_d1), 3), "d1_p": float(p_d1), "d1_matches_polarity": d1_ok,
            "dry_d6_pct": a["D6_edy_pct"], "wet_d6_pct": b["D6_edy_pct"],
            "d6_or": round(float(or_d6), 3), "d6_p": float(p_d6), "d6_matches_polarity": d6_ok,
        }

    contrasts = {
        "H1_PharmaLabels_vs_HerbalA": contrast("H1: @Lf/@Lc vs Herbal_A", "H1_Pharma_Labels_LfLc", "H1_HerbalA_Prose"),
        "H2_HerbalB_vs_BalneoProse": contrast("H2: Herbal_B vs Balneo Prose", "H2_HerbalB_DryPlants", "H2_Balneo_WetProse"),
        "H2_HerbalB_vs_BalneoLabels": contrast("H2: Herbal_B vs Balneo @Lt/@Ln", "H2_HerbalB_DryPlants", "H2_Balneo_WaterLabels"),
        "H3_HerbalB_vs_Stars": contrast("H3: Herbal_B vs Stars", "H3_HerbalB_DryPlants", "H3_Stars_Recipes"),
        "H4_Zodiac_Summer_vs_Winter": contrast("H4: Zodiac Summer vs Winter @Lz", "H4_Zodiac_Summer_Lz", "H4_Zodiac_Winter_Lz"),
    }

    n_d1_sig = sum(1 for v in contrasts.values() if v["d1_matches_polarity"])
    n_d6_sig = sum(1 for v in contrasts.values() if v["d6_matches_polarity"])
    print(f"  Within-Scribe Polarity Scorecard: D1(V:a) {n_d1_sig}/5 | D6(-edy) {n_d6_sig}/5")

    res = {
        "experiment": "Exp804_Within_Scribe_Control_Dry_Summer_vs_Wet_Winter_Polarity",
        "bucket_stats": stats,
        "within_scribe_contrasts": contrasts,
        "summary": {"n_d1_sig_of_5": n_d1_sig, "n_d6_sig_of_5": n_d6_sig},
    }
    out_p = ROOT / "results/exp804_within_scribe_control_dry_summer_vs_wet_winter_polarity.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp804()
