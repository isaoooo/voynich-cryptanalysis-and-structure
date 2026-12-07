#!/usr/bin/env python3
"""
Exp972 ([Hole L2-3 / L4-2]): Zodiac 26 Physical Anchors — 12-Month Seasonal
Phase, Concentric Ring (Outer vs Inner) & Cross-Section Prose Transfer Map
===========================================================================
After Exp962 showed that Zodiac's Early/Warm vs Late/Cool prose W_last split
was mediated by Vowel x Ending orthography, we audit the 26 Zodiac @Lz
physical anchors (`Exp961`) directly in physical Zodiac coordinates:
  1. Per-anchor 12-month profile (mean month 1..12, month span, Warm 1..6 vs Cool 7..12)
     and concentric position (Outer half vs Inner half of each folio's @Lz nymphs).
  2. Direct contrast: do the 5 Dual-Channel Overlap Stems (`ees, eod, eol, eos, kee`)
     differ from the 21 Zodiac-only anchors in seasonal breadth (month span),
     Warm/Cool balance, or Outer/Inner ring share?
  3. Does a Zodiac anchor's mean calendar month (1..12) predict its codex-prose
     section balance (Herbal-A share, Balneo share, Stars share)?

Honest reporting whether enriched or NULL. Zero historical plaintext words claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)

ZODIAC_MONTHS = [
    ("f70v2", 1, "Pisces"),
    ("f70v1", 2, "Aries_1"),
    ("f71r", 3, "Aries_2"),
    ("f71v", 4, "Taurus_1"),
    ("f72r1", 5, "Taurus_2"),
    ("f72r2", 6, "Gemini"),
    ("f72r3", 7, "Cancer"),
    ("f72v3", 8, "Leo"),
    ("f72v2", 9, "Virgo"),
    ("f72v1", 10, "Libra"),
    ("f73r", 11, "Scorpio"),
    ("f73v", 12, "Sagittarius"),
]


def run_exp972() -> dict:
    print("=== Exp972 ([Hole L2-3/L4-2]): Zodiac-26 Anchors 12-Month & Concentric Ring Profile ===")
    r961 = json.loads((ROOT / "results/exp961_960exp_milestone_open_layer4_physical_anchor_crib_benchmark.json").read_text(encoding="utf-8"))
    z26 = sorted(a["stem"] for a in r961["anchors"] if a["channel"] in ("Zodiac_26", "Both_Pharma_Zodiac"))
    dual5 = set(r961["counts"]["overlap_stems"])
    z26_set = set(z26)
    month_map = {f: m for f, m, _ in ZODIAC_MONTHS}

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def strip_core(w: str) -> str:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        return rem if rem else w

    # Collect @Lz labels per Zodiac folio to assign Outer (first half) vs Inner (second half)
    z_by_fol = defaultdict(list)
    for r in lines:
        if r.folio in month_map and "Lz" in r.locus_type:
            ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
            for w in ws:
                z_by_fol[r.folio].append((w, strip_core(w)))

    stem_months = defaultdict(list)
    stem_ring = defaultdict(Counter)
    for f, m, _ in ZODIAC_MONTHS:
        items = z_by_fol[f]
        half = len(items) / 2.0
        for idx, (w, st) in enumerate(items):
            if st in z26_set:
                stem_months[st].append(m)
                stem_ring[st]["Outer" if idx < half else "Inner"] += 1

    # Prose section distribution per Zodiac-26 anchor
    prose_sec = defaultdict(Counter)
    for r in lines:
        if r.locus_class != "P":
            continue
        sec = "H_A" if (r.section == "H" and r.language == "A") else r.section
        for t in r.tokens:
            if re.match(r"^[a-z]+$", t.word):
                st = strip_core(t.word)
                if st in z26_set:
                    prose_sec[st][sec] += 1

    profiles = []
    for st in z26:
        ms = stem_months[st]
        uniq_m = sorted(set(ms))
        n_out = stem_ring[st]["Outer"]
        n_in = stem_ring[st]["Inner"]
        p_tot = sum(prose_sec[st].values())
        profiles.append({
            "stem": st,
            "is_dual5": st in dual5,
            "n_lz_tokens": len(ms),
            "n_distinct_months": len(uniq_m),
            "mean_month": round(float(np.mean(ms)), 2) if ms else None,
            "warm_m1_6_count": sum(1 for m in ms if m <= 6),
            "cool_m7_12_count": sum(1 for m in ms if m >= 7),
            "outer_count": n_out,
            "inner_count": n_in,
            "outer_pct": round(n_out / max(1, n_out + n_in) * 100.0, 1),
            "prose_tokens": p_tot,
            "prose_ha_pct": round(prose_sec[st]["H_A"] / max(1, p_tot) * 100.0, 1) if p_tot else None,
            "prose_balneo_pct": round(prose_sec[st]["B"] / max(1, p_tot) * 100.0, 1) if p_tot else None,
            "prose_stars_pct": round(prose_sec[st]["S"] / max(1, p_tot) * 100.0, 1) if p_tot else None,
        })

    # Dual-5 vs Zodiac-only-21 contrasts
    d5_p = [p for p in profiles if p["is_dual5"]]
    z21_p = [p for p in profiles if not p["is_dual5"]]
    _, p_span = mannwhitneyu([p["n_distinct_months"] for p in d5_p], [p["n_distinct_months"] for p in z21_p], alternative="two-sided")
    _, p_mmonth = mannwhitneyu([p["mean_month"] for p in d5_p if p["mean_month"] is not None], [p["mean_month"] for p in z21_p if p["mean_month"] is not None], alternative="two-sided")

    d5_out = sum(p["outer_count"] for p in d5_p)
    d5_in = sum(p["inner_count"] for p in d5_p)
    z21_out = sum(p["outer_count"] for p in z21_p)
    z21_in = sum(p["inner_count"] for p in z21_p)
    or_ring, p_ring = fisher_exact([[d5_out, d5_in], [z21_out, z21_in]])

    # Mean month vs Prose section shares (among prose-attested anchors with >=3 prose tokens)
    att = [p for p in profiles if p["prose_tokens"] >= 3 and p["mean_month"] is not None]
    ms_arr = [p["mean_month"] for p in att]
    r_ha, p_ha = spearmanr(ms_arr, [p["prose_ha_pct"] for p in att])
    r_b, p_b = spearmanr(ms_arr, [p["prose_balneo_pct"] for p in att])
    r_s, p_s = spearmanr(ms_arr, [p["prose_stars_pct"] for p in att])

    print(
        f"  Dual5 (n=5) vs ZodiacOnly (n=21): DistinctMonths {np.mean([p['n_distinct_months'] for p in d5_p]):.2f} vs {np.mean([p['n_distinct_months'] for p in z21_p]):.2f} (MW p={p_span:.4f}) | "
        f"MeanMonth {np.mean([p['mean_month'] for p in d5_p]):.2f} vs {np.mean([p['mean_month'] for p in z21_p]):.2f} (p={p_mmonth:.4f}) | "
        f"OuterRing {d5_out}/{d5_out+d5_in} ({d5_out/max(1,d5_out+d5_in)*100:.1f}%) vs {z21_out}/{z21_out+z21_in} ({z21_out/max(1,z21_out+z21_in)*100:.1f}%, OR={or_ring:.2f}, p={p_ring:.4f})"
    )
    print(
        f"  Calendar Month -> Prose Section (n={len(att)} anchors>=3 toks): "
        f"Herbal-A r={r_ha:+.3f} (p={p_ha:.4f}) | Balneo r={r_b:+.3f} (p={p_b:.4f}) | Stars r={r_s:+.3f} (p={p_s:.4f})"
    )

    out = {
        "experiment": "Exp972_Zodiac26_Anchors_12Month_Seasonal_and_Concentric_Ring_Profile",
        "n_zodiac26": len(profiles),
        "dual5_vs_zodiac21": {
            "dual5_mean_distinct_months": round(float(np.mean([p["n_distinct_months"] for p in d5_p])), 2),
            "zodiac21_mean_distinct_months": round(float(np.mean([p["n_distinct_months"] for p in z21_p])), 2),
            "distinct_months_mw_p": round(float(p_span), 4),
            "dual5_mean_month": round(float(np.mean([p["mean_month"] for p in d5_p])), 2),
            "zodiac21_mean_month": round(float(np.mean([p["mean_month"] for p in z21_p])), 2),
            "mean_month_mw_p": round(float(p_mmonth), 4),
            "dual5_outer_pct": round(d5_out / max(1, d5_out + d5_in) * 100.0, 1),
            "zodiac21_outer_pct": round(z21_out / max(1, z21_out + z21_in) * 100.0, 1),
            "outer_ring_or": round(float(or_ring), 3),
            "outer_ring_fisher_p": round(float(p_ring), 4),
        },
        "calendar_month_to_prose_section": {
            "n_attested_ge3": len(att),
            "herbalA_spearman_r": round(float(r_ha), 4),
            "herbalA_p": round(float(p_ha), 4),
            "balneo_spearman_r": round(float(r_b), 4),
            "balneo_p": round(float(p_b), 4),
            "stars_spearman_r": round(float(r_s), 4),
            "stars_p": round(float(p_s), 4),
        },
        "profiles": sorted(profiles, key=lambda x: (-x["n_distinct_months"], -x["n_lz_tokens"], x["stem"])),
        "plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp972_zodiac26_anchors_12month_seasonal_and_concentric_ring_profile.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_path}")
    return out


if __name__ == "__main__":
    run_exp972()
