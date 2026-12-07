#!/usr/bin/env python3
"""
Exp946 ([Hole L4-1 / L4-2]): Cross-Section Structural Profile of MS 408's
21 Highest-Confidence Rare Anchor Stems (9 Stars Atomic + 12 Pharma Bridges)
============================================================================
Combines our two independently verified rare content-stem anchor sets:
  - 9 Stars Folio-Shared Strictly Atomic Stems (Exp929: 3.93x cohesion,
    77.8% cross-section attested, 88.9% inflected)
  - 12 Pharma @Lf/@Lc -> Prose Rare Bridge Stems (Exp884/887: 1.97x local
    bridge, 91.7% attested in Herbal-A)
and profiles every anchor stem across all 6 prose sections + diagram labels,
classifying each into structural distribution classes (Universal Cross-Codex
Hub vs Currier-B Recipe/Herbal-B Specialist vs Currier-A Herbal/Pharma
Specialist) to constrain future external historical crib screening.

Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)


def run_exp946() -> dict:
    print("=== Exp946 ([Hole L4-1/L4-2]): Cross-Section Profile of 21 Highest-Confidence Rare Anchor Stems ===")
    r929 = json.loads((ROOT / "results/exp929_stars_393x_atomic_rare_stems_inventory_and_cross_section_comparison.json").read_text(encoding="utf-8"))
    r887 = json.loads((ROOT / "results/exp887_pharma_rare_matched_stems_inventory_and_herbal_folio_concentration.json").read_text(encoding="utf-8"))

    stars9 = [x["core_stem"] for x in r929["atomic_shared_inventory"]]
    pharma12 = sorted({x["stem"] for x in r887["matched_records"]})

    anchors = []
    seen = set()
    for s in stars9:
        if s not in seen:
            anchors.append((s, "Stars_Atomic_9"))
            seen.add(s)
    for s in pharma12:
        if s not in seen:
            anchors.append((s, "Pharma_Bridge_12"))
            seen.add(s)
        else:
            # Mark overlap if any
            anchors = [(st, "BOTH" if st == s else src) for st, src in anchors]

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_prose_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_prose_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def strip_core(w: str) -> str:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        return rem if rem else w

    anchor_set = {s for s, _ in anchors}
    sec_counts = defaultdict(Counter)
    fol_sets = defaultdict(set)
    lbl_counts = Counter()

    for r in lines:
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        sec_tag = f"{r.section}_{r.language}" if r.section == "H" else r.section
        for w in ws:
            st = strip_core(w)
            if st in anchor_set:
                fol_sets[st].add(r.folio)
                if r.locus_class == "L":
                    lbl_counts[st] += 1
                else:
                    sec_counts[st][sec_tag] += 1

    profiles = []
    role_counts = Counter()
    for st, src in anchors:
        sc = sec_counts[st]
        tot_p = sum(sc.values())
        n_secs = sum(1 for k, v in sc.items() if v > 0 and k in ("H_A", "H_B", "P", "B", "S", "C", "A", "Z"))
        ha_p = sc["H_A"] + sc["P"]
        hb_bs = sc["H_B"] + sc["B"] + sc["S"]
        if n_secs >= 4:
            role = "Universal_CrossCodex_Hub"
        elif ha_p > 0 and hb_bs == 0:
            role = "CurA_Herbal_Pharma_Specialist"
        elif hb_bs > 0 and ha_p == 0:
            role = "CurB_Recipe_HerbalB_Specialist"
        else:
            role = "Dual_CurAB_Bridge"
        role_counts[role] += 1
        profiles.append(
            {
                "stem": st,
                "anchor_source": src,
                "role_class": role,
                "n_folios": len(fol_sets[st]),
                "n_prose_tokens": tot_p,
                "n_label_tokens": lbl_counts[st],
                "n_sections": n_secs,
                "sec_counts": {k: sc[k] for k in ("H_A", "H_B", "P", "B", "S") if sc[k] > 0},
            }
        )

    print(f"  Total Unique High-Confidence Anchor Stems: {len(profiles)} (Stars={len(stars9)}, Pharma={len(pharma12)})")
    print(f"  Structural Role Breakdown: {dict(role_counts)}")
    for p in profiles[:10]:
        print(
            f"    {p['stem']:10s} [{p['anchor_source']:16s}] {p['role_class']:30s} | "
            f"fols={p['n_folios']:2d} | lbl={p['n_label_tokens']:2d} | secs={p['sec_counts']}"
        )

    out = {
        "experiment": "Exp946_21_Highest_Confidence_Anchor_Stems_CrossSection_Profile",
        "n_anchors": len(profiles),
        "role_breakdown": dict(role_counts),
        "anchor_profiles": profiles,
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp946_21_highest_confidence_anchor_stems_cross_section_semantic_profile.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp946()
