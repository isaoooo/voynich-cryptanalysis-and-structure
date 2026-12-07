#!/usr/bin/env python3
"""
Exp961 ([960-Experiment Milestone — Hole L4-2]): Open 38-Anchor Layer-4
External Crib Verification Benchmark (`#1 Pharma 12` + `#2 Zodiac 26`)
========================================================================
Exp955 proved that crossing Layer 4 via seeded 13x13 network propagation
requires `k >= 5-7` externally verified bilingual cribs. Exp957 ranked
`#1 Pharma @Lf/@Lc Bridges` (12 stems, Util 100.0) and `#2 Zodiac @Lz
Rare Labels` (26 stems, Util 73.1) as the only two high-yield physical
anchor channels, and Exp959-960 discovered matching prose-slot/dialect
double dissociations in BOTH channels (`Lf / EarlyWarm -> W_last & CurA`
vs `Lc / LateCool -> Early Slot & CurB`).

Here we freeze a clean, deterministic, machine-readable benchmark of all
priority physical anchor stems (deduplicated union of Pharma 12 + Zodiac 26),
recording exact codex prose profiles, visual polarities, top surface forms,
and folio-level co-occurrence partners to serve as the standing Layer-4
external crib testbed. Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)
from exp960_960exp_milestone_zodiac_lz_earlywarm_vs_latecool_prose_transfer import (
    EARLY_WARM_FOLS,
    LATE_COOL_FOLS,
)


def run_exp961() -> dict:
    print("=== Exp961 (960-Exp Milestone): Open Layer-4 Physical Anchor Crib Benchmark Package ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def strip_core(w: str) -> str:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        return rem if rem else w

    prose_cnt = Counter()
    prose_fols = defaultdict(set)
    prose_secs = defaultdict(set)
    prose_pos = defaultdict(list)
    prose_w0 = Counter()
    prose_wl = Counter()
    prose_curA = Counter()
    prose_curB = Counter()
    prose_surf = defaultdict(Counter)
    fol_stems = defaultdict(set)

    for r in lines:
        if r.locus_class != "P" or not r.tokens:
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        nw = len(ws)
        for wi, w in enumerate(ws):
            st = strip_core(w)
            prose_cnt[st] += 1
            prose_fols[st].add(r.folio)
            prose_secs[st].add(r.section)
            prose_pos[st].append(wi / max(nw - 1, 1))
            prose_surf[st][w] += 1
            fol_stems[r.folio].add(st)
            if wi == 0:
                prose_w0[st] += 1
            if wi == nw - 1:
                prose_wl[st] += 1
            if r.language == "A":
                prose_curA[st] += 1
            elif r.language == "B":
                prose_curB[st] += 1

    top50 = {s for s, _ in prose_cnt.most_common(50)}

    # Load Pharma 12
    r887 = json.loads((ROOT / "results/exp887_pharma_rare_matched_stems_inventory_and_herbal_folio_concentration.json").read_text(encoding="utf-8"))
    pharma12 = sorted({rec["stem"] for rec in r887["matched_records"]})

    # Recompute Pharma Lf/Lc and Zodiac Early/Late counts
    lf_cnt, lc_cnt, ze_cnt, zl_cnt = Counter(), Counter(), Counter(), Counter()
    lz_tot = Counter()
    for r in lines:
        if r.locus_class != "L" or not r.tokens:
            continue
        for t in r.tokens:
            if not re.match(r"^[a-z]+$", t.word):
                continue
            st = strip_core(t.word)
            if r.section == "P":
                if (r.locus_type or "").endswith("Lf"):
                    lf_cnt[st] += 1
                elif (r.locus_type or "").endswith("Lc"):
                    lc_cnt[st] += 1
            elif r.section == "Z" and st not in top50 and len(st) >= 2:
                lz_tot[st] += 1
                if r.folio in EARLY_WARM_FOLS:
                    ze_cnt[st] += 1
                elif r.folio in LATE_COOL_FOLS:
                    zl_cnt[st] += 1

    zodiac26 = [s for s, c in lz_tot.most_common(30) if c >= 2]
    p_set = set(pharma12)
    z_set = set(zodiac26)
    overlap = sorted(p_set & z_set)
    union_stems = sorted(p_set | z_set, key=lambda s: (-prose_cnt[s], s))

    records = []
    for st in union_stems:
        tot = prose_cnt[st]
        ca, cb = prose_curA[st], prose_curB[st]
        ch = "Both_Pharma_Zodiac" if (st in p_set and st in z_set) else ("Pharma_12" if st in p_set else "Zodiac_26")
        p_pol = "Lf_Plant" if lf_cnt[st] > lc_cnt[st] else ("Lc_Jar" if lc_cnt[st] > lf_cnt[st] else ("Lf+Lc" if lf_cnt[st] > 0 else "None"))
        z_pol = "EarlyWarm" if ze_cnt[st] > zl_cnt[st] else ("LateCool" if zl_cnt[st] > ze_cnt[st] else ("Tie" if ze_cnt[st] > 0 else "None"))
        # Top 3 co-occurring anchors across prose folios
        cooc = Counter()
        for f in prose_fols[st]:
            for other in union_stems:
                if other != st and other in fol_stems[f]:
                    cooc[other] += 1
        records.append({
            "stem": st,
            "channel": ch,
            "pharma_polarity": p_pol,
            "zodiac_polarity": z_pol,
            "prose_tokens": tot,
            "n_prose_folios": len(prose_fols[st]),
            "n_prose_sections": len(prose_secs[st]),
            "curA_pct": round(ca / max(ca + cb, 1) * 100.0, 1),
            "mean_slot": round(float(np.mean(prose_pos[st])), 3) if prose_pos[st] else 0.0,
            "w0_pct": round(prose_w0[st] / max(tot, 1) * 100.0, 1),
            "wlast_pct": round(prose_wl[st] / max(tot, 1) * 100.0, 1),
            "top3_surface_forms": [w for w, _ in prose_surf[st].most_common(3)],
            "top3_anchor_cooc": [w for w, _ in cooc.most_common(3)],
        })

    print(f"  Priority Physical Anchor Benchmark: Pharma12={len(p_set)}, Zodiac26={len(z_set)}, Overlap={len(overlap)} ({overlap}), Union={len(union_stems)}")
    print(f"  Top 5 Highest-Leverage Anchors (by prose tokens):")
    for rec in records[:5]:
        print(
            f"    {rec['stem']:8s} [{rec['channel']:18s}] | toks={rec['prose_tokens']:3d}, fols={rec['n_prose_folios']:2d}, "
            f"P={rec['pharma_polarity']:8s}, Z={rec['zodiac_polarity']:9s}, slot={rec['mean_slot']:.3f}, Wlast={rec['wlast_pct']:4.1f}%"
        )

    out = {
        "experiment": "Exp961_960Exp_Milestone_Open_Layer4_Physical_Anchor_Crib_Benchmark",
        "counts": {
            "pharma12": len(p_set),
            "zodiac26": len(z_set),
            "overlap_pharma_and_zodiac": len(overlap),
            "overlap_stems": overlap,
            "unique_union_anchors": len(union_stems),
        },
        "anchors": records,
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp961_960exp_milestone_open_layer4_physical_anchor_crib_benchmark.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp961()
