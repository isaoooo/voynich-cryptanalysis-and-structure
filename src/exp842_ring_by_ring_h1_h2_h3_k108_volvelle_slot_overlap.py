#!/usr/bin/env python3
"""
Exp842 (Solid 1 — Track B): Ring-by-Ring Slot Overlap Audit of Independently
Extracted H1, H2, and H3 K*=108 (18 x 72 x 18) Volvelles
=============================================================================
Exp840 proved that a single K*=108 volvelle trained on 4 scribes transfers
zero-shot to all 5 unseen Davis scribes at 93.84% <=L1 / 97.49% +2-Part.

Here we extract K*=108 (18 Pre x 72 Stem x 18 Suf) INDEPENDENTLY from each
of the 3 major prose scribes — H1 (Currier A), H2 (Currier B), H3 (Currier B)
— and audit ring-by-ring overlap (Ring 1 Prefixes, Ring 2 Stems, Ring 3
Suffixes):
  1. Pairwise overlap & Jaccard (H1∩H2, H1∩H3, H2∩H3) + 3-way invariant core
     (H1∩H2∩H3) with exact hypergeometric p-values against the full candidate
     slot inventory of each ring.
  2. Token-mass share of the 3-way scribe-invariant core vs Currier-A-only
     (H1 \\ (H2∪H3)) and Currier-B-only ((H2∩H3) \\ H1) dial-shifted slots.
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from scipy.stats import hypergeom

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)


def strip_with_rings(w: str, r1_s: list[str], r3_s: list[str]) -> tuple[str, str, str]:
    pre, rem, suf = "", w, ""
    for p in r1_s:
        if rem.startswith(p) and len(rem) > len(p):
            pre = p
            rem = rem[len(p):]
            break
    for s in r3_s:
        if rem.endswith(s) and len(rem) > len(s):
            suf = s
            rem = rem[:-len(s)]
            break
    return pre, rem, suf


def jaccard(a: set, b: set) -> float:
    return len(a & b) / max(len(a | b), 1)


def run_exp842() -> dict:
    print("=== Exp842 (Solid 1 — Track B): Ring-by-Ring H1/H2/H3 K*=108 Volvelle Slot Overlap ===")
    lines, _, meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    by_hand = defaultdict(list)
    all_ws = []
    for r in lines:
        if not r.tokens:
            continue
        h = meta.get(r.folio, {}).get("H", "?")
        ws = [t.word for t in r.tokens]
        all_ws.extend(ws)
        if h in ("1", "2", "3"):
            by_hand[f"H{h}"].extend(ws)

    # Full candidate inventories across the manuscript for hypergeometric null
    r1_all, r2_all, r3_all, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_all_s = sorted([p for p in r1_all if p], key=len, reverse=True)
    r3_all_s = sorted([s for s in r3_all if s], key=len, reverse=True)
    cand = {"R1": {""}, "R2": set(), "R3": {""}}
    for w in all_ws:
        for k in (1, 2, 3):
            if len(w) > k:
                cand["R1"].add(w[:k])
                cand["R3"].add(w[-k:])
        _, st, _ = strip_with_rings(w, r1_all_s, r3_all_s)
        cand["R2"].add(st)

    wheels = {}
    for hk in ("H1", "H2", "H3"):
        r1, r2, r3, gv = extract_volvelle_108(by_hand[hk], 18, 72, 18)
        wheels[hk] = {"R1": set(r1), "R2": set(r2), "R3": set(r3), "gv": gv}
        print(f"  [{hk}] n_tok={len(by_hand[hk]):5d} | R1={len(r1)}, R2={len(r2)}, R3={len(r3)}")

    ring_audit = {}
    ring_names = {"R1": "Ring1_Prefix_18", "R2": "Ring2_Stem_72", "R3": "Ring3_Suffix_18"}
    for rk in ("R1", "R2", "R3"):
        s1, s2, s3 = wheels["H1"][rk], wheels["H2"][rk], wheels["H3"][rk]
        core3 = s1 & s2 & s3
        curA_only = s1 - (s2 | s3)
        curB_shared_only = (s2 & s3) - s1
        M = len(cand[rk])
        K = len(s1)
        n_draw = len(s2)
        k_12 = len(s1 & s2)
        k_13 = len(s1 & s3)
        k_23 = len(s2 & s3)
        p_12 = float(hypergeom.sf(k_12 - 1, M, K, n_draw))
        p_13 = float(hypergeom.sf(k_13 - 1, M, K, len(s3)))
        p_23 = float(hypergeom.sf(k_23 - 1, M, len(s2), len(s3)))

        # Token mass of the 3-way core on each scribe (using each scribe's own longest-match parse)
        core_mass = {}
        idx = {"R1": 0, "R2": 1, "R3": 2}[rk]
        for hk in ("H1", "H2", "H3"):
            r1_s = sorted([p for p in wheels[hk]["R1"] if p], key=len, reverse=True)
            r3_s = sorted([s for s in wheels[hk]["R3"] if s], key=len, reverse=True)
            hits = sum(1 for w in by_hand[hk] if strip_with_rings(w, r1_s, r3_s)[idx] in core3)
            core_mass[hk] = round(100.0 * hits / max(len(by_hand[hk]), 1), 2)

        ring_audit[rk] = {
            "label": ring_names[rk],
            "universe_size": M,
            "ring_size": len(s1),
            "h1_cap_h2": k_12,
            "h1_cap_h3": k_13,
            "h2_cap_h3": k_23,
            "jaccard_h1_h2": round(jaccard(s1, s2), 3),
            "jaccard_h1_h3": round(jaccard(s1, s3), 3),
            "jaccard_h2_h3": round(jaccard(s2, s3), 3),
            "hypergeom_p_h1_h2": p_12,
            "hypergeom_p_h1_h3": p_13,
            "hypergeom_p_h2_h3": p_23,
            "core3_count": len(core3),
            "core3_pct_of_ring": round(100.0 * len(core3) / max(len(s1), 1), 1),
            "core3_token_mass_pct": core_mass,
            "core3_slots": sorted(core3),
            "curA_only_slots": sorted(curA_only),
            "curB_shared_only_slots": sorted(curB_shared_only),
        }
        print(
            f"  [{ring_names[rk]:15s}] U={M:4d} | H1∩H2={k_12:2d} (p={p_12:.2e}) | "
            f"H1∩H3={k_13:2d} (p={p_13:.2e}) | H2∩H3={k_23:2d} (p={p_23:.2e}) | "
            f"3-Way Core={len(core3):2d}/{len(s1)} ({100*len(core3)/len(s1):5.1f}%, "
            f"TokMass H1={core_mass['H1']:.1f}% H2={core_mass['H2']:.1f}% H3={core_mass['H3']:.1f}%)"
        )
        if rk in ("R1", "R3"):
            print(f"      CurA-only: {sorted(curA_only)} | CurB-shared-only: {sorted(curB_shared_only)}")

    # Combined 3-way invariant core coverage across all H1+H2+H3 tokens
    c_r1, c_r2, c_r3 = set(ring_audit["R1"]["core3_slots"]), set(ring_audit["R2"]["core3_slots"]), set(ring_audit["R3"]["core3_slots"])
    core_gv = {p + st + s for p in c_r1 for st in c_r2 for s in c_r3}
    core_exact_by_h = {}
    for hk in ("H1", "H2", "H3"):
        hits = sum(1 for w in by_hand[hk] if w in core_gv)
        core_exact_by_h[hk] = round(100.0 * hits / max(len(by_hand[hk]), 1), 2)
    print(f"  3-Way Invariant Core ({len(c_r1)}x{len(c_r2)}x{len(c_r3)}={len(c_r1)+len(c_r2)+len(c_r3)} slots) Exact Token Mass: {core_exact_by_h}")

    res = {
        "experiment": "Exp842_Ring_By_Ring_H1_H2_H3_K108_Volvelle_Slot_Overlap",
        "scribe_token_counts": {k: len(v) for k, v in by_hand.items()},
        "rings": ring_audit,
        "core3_total_slots": len(c_r1) + len(c_r2) + len(c_r3),
        "core3_exact_token_mass_by_scribe_pct": core_exact_by_h,
    }
    out_p = ROOT / "results/exp842_ring_by_ring_h1_h2_h3_k108_volvelle_slot_overlap.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp842()
