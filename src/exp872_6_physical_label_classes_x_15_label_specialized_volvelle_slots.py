#!/usr/bin/env python3
"""
Exp872 (Solid 1 — Track A): 6 Physical Diagram Label Classes x 15
Label-Specialized Volvelle Slots Contingency & Circular-vs-NonCircular Audit
=============================================================================
Exp870 audited all 108 volvelle slots (Class L Labels vs Class P Prose) and
isolated 15 Label-Specialized slots (5 R1 prefixes, 7 R2 stems, 3 R3 suffixes).

Here we project ALL 6 physical diagram label classes of MS 408 onto those
exact 15 Label-Specialized slots:
  - Non-Circular Diagrams: @Lf (Pharma Plants), @Lc (Pharma Jars),
                           @Lt (Balneo Tubes), @Ln (Balneo Nymphs)
  - Circular Diagrams:     @Lz (Zodiac Nymphs), @Ls (Astro/Lunar Stars)

Tests:
  1. 6 Physical Label Classes x 15 Label-Specialized Slots contingency
     chi-square & Cramer's V.
  2. Non-Circular (@Lf/@Lc/@Lt/@Ln) vs Circular (@Lz/@Ls) enrichment across
     each of the 15 Label-Specialized slots (Fisher exact + BH-FDR).
  3. Dominant physical diagram class driving each of the 15 slots.
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import chi2_contingency, fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)
from exp870_870exp_milestone_label_vs_prose_108slot_sector_specialization import bh_fdr

CLASSES_6 = ["Lf", "Lc", "Lt", "Ln", "Lz", "Ls"]
NON_CIRC = {"Lf", "Lc", "Lt", "Ln"}
CIRC = {"Lz", "Ls"}


def run_exp872() -> dict:
    print("=== Exp872 (Solid 1 — Track A): 6 Physical Label Classes x 15 Label-Specialized Wheel Slots ===")
    r870 = json.loads(
        (ROOT / "results/exp870_870exp_milestone_label_vs_prose_108slot_sector_specialization.json").read_text(encoding="utf-8")
    )
    lab_slots = []
    for rkey, ring_idx in [("R1_Prefix_18", 0), ("R2_Stem_72", 1), ("R3_Suffix_18", 2)]:
        for row in r870["rings"][rkey]["all_slots"]:
            if row["sector"] == "LABEL_SPECIALIZED":
                raw_s = "" if row["slot"] == "<EMPTY>" else row["slot"]
                lab_slots.append((rkey[:2], ring_idx, row["slot"], raw_s))
    print(f"  Loaded {len(lab_slots)} Label-Specialized slots from Exp870.")

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_ws = [t.word for r in lines for t in r.tokens]
    r1_set, r2_set, r3_set, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    cls_triples = defaultdict(list)
    for r in lines:
        if r.locus_class != "L" or not r.tokens:
            continue
        lc = re.sub(r"^[@+*=~&]+", "", r.locus_type)
        if lc in CLASSES_6:
            for t in r.tokens:
                cls_triples[lc].append(strip_with_rings(t.word, r1_s, r3_s))

    cls_counts = {c: len(cls_triples[c]) for c in CLASSES_6}
    print(f"  Label token counts: {cls_counts}")

    # Build 6 x 15 count matrix
    mat = np.zeros((len(CLASSES_6), len(lab_slots)), dtype=int)
    for ci, c in enumerate(CLASSES_6):
        ts = cls_triples[c]
        for si, (rk, ridx, slbl, raw_s) in enumerate(lab_slots):
            mat[ci, si] = sum(1 for tr in ts if tr[ridx] == raw_s)

    # Drop any all-zero columns (if any) for chi2
    col_sums = mat.sum(axis=0)
    nz_cols = col_sums > 0
    mat_nz = mat[:, nz_cols]
    chi2, p_chi2, dof, _ = chi2_contingency(mat_nz)
    n_tot = int(mat_nz.sum())
    cramer_v = float(np.sqrt(chi2 / max(n_tot * (min(mat_nz.shape) - 1), 1)))
    print(f"  6-Class x 15-Slot Matrix: chi2={chi2:.2f}, dof={dof}, V={cramer_v:.4f}, p={p_chi2:.2e}")

    # Circular vs Non-Circular per slot
    n_nc = sum(cls_counts[c] for c in NON_CIRC)
    n_ci = sum(cls_counts[c] for c in CIRC)
    slot_rows = []
    pvals = []
    for si, (rk, ridx, slbl, raw_s) in enumerate(lab_slots):
        a_ci = sum(int(mat[CLASSES_6.index(c), si]) for c in CIRC)
        b_ci = n_ci - a_ci
        c_nc = sum(int(mat[CLASSES_6.index(c), si]) for c in NON_CIRC)
        d_nc = n_nc - c_nc
        orr, pv = fisher_exact([[a_ci, b_ci], [c_nc, d_nc]])
        pvals.append(float(pv))
        # Normalized rate per class to find dominant physical class
        rates = {c: round(100.0 * int(mat[CLASSES_6.index(c), si]) / max(cls_counts[c], 1), 2) for c in CLASSES_6}
        dom_cls = max(CLASSES_6, key=lambda c: rates[c])
        slot_rows.append({
            "ring": rk,
            "slot": slbl,
            "circ_n": a_ci,
            "circ_pct": round(100.0 * a_ci / max(n_ci, 1), 2),
            "noncirc_n": c_nc,
            "noncirc_pct": round(100.0 * c_nc / max(n_nc, 1), 2),
            "circ_vs_noncirc_or": round(float(orr), 3) if np.isfinite(orr) else 999.0,
            "p": float(pv),
            "dominant_class": dom_cls,
            "dominant_rate_pct": rates[dom_cls],
            "rates_by_class_pct": rates,
        })

    qs = bh_fdr(pvals)
    n_fdr_sig = 0
    for row, qv in zip(slot_rows, qs):
        row["q_bh"] = round(qv, 6)
        if qv < 0.05:
            n_fdr_sig += 1
        tag = "CIRC" if (qv < 0.05 and row["circ_vs_noncirc_or"] > 1.0) else ("NONC" if (qv < 0.05 and row["circ_vs_noncirc_or"] < 1.0) else "BOTH")
        row["circ_bias"] = tag
        print(
            f"    [{row['ring']}:{row['slot']:6s}] Circ={row['circ_pct']:5.2f}% vs NonC={row['noncirc_pct']:5.2f}% "
            f"OR={row['circ_vs_noncirc_or']:5.2f} q={row['q_bh']:.4f} [{tag:4s}] | #1={row['dominant_class']} ({row['dominant_rate_pct']:.1f}%)"
        )

    out = {
        "experiment": "Exp872_6_Physical_Label_Classes_x_15_Label_Specialized_Volvelle_Slots",
        "class_token_counts": cls_counts,
        "n_label_specialized_slots": len(lab_slots),
        "matrix_6x15_chi2": round(float(chi2), 2),
        "matrix_6x15_dof": int(dof),
        "matrix_6x15_cramer_v": round(cramer_v, 4),
        "matrix_6x15_p": float(p_chi2),
        "n_circ_vs_noncirc_fdr_sig": n_fdr_sig,
        "slots": slot_rows,
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp872_6_physical_label_classes_x_15_label_specialized_volvelle_slots.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp872()
