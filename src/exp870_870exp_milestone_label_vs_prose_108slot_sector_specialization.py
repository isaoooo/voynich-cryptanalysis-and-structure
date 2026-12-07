#!/usr/bin/env python3
"""
Exp870 (Solid 2 — 870-Experiment Milestone, Track A): Complete 108-Slot
Volvelle Sector Specialization Audit (ALL Physical Diagram Labels vs ALL Prose)
=============================================================================
Exp849 proved that ALL Physical Diagram Labels (Circular + Non-Circular) sit
on the Dry Label Pole (80.6% vs Prose 56.4%, OR=3.21, p=8.76e-32).

Here we audit EVERY SINGLE SLOT of MS 408's canonical 108-slot (18x72x18)
concentric volvelle comparing ALL Physical Diagram Labels (Class L) vs ALL
Linear Prose (Class P):
  1. Per-slot two-sided Fisher exact test + Benjamini-Hochberg FDR (q < 0.05)
     separately for Ring 1 (18 prefixes), Ring 2 (72 stems), and Ring 3
     (18 suffixes).
  2. Partition all 108 wheel slots into:
       - Label-Specialized Sectors (OR > 1.5, q < 0.05)
       - Prose-Specialized Sectors (OR < 0.67, q < 0.05)
       - Shared / Neutral Wheel Sectors
  3. Ring-level Chi-square contingency test (Cramer's V) and Spearman rank
     correlation of slot usage between Class L and Class P.
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import chi2_contingency, fisher_exact, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    q = np.zeros(m, dtype=float)
    prev = 1.0
    for rank_rev, idx in enumerate(order[::-1]):
        rank = m - rank_rev
        val = min(prev, pvals[idx] * m / rank)
        q[idx] = val
        prev = val
    return [float(x) for x in q]


def run_exp870() -> dict:
    print("=== Exp870 (Solid 2 — 870-Exp Milestone, Track A): 108-Slot Label vs Prose Sector Specialization ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_ws = [t.word for r in lines for t in r.tokens]
    r1_set, r2_set, r3_set, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    lab_ws = [t.word for r in lines if r.locus_class == "L" for t in r.tokens]
    prs_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens]

    lab_tr = [strip_with_rings(w, r1_s, r3_s) for w in lab_ws]
    prs_tr = [strip_with_rings(w, r1_s, r3_s) for w in prs_ws]

    rings = [
        ("R1_Prefix_18", sorted(r1_set), 0),
        ("R2_Stem_72", sorted(r2_set), 1),
        ("R3_Suffix_18", sorted(r3_set), 2),
    ]

    ring_reports = {}
    total_lab_spec = 0
    total_prs_spec = 0
    total_sig = 0

    for rname, slots, idx in rings:
        c_lab = Counter(t[idx] for t in lab_tr)
        c_prs = Counter(t[idx] for t in prs_tr)
        n_lab = len(lab_tr)
        n_prs = len(prs_tr)

        rows = []
        pvals = []
        table = []
        for s in slots:
            a = c_lab[s]
            b = n_lab - a
            c = c_prs[s]
            d = n_prs - c
            orr, pv = fisher_exact([[a, b], [c, d]])
            pvals.append(float(pv))
            table.append([a, c])
            rows.append({
                "slot": s if s != "" else "<EMPTY>",
                "lab_n": a,
                "lab_pct": round(100.0 * a / max(n_lab, 1), 2),
                "prs_n": c,
                "prs_pct": round(100.0 * c / max(n_prs, 1), 2),
                "odds_ratio": round(float(orr), 3) if np.isfinite(orr) else 999.0,
                "p": float(pv),
            })

        qs = bh_fdr(pvals)
        lab_spec, prs_spec = [], []
        for row, qv in zip(rows, qs):
            row["q_bh"] = round(qv, 6)
            if qv < 0.05 and row["odds_ratio"] > 1.5:
                row["sector"] = "LABEL_SPECIALIZED"
                lab_spec.append(row)
            elif qv < 0.05 and row["odds_ratio"] < (1.0 / 1.5):
                row["sector"] = "PROSE_SPECIALIZED"
                prs_spec.append(row)
            else:
                row["sector"] = "SHARED_OR_NEUTRAL"

        # Chi-square on slots with non-zero sum
        nz_tab = [row_t for row_t in table if sum(row_t) > 0]
        chi2, p_chi, dof, _ = chi2_contingency(nz_tab)
        n_tot = sum(sum(x) for x in nz_tab)
        cramer_v = float(np.sqrt(chi2 / max(n_tot, 1)))
        rho, p_rho = spearmanr([r["lab_n"] for r in rows], [r["prs_n"] for r in rows])

        lab_spec.sort(key=lambda x: x["odds_ratio"], reverse=True)
        prs_spec.sort(key=lambda x: x["odds_ratio"])

        n_sig = sum(1 for r in rows if r["q_bh"] < 0.05)
        total_sig += n_sig
        total_lab_spec += len(lab_spec)
        total_prs_spec += len(prs_spec)

        ring_reports[rname] = {
            "n_slots": len(slots),
            "n_fdr_sig": n_sig,
            "n_label_specialized": len(lab_spec),
            "n_prose_specialized": len(prs_spec),
            "n_shared_neutral": len(slots) - len(lab_spec) - len(prs_spec),
            "chi2": round(float(chi2), 2),
            "dof": int(dof),
            "p_chi2": float(p_chi),
            "cramer_v": round(cramer_v, 4),
            "spearman_r_lab_vs_prs": round(float(rho), 4),
            "spearman_p": float(p_rho),
            "top_label_specialized": lab_spec[:6],
            "top_prose_specialized": prs_spec[:6],
            "all_slots": rows,
        }
        top_l_str = ", ".join(f"{x['slot']}({x['odds_ratio']:.2f}x)" for x in lab_spec[:4])
        top_p_str = ", ".join(f"{x['slot']}({x['odds_ratio']:.2f}x)" for x in prs_spec[:4])
        print(
            f"  [{rname:12s}] chi2={chi2:7.1f} V={cramer_v:.3f} p={p_chi:.2e} | "
            f"LabSpec={len(lab_spec):2d} PrsSpec={len(prs_spec):2d} | rho={rho:+.3f}"
        )
        print(f"    Top Label-Spec: {top_l_str}")
        print(f"    Top Prose-Spec: {top_p_str}")

    out = {
        "experiment": "Exp870_870Exp_Milestone_Label_vs_Prose_108Slot_Sector_Specialization",
        "n_label_tokens": len(lab_ws),
        "n_prose_tokens": len(prs_ws),
        "total_slots_audited": 108,
        "total_fdr_significant_slots": total_sig,
        "total_label_specialized_slots": total_lab_spec,
        "total_prose_specialized_slots": total_prs_spec,
        "total_shared_neutral_slots": 108 - total_lab_spec - total_prs_spec,
        "rings": ring_reports,
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp870_870exp_milestone_label_vs_prose_108slot_sector_specialization.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp870()
