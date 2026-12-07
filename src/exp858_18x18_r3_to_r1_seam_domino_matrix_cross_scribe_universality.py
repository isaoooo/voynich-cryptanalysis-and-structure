#!/usr/bin/env python3
"""
Exp858 (Solid 2 — Track B): Cross-Scribe Universality of the 18x18
Ring-3(t) -> Ring-1(t+1) Seam Domino Transition Matrix (H1 vs H2 vs H3)
=============================================================================
Exp854 proved that R3(t) -> R1(t+1) is the #1 within-line domino channel
(+0.1540b, z=+275.34, collapsing to 8.7% retention at line wraps).

Here we extract the exact 18x18 R3(t) -> R1(t+1) within-line PMI matrix
INDEPENDENTLY for H1 (Currier A), H2 (Currier B), and H3 (Currier B) on the
global 108-slot volvelle and test:
  1. Pairwise cross-scribe Spearman r & p (H1 vs H2, H1 vs H3, H2 vs H3)
     and PMI sign-agreement (%) across all powered (R3, R1) pairs.
  2. Universal Scribe-Invariant Seam Rules: Top-6 Attractors (PMI > 0 in all
     3 scribes) and Top-6 Repellors (PMI < 0 in all 3 scribes).
Zero historical plaintext words are claimed.
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings


def run_exp858() -> dict:
    print("=== Exp858 (Solid 2 — Track B): Cross-Scribe 18x18 R3(t)->R1(t+1) Seam Domino Matrix ===")
    lines, _, meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_ws = [t.word for r in lines for t in r.tokens]
    r1_list, _, r3_list, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_list if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_list if s], key=len, reverse=True)

    pairs_by_h = {h: Counter() for h in ("H1", "H2", "H3")}
    r3_by_h = {h: Counter() for h in ("H1", "H2", "H3")}
    r1_by_h = {h: Counter() for h in ("H1", "H2", "H3")}
    tot_by_h = Counter()

    for r in lines:
        if r.locus_class != "P" or len(r.tokens) < 2:
            continue
        h_raw = meta.get(r.folio, {}).get("H", "?")
        if h_raw not in ("1", "2", "3"):
            continue
        hk = f"H{h_raw}"
        ts = [strip_with_rings(t.word, r1_s, r3_s) for t in r.tokens]
        for j in range(len(ts) - 1):
            s_cur = ts[j][2]
            p_nxt = ts[j + 1][0]
            pairs_by_h[hk][(s_cur, p_nxt)] += 1
            r3_by_h[hk][s_cur] += 1
            r1_by_h[hk][p_nxt] += 1
            tot_by_h[hk] += 1

    # Compute smoothed PMI for all 18x18 pairs per scribe
    pmi_by_h = {h: {} for h in ("H1", "H2", "H3")}
    for hk in ("H1", "H2", "H3"):
        N = tot_by_h[hk]
        for s in r3_list:
            for p in r1_list:
                c_sp = pairs_by_h[hk][(s, p)]
                c_s = r3_by_h[hk][s]
                c_p = r1_by_h[hk][p]
                exp_sp = (c_s * c_p) / max(N, 1)
                if exp_sp >= 5.0:
                    pmi_by_h[hk][(s, p)] = math.log2((c_sp + 0.5) / (exp_sp + 0.5))

    cross = {}
    for a, b in (("H1", "H2"), ("H1", "H3"), ("H2", "H3")):
        shared = sorted(set(pmi_by_h[a].keys()) & set(pmi_by_h[b].keys()))
        va = [pmi_by_h[a][k] for k in shared]
        vb = [pmi_by_h[b][k] for k in shared]
        rv, pv = spearmanr(va, vb)
        sign_agree = 100.0 * sum(1 for x, y in zip(va, vb) if (x >= 0 and y >= 0) or (x < 0 and y < 0)) / max(len(shared), 1)
        cross[f"{a}_vs_{b}"] = {
            "n_powered_cells": len(shared),
            "spearman_r": round(float(rv), 4),
            "p": float(pv),
            "sign_agreement_pct": round(sign_agree, 1),
        }
        print(f"  [{a} vs {b}] powered cells={len(shared):3d} | Spearman r={rv:+.4f} (p={pv:.3e}) | Sign Agree={sign_agree:.1f}%")

    # Universal rules shared by ALL 3 scribes
    shared3 = sorted(set(pmi_by_h["H1"]) & set(pmi_by_h["H2"]) & set(pmi_by_h["H3"]))
    univ_pos, univ_neg = [], []
    for k in shared3:
        vals = [pmi_by_h[h][k] for h in ("H1", "H2", "H3")]
        mean_v = sum(vals) / 3.0
        entry = {"r3": k[0] or "<bare>", "r1": k[1] or "<bare>", "mean_pmi": round(mean_v, 3), "H1": round(vals[0], 2), "H2": round(vals[1], 2), "H3": round(vals[2], 2)}
        if all(v > 0 for v in vals):
            univ_pos.append(entry)
        elif all(v < 0 for v in vals):
            univ_neg.append(entry)
    univ_pos.sort(key=lambda x: x["mean_pmi"], reverse=True)
    univ_neg.sort(key=lambda x: x["mean_pmi"])
    print(f"  3-Way Shared Cells={len(shared3)} | Unanimous Attractors={len(univ_pos)} | Unanimous Repellors={len(univ_neg)}")
    print("  Top-5 Universal Attractors:", [(x["r3"] + "->" + x["r1"], x["mean_pmi"]) for x in univ_pos[:5]])
    print("  Top-5 Universal Repellors:", [(x["r3"] + "->" + x["r1"], x["mean_pmi"]) for x in univ_neg[:5]])

    res = {
        "experiment": "Exp858_18x18_R3_to_R1_Seam_Domino_Matrix_Cross_Scribe_Universality",
        "scribe_pair_counts": dict(tot_by_h),
        "cross_scribe_pmi": cross,
        "n_shared3_cells": len(shared3),
        "n_unanimous_attractors": len(univ_pos),
        "n_unanimous_repellors": len(univ_neg),
        "top6_universal_attractors": univ_pos[:6],
        "top6_universal_repellors": univ_neg[:6],
    }
    out_p = ROOT / "results/exp858_18x18_r3_to_r1_seam_domino_matrix_cross_scribe_universality.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp858()
