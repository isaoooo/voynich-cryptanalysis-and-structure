#!/usr/bin/env python3
"""
Exp749 (Solid 1): Section-Stratified Same-Leaf (R/V) 2D (V:a, -l) Coherence
===========================================================================
Exp746 showed that folio 2D (V:a, -l) coordinates cohere on the same leaf
(R/V d2D=1.067 vs distant 1.226, MW p=0.0406) while facing spreads (p=0.389)
and conjoint bifolia (Exp743 p=0.754) are NULL. Here we stratify the 81 R/V
leaves by section (Herbal-A, Herbal-B, Balneo, Stars) to test whether R/V
coherence is driven by continuous sections (Balneo/Stars) or also holds inside
single-plant Herbal-A leaves!
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp739_unified_2x2_elemental_humoral_axis_test_across_4_sections import axis_scores
from exp746_facing_spread_vs_same_leaf_2d_axis_coherence import parse_fol_num_side


def sec_group(m: dict) -> str:
    p = m.get("I", "?")
    L = m.get("L", "?")
    if p == "H" and L == "A":
        return "Herbal_A"
    if p == "H" and L == "B":
        return "Herbal_B"
    if p == "B":
        return "Balneo"
    if p == "S":
        return "Stars"
    return "Other"


def run_exp749() -> dict:
    print("=== Exp749: Section-Stratified Same-Leaf (R/V) 2D (V:a, -l) Coherence ===")
    lines, _, meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_words = defaultdict(list)
    for r in lines:
        if r.locus_class == "P" and r.tokens:
            fol_words[r.folio].extend(t.word for t in r.tokens)

    coords = {}
    for fol, ws in fol_words.items():
        ps = parse_fol_num_side(fol)
        if not ps or len(ws) < 40:
            continue
        va, vl, na, nl = axis_scores(ws)
        if na >= 10 and nl >= 8:
            m = meta.get(fol, {})
            coords[fol] = {
                "va": va,
                "vl": vl,
                "fnum": ps[0],
                "side": ps[1],
                "Q": m.get("Q", "?"),
                "H": m.get("H", "?"),
                "L": m.get("L", "?"),
                "sec": sec_group(m),
            }

    all_va = np.array([v["va"] for v in coords.values()])
    all_vl = np.array([v["vl"] for v in coords.values()])
    mu_a, sd_a = float(all_va.mean()), float(all_va.std())
    mu_l, sd_l = float(all_vl.mean()), float(all_vl.std())
    for v in coords.values():
        v["za"] = (v["va"] - mu_a) / max(sd_a, 1e-6)
        v["zl"] = (v["vl"] - mu_l) / max(sd_l, 1e-6)

    fols = sorted(coords.keys())
    by_sec_rv = defaultdict(list)
    by_sec_dist = defaultdict(list)
    for i in range(len(fols)):
        c1 = coords[fols[i]]
        for j in range(i + 1, len(fols)):
            c2 = coords[fols[j]]
            if c1["Q"] != c2["Q"] or c1["H"] != c2["H"] or c1["L"] != c2["L"] or c1["sec"] != c2["sec"] or c1["Q"] == "?":
                continue
            d2 = float(np.hypot(c1["za"] - c2["za"], c1["zl"] - c2["zl"]))
            if c1["fnum"] == c2["fnum"]:
                by_sec_rv[c1["sec"]].append(d2)
            else:
                by_sec_dist[c1["sec"]].append(d2)

    results = {}
    for sec in ("Herbal_A", "Herbal_B", "Balneo", "Stars"):
        rv = by_sec_rv[sec]
        ds = by_sec_dist[sec]
        if len(rv) >= 4 and len(ds) >= 10:
            _, p = mannwhitneyu(rv, ds, alternative="less")
            results[sec] = {
                "n_rv": len(rv),
                "n_dist": len(ds),
                "rv_mean": round(float(np.mean(rv)), 3),
                "dist_mean": round(float(np.mean(ds)), 3),
                "diff": round(float(np.mean(rv) - np.mean(ds)), 3),
                "mw_p": float(p),
            }
            print(f"  {sec:10s} (n_rv={len(rv):2d}, n_dist={len(ds):3d}): R/V d2D={np.mean(rv):.3f} vs Dist {np.mean(ds):.3f} (diff={np.mean(rv)-np.mean(ds):+.3f}, MW p={p:.4f})")

    cont_rv = by_sec_rv["Balneo"] + by_sec_rv["Stars"]
    cont_ds = by_sec_dist["Balneo"] + by_sec_dist["Stars"]
    _, p_cont = mannwhitneyu(cont_rv, cont_ds, alternative="less")
    results["Continuous_Balneo_Stars"] = {
        "n_rv": len(cont_rv),
        "n_dist": len(cont_ds),
        "rv_mean": round(float(np.mean(cont_rv)), 3),
        "dist_mean": round(float(np.mean(cont_ds)), 3),
        "diff": round(float(np.mean(cont_rv) - np.mean(cont_ds)), 3),
        "mw_p": float(p_cont),
    }
    print(f"  Continuous B+S (n_rv={len(cont_rv):2d}): R/V d2D={np.mean(cont_rv):.3f} vs Dist {np.mean(cont_ds):.3f} (MW p={p_cont:.4f})")

    out = {
        "experiment": "Exp749_Section_Stratified_SameLeaf_RV_2D_Coherence",
        "sections": results,
        "summary": {
            "herbalA_rv_p": results["Herbal_A"]["mw_p"],
            "herbalA_diff": results["Herbal_A"]["diff"],
            "continuous_bs_rv_p": float(p_cont),
            "continuous_bs_diff": results["Continuous_Balneo_Stars"]["diff"],
        },
        "historical_plaintext_words_claimed": 0,
    }
    (ROOT / "results/exp749_section_stratified_same_leaf_rv_2d_coherence.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp749()
