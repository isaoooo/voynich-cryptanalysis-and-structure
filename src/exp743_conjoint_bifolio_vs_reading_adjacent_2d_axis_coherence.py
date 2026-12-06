#!/usr/bin/env python3
"""
Exp743 (Solid 1): Conjoint Bifolio vs Same-Quire Non-Conjoint Coherence of Folio 2D Axes
========================================================================================
Exp741 proved every individual folio has a reproducible 2D (V:a, -l) coordinate across 173
folios (Axis 1 r=+0.769 p=4.1e-35; Axis 2 r=+0.671 p=5.9e-24). Here we test whether those
2D coordinates cluster on the SAME physical parchment sheet (conjoint bifolio (Q, B) within
the same quire & scribe) vs non-conjoint folios in the same quire & scribe, plus Recto vs
Verso of the exact same leaf!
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


def leaf_id(fol: str) -> str:
    return fol.rstrip("rv0123456789") if fol.endswith(("r", "v")) else fol[:-1]


def run_exp743() -> dict:
    print("=== Exp743: Conjoint Bifolio vs Same-Quire Non-Conjoint Coherence of Folio 2D Axes ===")
    lines, _, meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_words = defaultdict(list)
    for r in lines:
        if r.locus_class == "P" and r.tokens:
            fol_words[r.folio].extend(t.word for t in r.tokens)

    coords = {}
    for fol, ws in fol_words.items():
        if len(ws) < 40:
            continue
        va, vl, na, nl = axis_scores(ws)
        if na >= 10 and nl >= 8:
            m = meta.get(fol, {})
            coords[fol] = {
                "va": va,
                "vl": vl,
                "Q": m.get("Q", "?"),
                "B": m.get("B", "?"),
                "H": m.get("H", "?"),
                "L": m.get("L", "?"),
                "leaf": fol[:-1] if fol[-1] in ("r", "v") else fol,
            }

    # Standardize va and vl for 2D distance
    all_va = np.array([v["va"] for v in coords.values()])
    all_vl = np.array([v["vl"] for v in coords.values()])
    mu_a, sd_a = float(all_va.mean()), float(all_va.std())
    mu_l, sd_l = float(all_vl.mean()), float(all_vl.std())
    for v in coords.values():
        v["za"] = (v["va"] - mu_a) / max(sd_a, 1e-6)
        v["zl"] = (v["vl"] - mu_l) / max(sd_l, 1e-6)

    fols = sorted(coords.keys())
    rv_d2, conj_d2, nonc_d2 = [], [], []
    rv_da, conj_da, nonc_da = [], [], []
    rv_dl, conj_dl, nonc_dl = [], [], []

    for i in range(len(fols)):
        f1 = fols[i]
        c1 = coords[f1]
        for j in range(i + 1, len(fols)):
            f2 = fols[j]
            c2 = coords[f2]
            if c1["Q"] != c2["Q"] or c1["H"] != c2["H"] or c1["L"] != c2["L"] or c1["Q"] == "?":
                continue
            da = abs(c1["va"] - c2["va"])
            dl = abs(c1["vl"] - c2["vl"])
            d2 = float(np.hypot(c1["za"] - c2["za"], c1["zl"] - c2["zl"]))
            if c1["leaf"] == c2["leaf"]:
                rv_d2.append(d2)
                rv_da.append(da)
                rv_dl.append(dl)
            elif c1["B"] == c2["B"] and c1["B"] != "?":
                conj_d2.append(d2)
                conj_da.append(da)
                conj_dl.append(dl)
            else:
                nonc_d2.append(d2)
                nonc_da.append(da)
                nonc_dl.append(dl)

    _, p_conj_d2 = mannwhitneyu(conj_d2, nonc_d2, alternative="less")
    _, p_conj_da = mannwhitneyu(conj_da, nonc_da, alternative="less")
    _, p_conj_dl = mannwhitneyu(conj_dl, nonc_dl, alternative="less")
    _, p_rv_d2 = mannwhitneyu(rv_d2, nonc_d2, alternative="less")

    print(
        f"  Same-Leaf R/V (n={len(rv_d2):3d}): 2D={np.mean(rv_d2):.3f} vs NonConj {np.mean(nonc_d2):.3f} (MW p={p_rv_d2:.2e})"
    )
    print(
        f"  Conjoint Bifolio (n={len(conj_d2):3d} vs {len(nonc_d2):4d} same-Q/H/L): "
        f"2D={np.mean(conj_d2):.3f} vs {np.mean(nonc_d2):.3f} (p={p_conj_d2:.2e}) | "
        f"|dVa|={np.mean(conj_da):.2f} vs {np.mean(nonc_da):.2f} (p={p_conj_da:.2e}) | "
        f"|d-l|={np.mean(conj_dl):.2f} vs {np.mean(nonc_dl):.2f} (p={p_conj_dl:.2e})"
    )

    out = {
        "experiment": "Exp743_Conjoint_Bifolio_vs_ReadingAdjacent_2D_Axis_Coherence",
        "n_folios_with_2d": len(coords),
        "n_pairs": {"same_leaf_rv": len(rv_d2), "conjoint_bifolio": len(conj_d2), "same_quire_nonconjoint": len(nonc_d2)},
        "same_leaf_rv_2d_mean": round(float(np.mean(rv_d2)), 3),
        "conjoint_2d_mean": round(float(np.mean(conj_d2)), 3),
        "nonconjoint_2d_mean": round(float(np.mean(nonc_d2)), 3),
        "rv_vs_nonconj_2d_p": float(p_rv_d2),
        "conj_vs_nonconj_2d_p": float(p_conj_d2),
        "conj_vs_nonconj_va_p": float(p_conj_da),
        "conj_vs_nonconj_l_p": float(p_conj_dl),
        "summary": {
            "conj_2d_mean": round(float(np.mean(conj_d2)), 3),
            "nonconj_2d_mean": round(float(np.mean(nonc_d2)), 3),
            "conj_2d_p": float(p_conj_d2),
            "conj_va_p": float(p_conj_da),
            "conj_l_p": float(p_conj_dl),
            "rv_2d_p": float(p_rv_d2),
        },
        "historical_plaintext_words_claimed": 0,
    }
    (ROOT / "results/exp743_conjoint_bifolio_vs_reading_adjacent_2d_axis_coherence.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp743()
