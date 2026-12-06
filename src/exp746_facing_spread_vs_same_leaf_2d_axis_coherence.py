#!/usr/bin/env python3
"""
Exp746 (Solid 1): Facing Two-Page Spread (fNv <-> f(N+1)r) vs Same-Leaf 2D Axis Coherence
=========================================================================================
Exp743 showed folio 2D (V:a, -l) coordinates cluster on the same leaf (R/V d2D=1.062 vs
non-conjoint 1.223, p=0.0384) while conjoint parchment sheets are NULL (p=0.754). Here we
test open two-page facing spreads (fNv <-> f(N+1)r within the same quire, scribe & dialect)
to determine whether the 2D coordinate is continuous across open spreads or leaf-bound!
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp739_unified_2x2_elemental_humoral_axis_test_across_4_sections import axis_scores


def parse_fol_num_side(fol: str) -> tuple[int, str] | None:
    m = re.match(r"^f(\d+)([rv])$", fol)
    if not m:
        return None
    return int(m.group(1)), m.group(2)


def run_exp746() -> dict:
    print("=== Exp746: Facing Spread (fNv <-> f(N+1)r) vs Same-Leaf 2D Axis Coherence ===")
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
            }

    all_va = np.array([v["va"] for v in coords.values()])
    all_vl = np.array([v["vl"] for v in coords.values()])
    mu_a, sd_a = float(all_va.mean()), float(all_va.std())
    mu_l, sd_l = float(all_vl.mean()), float(all_vl.std())
    for v in coords.values():
        v["za"] = (v["va"] - mu_a) / max(sd_a, 1e-6)
        v["zl"] = (v["vl"] - mu_l) / max(sd_l, 1e-6)

    fols = sorted(coords.keys())
    rv_d, face_d, dist_d = [], [], []
    for i in range(len(fols)):
        c1 = coords[fols[i]]
        for j in range(i + 1, len(fols)):
            c2 = coords[fols[j]]
            if c1["Q"] != c2["Q"] or c1["H"] != c2["H"] or c1["L"] != c2["L"] or c1["Q"] == "?":
                continue
            d2 = float(np.hypot(c1["za"] - c2["za"], c1["zl"] - c2["zl"]))
            if c1["fnum"] == c2["fnum"]:
                rv_d.append(d2)
            elif (c1["side"] == "v" and c2["side"] == "r" and c2["fnum"] == c1["fnum"] + 1) or (
                c2["side"] == "v" and c1["side"] == "r" and c1["fnum"] == c2["fnum"] + 1
            ):
                face_d.append(d2)
            else:
                dist_d.append(d2)

    _, p_face = mannwhitneyu(face_d, dist_d, alternative="less")
    _, p_rv = mannwhitneyu(rv_d, dist_d, alternative="less")
    _, p_rv_vs_face = mannwhitneyu(rv_d, face_d, alternative="two-sided")

    print(f"  Same-Leaf R/V (n={len(rv_d):2d}): d2D={np.mean(rv_d):.3f} vs Distant {np.mean(dist_d):.3f} (MW p={p_rv:.4f})")
    print(f"  Facing Spread (n={len(face_d):2d}): d2D={np.mean(face_d):.3f} vs Distant {np.mean(dist_d):.3f} (MW p={p_face:.4f})")
    print(f"  Same-Leaf vs Facing Spread: MW p={p_rv_vs_face:.4f}")

    out = {
        "experiment": "Exp746_Facing_Spread_vs_SameLeaf_2D_Axis_Coherence",
        "n_pairs": {"same_leaf_rv": len(rv_d), "facing_spread": len(face_d), "same_quire_distant": len(dist_d)},
        "same_leaf_rv_mean": round(float(np.mean(rv_d)), 3),
        "facing_spread_mean": round(float(np.mean(face_d)), 3),
        "distant_mean": round(float(np.mean(dist_d)), 3),
        "rv_vs_distant_p": float(p_rv),
        "facing_vs_distant_p": float(p_face),
        "rv_vs_facing_p": float(p_rv_vs_face),
        "summary": {
            "rv_mean": round(float(np.mean(rv_d)), 3),
            "facing_mean": round(float(np.mean(face_d)), 3),
            "distant_mean": round(float(np.mean(dist_d)), 3),
            "facing_vs_distant_p": float(p_face),
            "rv_vs_distant_p": float(p_rv),
        },
        "historical_plaintext_words_claimed": 0,
    }
    (ROOT / "results/exp746_facing_spread_vs_same_leaf_2d_axis_coherence.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp746()
