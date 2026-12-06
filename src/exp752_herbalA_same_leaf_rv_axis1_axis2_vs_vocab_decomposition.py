#!/usr/bin/env python3
"""
Exp752 (Solid 1): Decomposing Herbal-A Same-Leaf (R/V) Coherence Into
Axis 1 (V:a), Axis 2 (-l), and Peeled Content-Stem Vocabulary Jaccard
=====================================================================
Exp749 showed that even in single-plant Herbal-A (42 leaves, each side
depicting a different plant), the recto and verso of the same physical leaf
cohere on the 2D (V:a, -l) plane (p=0.0139). Here we decompose that leaf-level
coherence into 3 independent channels:
  1. Axis 1 (V:a) distance |za_1 - za_2|
  2. Axis 2 (-l) distance |zl_1 - zl_2|
  3. Peeled content-stem (NoTop30, len>=3) Jaccard similarity Jacc(R, V)
to determine whether recto/verso share a morphological dial or plant vocabulary!
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split
from exp739_unified_2x2_elemental_humoral_axis_test_across_4_sections import axis_scores
from exp746_facing_spread_vs_same_leaf_2d_axis_coherence import parse_fol_num_side


def run_exp752() -> dict:
    print("=== Exp752: Herbal-A Same-Leaf (R/V) Decomposition — Axis 1 (V:a) vs Axis 2 (-l) vs Content Vocab ===")
    lines, _, meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_words = defaultdict(list)
    all_stems = Counter()
    for r in lines:
        if r.locus_class == "P" and r.tokens:
            ws = [t.word for t in r.tokens]
            fol_words[r.folio].extend(ws)
            for w in ws:
                all_stems[ms_split(w)[0]] += 1
    top30 = {w for w, _ in all_stems.most_common(30)}

    coords = {}
    for fol, ws in fol_words.items():
        ps = parse_fol_num_side(fol)
        m = meta.get(fol, {})
        if not ps or len(ws) < 40 or m.get("I") != "H" or m.get("L") != "A":
            continue
        va, vl, na, nl = axis_scores(ws)
        if na >= 10 and nl >= 8:
            st_set = {ms_split(w)[0] for w in ws if ms_split(w)[0] not in top30 and len(ms_split(w)[0]) >= 3}
            coords[fol] = {
                "va": va,
                "vl": vl,
                "fnum": ps[0],
                "Q": m.get("Q", "?"),
                "H": m.get("H", "?"),
                "stems": st_set,
            }

    all_va = np.array([v["va"] for v in coords.values()])
    all_vl = np.array([v["vl"] for v in coords.values()])
    mu_a, sd_a = float(all_va.mean()), float(all_va.std())
    mu_l, sd_l = float(all_vl.mean()), float(all_vl.std())
    for v in coords.values():
        v["za"] = (v["va"] - mu_a) / max(sd_a, 1e-6)
        v["zl"] = (v["vl"] - mu_l) / max(sd_l, 1e-6)

    fols = sorted(coords.keys())
    rv_a, ds_a, rv_l, ds_l, rv_j, ds_j = [], [], [], [], [], []
    for i in range(len(fols)):
        c1 = coords[fols[i]]
        for j in range(i + 1, len(fols)):
            c2 = coords[fols[j]]
            if c1["Q"] != c2["Q"] or c1["H"] != c2["H"] or c1["Q"] == "?":
                continue
            da = abs(c1["za"] - c2["za"])
            dl = abs(c1["zl"] - c2["zl"])
            u = len(c1["stems"] | c2["stems"])
            jc = len(c1["stems"] & c2["stems"]) / max(u, 1)
            if c1["fnum"] == c2["fnum"]:
                rv_a.append(da)
                rv_l.append(dl)
                rv_j.append(jc)
            else:
                ds_a.append(da)
                ds_l.append(dl)
                ds_j.append(jc)

    _, p_a = mannwhitneyu(rv_a, ds_a, alternative="less")
    _, p_l = mannwhitneyu(rv_l, ds_l, alternative="less")
    _, p_j = mannwhitneyu(rv_j, ds_j, alternative="greater")

    print(f"  Herbal-A Same-Leaf R/V (n={len(rv_a)}) vs Same-Quire Distant (n={len(ds_a)}):")
    print(f"    Axis 1 (V:a) |dz|: R/V={np.mean(rv_a):.3f} vs Dist={np.mean(ds_a):.3f} (MW p={p_a:.4f})")
    print(f"    Axis 2 (-l)  |dz|: R/V={np.mean(rv_l):.3f} vs Dist={np.mean(ds_l):.3f} (MW p={p_l:.4f})")
    print(f"    Content Vocab Jacc: R/V={np.mean(rv_j):.4f} vs Dist={np.mean(ds_j):.4f} (MW p={p_j:.4f})")

    out = {
        "experiment": "Exp752_HerbalA_SameLeaf_RV_Axis1_Axis2_vs_Vocab_Decomposition",
        "n_rv": len(rv_a),
        "n_dist": len(ds_a),
        "channels": {
            "Axis1_Va_abs_dz": {"rv_mean": round(float(np.mean(rv_a)), 4), "dist_mean": round(float(np.mean(ds_a)), 4), "mw_p": float(p_a)},
            "Axis2_L_abs_dz": {"rv_mean": round(float(np.mean(rv_l)), 4), "dist_mean": round(float(np.mean(ds_l)), 4), "mw_p": float(p_l)},
            "Content_Vocab_Jaccard": {"rv_mean": round(float(np.mean(rv_j)), 4), "dist_mean": round(float(np.mean(ds_j)), 4), "mw_p": float(p_j)},
        },
        "summary": {
            "axis1_va_p": float(p_a),
            "axis2_l_p": float(p_l),
            "vocab_jacc_p": float(p_j),
        },
        "historical_plaintext_words_claimed": 0,
    }
    (ROOT / "results/exp752_herbalA_same_leaf_rv_axis1_axis2_vs_vocab_decomposition.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp752()
