#!/usr/bin/env python3
"""
Exp761 (Solid 1): Herbal-A Exclusive R/V Shared Content Stems —
Ortho-Echo / Leaf-Turn Cache vs Independent Full-Page Local Vocabulary
======================================================================
Exp759 proved that Scribe-1 Herbal-A same-leaf R/V content-stem sharing
is concentrated 5.85x in HerbalA-Exclusive stems (p=1.1e-5, OR=4.27).

Here we separate TWO competing mechanisms for this 5.85x R/V sharing:
  1. Ortho-Distant Filter: Remove any HerbalA-Exclusive stem within Lev<=2
     of ANY Top-100 MS 408 stem (ruling out typos/variants of common words).
  2. Exact vs Ortho-Close (Lev==1..2) Cross-Leaf Echo: Compare R/V vs Distant
     for exact HerbalA-Exclusive matches AND distinct-stem Lev==1 near-matches.
  3. Spatial Proximity to the Physical Leaf Turn (Recto Bottom -> Verso Top):
     If driven by short-term working memory across flipping the leaf, shared
     HerbalA-Exclusive stems should cluster near the bottom of Recto (y>0.5)
     and top of Verso (y<0.5), yielding recto_y > verso_y.
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split
from exp746_facing_spread_vs_same_leaf_2d_axis_coherence import parse_fol_num_side


def lev(a: str, b: str) -> int:
    if abs(len(a) - len(b)) > 2:
        return 9
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1))
        prev = curr
    return prev[-1]


def run_exp761() -> dict:
    print("=== Exp761 (Solid 1): Herbal-A Exclusive R/V Stems — Ortho-Echo vs Leaf-Turn Cache vs Distinct Vocab ===")
    lines, _, meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    all_stems = Counter()
    non_ha_prose_stems = set()
    fol_lines = defaultdict(list)

    for r in lines:
        m = meta.get(r.folio, {})
        if r.locus_class == "P" and r.tokens:
            ws = [t.word for t in r.tokens]
            fol_lines[r.folio].append(ws)
            for w in ws:
                s = ms_split(w)[0]
                all_stems[s] += 1
                if not (m.get("I") == "H" and m.get("L") == "A"):
                    non_ha_prose_stems.add(s)

    top30 = {w for w, _ in all_stems.most_common(30)}
    top100 = [w for w, _ in all_stems.most_common(100)]

    ha_fols = {}
    for fol, lns in fol_lines.items():
        ps = parse_fol_num_side(fol)
        m = meta.get(fol, {})
        ws = [w for ln in lns for w in ln]
        if not ps or len(ws) < 40 or m.get("I") != "H" or m.get("L") != "A" or m.get("Q", "?") == "?":
            continue
        excl = set()
        excl_pos = defaultdict(list)
        n_ln = len(lns)
        for li, ln in enumerate(lns):
            y_rel = li / max(n_ln - 1, 1) if n_ln > 1 else 0.5
            for w in ln:
                s = ms_split(w)[0]
                if s not in top30 and len(s) >= 3 and s not in non_ha_prose_stems:
                    excl.add(s)
                    excl_pos[s].append(y_rel)
        excl_dist = {s for s in excl if all(lev(s, t) > 2 for t in top100)}
        ha_fols[fol] = {
            "fnum": ps[0], "side": ps[1], "Q": m["Q"], "H": m.get("H", "?"),
            "excl": excl, "excl_dist": excl_dist, "excl_pos": excl_pos,
        }

    fols = sorted(ha_fols.keys())
    rv_pairs, dist_pairs = [], []
    for i in range(len(fols)):
        c1 = ha_fols[fols[i]]
        for j in range(i + 1, len(fols)):
            c2 = ha_fols[fols[j]]
            if c1["Q"] != c2["Q"] or c1["H"] != c2["H"]:
                continue
            if c1["fnum"] == c2["fnum"]:
                # Ensure (recto, verso) ordering
                pair = (fols[i], fols[j]) if c1["side"] == "r" else (fols[j], fols[i])
                rv_pairs.append(pair)
            elif abs(c1["fnum"] - c2["fnum"]) >= 2:
                dist_pairs.append((fols[i], fols[j]))

    def jacc_list(pairs, key):
        vals = []
        for f1, f2 in pairs:
            s1, s2 = ha_fols[f1][key], ha_fols[f2][key]
            u = len(s1 | s2)
            vals.append(len(s1 & s2) / u if u > 0 else 0.0)
        return vals

    rv_all = jacc_list(rv_pairs, "excl")
    d_all = jacc_list(dist_pairs, "excl")
    _, p_all = mannwhitneyu(rv_all, d_all, alternative="greater")

    rv_od = jacc_list(rv_pairs, "excl_dist")
    d_od = jacc_list(dist_pairs, "excl_dist")
    _, p_od = mannwhitneyu(rv_od, d_od, alternative="greater")

    # Distinct-stem Lev==1 near-match rate between Recto & Verso vs Distant
    def lev1_rate(pairs):
        rates = []
        for f1, f2 in pairs:
            s1, s2 = ha_fols[f1]["excl"], ha_fols[f2]["excl"]
            if not s1 or not s2:
                rates.append(0.0)
                continue
            hits = sum(1 for a in s1 for b in s2 if a != b and lev(a, b) == 1)
            rates.append(hits / (len(s1) * len(s2)))
        return rates

    rv_l1 = lev1_rate(rv_pairs)
    d_l1 = lev1_rate(dist_pairs)
    _, p_l1 = mannwhitneyu(rv_l1, d_l1, alternative="greater")

    # Test 3: Leaf-turn spatial proximity (Recto Bottom y -> Verso Top y) for shared HerbalA-Exclusive stems
    r_ys, v_ys, diff_rv = [], [], []
    shared_examples = []
    for fr, fv in rv_pairs:
        sh = ha_fols[fr]["excl"] & ha_fols[fv]["excl"]
        for s in sorted(sh):
            ry = float(np.mean(ha_fols[fr]["excl_pos"][s]))
            vy = float(np.mean(ha_fols[fv]["excl_pos"][s]))
            r_ys.append(ry)
            v_ys.append(vy)
            diff_rv.append(ry - vy)
            shared_examples.append({"leaf": fr[:-1], "stem": s, "recto_y": round(ry, 3), "verso_y": round(vy, 3)})

    p_turn = float(wilcoxon(diff_rv, alternative="greater").pvalue) if len(diff_rv) >= 5 else 1.0

    print(f"  All HerbalA-Exclusive R/V vs Dist: {np.mean(rv_all):.4f} vs {np.mean(d_all):.4f} ({np.mean(rv_all)/max(np.mean(d_all),1e-9):.2f}x, p={p_all:.2e})")
    print(f"  Ortho-Distant (Lev>2 from Top-100): {np.mean(rv_od):.4f} vs {np.mean(d_od):.4f} ({np.mean(rv_od)/max(np.mean(d_od),1e-9):.2f}x, p={p_od:.2e})")
    print(f"  Distinct-Stem Lev==1 Near-Match:    {np.mean(rv_l1):.5f} vs {np.mean(d_l1):.5f} ({np.mean(rv_l1)/max(np.mean(d_l1),1e-9):.2f}x, p={p_l1:.4f})")
    print(f"  Leaf-Turn Spatial Test (n={len(r_ys)} shared excl stems): Recto y={np.mean(r_ys):.3f} | Verso y={np.mean(v_ys):.3f} | Recto-Verso={np.mean(diff_rv):+.3f} (Wilc p_turn={p_turn:.4f})")

    res = {
        "experiment": "Exp761_HerbalA_Exclusive_RV_Stems_Ortho_Echo_vs_Distinct_Vocab",
        "n_rv_pairs": len(rv_pairs),
        "n_dist_pairs": len(dist_pairs),
        "all_herbalA_exclusive": {
            "rv_mean": round(float(np.mean(rv_all)), 5),
            "dist_mean": round(float(np.mean(d_all)), 5),
            "ratio": round(float(np.mean(rv_all) / max(np.mean(d_all), 1e-9)), 3),
            "p": float(p_all),
        },
        "ortho_distant_gt2_from_top100": {
            "rv_mean": round(float(np.mean(rv_od)), 5),
            "dist_mean": round(float(np.mean(d_od)), 5),
            "ratio": round(float(np.mean(rv_od) / max(np.mean(d_od), 1e-9)), 3),
            "p": float(p_od),
        },
        "distinct_stem_lev1_echo": {
            "rv_mean": round(float(np.mean(rv_l1)), 6),
            "dist_mean": round(float(np.mean(d_l1)), 6),
            "ratio": round(float(np.mean(rv_l1) / max(np.mean(d_l1), 1e-9)), 3),
            "p": float(p_l1),
        },
        "leaf_turn_spatial_test": {
            "n_shared_excl_stems": len(r_ys),
            "mean_recto_y": round(float(np.mean(r_ys)), 4) if r_ys else 0.5,
            "mean_verso_y": round(float(np.mean(v_ys)), 4) if v_ys else 0.5,
            "mean_recto_minus_verso": round(float(np.mean(diff_rv)), 4) if diff_rv else 0.0,
            "wilcoxon_p_recto_gt_verso": p_turn,
            "sample_shared": shared_examples[:15],
        },
        "summary": {
            "ortho_distant_ratio": round(float(np.mean(rv_od) / max(np.mean(d_od), 1e-9)), 3),
            "ortho_distant_p": float(p_od),
            "lev1_echo_ratio": round(float(np.mean(rv_l1) / max(np.mean(d_l1), 1e-9)), 3),
            "lev1_echo_p": float(p_l1),
            "leaf_turn_p": p_turn,
        },
    }
    out = ROOT / "results/exp761_herbalA_exclusive_rv_stems_ortho_echo_vs_distinct_vocab.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved -> {out.relative_to(ROOT)}")
    return res


if __name__ == "__main__":
    run_exp761()
