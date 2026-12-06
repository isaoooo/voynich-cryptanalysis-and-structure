#!/usr/bin/env python3
"""
Exp765 (Solid 2): Does Herbal-A's Full Content-Stem R/V Sharing (Exp756 p=0.0115)
Survive Stripping Lev<=2 Variants of Top-100 Common Stems?
=================================================================================
Exp761 found that Herbal-A's HerbalA-Exclusive R/V sharing collapsed from 5.37x
to 0.00x (p=0.643 NULL) once stems within Lev<=2 of Top-100 stems were removed.
Here we test ALL Herbal-A content stems (NoTop30, len>=3, n=45 R/V leaves vs
352 distant same-quire pairs) across 4 nested filters:
  1. All Content Stems (NoTop30, len>=3) — baseline replication of Exp756
  2. Ranks 31..100 ONLY (medium-high frequency common stems)
  3. Non-Top100 within Lev<=2 of Top-100 (local orthographic variants)
  4. Strictly Ortho-Distant Non-Top100 (Lev>2 from ALL Top-100 stems)
Zero historical plaintext words are claimed.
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
from exp746_facing_spread_vs_same_leaf_2d_axis_coherence import parse_fol_num_side
from exp761_herbalA_exclusive_rv_stems_ortho_echo_vs_distinct_vocab import lev


def run_exp765() -> dict:
    print("=== Exp765 (Solid 2): Herbal-A Full Content-Stem R/V Sharing vs Top-100 Lev<=2 Filter ===")
    lines, _, meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    all_stems = Counter()
    fol_words = defaultdict(list)
    for r in lines:
        if r.locus_class == "P" and r.tokens:
            ws = [t.word for t in r.tokens]
            fol_words[r.folio].extend(ws)
            for w in ws:
                all_stems[ms_split(w)[0]] += 1

    top30 = {w for w, _ in all_stems.most_common(30)}
    top100_list = [w for w, _ in all_stems.most_common(100)]
    top100_set = set(top100_list)

    # Pre-classify every len>=3 non-top30 stem
    stem_cat = {}
    for s in all_stems:
        if s in top30 or len(s) < 3:
            continue
        if s in top100_set:
            stem_cat[s] = "Ranks31_100"
        elif any(lev(s, t) <= 2 for t in top100_list):
            stem_cat[s] = "NonTop100_LevLE2"
        else:
            stem_cat[s] = "NonTop100_OrthoDist_GT2"

    ha_fols = {}
    for fol, ws in fol_words.items():
        ps = parse_fol_num_side(fol)
        m = meta.get(fol, {})
        if not ps or len(ws) < 40 or m.get("I") != "H" or m.get("L") != "A" or m.get("Q", "?") == "?":
            continue
        sts = {ms_split(w)[0] for w in ws if ms_split(w)[0] in stem_cat}
        ha_fols[fol] = {
            "fnum": ps[0], "side": ps[1], "Q": m["Q"], "H": m.get("H", "?"),
            "All_Content": sts,
            "Ranks31_100": {s for s in sts if stem_cat[s] == "Ranks31_100"},
            "NonTop100_LevLE2": {s for s in sts if stem_cat[s] == "NonTop100_LevLE2"},
            "NonTop100_OrthoDist_GT2": {s for s in sts if stem_cat[s] == "NonTop100_OrthoDist_GT2"},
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
                rv_pairs.append((fols[i], fols[j]))
            elif abs(c1["fnum"] - c2["fnum"]) >= 2:
                dist_pairs.append((fols[i], fols[j]))

    strata = {}
    for k in ("All_Content", "Ranks31_100", "NonTop100_LevLE2", "NonTop100_OrthoDist_GT2"):
        rv_j, d_j = [], []
        for f1, f2 in rv_pairs:
            s1, s2 = ha_fols[f1][k], ha_fols[f2][k]
            u = len(s1 | s2)
            rv_j.append(len(s1 & s2) / u if u > 0 else 0.0)
        for f1, f2 in dist_pairs:
            s1, s2 = ha_fols[f1][k], ha_fols[f2][k]
            u = len(s1 | s2)
            d_j.append(len(s1 & s2) / u if u > 0 else 0.0)
        _, p = mannwhitneyu(rv_j, d_j, alternative="greater")
        strata[k] = {
            "rv_mean": round(float(np.mean(rv_j)), 4),
            "dist_mean": round(float(np.mean(d_j)), 4),
            "ratio": round(float(np.mean(rv_j) / max(np.mean(d_j), 1e-9)), 3),
            "p": float(p),
        }
        print(f"  {k:24s}: R/V={strata[k]['rv_mean']:.4f} vs Dist={strata[k]['dist_mean']:.4f} ({strata[k]['ratio']:.2f}x, p={p:.4f})")

    res = {
        "experiment": "Exp765_HerbalA_Full_Content_Vocab_RV_After_Top100_Lev2_Filter",
        "n_rv_pairs": len(rv_pairs),
        "n_dist_pairs": len(dist_pairs),
        "strata": strata,
        "summary": {
            "all_content_p": strata["All_Content"]["p"],
            "ranks31_100_p": strata["Ranks31_100"]["p"],
            "nontop100_levle2_p": strata["NonTop100_LevLE2"]["p"],
            "nontop100_orthodist_ratio": strata["NonTop100_OrthoDist_GT2"]["ratio"],
            "nontop100_orthodist_p": strata["NonTop100_OrthoDist_GT2"]["p"],
        },
    }
    out = ROOT / "results/exp765_herbalA_full_content_vocab_rv_after_top100_lev2_filter.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved -> {out.relative_to(ROOT)}")
    return res


if __name__ == "__main__":
    run_exp765()
