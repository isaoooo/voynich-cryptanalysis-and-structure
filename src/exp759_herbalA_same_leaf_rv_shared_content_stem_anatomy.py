#!/usr/bin/env python3
"""
Exp759 (Solid 2): Herbal-A Same-Leaf (R/V) Shared Content-Stem Anatomy —
Rare Local Botanical Stems vs Broad Cross-Section Hubs
========================================================================
Exp756 established that Scribe-1 Herbal-A peeled content-stem sharing
(NoTop30, len>=3) is specific to Same-Leaf R/V (n=45, Jacc 0.0762 vs 0.0586,
p=0.0115), whereas Facing Spreads (p=0.158) and Conjoint Bifolia (p=0.061)
are non-significant.

Here we dissect WHAT KIND OF STEMS drive this R/V sharing:
  1. Stratify R/V vs Distant Jaccard across 4 Herbal-A document-frequency bins:
     Rare (df 2..5), Mid (df 6..15), Broad (df 16..40), VeryBroad (df > 40).
  2. Stratify by Cross-Section Hub Class:
     Herbal-A Exclusive vs Pharma @Lf Bridge vs Cross-Section (Q20/Balneo) Hubs.
  3. Stratify by Line Position: w_0 vs Interior vs W_last.
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split
from exp746_facing_spread_vs_same_leaf_2d_axis_coherence import parse_fol_num_side


def run_exp759() -> dict:
    print("=== Exp759 (Solid 2): Herbal-A Same-Leaf R/V Shared Content-Stem Anatomy ===")
    lines, _, meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    all_stems = Counter()
    fol_lines = defaultdict(list)
    pharma_lf_stems = set()
    non_ha_prose_stems = set()

    for r in lines:
        m = meta.get(r.folio, {})
        if r.locus_type.endswith("Lf"):
            for t in r.tokens:
                pharma_lf_stems.add(ms_split(t.word)[0])
        if r.locus_class == "P" and r.tokens:
            ws = [t.word for t in r.tokens]
            fol_lines[r.folio].append(ws)
            for w in ws:
                s = ms_split(w)[0]
                all_stems[s] += 1
                if not (m.get("I") == "H" and m.get("L") == "A"):
                    non_ha_prose_stems.add(s)

    top30 = {w for w, _ in all_stems.most_common(30)}

    # Collect Herbal-A folios (same filter as Exp756)
    ha_fols = {}
    ha_df = Counter()
    for fol, lns in fol_lines.items():
        ps = parse_fol_num_side(fol)
        m = meta.get(fol, {})
        ws = [w for ln in lns for w in ln]
        if not ps or len(ws) < 40 or m.get("I") != "H" or m.get("L") != "A" or m.get("Q", "?") == "?":
            continue
        st_all = {ms_split(w)[0] for w in ws if ms_split(w)[0] not in top30 and len(ms_split(w)[0]) >= 3}
        st_w0 = {ms_split(ln[0])[0] for ln in lns if ln and ms_split(ln[0])[0] not in top30 and len(ms_split(ln[0])[0]) >= 3}
        st_wl = {ms_split(ln[-1])[0] for ln in lns if ln and ms_split(ln[-1])[0] not in top30 and len(ms_split(ln[-1])[0]) >= 3}
        st_int = {ms_split(w)[0] for ln in lns for w in ln[1:-1] if ms_split(w)[0] not in top30 and len(ms_split(w)[0]) >= 3}
        for s in st_all:
            ha_df[s] += 1
        ha_fols[fol] = {
            "fnum": ps[0], "side": ps[1], "Q": m["Q"], "H": m.get("H", "?"),
            "all": st_all, "w0": st_w0, "int": st_int, "wl": st_wl,
        }

    # Classify stems by df bin & cross-section hub class
    def df_bin(s: str) -> str:
        d = ha_df[s]
        if d <= 5:
            return "Rare_df2_5"
        if d <= 15:
            return "Mid_df6_15"
        if d <= 40:
            return "Broad_df16_40"
        return "VeryBroad_df41p"

    def hub_class(s: str) -> str:
        if s in pharma_lf_stems:
            return "Pharma_Lf_Bridge"
        if s in non_ha_prose_stems:
            return "CrossSec_Prose_Hub"
        return "HerbalA_Exclusive"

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

    def eval_subset(subset_filter, pos_key="all"):
        rv_j, d_j = [], []
        for f1, f2 in rv_pairs:
            s1 = {s for s in ha_fols[f1][pos_key] if subset_filter(s)}
            s2 = {s for s in ha_fols[f2][pos_key] if subset_filter(s)}
            u = len(s1 | s2)
            rv_j.append(len(s1 & s2) / u if u > 0 else 0.0)
        for f1, f2 in dist_pairs:
            s1 = {s for s in ha_fols[f1][pos_key] if subset_filter(s)}
            s2 = {s for s in ha_fols[f2][pos_key] if subset_filter(s)}
            u = len(s1 | s2)
            d_j.append(len(s1 & s2) / u if u > 0 else 0.0)
        _, p = mannwhitneyu(rv_j, d_j, alternative="greater")
        return {
            "rv_mean": round(float(np.mean(rv_j)), 4),
            "dist_mean": round(float(np.mean(d_j)), 4),
            "ratio": round(float(np.mean(rv_j) / max(np.mean(d_j), 1e-9)), 3),
            "p": float(p),
        }

    df_bins = {}
    for b in ("Rare_df2_5", "Mid_df6_15", "Broad_df16_40", "VeryBroad_df41p"):
        df_bins[b] = eval_subset(lambda s, b=b: df_bin(s) == b)

    hub_bins = {}
    for h in ("HerbalA_Exclusive", "Pharma_Lf_Bridge", "CrossSec_Prose_Hub"):
        hub_bins[h] = eval_subset(lambda s, h=h: hub_class(s) == h)

    pos_bins = {}
    for pk in ("w0", "int", "wl"):
        pos_bins[pk] = eval_subset(lambda s: True, pos_key=pk)

    # Direct stem-level comparison: stems shared on R/V vs stems shared on Distant pairs
    rv_shared_df, dist_shared_df = [], []
    rv_excl_n = rv_tot_n = dist_excl_n = dist_tot_n = 0
    for f1, f2 in rv_pairs:
        sh = ha_fols[f1]["all"] & ha_fols[f2]["all"]
        for s in sh:
            rv_shared_df.append(ha_df[s])
            rv_tot_n += 1
            if s not in non_ha_prose_stems:
                rv_excl_n += 1
    for f1, f2 in dist_pairs:
        sh = ha_fols[f1]["all"] & ha_fols[f2]["all"]
        for s in sh:
            dist_shared_df.append(ha_df[s])
            dist_tot_n += 1
            if s not in non_ha_prose_stems:
                dist_excl_n += 1

    _, p_df_lower = mannwhitneyu(rv_shared_df, dist_shared_df, alternative="less")
    or_excl, p_excl = fisher_exact(
        [[rv_excl_n, rv_tot_n - rv_excl_n], [dist_excl_n, dist_tot_n - dist_excl_n]],
        alternative="greater",
    )

    print(f"  Pairs: R/V n={len(rv_pairs)} | Distant (|dfnum|>=2) n={len(dist_pairs)}")
    print("  By Herbal-A df bin:")
    for k, v in df_bins.items():
        print(f"    {k:16s}: R/V={v['rv_mean']:.4f} vs Dist={v['dist_mean']:.4f} ({v['ratio']:.2f}x, p={v['p']:.4f})")
    print("  By Cross-Section Hub class:")
    for k, v in hub_bins.items():
        print(f"    {k:20s}: R/V={v['rv_mean']:.4f} vs Dist={v['dist_mean']:.4f} ({v['ratio']:.2f}x, p={v['p']:.4f})")
    print("  By Line Position:")
    for k, v in pos_bins.items():
        print(f"    {k:8s}: R/V={v['rv_mean']:.4f} vs Dist={v['dist_mean']:.4f} ({v['ratio']:.2f}x, p={v['p']:.4f})")
    print(f"  Shared-stem mean df: R/V={np.mean(rv_shared_df):.2f} vs Dist={np.mean(dist_shared_df):.2f} (p_lower={p_df_lower:.4f}) | HerbalA-Excl share: {100*rv_excl_n/max(rv_tot_n,1):.1f}% vs {100*dist_excl_n/max(dist_tot_n,1):.1f}% (OR={or_excl:.2f}, p={p_excl:.4f})")

    res = {
        "experiment": "Exp759_HerbalA_SameLeaf_RV_Shared_Content_Stem_Anatomy",
        "n_rv_pairs": len(rv_pairs),
        "n_dist_pairs": len(dist_pairs),
        "by_df_bin": df_bins,
        "by_hub_class": hub_bins,
        "by_line_position": pos_bins,
        "shared_stem_profile": {
            "rv_mean_df": round(float(np.mean(rv_shared_df)), 2),
            "dist_mean_df": round(float(np.mean(dist_shared_df)), 2),
            "p_rv_df_lower": float(p_df_lower),
            "rv_herbalA_excl_pct": round(100.0 * rv_excl_n / max(rv_tot_n, 1), 2),
            "dist_herbalA_excl_pct": round(100.0 * dist_excl_n / max(dist_tot_n, 1), 2),
            "or_herbalA_excl": round(float(or_excl), 3),
            "p_herbalA_excl": float(p_excl),
        },
        "summary": {
            "rare_df2_5_ratio": df_bins["Rare_df2_5"]["ratio"],
            "rare_df2_5_p": df_bins["Rare_df2_5"]["p"],
            "mid_df6_15_ratio": df_bins["Mid_df6_15"]["ratio"],
            "mid_df6_15_p": df_bins["Mid_df6_15"]["p"],
            "broad_df16_40_p": df_bins["Broad_df16_40"]["p"],
            "herbalA_excl_p": hub_bins["HerbalA_Exclusive"]["p"],
            "cross_sec_hub_p": hub_bins["CrossSec_Prose_Hub"]["p"],
            "p_rv_df_lower": float(p_df_lower),
        },
    }
    out = ROOT / "results/exp759_herbalA_same_leaf_rv_shared_content_stem_anatomy.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved -> {out.relative_to(ROOT)}")
    return res


if __name__ == "__main__":
    run_exp759()
