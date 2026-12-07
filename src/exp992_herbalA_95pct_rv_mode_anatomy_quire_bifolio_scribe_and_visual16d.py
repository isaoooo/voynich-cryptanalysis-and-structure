#!/usr/bin/env python3
"""
Exp992 ([Hole L4-1 / L2-2]): Anatomy of Herbal-A's 95.2% (40/42) Same-Leaf R/V
Discrete Mode Lock — Quire, Conjoint Bifolium, Scribe & 16D Botanical Visuals
=============================================================================
Exp990 discovered that MS 408 Herbal-A (90 folios) splits into K=2 discrete
modes (67 vs 23 folios, Sil z=+12.34, Ashman D=3.73) with 40/42 (95.2% vs 61.2%,
OR=12.70, p=4.52e-7) Same-Leaf R/V concordance — EVEN THOUGH Recto and Verso
of each Herbal-A leaf depict DIFFERENT plants!

Here we directly test 5 physical & codicological causes of Herbal-A's 67-vs-23
mode split:
  1. Quire concentration (chi-square across Quires Q1..Q17)
  2. Conjoint Bifolium concordance (pairs of leaves inside each intact 4-leaf
     Herbal-A quire Q1..Q8: do conjoint bifolia ALSO lock to the same mode?)
  3. Scribe attribution (`r.hand` — is it driven by Scribe 1 vs another hand?)
  4. 16D Botanical Visual Descriptors (`data/ms408_folio_visual_descriptors.json`,
     Mann-Whitney U + BH-FDR across all 16 plant color/shape/layout traits)
  5. Lexical & Wrapper Signature (80-feature BH-FDR scan: is it Currier A's
     known `V:a / V:e` or `chol/daiin` vs `shol/cthy` sub-dialect?)

Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from scipy.stats import chi2_contingency, fisher_exact, mannwhitneyu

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
    n = len(pvals)
    order = np.argsort(pvals)
    q = np.ones(n, dtype=float)
    prev = 1.0
    for rank_rev, idx in enumerate(order[::-1]):
        rank = n - rank_rev
        val = min(prev, pvals[idx] * n / rank)
        q[idx] = val
        prev = val
    return [float(x) for x in q]


def run_exp992() -> dict:
    print("=== Exp992 ([Hole L4-1/L2-2]): Herbal-A 95.2% (40/42) Same-Leaf R/V Mode Anatomy ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def ms_split(w: str) -> tuple[str, str]:
        p, rem, s = strip_with_rings(w, r1_s, r3_s)
        return (rem if rem else w), f"{p}|{s}"

    fol_st = defaultdict(list)
    fol_wr = defaultdict(list)
    fol_ws = defaultdict(list)
    fol_quire = {}
    fol_hand = {}
    for r in lines:
        if r.locus_class == "P" and r.section == "H" and r.language == "A":
            fol_quire[r.folio] = r.quire
            fol_hand[r.folio] = r.hand
            for t in r.tokens:
                if re.match(r"^[a-z]+$", t.word):
                    st, wr = ms_split(t.word)
                    fol_st[r.folio].append(st)
                    fol_wr[r.folio].append(wr)
                    fol_ws[r.folio].append(t.word)

    fols = [f for f in sorted(fol_st) if len(fol_st[f]) >= 50]
    tot_s = Counter(w for f in fols for w in fol_st[f])
    tot_w = Counter(w for f in fols for w in fol_wr[f])
    top50_s = [w for w, _ in tot_s.most_common(50)]
    top30_w = [w for w, _ in tot_w.most_common(30)]

    rows = []
    for f in fols:
        ns, nw = max(1, len(fol_st[f])), max(1, len(fol_wr[f]))
        cs, cw = Counter(fol_st[f]), Counter(fol_wr[f])
        rows.append([cs[k] / ns for k in top50_s] + [cw[k] / nw for k in top30_w])
    X = np.array(rows, dtype=float)
    X = X - X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    sd[sd < 1e-9] = 1.0
    X = X / sd

    Z = linkage(pdist(X, metric="euclidean"), method="ward")
    lab = fcluster(Z, 2, criterion="maxclust")
    # Label larger cluster as Mode 1 (n=67), smaller as Mode 2 (n=23)
    cnt_l = Counter(lab.tolist())
    maj_c = cnt_l.most_common(1)[0][0]
    fol_mode = {f: (1 if int(c) == maj_c else 2) for f, c in zip(fols, lab)}
    m1_fols = sorted(f for f, m in fol_mode.items() if m == 1)
    m2_fols = sorted(f for f, m in fol_mode.items() if m == 2)

    # 1. Quire distribution & Chi-square
    q_tab = defaultdict(lambda: [0, 0])
    for f in fols:
        q_tab[fol_quire[f]][fol_mode[f] - 1] += 1
    q_keys = sorted(q_tab)
    q_mat = np.array([q_tab[q] for q in q_keys])
    chi2_q, p_q, _, _ = chi2_contingency(q_mat)

    # 2. Scribe (`hand`) distribution
    h_tab = defaultdict(lambda: [0, 0])
    for f in fols:
        h_tab[fol_hand[f]][fol_mode[f] - 1] += 1
    h_keys = sorted(h_tab)
    h_mat = np.array([h_tab[h] for h in h_keys])
    p_h = float(chi2_contingency(h_mat)[1]) if len(h_keys) >= 2 else 1.0

    # 3. Conjoint Bifolium Concordance across Herbal-A quires (pair leaf i with leaf n-1-i within each quire of 8 leaves)
    q_leaves = defaultdict(list)
    leaf_mode_map = {}
    for f in fols:
        lf = f[:-1]
        if lf not in leaf_mode_map:
            leaf_mode_map[lf] = fol_mode[f]
            q_leaves[fol_quire[f]].append(lf)

    bif_match = bif_tot = nonbif_match = nonbif_tot = 0
    for q, lfs in q_leaves.items():
        # Sort leaves by numeric folio id
        lfs_s = sorted(lfs, key=lambda x: int(re.sub(r"[^0-9]", "", x)))
        if len(lfs_s) == 8:
            # Standard 4-bifolium quire: (0,7), (1,6), (2,5), (3,4)
            b_pairs = {(0, 7), (1, 6), (2, 5), (3, 4)}
            for i in range(8):
                for j in range(i + 1, 8):
                    same = (leaf_mode_map[lfs_s[i]] == leaf_mode_map[lfs_s[j]])
                    if (i, j) in b_pairs:
                        bif_tot += 1
                        if same:
                            bif_match += 1
                    else:
                        nonbif_tot += 1
                        if same:
                            nonbif_match += 1
    if bif_tot > 0 and nonbif_tot > 0:
        bif_or, bif_p = fisher_exact([[bif_match, bif_tot - bif_match], [nonbif_match, nonbif_tot - nonbif_match]], alternative="greater")
    else:
        bif_or, bif_p = 1.0, 1.0

    # 4. 16D Botanical Visual Descriptors Audit
    vd = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))
    feat_names = sorted(next(iter(vd["folios"].values()))["features_16d"].keys())
    vis_rows = []
    for fn in feat_names:
        v1 = [vd["folios"][f]["features_16d"][fn] for f in m1_fols if f in vd["folios"]]
        v2 = [vd["folios"][f]["features_16d"][fn] for f in m2_fols if f in vd["folios"]]
        _, p = mannwhitneyu(v1, v2, alternative="two-sided")
        vis_rows.append({"feature": fn, "m1_mean": round(float(np.mean(v1)), 4), "m2_mean": round(float(np.mean(v2)), 4), "mw_p": float(p)})
    vqs = bh_fdr([x["mw_p"] for x in vis_rows])
    for x, q in zip(vis_rows, vqs):
        x["bh_q"] = float(f"{q:.4g}")
        x["mw_p"] = float(f"{x['mw_p']:.4g}")
    n_vis_fdr = sum(1 for x in vis_rows if x["bh_q"] < 0.05)
    min_vis_q = min(x["bh_q"] for x in vis_rows)

    # 5. Lexical & Wrapper 80-Feature Scan
    lex_rows = []
    for k in top50_s:
        v1 = [100.0 * fol_st[f].count(k) / max(1, len(fol_st[f])) for f in m1_fols]
        v2 = [100.0 * fol_st[f].count(k) / max(1, len(fol_st[f])) for f in m2_fols]
        _, p = mannwhitneyu(v1, v2, alternative="two-sided")
        lex_rows.append({"feature": f"S:{k}", "m1_pct": round(float(np.mean(v1)), 3), "m2_pct": round(float(np.mean(v2)), 3), "mw_p": float(p)})
    for k in top30_w:
        v1 = [100.0 * fol_wr[f].count(k) / max(1, len(fol_wr[f])) for f in m1_fols]
        v2 = [100.0 * fol_wr[f].count(k) / max(1, len(fol_wr[f])) for f in m2_fols]
        _, p = mannwhitneyu(v1, v2, alternative="two-sided")
        lex_rows.append({"feature": f"W:{k}", "m1_pct": round(float(np.mean(v1)), 3), "m2_pct": round(float(np.mean(v2)), 3), "mw_p": float(p)})
    lqs = bh_fdr([x["mw_p"] for x in lex_rows])
    for x, q in zip(lex_rows, lqs):
        x["bh_q"] = float(f"{q:.4g}")
        x["mw_p"] = float(f"{x['mw_p']:.4g}")
    n_lex_fdr = sum(1 for x in lex_rows if x["bh_q"] < 0.05)
    top_m1 = sorted([x for x in lex_rows if x["m1_pct"] > x["m2_pct"]], key=lambda x: x["mw_p"])[:6]
    top_m2 = sorted([x for x in lex_rows if x["m2_pct"] > x["m1_pct"]], key=lambda x: x["mw_p"])[:6]

    print(f"  Herbal-A K=2: Mode1={len(m1_fols)} vs Mode2={len(m2_fols)} folios")
    print(f"  Quire Chi2={chi2_q:.2f}, p={p_q:.4g} | Breakdown: {dict(q_tab)}")
    print(f"  Scribe Chi2 p={p_h:.4g} | Breakdown: {dict(h_tab)}")
    print(f"  Conjoint Bifolia (intact 8-leaf quires): {bif_match}/{bif_tot} ({100*bif_match/max(1,bif_tot):.1f}%) vs non-bif {nonbif_match}/{nonbif_tot} ({100*nonbif_match/max(1,nonbif_tot):.1f}%), OR={bif_or:.2f}, p={bif_p:.4f}")
    print(f"  16D Botanical Visuals: {n_vis_fdr}/16 BH-FDR < 0.05 (min q={min_vis_q})")
    print(f"  80-Feature Lexical Scan: {n_lex_fdr}/80 BH-FDR < 0.05")
    print(f"    Top Mode-1 (67): {[(x['feature'], x['m1_pct'], x['m2_pct'], x['bh_q']) for x in top_m1[:4]]}")
    print(f"    Top Mode-2 (23): {[(x['feature'], x['m1_pct'], x['m2_pct'], x['bh_q']) for x in top_m2[:4]]}")

    out = {
        "experiment": "Exp992_HerbalA_95pct_RV_Mode_Anatomy_Quire_Bifolium_Scribe_and_Visual16D",
        "mode1_n_folios": len(m1_fols),
        "mode2_n_folios": len(m2_fols),
        "mode2_folios": m2_fols,
        "quire_test": {"chi2": round(float(chi2_q), 2), "p_value": float(f"{p_q:.4g}"), "by_quire": {k: v for k, v in sorted(q_tab.items())}},
        "scribe_test": {"p_value": float(f"{p_h:.4g}"), "by_hand": {k: v for k, v in sorted(h_tab.items())}},
        "conjoint_bifolium_test": {
            "bif_match": bif_match,
            "bif_total": bif_tot,
            "bif_pct": round(100.0 * bif_match / max(1, bif_tot), 1),
            "nonbif_pct": round(100.0 * nonbif_match / max(1, nonbif_tot), 1),
            "fisher_or": round(float(bif_or), 2),
            "fisher_p": float(f"{bif_p:.4g}"),
        },
        "visual_16d_audit": {"n_bh_fdr_lt_05": n_vis_fdr, "min_bh_q": min_vis_q, "top4": sorted(vis_rows, key=lambda x: x["mw_p"])[:4]},
        "lexical_80_scan": {"n_bh_fdr_lt_05": n_lex_fdr, "top6_mode1": top_m1, "top6_mode2": top_m2},
        "plaintext_words_claimed": 0,
    }
    res_path = ROOT / "results/exp992_herbalA_95pct_rv_mode_anatomy_quire_bifolio_scribe_and_visual16d.json"
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {res_path}")
    return out


if __name__ == "__main__":
    run_exp992()
