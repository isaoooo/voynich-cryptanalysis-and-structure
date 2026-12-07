#!/usr/bin/env python3
"""
Exp988 ([Hole L4-1 / L4-2]): Stars 25-Leaf Unified Mode — Discrete Clusters
(K=2,3,4 Recipe Types) vs Continuous Parametric Gradient?
============================================================================
Exp983 proved that MS 408 Stars' 25 folios lock onto ONE unified multi-channel
mode (Wrapper <-> Top-50 r=+0.618, Same-Leaf R/V p<1e-4, page-order NULL).

Direct geometry test on Stars' 25-folio x 80-feature (Top-50 stems + Top-30
wrappers) space:
  1. Silhouette score for K=2, 3, 4 (Ward hierarchical clustering on cosine
     distance) vs 300x column-permuted Gaussian/feature-shuffled null!
  2. PC1 bimodality check (Ashman's D via 2-component Gaussian mixture EM on PC1)
  3. Same-Leaf R/V Cluster Concordance at K=2: do Recto & Verso of the exact
     same physical leaf land in the SAME cluster (exact Fisher test)?

Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist, squareform
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)


def silhouette_score_dist(D: np.ndarray, labels: np.ndarray) -> float:
    n = len(labels)
    uniq = np.unique(labels)
    if len(uniq) < 2 or len(uniq) >= n:
        return 0.0
    s_vals = []
    for i in range(n):
        c_i = labels[i]
        same = [j for j in range(n) if j != i and labels[j] == c_i]
        a_i = float(np.mean([D[i, j] for j in same])) if same else 0.0
        b_i = min(
            float(np.mean([D[i, j] for j in range(n) if labels[j] == c_o]))
            for c_o in uniq if c_o != c_i
        )
        s_vals.append((b_i - a_i) / max(a_i, b_i, 1e-12))
    return float(np.mean(s_vals))


def ashman_d_1d(x: np.ndarray) -> tuple[float, float, float]:
    """2-component 1D Gaussian Mixture EM -> Ashman's D (>2.0 indicates clean bimodality)."""
    m1, m2 = float(np.percentile(x, 25)), float(np.percentile(x, 75))
    s1 = s2 = float(np.std(x) * 0.6)
    w1 = 0.5
    for _ in range(50):
        p1 = w1 * np.exp(-0.5 * ((x - m1) / max(s1, 1e-6)) ** 2) / max(s1, 1e-6)
        p2 = (1 - w1) * np.exp(-0.5 * ((x - m2) / max(s2, 1e-6)) ** 2) / max(s2, 1e-6)
        g1 = p1 / np.maximum(p1 + p2, 1e-12)
        g2 = 1.0 - g1
        w1 = float(np.mean(g1))
        m1 = float(np.sum(g1 * x) / max(np.sum(g1), 1e-9))
        m2 = float(np.sum(g2 * x) / max(np.sum(g2), 1e-9))
        s1 = float(np.sqrt(np.sum(g1 * (x - m1) ** 2) / max(np.sum(g1), 1e-9)))
        s2 = float(np.sqrt(np.sum(g2 * (x - m2) ** 2) / max(np.sum(g2), 1e-9)))
    d = math.sqrt(2.0) * abs(m1 - m2) / max(math.sqrt(s1 * s1 + s2 * s2), 1e-6)
    return round(d, 3), round(m1, 3), round(m2, 3)


import math


def run_exp988() -> dict:
    print("=== Exp988 ([Hole L4-1/L4-2]): Stars 25-Leaf Discrete Clusters vs Continuous Gradient ===")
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
    for r in lines:
        if r.locus_class == "P" and r.section == "S":
            for t in r.tokens:
                if re.match(r"^[a-z]+$", t.word):
                    st, wr = ms_split(t.word)
                    fol_st[r.folio].append(st)
                    fol_wr[r.folio].append(wr)

    fols = [f for f in sorted(fol_st) if len(fol_st[f]) >= 100][:25]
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

    D_cos = squareform(pdist(X, metric="cosine"))
    Z = linkage(pdist(X, metric="euclidean"), method="ward")

    rng = np.random.default_rng(988)
    sil_res = []
    k2_labels = None
    for k in (2, 3, 4):
        lbl = fcluster(Z, t=k, criterion="maxclust")
        if k == 2:
            k2_labels = lbl
        obs_s = silhouette_score_dist(D_cos, lbl)
        null_s = []
        for _ in range(200):
            Xp = np.column_stack([X[rng.permutation(len(fols)), c] for c in range(X.shape[1])])
            Dp = squareform(pdist(Xp, metric="cosine"))
            Zp = linkage(pdist(Xp, metric="euclidean"), method="ward")
            lp = fcluster(Zp, t=k, criterion="maxclust")
            null_s.append(silhouette_score_dist(Dp, lp))
        nm, ns = float(np.mean(null_s)), float(np.std(null_s))
        pv = (int(np.sum(np.array(null_s) >= obs_s)) + 1) / 201.0
        zv = (obs_s - nm) / max(ns, 1e-6)
        sizes = sorted(Counter(lbl.tolist()).values(), reverse=True)
        sil_res.append({
            "k": k,
            "obs_silhouette": round(obs_s, 4),
            "null_mean_silhouette": round(nm, 4),
            "z_score": round(zv, 2),
            "perm_p": round(pv, 4),
            "cluster_sizes": sizes,
        })
        print(f"  K={k}: Silhouette={obs_s:.4f} vs Null={nm:.4f} (z={zv:+.2f}, p={pv:.4f}) | sizes={sizes}")

    # PC1 Ashman's D bimodality
    U, S, _ = np.linalg.svd(X, full_matrices=False)
    pc1 = U[:, 0] * S[0]
    ash_d, m1, m2 = ashman_d_1d(pc1)

    # Same-Leaf R/V Cluster Concordance at K=2
    fol_c = {f: int(c) for f, c in zip(fols, k2_labels)}
    same_rv_match = same_rv_tot = diff_match = diff_tot = 0
    for i in range(len(fols)):
        for j in range(i + 1, len(fols)):
            is_rv = fols[i][:-1] == fols[j][:-1]
            same_c = fol_c[fols[i]] == fol_c[fols[j]]
            if is_rv:
                same_rv_tot += 1
                same_rv_match += int(same_c)
            else:
                diff_tot += 1
                diff_match += int(same_c)
    or_rv, p_rv = fisher_exact([
        [same_rv_match, same_rv_tot - same_rv_match],
        [diff_match, diff_tot - diff_match],
    ])

    best_k = max(sil_res, key=lambda x: x["z_score"])
    verdict = (
        f"DISCRETE_MODES (K={best_k['k']}, Sil={best_k['obs_silhouette']:.3f}, p={best_k['perm_p']:.4f}, AshmanD={ash_d})"
        if best_k["perm_p"] < 0.05 and ash_d >= 2.0
        else f"CONTINUOUS_OR_WEAKLY_CLUSTERED_MANIFOLD (Sil={best_k['obs_silhouette']:.3f}, p={best_k['perm_p']:.4f}, AshmanD={ash_d})"
    )
    print(f"  PC1 Ashman's D = {ash_d:.3f} (m1={m1:+.2f}, m2={m2:+.2f})")
    print(f"  K=2 Same-Leaf R/V Concordance: {same_rv_match}/{same_rv_tot} ({same_rv_match/max(1,same_rv_tot)*100:.1f}%) vs Diff-Leaf {diff_match}/{diff_tot} ({diff_match/max(1,diff_tot)*100:.1f}%, OR={or_rv:.2f}, p={p_rv:.4f})")
    print(f"  Verdict: {verdict}")

    c1_fols = [f for f, c in zip(fols, k2_labels) if c == 1]
    c2_fols = [f for f, c in zip(fols, k2_labels) if c == 2]
    out = {
        "experiment": "Exp988_Stars_25Leaves_Unified_Mode_Discrete_Clusters_vs_Continuous_Gradient",
        "n_stars_folios": len(fols),
        "silhouette_sweep": sil_res,
        "pc1_bimodality": {"ashman_d": ash_d, "mean1": m1, "mean2": m2},
        "k2_same_leaf_rv_concordance": {
            "same_leaf_match": same_rv_match,
            "same_leaf_total": same_rv_tot,
            "same_leaf_pct": round(same_rv_match / max(1, same_rv_tot) * 100.0, 1),
            "diff_leaf_pct": round(diff_match / max(1, diff_tot) * 100.0, 1),
            "fisher_or": round(float(or_rv), 2),
            "fisher_p": round(float(p_rv), 5),
        },
        "k2_clusters": {"cluster_1_folios": c1_fols, "cluster_2_folios": c2_fols},
        "verdict": verdict,
        "plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp988_stars_25leaves_unified_mode_discrete_clusters_vs_continuous_gradient.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_path}")
    return out


if __name__ == "__main__":
    run_exp988()
