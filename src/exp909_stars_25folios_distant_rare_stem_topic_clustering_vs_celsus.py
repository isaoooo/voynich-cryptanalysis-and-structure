#!/usr/bin/env python3
"""
Exp909 ([Hole L4-1]): Do Quire 20 Stars' 25 Folios Form Multi-Folio Topic
Chapters in Ortho-Distant Rare-Stem Space (Lev >= 2), or Isolated 1-Leaf Islands?
=================================================================================
Exp902 & Exp905 proved that Quire 20 Stars has strong within-folio (2.60x-4.59x)
and same-leaf R/V (1.48x-1.54x) cohesion on orthographically distant rare stems.

Next structural question:
  At the whole-quire level (25 folios of Stars, f103r-f116r), using ONLY
  Distant_Lev2plus rare stems:
    (A) Do consecutive/related leaves cluster into multi-folio "topic chapters"
        (like Celsus Latin's consecutive medical chapters), OR
    (B) Is each physical leaf (r/v) an isolated island with near-zero similarity
        to all other leaves?

Metrics (benchmarked directly against 25 consecutive Celsus Latin pages):
  1. #1 Nearest-Neighbor Same-Leaf Rate (% of folios whose top-1 NN is its own r/v)
  2. Top-1 NN similarity vs median non-self similarity (peak-to-median contrast)
  3. Adjacent-Leaf (|leaf1 - leaf2| == 1) vs Distant-Leaf (|leaf1 - leaf2| >= 4)
     rare-stem Jaccard (Mann-Whitney U)
  4. Spearman correlation between folio-pair Jaccard and folio distance |i - j|

Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    load_latin_benchmark,
    split_latin_3ring,
    strip_with_rings,
)
from exp905_stars_leaf_cohesion_ortho_distant_lev3_vs_lev2_family_test import (
    folio_num_side,
    lev,
)


def jacc(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def run_exp909() -> dict:
    print("=== Exp909 ([Hole L4-1]): Stars 25 Folios — Multi-Folio Chapters vs Isolated 1-Leaf Islands (vs Celsus) ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_ws = [t.word for r in lines for t in r.tokens if r.locus_class == "P"]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def ms_stem(w: str) -> str:
        _, st, _ = strip_with_rings(w, r1_s, r3_s)
        return st

    stem_freq = Counter(ms_stem(w) for w in all_ws)
    top50 = [s for s, _ in stem_freq.most_common(50)]
    top50_set = set(top50)
    min_lev = {s: (0 if s in top50_set else min(lev(s, t) for t in top50)) for s in stem_freq}

    fol_stems = defaultdict(set)
    for r in lines:
        if r.locus_class == "P" and r.section == "S" and r.tokens:
            for t in r.tokens:
                st = ms_stem(t.word)
                if min_lev.get(st, 99) >= 2:
                    fol_stems[r.folio].add(st)

    fols = sorted(fol_stems.keys(), key=lambda f: (folio_num_side(f)[0], folio_num_side(f)[1], f))
    N = len(fols)
    M = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            if i != j:
                M[i, j] = jacc(fol_stems[fols[i]], fol_stems[fols[j]])

    # 1. Top-1 NN same-leaf rate (among folios that have an r/v partner in Stars)
    has_partner = 0
    nn_is_rv = 0
    nn_vals = []
    med_vals = []
    for i, f in enumerate(fols):
        n1, s1 = folio_num_side(f)
        partner = f"f{n1}{'v' if s1 == 'r' else 'r'}"
        j_best = int(np.argmax(M[i]))
        nn_vals.append(float(M[i, j_best]))
        med_vals.append(float(np.median([M[i, j] for j in range(N) if j != i])))
        if partner in fol_stems:
            has_partner += 1
            if fols[j_best] == partner:
                nn_is_rv += 1

    # 2. Cross-leaf only (exclude same-leaf r/v): Adjacent leaf (|n1-n2|==1) vs Distant leaf (|n1-n2|>=4)
    adj_leaf, dist_leaf = [], []
    all_cross_d, all_cross_j = [], []
    for i in range(N):
        n1, _ = folio_num_side(fols[i])
        for j in range(i + 1, N):
            n2, _ = folio_num_side(fols[j])
            if n1 == n2:
                continue
            d = abs(n2 - n1)
            all_cross_d.append(d)
            all_cross_j.append(M[i, j])
            if d == 1:
                adj_leaf.append(M[i, j])
            elif d >= 4:
                dist_leaf.append(M[i, j])

    p_adj_vs_dist = float(mannwhitneyu(adj_leaf, dist_leaf, alternative="greater").pvalue)
    r_dist, p_dist = spearmanr(all_cross_d, all_cross_j)
    ms_out = {
        "n_folios": N,
        "nn_same_leaf_hits": nn_is_rv,
        "nn_same_leaf_total": has_partner,
        "nn_same_leaf_pct": round(nn_is_rv / max(has_partner, 1) * 100.0, 1),
        "chance_nn_pct": round(100.0 / (N - 1), 1),
        "mean_nn_jacc": round(float(np.mean(nn_vals)), 4),
        "mean_median_jacc": round(float(np.mean(med_vals)), 4),
        "adj_leaf_mean_jacc": round(float(np.mean(adj_leaf)), 4),
        "dist_leaf_mean_jacc": round(float(np.mean(dist_leaf)), 4),
        "adj_over_dist_ratio": round(float(np.mean(adj_leaf)) / max(float(np.mean(dist_leaf)), 1e-9), 3),
        "adj_vs_dist_p": p_adj_vs_dist,
        "cross_leaf_dist_spearman_r": round(float(r_dist), 4),
        "cross_leaf_dist_spearman_p": float(p_dist),
    }
    print(
        f"  [Stars N={N}] Top-1 NN is Same-Leaf R/V: {nn_is_rv}/{has_partner} ({ms_out['nn_same_leaf_pct']:.1f}% vs chance {ms_out['chance_nn_pct']:.1f}%) | "
        f"Cross-Leaf Adj/Dist={ms_out['adj_over_dist_ratio']:.3f}x (p={p_adj_vs_dist:.3f}) | "
        f"Dist Spearman r={r_dist:+.4f} (p={p_dist:.3e})"
    )

    # Celsus Latin 25 consecutive 450-word pages (~matched to Stars folio token count)
    _, lat_ws = load_latin_benchmark(max_tokens=15000)
    lat_stems = [split_latin_3ring(w)[1] for w in lat_ws]
    lat_freq = Counter(lat_stems)
    lat_t50 = [s for s, _ in lat_freq.most_common(50)]
    lat_t50_set = set(lat_t50)
    lat_lev = {s: (0 if s in lat_t50_set else min(lev(s, t) for t in lat_t50)) for s in lat_freq}
    lat_pages = [
        {s for s in lat_stems[i * 450 : (i + 1) * 450] if lat_lev[s] >= 2}
        for i in range(25)
    ]
    l_adj, l_dist, l_cd, l_cj = [], [], [], []
    for i in range(25):
        for j in range(i + 1, 25):
            # Mirror leaf pairing: pages (2k, 2k+1) are "same leaf", cross-leaf is k1 != k2
            k1, k2 = i // 2, j // 2
            if k1 == k2:
                continue
            v = jacc(lat_pages[i], lat_pages[j])
            d = abs(k2 - k1)
            l_cd.append(d)
            l_cj.append(v)
            if d == 1:
                l_adj.append(v)
            elif d >= 4:
                l_dist.append(v)
    lp_adj = float(mannwhitneyu(l_adj, l_dist, alternative="greater").pvalue)
    lr_d, lp_d = spearmanr(l_cd, l_cj)
    lat_out = {
        "adj_leaf_mean_jacc": round(float(np.mean(l_adj)), 4),
        "dist_leaf_mean_jacc": round(float(np.mean(l_dist)), 4),
        "adj_over_dist_ratio": round(float(np.mean(l_adj)) / max(float(np.mean(l_dist)), 1e-9), 3),
        "adj_vs_dist_p": lp_adj,
        "cross_leaf_dist_spearman_r": round(float(lr_d), 4),
        "cross_leaf_dist_spearman_p": float(lp_d),
    }
    print(
        f"  [Celsus N=25] Cross-Leaf Adj/Dist={lat_out['adj_over_dist_ratio']:.3f}x (p={lp_adj:.3e}) | "
        f"Dist Spearman r={lr_d:+.4f} (p={lp_d:.3e})"
    )

    res = {
        "experiment": "Exp909_Stars_25Folios_Distant_RareStem_Chapters_vs_Leaf_Islands",
        "ms408_stars": ms_out,
        "celsus_latin": lat_out,
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp909_stars_25folios_distant_rare_stem_topic_clustering_vs_celsus.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    run_exp909()
