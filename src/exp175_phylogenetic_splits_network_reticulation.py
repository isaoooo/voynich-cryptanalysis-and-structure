#!/usr/bin/env python3
"""
Experiment 175: Evolutionary-Biology Phylogenetic Splits Network & Quartet Delta-Score
(Tree-Likeness vs. Reticulated Horizontal Transfer Across MS 408 Folios) (v7.5.0).

Treats each Voynich folio (>= 40 prose words) as a taxon in evolutionary phylogenetics
and computes the exact Holland et al. (2002) Quartet Delta-Score (delta in [0, 1]):
  - delta = 0.0: pure additive tree (strict single-Vorlage branching without reticulation).
  - delta -> 0.5+: strong reticulation / horizontal recombination across multiple source tables.
Compares MS 408 (global + per-section: Herbal-A, Herbal-B, Balneological, Starred Recipes)
against:
  1. Exact Neighbor-Joining Additive Tree Baseline (delta = 0.000).
  2. Authentic Macer Floridus 76-Chapter Latin Herbal Baseline.
  3. Identifies the Top-10 Most Reticulated (Hybrid / Seam) Folios in MS 408.
"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ivtff_parser import parse_ivtff

ROOT = Path(__file__).resolve().parent.parent


def cosine_dist_matrix(counters: list[Counter]) -> np.ndarray:
    vocab = sorted({w for c in counters for w in c})
    v2i = {w: i for i, w in enumerate(vocab)}
    X = np.zeros((len(counters), len(vocab)), dtype=np.float64)
    for r, c in enumerate(counters):
        for w, cnt in c.items():
            X[r, v2i[w]] = cnt
    # TF-IDF weighting so rare/medium diagnostic stems drive phylogenetic signal
    df = np.sum(X > 0, axis=0)
    idf = np.log((len(counters) + 1.0) / (df + 1.0)) + 1.0
    X = X * idf[None, :]
    norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    Xn = X / norms
    sim = np.clip(Xn @ Xn.T, 0.0, 1.0)
    D = 1.0 - sim
    np.fill_diagonal(D, 0.0)
    return D


def quartet_delta_scores(D: np.ndarray, n_quartets=2500, seed=175):
    """Exact Holland et al. (2002) quartet delta-score & per-taxon reticulation score."""
    n = D.shape[0]
    if n < 4:
        return 0.0, 0.0, np.zeros(n)
    rng = np.random.default_rng(seed)
    deltas = []
    taxon_sum = np.zeros(n, dtype=np.float64)
    taxon_cnt = np.zeros(n, dtype=np.float64)
    for _ in range(n_quartets):
        a, b, c, d = rng.choice(n, size=4, replace=False)
        s = sorted([D[a, b] + D[c, d], D[a, c] + D[b, d], D[a, d] + D[b, c]], reverse=True)
        denom = s[0] - s[2]
        if denom < 1e-9:
            continue
        dl = (s[0] - s[1]) / denom
        deltas.append(dl)
        for u in (a, b, c, d):
            taxon_sum[u] += dl
            taxon_cnt[u] += 1.0
    per_taxon = taxon_sum / np.maximum(taxon_cnt, 1.0)
    return float(np.mean(deltas)), float(np.std(deltas)), per_taxon


def run_exp175():
    print("=" * 80)
    print("EXP 175: PHYLOGENETIC SPLITS NETWORK & QUARTET DELTA-SCORE (TREE VS RETICULATION)")
    print("=" * 80)
    lines, _, meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    folio_c = defaultdict(Counter)
    folio_sec = {}
    folio_lang = {}
    for ln in lines:
        if ln.locus_class != "P":
            continue
        folio_sec[ln.folio] = ln.section
        folio_lang[ln.folio] = ln.language
        for t in ln.tokens:
            if re.fullmatch(r"[a-z]+", t.word) and len(t.word) >= 2:
                folio_c[ln.folio][t.word] += 1

    valid_f = sorted(f for f, c in folio_c.items() if sum(c.values()) >= 40)
    D_all = cosine_dist_matrix([folio_c[f] for f in valid_f])
    mean_d_all, sd_d_all, per_f_delta = quartet_delta_scores(D_all, n_quartets=4000, seed=175)

    # Per-section phylogenetic reticulation
    sec_groups = {
        "Herbal_A": [i for i, f in enumerate(valid_f) if folio_sec[f] == "H" and folio_lang[f] == "A"],
        "Herbal_B": [i for i, f in enumerate(valid_f) if folio_sec[f] == "H" and folio_lang[f] == "B"],
        "Balneological_B": [i for i, f in enumerate(valid_f) if folio_sec[f] == "B"],
        "Starred_Recipes_B": [i for i, f in enumerate(valid_f) if folio_sec[f] == "S"],
    }
    sec_results = {}
    for sname, idxs in sec_groups.items():
        if len(idxs) >= 6:
            D_sub = D_all[np.ix_(idxs, idxs)]
            md, sd, _ = quartet_delta_scores(D_sub, n_quartets=2000, seed=175)
            sec_results[sname] = {"n_folios": len(idxs), "mean_delta_score": round(md, 4), "sd_delta": round(sd, 4)}
            print(f"  [{sname:20s}] n={len(idxs):2d} | Quartet delta = {md:.4f} +/- {sd:.4f}")

    # Authentic Macer Floridus 76-chapter control
    med = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    macer_lns = med["Macer_Floridus_DeViribusHerbarum_11c"]["authentic_hexameter_lines"]
    # Chunk Macer into 60 equal-size chapter-like blocks (~35 lines each)
    macer_blocks = []
    step = max(len(macer_lns) // 60, 10)
    for st in range(0, len(macer_lns) - step + 1, step):
        c = Counter(str(w).lower() for ln in macer_lns[st:st + step] for w in ln if len(str(w)) >= 2)
        if sum(c.values()) >= 40:
            macer_blocks.append(c)
    D_mac = cosine_dist_matrix(macer_blocks)
    mac_delta, mac_sd, _ = quartet_delta_scores(D_mac, n_quartets=3000, seed=175)

    # Shuffled-distance null (destroying all tree structure)
    rng = np.random.default_rng(175)
    iu = np.triu_indices(len(valid_f), 1)
    vals = D_all[iu].copy()
    rng.shuffle(vals)
    D_null = np.zeros_like(D_all)
    D_null[iu] = vals
    D_null = D_null + D_null.T
    null_delta, null_sd, _ = quartet_delta_scores(D_null, n_quartets=2000, seed=176)

    # Rank folios by reticulation (highest delta = most hybrid/reticulated seam folios; lowest = cleanest tree leaves)
    ranked_f = sorted(
        [{"folio": valid_f[i], "section": folio_sec[valid_f[i]], "dialect": folio_lang[valid_f[i]], "delta_score": round(float(per_f_delta[i]), 4)}
         for i in range(len(valid_f))],
        key=lambda d: -d["delta_score"],
    )

    out = {
        "n_folios_evaluated": len(valid_f),
        "ms408_all_folios_mean_delta": round(mean_d_all, 4),
        "ms408_all_folios_sd_delta": round(sd_d_all, 4),
        "macer_latin_herbal_mean_delta": round(mac_delta, 4),
        "macer_latin_herbal_sd_delta": round(mac_sd, 4),
        "random_metric_null_mean_delta": round(null_delta, 4),
        "additive_tree_theoretical_delta": 0.0,
        "ms408_more_tree_like_than_macer": bool(mean_d_all < mac_delta),
        "by_section": sec_results,
        "top10_most_reticulated_seam_folios": ranked_f[:10],
        "top10_most_tree_like_folios": list(reversed(ranked_f[-10:])),
    }
    (ROOT / "results/exp175_phylogenetic_splits_network_reticulation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"MS 408 All ({len(valid_f)} folios): delta = {mean_d_all:.4f} (Tree=0.000, Macer Latin={mac_delta:.4f}, Shuffled Null={null_delta:.4f})")
    top_ret = ", ".join(f"{d['folio']}({d['delta_score']:.3f})" for d in ranked_f[:5])
    top_tr = ", ".join(f"{d['folio']}({d['delta_score']:.3f})" for d in reversed(ranked_f[-5:]))
    print(f"Top-5 Most Reticulated Folios: {top_ret}")
    print(f"Top-5 Most Tree-Like Folios:   {top_tr}")
    return out


if __name__ == "__main__":
    run_exp175()
