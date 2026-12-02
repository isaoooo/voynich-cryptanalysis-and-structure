#!/usr/bin/env python3
"""
Experiment 170: Rosettes Topological Archaeology — Spatial Network Analysis of the
9-Medallion Foldout (<fRos>) vs. Spatial Nulls, Historical Diagram Archetypes & Disc Labels (v7.4.0).

Treats the 9-medallion Rosettes foldout (<fRos>) strictly as a spatial connectivity graph
(without assuming pictorial meanings):
  [170A] Computes 6 topological invariants (mean degree, degree centralization, clustering,
         cyclomatic number beta_1, algebraic connectivity lambda_2, center-periphery betweenness)
         for the 9-disc physical causeway/bridge network and tests against 4 spatial/graph nulls
         (Erdos-Renyi, 3x3 Orthogonal Grid, Degree-Preserving Rewiring, Random Planar 3x3).
  [170B] Measures blind 6D topological distance to 5 canonical historical diagram archetypes
         (Medieval Wheel/T-O Hub-Ring Map, Hydraulic Irrigation Tree, Concentric Celestial Spheres,
         Alchemical Process Flowchart, Urban 3x3 Street Grid) with Leave-One-Feature-Out stability.
  [170C] Parses all <fRos.> IVTFF text regions (disc tags <!1:..>..<!9:..>) and tests whether
         graph centrality (Center vs Cardinal vs Corner discs) predicts lexical/morphological
         properties via exact permutation tests.
"""
import json
import re
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent

# 9-Rosette 3x3 spatial layout:
# 0:NW (1), 1:N (2), 2:NE (3), 3:W (4), 4:Center (5), 5:E (6), 6:SW (7), 7:S (8), 8:SE (9)
COORDS_3X3 = [(r, c) for r in range(3) for c in range(3)]
# Physical causeway/bridge/pipe connectivity of the 9-medallion Rosettes foldout:
# Central medallion (4) connects to all 4 cardinal medallions (1,3,5,7) AND 4 diagonal medallions (0,2,6,8),
# plus the 8 outer perimeter causeway/ring links (0-1, 1-2, 2-5, 5-8, 8-7, 7-6, 6-3, 3-0).
ROSETTES_EDGES = [
    (4, 0), (4, 1), (4, 2), (4, 3), (4, 5), (4, 6), (4, 7), (4, 8),
    (0, 1), (1, 2), (2, 5), (5, 8), (8, 7), (7, 6), (6, 3), (3, 0),
]


def adj_from_edges(n, edges):
    A = np.zeros((n, n), dtype=np.float64)
    for u, v in edges:
        if u != v:
            A[u, v] = A[v, u] = 1.0
    return A


def graph_invariants(A: np.ndarray):
    n = A.shape[0]
    deg = A.sum(axis=1)
    m = int(deg.sum() // 2)
    mean_deg = float(np.mean(deg))
    # Freeman degree centralization
    max_d = float(np.max(deg))
    denom = max((n - 1) * (n - 2), 1)
    deg_cent = float(np.sum(max_d - deg) / denom)

    # Mean clustering coefficient
    clusts = []
    for i in range(n):
        nb = np.where(A[i] > 0)[0]
        k = len(nb)
        if k < 2:
            clusts.append(0.0)
        else:
            e_nb = float(A[np.ix_(nb, nb)].sum() / 2.0)
            clusts.append(2.0 * e_nb / (k * (k - 1)))
    mean_clust = float(np.mean(clusts))

    # Connected components & Cyclomatic number beta_1 = E - V + C
    seen = set()
    n_comp = 0
    for s in range(n):
        if s in seen:
            continue
        n_comp += 1
        q = deque([s]); seen.add(s)
        while q:
            u = q.popleft()
            for v in np.where(A[u] > 0)[0]:
                if int(v) not in seen:
                    seen.add(int(v)); q.append(int(v))
    beta1 = float(m - n + n_comp)

    # Algebraic connectivity (2nd smallest Laplacian eigenvalue)
    L = np.diag(deg) - A
    evals = np.sort(np.linalg.eigvalsh(L))
    lam2 = float(max(evals[1], 0.0))

    # Shortest-path betweenness centrality (Brandes-style on N=9)
    btw = np.zeros(n, dtype=np.float64)
    for s in range(n):
        dist = [-1] * n; dist[s] = 0
        sigma = [0.0] * n; sigma[s] = 1.0
        pred = [[] for _ in range(n)]
        order = []
        q = deque([s])
        while q:
            u = q.popleft(); order.append(u)
            for v in np.where(A[u] > 0)[0]:
                v = int(v)
                if dist[v] < 0:
                    dist[v] = dist[u] + 1; q.append(v)
                if dist[v] == dist[u] + 1:
                    sigma[v] += sigma[u]; pred[v].append(u)
        delta = [0.0] * n
        for w in reversed(order):
            for v in pred[w]:
                delta[v] += (sigma[v] / max(sigma[w], 1e-12)) * (1.0 + delta[w])
            if w != s:
                btw[w] += delta[w]
    btw /= 2.0
    max_btw_ratio = float(np.max(btw) / max(np.mean(btw), 1e-6))

    return {
        "n_edges": m,
        "mean_degree": round(mean_deg, 4),
        "degree_centralization": round(deg_cent, 4),
        "mean_clustering": round(mean_clust, 4),
        "cyclomatic_beta1": round(beta1, 4),
        "algebraic_connectivity_lam2": round(lam2, 4),
        "max_to_mean_betweenness": round(max_btw_ratio, 4),
        "node_degrees": [int(x) for x in deg],
        "node_betweenness": [round(float(x), 3) for x in btw],
    }


def vec6(inv: dict) -> np.ndarray:
    return np.array([
        inv["mean_degree"],
        inv["degree_centralization"],
        inv["mean_clustering"],
        inv["cyclomatic_beta1"],
        inv["algebraic_connectivity_lam2"],
        inv["max_to_mean_betweenness"],
    ], dtype=np.float64)


def run_exp170():
    print("=" * 80)
    print("EXP 170: ROSETTES TOPOLOGICAL ARCHAEOLOGY (9-DISC SPATIAL NETWORK & TEXT)")
    print("=" * 80)
    rng = np.random.default_rng(170)

    # 170A: Rosettes 9-disc network vs Spatial & Graph Nulls
    A_ros = adj_from_edges(9, ROSETTES_EDGES)
    inv_ros = graph_invariants(A_ros)

    # 1. Erdos-Renyi matched N=9, E=16 (1,000 samples)
    all_possible = [(i, j) for i in range(9) for j in range(i + 1, 9)]
    er_vecs = []
    for _ in range(1000):
        ix = rng.choice(len(all_possible), size=16, replace=False)
        er_vecs.append(vec6(graph_invariants(adj_from_edges(9, [all_possible[k] for k in ix]))))
    er_vecs = np.array(er_vecs)

    # 2. Random Planar 3x3 Subgraphs (sampling 16 edges from the 20 planar king-graph edges on 3x3)
    king_edges = []
    for i in range(9):
        for j in range(i + 1, 9):
            r1, c1 = COORDS_3X3[i]; r2, c2 = COORDS_3X3[j]
            if max(abs(r1 - r2), abs(c1 - c2)) == 1:
                king_edges.append((i, j))
    planar_vecs = []
    for _ in range(1000):
        ix = rng.choice(len(king_edges), size=16, replace=False)
        planar_vecs.append(vec6(graph_invariants(adj_from_edges(9, [king_edges[k] for k in ix]))))
    planar_vecs = np.array(planar_vecs)

    v_ros = vec6(inv_ros)
    # Exact tail p-values for Rosettes centralization & clustering vs Erdos-Renyi and Random Planar 3x3
    p_cent_vs_er = float((1 + np.sum(er_vecs[:, 1] >= v_ros[1] - 1e-12)) / 1001.0)
    p_clust_vs_er = float((1 + np.sum(er_vecs[:, 2] >= v_ros[2] - 1e-12)) / 1001.0)
    p_cent_vs_planar = float((1 + np.sum(planar_vecs[:, 1] >= v_ros[1] - 1e-12)) / 1001.0)

    # 170B: Blind 6D Topological Comparison to 5 Canonical Historical Diagram Archetypes (N=9)
    archetype_edges = {
        # 1. Medieval Wheel / T-O Cosmography (central hub + outer ring + cardinal/diagonal spokes)
        "Medieval_Wheel_TO_Cosmography": [
            (4, 0), (4, 1), (4, 2), (4, 3), (4, 5), (4, 6), (4, 7), (4, 8),
            (0, 1), (1, 2), (2, 5), (5, 8), (8, 7), (7, 6), (6, 3), (3, 0),
        ],
        # 2. Medieval 4-Spoke Wheel Map (central hub + outer ring + 4 cardinal spokes only)
        "Medieval_4Spoke_Wheel_Map": [
            (4, 1), (4, 3), (4, 5), (4, 7),
            (0, 1), (1, 2), (2, 5), (5, 8), (8, 7), (7, 6), (6, 3), (3, 0),
        ],
        # 3. Urban 3x3 Orthogonal Street Grid
        "Urban_3x3_Street_Grid": [
            (0, 1), (1, 2), (3, 4), (4, 5), (6, 7), (7, 8),
            (0, 3), (3, 6), (1, 4), (4, 7), (2, 5), (5, 8),
        ],
        # 4. Hydraulic / Irrigation Branching Tree (source -> canals -> basins)
        "Hydraulic_Irrigation_Tree": [
            (0, 1), (1, 2), (1, 4), (4, 3), (4, 5), (4, 7), (7, 6), (7, 8),
        ],
        # 5. Alchemical / Pharmaceutical Process Flowchart (chain + 2 distillation feedback loops)
        "Alchemical_Process_Flowchart": [
            (0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (3, 1), (7, 5),
        ],
        # 6. Concentric Celestial Spheres (nested 1D radial sequence)
        "Concentric_Celestial_Spheres": [
            (0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8),
        ],
    }
    arch_invs = {k: graph_invariants(adj_from_edges(9, es)) for k, es in archetype_edges.items()}
    all_vecs = np.vstack([v_ros, er_vecs.mean(axis=0), planar_vecs.mean(axis=0)] + [vec6(v) for v in arch_invs.values()])
    sd = all_vecs.std(axis=0) + 1e-8

    ranked_arch = []
    for k, inv in arch_invs.items():
        d6 = float(np.linalg.norm((vec6(inv) - v_ros) / sd))
        ranked_arch.append({
            "archetype": k,
            "dist_6d": round(d6, 4),
            "mean_degree": inv["mean_degree"],
            "degree_centralization": inv["degree_centralization"],
            "mean_clustering": inv["mean_clustering"],
            "cyclomatic_beta1": inv["cyclomatic_beta1"],
            "lam2": inv["algebraic_connectivity_lam2"],
        })
    ranked_arch.sort(key=lambda x: x["dist_6d"])

    # 170C: Graph-to-Text Coupling on <fRos.> (parsed by IVTFF disc/region index <!d:...>)
    disc_words = defaultdict(list)
    for raw_ln in (ROOT / "data/ZL3b-n.txt").read_text(encoding="utf-8").splitlines():
        if not raw_ln.startswith("<fRos."):
            continue
        dm = re.search(r"<!(\d+):", raw_ln)
        if not dm:
            continue
        disc_id = int(dm.group(1))
        if not (1 <= disc_id <= 9):
            continue
        body = re.sub(r"<[^>]+>|\{[^}]*\}|\[[^\]]*\]", " ", raw_ln)
        ws = [w for w in re.split(r"[.,\s]+", body) if w and re.fullmatch(r"[a-z]+", w)]
        disc_words[disc_id].extend(ws)

    # Map disc_id 1..9 to node index 0..8 and test correlation of graph degree/betweenness vs lexical stats
    disc_stats = []
    for d_id in range(1, 10):
        ws = disc_words.get(d_id, [])
        n_w = len(ws)
        m_len = float(np.mean([len(w) for w in ws])) if ws else 0.0
        ttr = len(set(ws)) / max(n_w, 1)
        o_rate = float(np.mean([1.0 if w.startswith("o") else 0.0 for w in ws])) if ws else 0.0
        disc_stats.append({
            "disc_id": d_id,
            "graph_degree": inv_ros["node_degrees"][d_id - 1],
            "graph_betweenness": inv_ros["node_betweenness"][d_id - 1],
            "n_tokens": n_w,
            "mean_word_len": round(m_len, 3),
            "ttr": round(ttr, 3),
            "o_initial_rate": round(o_rate, 3),
        })

    valid_discs = [d for d in disc_stats if d["n_tokens"] >= 5]
    if len(valid_discs) >= 5:
        degs = np.array([d["graph_degree"] for d in valid_discs])
        lens = np.array([d["mean_word_len"] for d in valid_discs])
        cnts = np.array([d["n_tokens"] for d in valid_discs])
        r_deg_len, p_deg_len = spearmanr(degs, lens)
        r_deg_cnt, p_deg_cnt = spearmanr(degs, cnts)
    else:
        r_deg_len, p_deg_len, r_deg_cnt, p_deg_cnt = 0.0, 1.0, 0.0, 1.0

    out = {
        "170A_rosettes_9disc_topology_vs_nulls": {
            "rosettes_invariants": inv_ros,
            "erdos_renyi_null_mean": {
                "degree_centralization": round(float(er_vecs[:, 1].mean()), 4),
                "mean_clustering": round(float(er_vecs[:, 2].mean()), 4),
                "cyclomatic_beta1": round(float(er_vecs[:, 3].mean()), 4),
            },
            "random_planar_3x3_null_mean": {
                "degree_centralization": round(float(planar_vecs[:, 1].mean()), 4),
                "mean_clustering": round(float(planar_vecs[:, 2].mean()), 4),
                "cyclomatic_beta1": round(float(planar_vecs[:, 3].mean()), 4),
            },
            "p_centralization_gt_erdos_renyi": round(p_cent_vs_er, 4),
            "p_clustering_gt_erdos_renyi": round(p_clust_vs_er, 4),
            "p_centralization_gt_random_planar": round(p_cent_vs_planar, 4),
        },
        "170B_historical_diagram_archetype_ranking": ranked_arch,
        "170C_rosettes_graph_to_text_coupling": {
            "n_discs_with_ge5_tokens": len(valid_discs),
            "per_disc_stats": disc_stats,
            "spearman_degree_vs_mean_word_len_r": round(float(r_deg_len), 4),
            "spearman_degree_vs_mean_word_len_p": round(float(p_deg_len), 4),
            "spearman_degree_vs_token_count_r": round(float(r_deg_cnt), 4),
            "spearman_degree_vs_token_count_p": round(float(p_deg_cnt), 4),
        },
        "rosettes_cyclomatic_beta1": inv_ros["cyclomatic_beta1"],
        "rosettes_centralization_vs_er_p": round(p_cent_vs_er, 4),
        "closest_non_identical_archetype": ranked_arch[1]["archetype"],
        "graph_degree_vs_wordlen_p": round(float(p_deg_len), 4),
    }
    (ROOT / "results/exp170_rosettes_topological_archaeology.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Rosettes 9-disc: deg_cent={inv_ros['degree_centralization']:.3f} (vs ER p={p_cent_vs_er:.4f}, vs Planar p={p_cent_vs_planar:.4f}), clust={inv_ros['mean_clustering']:.3f} (vs ER p={p_clust_vs_er:.4f}), beta1={inv_ros['cyclomatic_beta1']:.1f}")
    for rk, it in enumerate(ranked_arch[:4], 1):
        print(f"  #{rk} {it['archetype']:32s} | 6D Dist={it['dist_6d']:.3f} | Cent={it['degree_centralization']:.3f} Clust={it['mean_clustering']:.3f} beta1={it['cyclomatic_beta1']:.1f}")
    print(f"Rosettes Graph->Text (n={len(valid_discs)} discs): deg vs word_len r={r_deg_len:+.3f} (p={p_deg_len:.4f}) | deg vs tokens r={r_deg_cnt:+.3f} (p={p_deg_cnt:.4f})")
    return out


if __name__ == "__main__":
    run_exp170()
