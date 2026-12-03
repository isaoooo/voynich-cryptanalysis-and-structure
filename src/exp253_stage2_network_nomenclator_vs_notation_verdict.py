#!/usr/bin/env python3
"""
Exp253: Stage-2 Root Co-Occurrence Network Community Showdown —
Opaque-Root Renaissance Nomenclators vs. Structured Non-Linguistic Notations (4 Graph Invariants)!

Exp218 compared macro-lexical growth (Heaps/Hapax/Fano) on Stage-1 peeled cores (favoring
Nomenclators 1.76x). Exp253 runs an independent **density-matched PPMI co-occurrence graph
topology showdown** directly on MS 408's validated **Stage-2 Allomorph Skeleton Roots**
(matched N = 10,000 tokens, Top-120 roots, window +/-4, strictly fixed 5% undirected edge density):
  - Class [13] Opaque-Root Natural-Language Nomenclators (Macer Latin, Celsus Latin, Old Italian)
  - Class [14] Structured Non-Linguistic Notations (Alfonsine Table, ABC Bar Motifs, Workshop C)

Evaluates 4 scale-free network invariants:
  1. Triangle Clustering Coefficient / ER-Null (5% density)
  2. PPMI Spectral Effective Rank (Participation Ratio / V)
  3. Degree Assortativity r
  4. Spectral 2-Way Community Modularity Q
"""
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp218_final_2class_nomenclator_vs_notation_showdown import (
    _gen_alfonsine_ephemeris_cores,
    _gen_abc_bar_motif_cores,
    _gen_finite_slot_workshop_cores,
)
from exp245_root_internal_allomorph_homophone_discovery import _skeletonize_core

OUT_JSON = ROOT / "results" / "exp253_stage2_network_nomenclator_vs_notation_verdict.json"


def _ppmi_network_4invariants(tokens: list[str], n_max: int = 10000, top_v: int = 120, edge_density: float = 0.05) -> dict:
    toks = tokens[:n_max]
    cnt = Counter(toks)
    vocab = [w for w, _ in cnt.most_common(top_v)]
    V = len(vocab)
    idx = {w: i for i, w in enumerate(vocab)}

    co = np.zeros((V, V), dtype=float)
    for i, u in enumerate(toks):
        iu = idx.get(u)
        if iu is None:
            continue
        for j in range(max(0, i - 4), min(len(toks), i + 5)):
            if i == j:
                continue
            iv = idx.get(toks[j])
            if iv is not None and iv != iu:
                co[iu, iv] += 1.0

    tot = max(co.sum(), 1.0)
    p_ij = co / tot
    p_i = p_ij.sum(axis=1, keepdims=True)
    p_j = p_ij.sum(axis=0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log2(p_ij / (p_i * p_j + 1e-12))
    ppmi = np.maximum(np.nan_to_num(pmi, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    np.fill_diagonal(ppmi, 0.0)

    # 1. PPMI Spectral Effective Rank (Participation Ratio / V)
    sv = np.linalg.svd(ppmi, compute_uv=False)
    sv2 = sv ** 2
    pr = float((sv2.sum() ** 2) / max((sv2 ** 2).sum(), 1e-12)) / max(V, 1)

    # Threshold upper triangle to exact `edge_density` (5%)
    iu_idx, ju_idx = np.triu_indices(V, k=1)
    vals = ppmi[iu_idx, ju_idx]
    n_edges = max(int(round(edge_density * len(vals))), 1)
    top_e = np.argsort(-vals)[:n_edges]
    A = np.zeros((V, V), dtype=float)
    for e in top_e:
        if vals[e] > 0:
            u, v = iu_idx[e], ju_idx[e]
            A[u, v] = 1.0
            A[v, u] = 1.0

    # 2. Triangle Clustering / ER-Null (density p = 2m / (V(V-1)))
    m = A.sum() / 2.0
    actual_dens = float(2.0 * m / max(V * (V - 1), 1))
    deg = A.sum(axis=1)
    A3_diag = np.diag(A @ A @ A)
    denom = deg * (deg - 1.0)
    valid = denom > 0
    clust = float(np.mean(A3_diag[valid] / denom[valid])) if np.any(valid) else 0.0
    clust_ratio = float(clust / max(actual_dens, 1e-9))

    # 3. Degree Assortativity r
    es = np.argwhere(np.triu(A, k=1) > 0)
    if len(es) >= 5:
        d1 = deg[es[:, 0]]
        d2 = deg[es[:, 1]]
        dm = np.concatenate([d1, d2])
        dn = np.concatenate([d2, d1])
        assort = float(np.corrcoef(dm, dn)[0, 1]) if dm.std() > 1e-9 else 0.0
    else:
        assort = 0.0

    # 4. Spectral Modularity Q (leading eigenvector of modularity matrix B = A - k k^T / 2m)
    if m > 0:
        B = A - np.outer(deg, deg) / (2.0 * m)
        evals, evecs = np.linalg.eigh(B)
        v_max = evecs[:, -1]
        s = np.where(v_max >= 0, 1.0, -1.0)
        mod_q = float((s @ B @ s) / (4.0 * m))
    else:
        mod_q = 0.0

    return {
        "clustering_over_er": round(clust_ratio, 3),
        "spectral_eff_rank": round(pr, 4),
        "degree_assortativity": round(assort, 4),
        "spectral_modularity_Q": round(mod_q, 4),
    }


def run_exp253() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]

    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_s2 = [
        _skeletonize_core(c, sub_map, True)
        for ln in lines_obj if ln.locus_class == "P"
        for t in ln.tokens if t.word.isalpha() and len(t.word) >= 3
        for c in [_peel_voynich_core(t.word)] if len(c) >= 2
    ]

    med_lat = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    mac_w = [w[:4] for w in re.findall(r"[a-z]+", str(med_lat["Macer_Floridus_DeViribusHerbarum_11c"]).lower()) if len(w) >= 3]
    cel_w = [w[:4] for w in re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8", errors="ignore").lower()) if len(w) >= 3]
    ita_w = [w[:4] for w in re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8", errors="ignore").lower()) if len(w) >= 3]

    alf_w = _gen_alfonsine_ephemeris_cores(10000, seed=42)
    abc_w = _gen_abc_bar_motif_cores(10000, seed=42)
    wks_w = _gen_finite_slot_workshop_cores(10000, seed=42)

    streams = {
        "MS408_Stage2_Roots": ("TARGET", ms_s2),
        "Nomenclator_Celsus_Latin": ("CLASS13_NOMENCLATOR", cel_w),
        "Nomenclator_Macer_Latin": ("CLASS13_NOMENCLATOR", mac_w),
        "Nomenclator_Old_Italian": ("CLASS13_NOMENCLATOR", ita_w),
        "Notation_Alfonsine_Table": ("CLASS14_NOTATION", alf_w),
        "Notation_ABC_Bar_Motifs": ("CLASS14_NOTATION", abc_w),
        "Notation_Finite_WorkshopC": ("CLASS14_NOTATION", wks_w),
    }

    invs = {k: {"class": cls, **_ppmi_network_4invariants(toks)} for k, (cls, toks) in streams.items()}
    keys4 = ["clustering_over_er", "spectral_eff_rank", "degree_assortativity", "spectral_modularity_Q"]
    names = list(streams.keys())
    X = np.array([[invs[nm][k] for k in keys4] for nm in names], dtype=float)
    Z = (X - X.mean(axis=0)) / np.maximum(X.std(axis=0), 1e-9)
    ms_z = Z[0]

    dists = {}
    for i, nm in enumerate(names[1:], 1):
        dists[nm] = round(float(np.linalg.norm(Z[i] - ms_z)), 3)

    nom_dists = [dists[nm] for nm in names[1:] if invs[nm]["class"] == "CLASS13_NOMENCLATOR"]
    not_dists = [dists[nm] for nm in names[1:] if invs[nm]["class"] == "CLASS14_NOTATION"]
    mean_nom = float(np.mean(nom_dists))
    mean_not = float(np.mean(not_dists))
    winner = "CLASS13_NOMENCLATOR" if mean_nom < mean_not else "CLASS14_NOTATION"
    ratio = round(max(mean_nom, mean_not) / max(min(mean_nom, mean_not), 1e-9), 2)

    ranked = sorted(
        [{"stream": nm, **invs[nm], "dist_4d_to_ms408": dists[nm]} for nm in names[1:]],
        key=lambda x: x["dist_4d_to_ms408"],
    )

    res = {
        "experiment": "Exp253_Stage2_Network_Nomenclator_vs_Notation_Showdown",
        "ms408_stage2_network": invs["MS408_Stage2_Roots"],
        "ranked_competitors": ranked,
        "class_mean_4d_distances": {
            "CLASS13_NOMENCLATOR_mean_dist": round(mean_nom, 3),
            "CLASS14_NOTATION_mean_dist": round(mean_not, 3),
            "winning_class": winner,
            "proximity_advantage_ratio": ratio,
        },
        "headline_metrics": {
            "ms408_clust_over_er": invs["MS408_Stage2_Roots"]["clustering_over_er"],
            "ms408_spectral_eff_rank": invs["MS408_Stage2_Roots"]["spectral_eff_rank"],
            "ms408_modularity_Q": invs["MS408_Stage2_Roots"]["spectral_modularity_Q"],
            "class13_nomenclator_mean_dist": round(mean_nom, 3),
            "class14_notation_mean_dist": round(mean_not, 3),
            "winning_class": winner,
            "proximity_advantage_ratio": ratio,
            "closest_single_stream": ranked[0]["stream"],
            "closest_single_dist": ranked[0]["dist_4d_to_ms408"],
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("Exp253 Stage-2 Root PPMI Network Topology Showdown (5% density, Top-120):")
    t = invs["MS408_Stage2_Roots"]
    print(f"  TARGET MS408_Stage2_Roots      | Clust={t['clustering_over_er']:.2f}x | EffRank={t['spectral_eff_rank']:.4f} | Assort={t['degree_assortativity']:+.3f} | ModQ={t['spectral_modularity_Q']:.3f}")
    for r in ranked:
        print(f"  {r['stream']:28s} | d4D={r['dist_4d_to_ms408']:.3f} | Clust={r['clustering_over_er']:.2f}x | EffRank={r['spectral_eff_rank']:.4f} | Assort={r['degree_assortativity']:+.3f} | ModQ={r['spectral_modularity_Q']:.3f}")
    print(f"  CLASS VERDICT: {winner} wins ({mean_nom:.3f} vs {mean_not:.3f}, {ratio}x closer!)")
    return res


if __name__ == "__main__":
    run_exp253()
