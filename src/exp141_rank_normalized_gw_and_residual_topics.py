#!/usr/bin/env python3
"""
Experiment 141: Rank-Normalized Gromov-Wasserstein Graph Geometry (Zero Density Confound)
& Residual Currier-B Semantic Topic Axis Decomposition (Odd -> Blind Even).
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp23_canonical_stem_peeling_and_reanalysis import learn_unsupervised_commutation_peeler
from ivtff_parser import parse_ivtff


def run_exp141() -> dict:
    print("=" * 72)
    print("EXP 141: RANK-NORMALIZED GW GEOMETRY & RESIDUAL TOPIC AXES (ODD->EVEN)")
    print("=" * 72)

    gpu = json.loads((ROOT / "data/ms408_colab_gpu_v680_suite.json").read_text(encoding="utf-8"))
    gw = gpu["GPU_141_rank_normalized_gw"]
    ranked = sorted(gw.items(), key=lambda kv: kv[1]["rank_norm_gw_dist"])
    print("\n[141A] Rank-Normalized GW Distance (mean_D == 0.5000 identically for all corpora):")
    for rk, (name, v) in enumerate(ranked, 1):
        print(f"  #{rk} {name:26s} | RankNorm_GW = {v['rank_norm_gw_dist']:.6f} (mean_D={v['mean_D']:.4f})")

    # [141B] Residual Currier-B Spectral Topic Axes (Odd -> Blind Even)
    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    odd_q = {chr(ord("A") + i) for i in range(0, 20, 2)}
    even_q = {chr(ord("A") + i) for i in range(1, 20, 2)}
    odd_p = [(l.folio, bool(l.is_para_start_line), set(), [t.word for t in l.tokens]) for l in lines if l.locus_class == "P" and len(l.tokens) >= 2 and fmeta.get(l.folio, {}).get("Q", "") in odd_q and fmeta.get(l.folio, {}).get("L") == "B"]
    even_p = [(l.folio, bool(l.is_para_start_line), set(), [t.word for t in l.tokens]) for l in lines if l.locus_class == "P" and len(l.tokens) >= 2 and fmeta.get(l.folio, {}).get("Q", "") in even_q and fmeta.get(l.folio, {}).get("L") == "B"]
    _, peeler, _ = learn_unsupervised_commutation_peeler(odd_p)

    def _cooc(seq):
        c = Counter()
        co = defaultdict(Counter)
        for _, ps, _, ws in seq:
            L = len(ws)
            sts = [peeler(w, bool(ps and j == 0), j == L - 1) for j, w in enumerate(ws)]
            c.update(sts)
            for j, s in enumerate(sts):
                for k in range(max(0, j - 2), min(L, j + 3)):
                    if k != j: co[s][sts[k]] += 1
        return c, co

    c_o, co_o = _cooc(odd_p)
    c_e, co_e = _cooc(even_p)
    shared = sorted([s for s in c_o if c_o[s] >= 12 and c_e[s] >= 12])
    n = len(shared)
    si = {s: i for i, s in enumerate(shared)}

    def _mat(co):
        M = np.zeros((n, n), dtype=np.float64)
        for s, i in si.items():
            for nw, v in co[s].items():
                if nw in si: M[i, si[nw]] = v
        M = np.log1p(M)
        M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-8)
        return M @ M.T

    S_o, S_e = _mat(co_o), _mat(co_e)
    # Spectral decomposition of Odd similarity matrix -> project Even similarity onto Odd eigenvectors
    evals_o, evecs_o = np.linalg.eigh(S_o)
    idx_desc = np.argsort(evals_o)[::-1]
    evecs_o = evecs_o[:, idx_desc]
    evals_e, evecs_e = np.linalg.eigh(S_e)
    evecs_e = evecs_e[:, np.argsort(evals_e)[::-1]]

    axis_rep = {}
    for k in range(1, 6):
        # Measure how well Odd axis k aligns with Even's top-5 subspace (canonical correlation proxy)
        v_o = evecs_o[:, k]  # skip trivial DC mode 0
        # Best absolute Spearman alignment with Even's non-DC axes 1..5
        best_r = max(abs(float(spearmanr(v_o, evecs_e[:, j])[0])) for j in range(1, 6))
        top_pos = [shared[i] for i in np.argsort(v_o)[-4:][::-1]]
        top_neg = [shared[i] for i in np.argsort(v_o)[:4]]
        axis_rep[f"axis_{k}"] = {"max_abs_spearman_vs_even_top5": round(best_r, 4), "pos_pole": top_pos, "neg_pole": top_neg}
        print(f"  [Residual Topic Axis {k}] Even alignment |r|={best_r:.4f} | +pole={top_pos} vs -pole={top_neg}")

    out = {
        "gpu_device": gpu["gpu_device"],
        "141A_rank_normalized_gw": gw,
        "closest_corpus_rank_norm_gw": ranked[0][0],
        "141B_residual_currierB_topic_axes": {"n_shared_stems": n, "axes": axis_rep},
    }
    (ROOT / "results/exp141_rank_normalized_gw_and_residual_topics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved -> results/exp141_rank_normalized_gw_and_residual_topics.json")
    return out


if __name__ == "__main__":
    run_exp141()
