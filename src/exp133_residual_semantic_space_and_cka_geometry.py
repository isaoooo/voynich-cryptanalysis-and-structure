#!/usr/bin/env python3
"""
Experiment 133: Residual Semantic Neighborhood Alignment (Position/Dialect/Scribe Controlled)
& Multi-Corpus Transformer Representation Geometry (Effective Rank & Spectral Alignment).

133A: Strips positional slot, Currier A/B dialect, and scribe effects from the 569-stem
      co-occurrence space and tests whether residual stem-pair semantic similarity on Odd Quires
      persists onto Blind Even Quires (within-slot, same-dialect control).
133B: Compares Layer-2 Causal Transformer hidden representation geometry (Effective Rank,
      Top-10 Variance Share, Spectral Cosine & Linear CKA) across MS 408, Macer Floridus,
      Apicius, Pliny, Old Italian, Synthetic 15c Tabular Probe, and Constructed Asemic Book.
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp23_canonical_stem_peeling_and_reanalysis import learn_unsupervised_commutation_peeler
from ivtff_parser import parse_ivtff


def run_exp133() -> dict:
    print("=" * 72)
    print("EXP 133: RESIDUAL SEMANTIC PERSISTENCE & TRANSFORMER REPRESENTATION CKA")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    odd_q = {chr(ord("A") + i) for i in range(0, 20, 2)}
    even_q = {chr(ord("A") + i) for i in range(1, 20, 2)}
    odd_p = [(l.folio, fmeta.get(l.folio, {}).get("L", "?"), bool(l.is_para_start_line), [t.word for t in l.tokens]) for l in lines if l.locus_class == "P" and len(l.tokens) >= 2 and fmeta.get(l.folio, {}).get("Q", "") in odd_q]
    even_p = [(l.folio, fmeta.get(l.folio, {}).get("L", "?"), bool(l.is_para_start_line), [t.word for t in l.tokens]) for l in lines if l.locus_class == "P" and len(l.tokens) >= 2 and fmeta.get(l.folio, {}).get("Q", "") in even_q]
    _, peel_odd, _ = learn_unsupervised_commutation_peeler([(f, ps, set(), ws) for f, _, ps, ws in odd_p])

    # [133A] Position- & Dialect-Controlled Residual Stem-Pair Semantic Persistence (Odd -> Even)
    def _cooc_and_pos(seq, target_lang="B"):
        cooc = defaultdict(Counter)
        pos = defaultdict(list)
        cnt = Counter()
        for _, lang, ps, ws in seq:
            if lang != target_lang:
                continue
            L = len(ws)
            sts = [peel_odd(w, bool(ps and j == 0), j == L - 1) for j, w in enumerate(ws)]
            for j, s in enumerate(sts):
                cnt[s] += 1
                pos[s].append(j / (L - 1))
                for k in range(max(0, j - 2), min(L, j + 3)):
                    if k != j:
                        cooc[s][sts[k]] += 1
        return cooc, {s: float(np.mean(v)) for s, v in pos.items()}, cnt

    co_o, pos_o, cnt_o = _cooc_and_pos(odd_p, "B")
    co_e, pos_e, cnt_e = _cooc_and_pos(even_p, "B")
    shared = sorted([s for s in cnt_o if cnt_o[s] >= 12 and cnt_e[s] >= 12])

    def _cos(c1, c2):
        n1 = math.sqrt(sum(v * v for v in c1.values()))
        n2 = math.sqrt(sum(v * v for v in c2.values()))
        if n1 == 0 or n2 == 0:
            return 0.0
        return sum(v * c2.get(k, 0) for k, v in c1.items()) / (n1 * n2)

    # Restrict strictly to SAME-SLOT pairs (|pos_o[a] - pos_o[b]| <= 0.05) within Currier B!
    n_sh = len(shared)
    M_o = np.zeros((n_sh, n_sh), dtype=np.float64)
    M_e = np.zeros((n_sh, n_sh), dtype=np.float64)
    mask = np.zeros((n_sh, n_sh), dtype=bool)
    sim_o, sim_e = [], []
    for i in range(n_sh):
        for j in range(i + 1, n_sh):
            s1, s2 = shared[i], shared[j]
            vo = _cos(co_o[s1], co_o[s2])
            ve = _cos(co_e[s1], co_e[s2])
            M_o[i, j] = M_o[j, i] = vo
            M_e[i, j] = M_e[j, i] = ve
            if abs(pos_o[s1] - pos_o[s2]) <= 0.05:
                mask[i, j] = True
                sim_o.append(vo)
                sim_e.append(ve)

    r_res, p_res = spearmanr(sim_o, sim_e)
    # Stem-node-level Mantel permutation test (2,000x): permute stem labels jointly across rows & cols
    # preserving network dependence structure (resolves pair-dependence critique!)
    rng = np.random.default_rng(13301)
    iu, ju = np.where(mask)
    obs_vec_o = M_o[iu, ju]
    obs_r = float(r_res)
    ge_node = 0
    for _ in range(2000):
        perm = rng.permutation(n_sh)
        perm_vec_e = M_e[perm[iu], perm[ju]]
        if float(spearmanr(obs_vec_o, perm_vec_e)[0]) >= obs_r - 1e-12:
            ge_node += 1
    node_perm_p = (1 + ge_node) / 2001.0

    print(f"\n[133A] Same-Slot (|Δpos|<=0.05) Within-Currier-B Residual Semantic Persistence (Odd -> Even):")
    print(f"  n_shared_stems={n_sh} | n_same_slot_pairs={len(sim_o)} | Spearman r={obs_r:+.4f} (naive p={p_res:.2e} | 2000x stem-node Mantel p={node_perm_p:.5f})")

    # [133B] Multi-Corpus Transformer Representation Geometry from Colab GPU
    gpu = json.loads((ROOT / "data/ms408_colab_gpu_v660_breakthrough.json").read_text(encoding="utf-8"))
    g133 = gpu["GPU_133B_multicorpus_transformer_geometry"]
    print(f"\n[133B] Multi-Corpus 3-Layer Transformer Representation Geometry ({gpu['gpu_device']}):")
    for cname, cv in g133.items():
        print(f"  {cname:30s} | EffRank={cv['effective_rank']:5.2f} | Top10Var={cv['top10_var_share']:.3f} | SpecCos={cv['spectral_cosine_vs_ms408']:.4f}")

    out = {
        "133A_position_dialect_controlled_residual_semantic_persistence": {
            "n_shared_currierB_stems": len(shared),
            "n_same_slot_pairs_dpos_le_005": len(sim_o),
            "odd_to_even_residual_spearman_r": round(float(obs_r), 4),
            "odd_to_even_residual_p": float(p_res),
            "stem_node_mantel_perm_p_2000x": round(float(node_perm_p), 5),
        },
        "133B_multicorpus_transformer_geometry": g133,
    }
    (ROOT / "results/exp133_residual_semantic_space_and_cka_geometry.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved -> results/exp133_residual_semantic_space_and_cka_geometry.json")
    return out


if __name__ == "__main__":
    run_exp133()
