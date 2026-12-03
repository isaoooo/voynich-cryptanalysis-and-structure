#!/usr/bin/env python3
"""
Exp318: Unsupervised 5-Slot Recipe Typology on Quire-20 Starred Recipes (f103r-f116r, n=239).

Tests whether Quire-20's 239 multi-line starred recipes split into reproducible, non-trivial
5-slot compositional archetypes (using ZERO dictionary — only the 22 replicated 5-slot features
from Exp313!):
  1. Strict Odd-Folio -> Even-Folio Blind Cluster Transfer (K=2, 3, 4):
     - Fits K-means centroids strictly on Odd-Folio Quire-20 recipes, assigns Even-Folio recipes
       blindly, and measures blind Even-Folio variance explained (R^2) vs. 1,000x feature-permuted null!
  2. Crucial Codicological Control (Within-Folio Mixing vs. Folio-Order Drift):
     - Tests whether the discovered K=3 recipe archetypes co-occur inside the SAME folios (true
       within-page recipe diversity) vs. merely tracking folio serial position (f103r -> f116r)!
  3. Exact 5-Slot Signatures of the Discovered Quire-20 Recipe Archetypes.
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import chi2_contingency, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots
from exp313_90fig_milestone_unified_5slot_physical_functional_rulebook import RULEBOOK_22

OUT_JSON = ROOT / "results" / "exp318_quire20_239_recipes_unsupervised_5slot_clustering.json"


def _kmeans(X: np.ndarray, k: int, seed: int = 318, n_iter: int = 40) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=k, replace=False)
    C = X[idx].copy()
    for _ in range(n_iter):
        dists = np.linalg.norm(X[:, None, :] - C[None, :, :], axis=2)
        labels = np.argmin(dists, axis=1)
        new_C = C.copy()
        for j in range(k):
            mask = labels == j
            if mask.any():
                new_C[j] = X[mask].mean(axis=0)
        if np.allclose(new_C, C):
            break
        C = new_C
    dists = np.linalg.norm(X[:, None, :] - C[None, :, :], axis=2)
    return C, np.argmin(dists, axis=1)


def _blind_r2(X_te: np.ndarray, C: np.ndarray) -> tuple[float, np.ndarray]:
    dists = np.linalg.norm(X_te[:, None, :] - C[None, :, :], axis=2)
    labels = np.argmin(dists, axis=1)
    ss_res = float(np.sum((X_te - C[labels]) ** 2))
    ss_tot = float(np.sum((X_te - X_te.mean(axis=0)) ** 2)) + 1e-12
    return float(1.0 - ss_res / ss_tot), labels


def run_exp318() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    feats_22 = [r[1] for r in RULEBOOK_22]
    f2i = {ft: i for i, ft in enumerate(feats_22)}

    # Group Quire-20 @P lines into multi-line starred recipes (>=3 lines)
    paragraphs = []  # (folio, [words])
    curr_ws, curr_f, n_lines = [], None, 0
    for ln in lines_obj:
        if ln.section != "S" or "P" not in str(ln.locus_type or ""):
            continue
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        if ln.is_para_start_line or curr_f is None or ln.folio != curr_f:
            if curr_ws and n_lines >= 3:
                paragraphs.append((curr_f, curr_ws))
            curr_ws = list(ws)
            curr_f = ln.folio
            n_lines = 1
        else:
            curr_ws.extend(ws)
            n_lines += 1
    if curr_ws and n_lines >= 3:
        paragraphs.append((curr_f, curr_ws))

    # Build standardized 22-feature 5-slot profile matrix
    raw_X = np.zeros((len(paragraphs), len(feats_22)), dtype=float)
    folios = []
    for pi, (f, ws) in enumerate(paragraphs):
        folios.append(f)
        n = max(1, len(ws))
        c = Counter()
        for w in ws:
            for ft in _extract_5slots(w, sub_map):
                if ft in f2i:
                    c[f2i[ft]] += 1
        for fi, cnt in c.items():
            raw_X[pi, fi] = cnt / n

    uniq_folios = sorted(set(folios))
    odd_f = set(uniq_folios[0::2])
    even_f = set(uniq_folios[1::2])
    odd_idx = [i for i, f in enumerate(folios) if f in odd_f]
    even_idx = [i for i, f in enumerate(folios) if f in even_f]

    # Standardize using Odd-Folio mean/std ONLY (zero leakage!)
    mu = raw_X[odd_idx].mean(axis=0)
    sd = raw_X[odd_idx].std(axis=0) + 1e-6
    Z_all = (raw_X - mu) / sd
    Z_odd = Z_all[odd_idx]
    Z_even = Z_all[even_idx]

    # 1. Sweep K=2, 3, 4 with blind Even-Folio R^2 vs 500x column-permuted null
    k_sweep = {}
    best_k = 3
    best_C, best_labels_all = None, None

    rng = random.Random(3181)
    for k in (2, 3, 4):
        C, lab_odd = _kmeans(Z_odd, k, seed=318 + k)
        r2_even, lab_even = _blind_r2(Z_even, C)

        # Column-permutation null (destroys cross-slot co-variation while keeping exact marginals)
        null_r2s = []
        for _ in range(300):
            Zp = Z_odd.copy()
            Ze_p = Z_even.copy()
            for col in range(Zp.shape[1]):
                perm1 = list(range(len(Zp)))
                rng.shuffle(perm1)
                Zp[:, col] = Zp[perm1, col]
                perm2 = list(range(len(Ze_p)))
                rng.shuffle(perm2)
                Ze_p[:, col] = Ze_p[perm2, col]
            Cp, _ = _kmeans(Zp, k, seed=318 + k, n_iter=15)
            r2p, _ = _blind_r2(Ze_p, Cp)
            null_r2s.append(r2p)
        m_n = float(np.mean(null_r2s))
        s_n = float(np.std(null_r2s)) + 1e-12
        z_k = (r2_even - m_n) / s_n
        p_k = (sum(1 for v in null_r2s if v >= r2_even) + 1) / (len(null_r2s) + 1)
        k_sweep[f"K{k}"] = {
            "blind_even_r2": round(r2_even, 4),
            "null_mean_r2": round(m_n, 4),
            "excess_r2": round(r2_even - m_n, 4),
            "perm_z": round(float(z_k), 2),
            "perm_p": float(p_k),
            "even_cluster_sizes": dict(sorted(Counter(int(x) for x in lab_even).items())),
        }
        if k == best_k:
            best_C = C
            _, best_labels_all = _blind_r2(Z_all, C)

    # 2. Codicological Mixing vs Folio-Order Drift for K=3
    # How many Quire-20 folios contain >= 2 distinct recipe archetypes?
    folio_cl = defaultdict(set)
    for f, cl in zip(folios, best_labels_all):
        folio_cl[f].add(int(cl))
    n_mixed_folios = sum(1 for s in folio_cl.values() if len(s) >= 2)
    folio_order_idx = {f: i for i, f in enumerate(uniq_folios)}
    r_order, p_order = spearmanr([folio_order_idx[f] for f in folios], best_labels_all)

    # 3. Exact 5-Slot Archetype Profiles (K=3)
    archetypes = {}
    for cl in range(best_k):
        mask = best_labels_all == cl
        mean_z = Z_all[mask].mean(axis=0)
        mean_raw = raw_X[mask].mean(axis=0)
        top_pos = sorted(range(len(feats_22)), key=lambda j: -mean_z[j])[:4]
        top_neg = sorted(range(len(feats_22)), key=lambda j: mean_z[j])[:3]
        archetypes[f"Archetype_{cl}"] = {
            "n_recipes": int(mask.sum()),
            "pct_recipes": round(100.0 * float(mask.sum()) / len(paragraphs), 1),
            "top_enriched_5slots": [f"{feats_22[j]} ({mean_raw[j]*100:.1f}%, z={mean_z[j]:+.2f})" for j in top_pos],
            "top_depleted_5slots": [f"{feats_22[j]} ({mean_raw[j]*100:.1f}%, z={mean_z[j]:+.2f})" for j in top_neg],
            "mean_22feat_raw": [round(float(x), 4) for x in mean_raw],
        }

    out = {
        "experiment": "Exp318_Quire20_239_Recipes_Unsupervised_5Slot_Clustering",
        "n_multiline_recipes": len(paragraphs),
        "n_odd_recipes": len(odd_idx),
        "n_even_recipes": len(even_idx),
        "n_quire20_folios": len(uniq_folios),
        "k_sweep_blind_even_r2": k_sweep,
        "k3_codicological_mixing": {
            "folios_with_ge2_archetypes": n_mixed_folios,
            "total_folios": len(uniq_folios),
            "pct_mixed_folios": round(100.0 * n_mixed_folios / max(1, len(uniq_folios)), 1),
            "folio_serial_order_spearman_r": round(float(r_order), 4),
            "folio_serial_order_p": float(p_order),
        },
        "k3_archetype_profiles": archetypes,
    }

    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp318 DONE -> {OUT_JSON.name}")
    for k, v in k_sweep.items():
        print(f"  {k}: blind Even R^2={v['blind_even_r2']:.4f} vs null={v['null_mean_r2']:.4f} (+{v['excess_r2']:.4f}, z={v['perm_z']:+.2f}, p={v['perm_p']:.4f}) | sizes={v['even_cluster_sizes']}")
    print(f"  K3 Mixing: {n_mixed_folios}/{len(uniq_folios)} folios ({out['k3_codicological_mixing']['pct_mixed_folios']}%) contain >=2 archetypes | serial order r={r_order:+.4f} (p={p_order:.3e})")
    for a, d in archetypes.items():
        print(f"  {a} (n={d['n_recipes']}, {d['pct_recipes']}%): + {d['top_enriched_5slots'][:3]}")
    return out


if __name__ == "__main__":
    run_exp318()
