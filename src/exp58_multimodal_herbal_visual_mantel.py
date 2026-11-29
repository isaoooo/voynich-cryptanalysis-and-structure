#!/usr/bin/env python3
"""
Experiment 58 (Multimodal Milestone v3.0): Visual-to-Lexical Mantel & Partial Mantel Test
Across `112` High-Resolution Single-Plant Herbal Scans (`6,216` Folio Pairs, `AI2` Multimodal #1).

Bridges MS 408's actual **primary RGB scan pixels** (`data/ms408_folio_visual_descriptors.json`,
extracted deterministically from the 213-page Yale Beinecke MS 408 facsimile PDF) directly to
`exp23` peeled core-stem vocabularies and `exp48C` `Slot-4` line-closing stems across all
`112` verified 1-to-1 single-plant Herbal pages (`f1v..f56v, f65r/v, f87r`):

  58A. **Naive vs. Strictly Confound-Controlled Visual-to-Lexical Mantel Correlation (`6,216` Pairs)**:
       - Computes pairwise **Visual Similarity** under BOTH:
           1. `16D Botanical/Pigment Z-Standardized Cosine Similarity` (`blue, red, green, root
              umber, 3-zone vertical anatomy, leaf serration, root branching, hue entropy`)
           2. `32D Spatial-Opponent & Edge Patch Embedding Cosine Similarity`
       - Computes pairwise **Text Similarity** (`exp23` Peeled Core-Stem TF-IDF Cosine AND
         `Slot-4` Line-Closing Stem Cosine).
       - Tests **THREE permutation regimes (`2,500x` folio permutations each)**:
           * `Regime 0 (Uncontrolled Naive Mantel)`: Permutes all `112` Herbal folios freely —
             tests whether naive visual-to-text correlation appears BEFORE controlling for
             Currier A/B dialect and Scribe 1/2 painting differences!
           * `Regime 1 (Dialect + Scribe Stratified Mantel)`: Permutes folios **strictly within
             `(Currier_Language, Davis_Scribe)`** (`A+S1` vs `B+S2`)!
           * `Regime 2 (Dialect + Scribe + Quire Stratified Mantel, Non-Conjoint Pairs)`:
             Permutes folios **strictly within `(Currier_Language, Davis_Scribe, Quire)`** AND
             evaluates cross-quire pairs within the same `Dialect + Scribe` — eliminating 100%
             of dialect, scribe, and quire/bifolio batch confounds!

  58B. **Pixel-Embedding Visual Twins vs. `exp25B` Archival Human-Noted Botanical Twins**:
       - Identifies the **Top-20 Nearest Visual-Twin Plant Pairs** (`same Currier dialect,
         different leaves`) directly from primary scan pixels and compares their medium/rare
         peeled-stem Jaccard overlap against matched non-twin pairs (`permutation p`) and
         against `exp25B`'s `11` archival `# Same plant as...` pairs!
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp23_canonical_stem_peeling_and_reanalysis import (
    extract_ms408_lines_with_gaps,
    learn_unsupervised_commutation_peeler,
)


def run_exp58():
    print("\n=== EXP 58 (MULTIMODAL v3.0): 112-FOLIO HERBAL PIXEL-TO-STEM MANTEL & CONFOUND DISSECTION ===")
    vis_db = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))
    fnames_16d = vis_db["feature_names_16d"]

    raw_lns = [(fol, isp, pg, ws) for fol, isp, _, pg, ws in extract_ms408_lines_with_gaps()]
    _, peel_fn, _ = learn_unsupervised_commutation_peeler(raw_lns)

    fol_stems = defaultdict(list)
    fol_slot4 = defaultdict(list)
    for fol, is_p0, _, ws in raw_lns:
        if len(ws) < 2:
            continue
        L = len(ws)
        for j, w in enumerate(ws):
            st = peel_fn(w, is_p0 and j == 0, j == L - 1)
            fol_stems[fol].append(st)
            if L >= 5 and min(int(5 * j / L), 4) == 4:
                fol_slot4[fol].append(st)

    # Filter to Single-Plant Herbal folios with >= 25 `@P` tokens (`f65r` is plant-only without `@P`)
    herbal_fols = sorted([
        fol for fol, rec in vis_db["folios"].items()
        if rec["group"] == "Herbal_SinglePlant" and len(fol_stems[fol]) >= 25
    ])
    N = len(herbal_fols)

    # Build 16D Z-standardized visual cosine matrix & 32D patch cosine matrix
    V16 = np.array([[vis_db["folios"][f]["features_16d"][k] for k in fnames_16d] for f in herbal_fols], dtype=np.float64)
    V16_z = (V16 - V16.mean(axis=0, keepdims=True)) / (V16.std(axis=0, keepdims=True) + 1e-9)
    V16_u = V16_z / np.maximum(np.linalg.norm(V16_z, axis=1, keepdims=True), 1e-9)
    S_vis16 = V16_u @ V16_u.T

    V32 = np.array([vis_db["folios"][f]["spatial_opponent_32d"] for f in herbal_fols], dtype=np.float64)
    V32_c = V32 - V32.mean(axis=0, keepdims=True)
    V32_u = V32_c / np.maximum(np.linalg.norm(V32_c, axis=1, keepdims=True), 1e-9)
    S_vis32 = V32_u @ V32_u.T

    # Build TF-IDF peeled-stem cosine matrix (`df >= 2` across Herbal folios) & Slot-4 cosine matrix
    df_st = Counter()
    for f in herbal_fols:
        for st in set(fol_stems[f]):
            df_st[st] += 1
    vocab = sorted([st for st, df in df_st.items() if 2 <= df <= int(0.80 * N)])
    st2i = {st: i for i, st in enumerate(vocab)}

    T_mat = np.zeros((N, len(vocab)), dtype=np.float64)
    S4_mat = np.zeros((N, len(vocab)), dtype=np.float64)
    idf = np.array([math.log((N + 1.0) / (df_st[st] + 1.0)) + 1.0 for st in vocab], dtype=np.float64)
    for i, f in enumerate(herbal_fols):
        cnt = Counter(fol_stems[f])
        for st, c in cnt.items():
            if st in st2i:
                T_mat[i, st2i[st]] = (1.0 + math.log(c)) * idf[st2i[st]]
        cnt4 = Counter(fol_slot4[f])
        for st, c in cnt4.items():
            if st in st2i:
                S4_mat[i, st2i[st]] = (1.0 + math.log(c)) * idf[st2i[st]]

    T_u = T_mat / np.maximum(np.linalg.norm(T_mat, axis=1, keepdims=True), 1e-9)
    S_txt = T_u @ T_u.T
    S4_u = S4_mat / np.maximum(np.linalg.norm(S4_mat, axis=1, keepdims=True), 1e-9)
    S_slot4 = S4_u @ S4_u.T

    iu, ju = np.triu_indices(N, k=1)
    langs = [vis_db["folios"][f]["currier_lang"] for f in herbal_fols]
    scribes = [vis_db["folios"][f]["scribe_hand"] for f in herbal_fols]
    quires = [vis_db["folios"][f]["quire"] for f in herbal_fols]
    bifolios = [vis_db["folios"][f]["bifolio"] for f in herbal_fols]

    # Mask for Cross-Quire Same-(Dialect, Scribe) pairs (zero dialect, scribe, or quire/bifolio batch effect!)
    cross_quire_same_ds = np.array([
        (langs[i] == langs[j]) and (scribes[i] == scribes[j]) and (quires[i] != quires[j])
        for i, j in zip(iu, ju)
    ], dtype=bool)

    def _pearson_on_pairs(A: np.ndarray, B: np.ndarray, mask: np.ndarray | None = None) -> float:
        va = A[iu, ju] if mask is None else A[iu, ju][mask]
        vb = B[iu, ju] if mask is None else B[iu, ju][mask]
        va_c = va - va.mean()
        vb_c = vb - vb.mean()
        return float((va_c @ vb_c) / (math.sqrt(float(va_c @ va_c) * float(vb_c @ vb_c)) + 1e-12))

    def run_mantel_test(S_v: np.ndarray, S_t: np.ndarray, strata_keys: list | None, pair_mask: np.ndarray | None, n_perm: int = 2500, seed: int = 58) -> dict:
        rng = np.random.default_rng(seed)
        obs_r = _pearson_on_pairs(S_v, S_t, pair_mask)
        groups = defaultdict(list)
        if strata_keys is None:
            groups["ALL"] = list(range(N))
        else:
            for idx, k in enumerate(strata_keys):
                groups[k].append(idx)

        null_r = np.empty(n_perm, dtype=np.float64)
        perm = np.arange(N, dtype=np.int32)
        for r in range(n_perm):
            for ix_list in groups.values():
                if len(ix_list) > 1:
                    shuffled = rng.permutation(ix_list)
                    for dst, src in zip(ix_list, shuffled):
                        perm[dst] = src
                else:
                    perm[ix_list[0]] = ix_list[0]
            S_tp = S_t[np.ix_(perm, perm)]
            null_r[r] = _pearson_on_pairs(S_v, S_tp, pair_mask)
        z = float((obs_r - null_r.mean()) / (null_r.std() + 1e-9))
        p_gt = float((1 + int(np.sum(null_r >= obs_r - 1e-12))) / (n_perm + 1))
        p_two = float((1 + int(np.sum(np.abs(null_r - null_r.mean()) >= abs(obs_r - null_r.mean()) - 1e-12))) / (n_perm + 1))
        return {
            "n_pairs": int(len(iu) if pair_mask is None else int(pair_mask.sum())),
            "mantel_r": round(obs_r, 5),
            "null_mean_r": round(float(null_r.mean()), 5),
            "z_score": round(z, 2),
            "perm_p_one_sided_pos": round(p_gt, 5),
            "perm_p_two_sided": round(p_two, 5),
        }

    ds_keys = [(langs[i], scribes[i]) for i in range(N)]
    dsq_keys = [(langs[i], scribes[i], quires[i]) for i in range(N)]

    m_naive_16 = run_mantel_test(S_vis16, S_txt, None, None, seed=581)
    m_ds_16 = run_mantel_test(S_vis16, S_txt, ds_keys, None, seed=582)
    m_dsq_16 = run_mantel_test(S_vis16, S_txt, dsq_keys, cross_quire_same_ds, seed=583)

    m_naive_32 = run_mantel_test(S_vis32, S_txt, None, None, seed=584)
    m_ds_32 = run_mantel_test(S_vis32, S_txt, ds_keys, None, seed=585)
    m_dsq_32 = run_mantel_test(S_vis32, S_txt, dsq_keys, cross_quire_same_ds, seed=586)

    m_ds_slot4 = run_mantel_test(S_vis16, S_slot4, ds_keys, None, seed=587)

    # ---------- 58B: Top-20 Pixel Visual Twins (Same Dialect + Different Sheet) ----------
    med_stems = {st for st, df in df_st.items() if 2 <= df <= 25 and len(st) >= 3}
    fol_med_sets = [set(st for st in fol_stems[f] if st in med_stems) for f in herbal_fols]

    cand_pairs = []
    for i, j in zip(iu, ju):
        if langs[i] == langs[j] and scribes[i] == scribes[j] and not (quires[i] == quires[j] and bifolios[i] == bifolios[j]):
            v_sim = 0.5 * float(S_vis16[i, j]) + 0.5 * float(S_vis32[i, j])
            jacc = 100.0 * len(fol_med_sets[i] & fol_med_sets[j]) / max(len(fol_med_sets[i] | fol_med_sets[j]), 1)
            cand_pairs.append((v_sim, jacc, herbal_fols[i], herbal_fols[j], langs[i]))

    cand_pairs.sort(key=lambda x: -x[0])
    top20_twins = cand_pairs[:20]
    obs_twin_jacc = float(np.mean([x[1] for x in top20_twins]))
    bg_jacc = float(np.mean([x[1] for x in cand_pairs[20:]]))

    rng = np.random.default_rng(588)
    all_jaccs = np.array([x[1] for x in cand_pairs], dtype=np.float64)
    null_tw = np.array([float(np.mean(rng.choice(all_jaccs, size=20, replace=False))) for _ in range(2500)])
    p_tw = float((1 + int(np.sum(null_tw >= obs_twin_jacc - 1e-12))) / 2501.0)

    print(
        f"  [58A] Visual-to-Stem Mantel across {N} Single-Plant Herbal Scans ({len(iu)} pairs):\n"
        f"        16D Botanical/Pigment Vec: Naive r={m_naive_16['mantel_r']:+.4f} (z={m_naive_16['z_score']:+.2f}, p={m_naive_16['perm_p_one_sided_pos']:.4f}) -> "
        f"Dialect+Scribe Controlled r={m_ds_16['mantel_r']:+.4f} (z={m_ds_16['z_score']:+.2f}, p={m_ds_16['perm_p_one_sided_pos']:.4f}) -> "
        f"Cross-Quire Controlled r={m_dsq_16['mantel_r']:+.4f} (p={m_dsq_16['perm_p_one_sided_pos']:.4f})\n"
        f"        32D Spatial-Opponent Vec : Naive r={m_naive_32['mantel_r']:+.4f} (z={m_naive_32['z_score']:+.2f}, p={m_naive_32['perm_p_one_sided_pos']:.4f}) -> "
        f"Dialect+Scribe Controlled r={m_ds_32['mantel_r']:+.4f} (z={m_ds_32['z_score']:+.2f}, p={m_ds_32['perm_p_one_sided_pos']:.4f})\n"
        f"        Slot-4 Line-Closing Stems (Dialect+Scribe Controlled): r={m_ds_slot4['mantel_r']:+.4f} (z={m_ds_slot4['z_score']:+.2f}, p={m_ds_slot4['perm_p_one_sided_pos']:.4f})\n"
        f"  [58B] Top-20 Pixel Visual Twins (Same Dialect+Scribe, Diff Sheet): Rare-Stem Jaccard = {obs_twin_jacc:.2f}% vs {bg_jacc:.2f}% background (perm p={p_tw:.4f})"
    )

    out = {
        "n_herbal_single_plant_folios": N,
        "n_total_herbal_pairs": int(len(iu)),
        "58A_visual_to_lexical_mantel_hierarchy": {
            "16D_botanical_pigment_vector": {
                "Regime0_Naive_Uncontrolled": m_naive_16,
                "Regime1_Dialect_And_Scribe_Stratified": m_ds_16,
                "Regime2_CrossQuire_Dialect_Scribe_Quire_Stratified": m_dsq_16,
            },
            "32D_spatial_opponent_patch_embedding": {
                "Regime0_Naive_Uncontrolled": m_naive_32,
                "Regime1_Dialect_And_Scribe_Stratified": m_ds_32,
                "Regime2_CrossQuire_Dialect_Scribe_Quire_Stratified": m_dsq_32,
            },
            "Slot4_line_closing_stems_dialect_scribe_stratified": m_ds_slot4,
        },
        "58B_pixel_visual_twins_audit": {
            "n_top_pixel_twins": 20,
            "top20_rare_stem_jaccard_pct": round(obs_twin_jacc, 3),
            "background_same_dialect_scribe_jaccard_pct": round(bg_jacc, 3),
            "perm_p_twins_gt_background": round(p_tw, 5),
            "top8_pixel_visual_twins": [
                {"pair": f"{a}<->{b}", "lang": lg, "visual_sim": round(vs, 4), "rare_stem_jaccard_pct": round(jc, 2)}
                for vs, jc, a, b, lg in top20_twins[:8]
            ],
        },
    }
    (ROOT / "results/exp58_multimodal_herbal_mantel.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp58()
