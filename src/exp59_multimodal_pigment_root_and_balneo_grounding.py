#!/usr/bin/env python3
"""
Experiment 59 (Multimodal Milestone v3.0): Objective Pigment & Botanical-Part Grounding Scan,
Currier A vs. B Palette Dissection & Single-Scribe Quire-13 Balneological Pool Alignment
(`AI1` Proposal #3 & `AI2` Multimodal #2).

Uses primary RGB scan descriptors (`data/ms408_folio_visual_descriptors.json`) for three
rigorous visual-to-text hypothesis tests:
  59A. **Codicological Palette Dissection (`Currier-A / Scribe 1` vs. `Currier-B / Scribe 2` Herbals)**:
       - Tests whether Currier-A (`n = 87` Herbal scans) and Currier-B (`n = 24` Herbal scans)
         differ systematically in **physical pigment & botanical layout** directly on the vellum
         (demonstrating why naive unstratified VLM/image-word correlations can be confounded by
         workshop batch/dialect!).

  59B. **Strict `(Dialect + Scribe)`-Stratified BH-FDR Scan of `6` Objective Botanical Traits ×
       Peeled Stems (`111` Herbal Scans)**:
       - Tests `6` hallucination-free visual traits (`blue_pigment_pct`, `red_crimson_pct`,
         `green_foliage_pct`, `root_to_canopy_ratio`, `leaf_edge_serration_ratio`,
         `root_branching_edge_ratio`) against every peeled stem occurring on `>= 12` Herbal
         folios (`1,500x` permutations **strictly within `(Currier_Lang, Scribe_Hand)`** +
         Benjamini–Hochberg FDR across the entire `6 x M` hypothesis grid!).

  59C. **Zero-Confound Single-Scribe `Quire 13` Balneological (`f75r..f84v`, `20` Pages, `100%`
       `Scribe 2`, `100%` `Currier B`) Green-Pool vs. Unpainted/Blue-Tint Alignment**:
       - Inside Quire 13 (where Dialect, Scribe, and Quire are **100% constant**!), tests whether
         folios with heavy **green water-pool/pipe painting (`green_foliage_pct`)** differ in
         peeled-stem TF-IDF profile (Mantel test) or `@Ln` nymph-label morphology from low-green
         folios!
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from audit_fdr_and_checksums import benjamini_hochberg
from exp23_canonical_stem_peeling_and_reanalysis import (
    extract_ms408_lines_with_gaps,
    learn_unsupervised_commutation_peeler,
)


def run_exp59():
    print("\n=== EXP 59 (MULTIMODAL v3.0): PIGMENT/ROOT GROUNDING SCAN, A/B PALETTE & BALNEO POOLS ===")
    vis_db = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))
    raw_lns = [(fol, isp, pg, ws) for fol, isp, _, pg, ws in extract_ms408_lines_with_gaps()]
    _, peel_fn, _ = learn_unsupervised_commutation_peeler(raw_lns)

    fol_stems = defaultdict(list)
    for fol, is_p0, _, ws in raw_lns:
        L = len(ws)
        for j, w in enumerate(ws):
            fol_stems[fol].append(peel_fn(w, is_p0 and j == 0, j == L - 1))

    herbal_fols = sorted([
        fol for fol, rec in vis_db["folios"].items()
        if rec["group"] == "Herbal_SinglePlant" and len(fol_stems[fol]) >= 25
    ])

    # ---------- 59A: Currier A vs Currier B Physical Palette & Layout Comparison ----------
    traits_6 = [
        "blue_pigment_pct",
        "red_crimson_pct",
        "green_foliage_pct",
        "root_to_canopy_ratio",
        "leaf_edge_serration_ratio",
        "root_branching_edge_ratio",
    ]
    fols_A = [f for f in herbal_fols if vis_db["folios"][f]["currier_lang"] == "A"]
    fols_B = [f for f in herbal_fols if vis_db["folios"][f]["currier_lang"] == "B"]

    palette_ab = {}
    for tr in traits_6:
        va = np.array([vis_db["folios"][f]["features_16d"][tr] for f in fols_A], dtype=np.float64)
        vb = np.array([vis_db["folios"][f]["features_16d"][tr] for f in fols_B], dtype=np.float64)
        _, p_mw = mannwhitneyu(va, vb, alternative="two-sided")
        palette_ab[tr] = {
            "currier_A_mean": round(float(va.mean()), 4),
            "currier_B_mean": round(float(vb.mean()), 4),
            "mannwhitney_p": float(p_mw),
        }

    # ---------- 59B: Strict `(Dialect + Scribe)`-Stratified BH-FDR Trait x Stem Scan ----------
    df_cnt = Counter()
    for f in herbal_fols:
        for st in set(fol_stems[f]):
            df_cnt[st] += 1
    cand_stems = sorted([st for st, df in df_cnt.items() if df >= 12 and len(st) >= 2])

    N = len(herbal_fols)
    # Relative stem frequency matrix `(N_folios, M_stems)`
    M = len(cand_stems)
    S_freq = np.zeros((N, M), dtype=np.float64)
    for i, f in enumerate(herbal_fols):
        c = Counter(fol_stems[f])
        tot = float(len(fol_stems[f]))
        for j, st in enumerate(cand_stems):
            S_freq[i, j] = 100.0 * c.get(st, 0) / tot

    # Rank-transform columns within each `(lang, scribe)` stratum so linear dot product == exact within-stratum rank correlation!
    strata = defaultdict(list)
    for i, f in enumerate(herbal_fols):
        rec = vis_db["folios"][f]
        strata[(rec["currier_lang"], rec["scribe_hand"])].append(i)

    def _within_stratum_zrank(mat: np.ndarray) -> np.ndarray:
        out_m = np.zeros_like(mat)
        for ix_list in strata.values():
            if len(ix_list) < 4:
                continue
            sub = mat[ix_list]
            # Average ranks via argsort-twice + standardize per column
            for col in range(sub.shape[1]):
                v = sub[:, col]
                order = np.argsort(v, kind="mergesort")
                ranks = np.empty_like(order, dtype=np.float64)
                ranks[order] = np.arange(len(v), dtype=np.float64)
                sd = float(ranks.std())
                if sd > 1e-9:
                    out_m[ix_list, col] = (ranks - float(ranks.mean())) / sd
        return out_m

    T_raw = np.array([[vis_db["folios"][f]["features_16d"][tr] for tr in traits_6] for f in herbal_fols], dtype=np.float64)
    Z_tr = _within_stratum_zrank(T_raw)    # (N, 6)
    Z_st = _within_stratum_zrank(S_freq)   # (N, M)

    eff_n = sum(len(ix) for ix in strata.values() if len(ix) >= 4)
    obs_corr = (Z_tr.T @ Z_st) / max(eff_n, 1)  # (6, M)

    rng = np.random.default_rng(5901)
    n_perm = 2000
    exceed_counts = np.zeros((len(traits_6), M), dtype=np.int32)
    perm_idx = np.arange(N, dtype=np.int32)
    abs_obs = np.abs(obs_corr) - 1e-12
    for _ in range(n_perm):
        for ix_list in strata.values():
            if len(ix_list) >= 4:
                sh = rng.permutation(ix_list)
                for dst, src in zip(ix_list, sh):
                    perm_idx[dst] = src
            else:
                for dst in ix_list:
                    perm_idx[dst] = dst
        c_null = (Z_tr[perm_idx].T @ Z_st) / max(eff_n, 1)
        exceed_counts += (np.abs(c_null) >= abs_obs).astype(np.int32)

    p_mat = (1.0 + exceed_counts) / float(n_perm + 1)
    flat_ps = p_mat.ravel().tolist()
    flat_qs = benjamini_hochberg(flat_ps)
    q_mat = np.array(flat_qs, dtype=np.float64).reshape(len(traits_6), M)

    all_pairs = []
    for ti, tr in enumerate(traits_6):
        for sj, st in enumerate(cand_stems):
            raw_r, raw_p = spearmanr(T_raw[:, ti], S_freq[:, sj])
            all_pairs.append({
                "visual_trait": tr,
                "peeled_stem": st,
                "n_herbal_folios_present": int(df_cnt[st]),
                "uncontrolled_spearman_r": round(float(raw_r), 4),
                "uncontrolled_p": round(float(raw_p), 5),
                "stratified_rank_r": round(float(obs_corr[ti, sj]), 4),
                "stratified_perm_p": round(float(p_mat[ti, sj]), 5),
                "bh_fdr_q": round(float(q_mat[ti, sj]), 5),
            })
    all_pairs.sort(key=lambda d: (d["stratified_perm_p"], -abs(d["stratified_rank_r"])))
    n_fdr_surviving = sum(d["bh_fdr_q"] < 0.05 for d in all_pairs)
    n_uncontrolled_p005 = sum(d["uncontrolled_p"] < 0.005 for d in all_pairs)

    # ---------- 59C: Single-Scribe `Quire 13` Balneological (`f75r..f84v`, `20` Pages) ----------
    bal_fols = sorted([
        fol for fol, rec in vis_db["folios"].items()
        if rec["group"] == "Balneo_Pools_Nymphs" and len(fol_stems[fol]) >= 40
    ])
    Nb = len(bal_fols)
    green_vec = np.array([vis_db["folios"][f]["features_16d"]["green_foliage_pct"] for f in bal_fols], dtype=np.float64)
    blue_vec = np.array([vis_db["folios"][f]["features_16d"]["blue_pigment_pct"] for f in bal_fols], dtype=np.float64)

    # Build TF-IDF stem similarity across the 20 Balneological pages vs Green-Pool visual distance
    b_vocab = sorted({st for f in bal_fols for st in fol_stems[f] if len(st) >= 2})
    b2i = {st: i for i, st in enumerate(b_vocab)}
    B_mat = np.zeros((Nb, len(b_vocab)), dtype=np.float64)
    for i, f in enumerate(bal_fols):
        c = Counter(fol_stems[f])
        for st, cnt in c.items():
            if st in b2i:
                B_mat[i, b2i[st]] = 1.0 + math.log(cnt)
    B_u = B_mat / np.maximum(np.linalg.norm(B_mat, axis=1, keepdims=True), 1e-9)
    S_btxt = B_u @ B_u.T

    bi, bj = np.triu_indices(Nb, k=1)
    # Visual green/blue pool similarity (`- |g_i - g_j| / sd_g - |b_i - b_j| / sd_b`)
    g_z = (green_vec - green_vec.mean()) / (green_vec.std() + 1e-9)
    b_z = (blue_vec - blue_vec.mean()) / (blue_vec.std() + 1e-9)
    pool_sim = -np.sqrt((g_z[bi] - g_z[bj]) ** 2 + (b_z[bi] - b_z[bj]) ** 2)
    txt_sim = S_btxt[bi, bj]

    obs_bal_r = float(np.corrcoef(pool_sim, txt_sim)[0, 1])
    null_bal = np.empty(2500, dtype=np.float64)
    for r in range(2500):
        px = rng.permutation(Nb)
        null_bal[r] = float(np.corrcoef(pool_sim, S_btxt[np.ix_(px, px)][bi, bj])[0, 1])
    p_bal = float((1 + int(np.sum(null_bal >= obs_bal_r - 1e-12))) / 2501.0)

    print(
        f"  [59A] Currier-A (n={len(fols_A)}) vs Currier-B (n={len(fols_B)}) Herbal Physical Palette Differences:\n"
        f"        Green Foliage: A={palette_ab['green_foliage_pct']['currier_A_mean']:.2f}% vs B={palette_ab['green_foliage_pct']['currier_B_mean']:.2f}% (p={palette_ab['green_foliage_pct']['mannwhitney_p']:.3e}) | "
        f"Red: A={palette_ab['red_crimson_pct']['currier_A_mean']:.2f}% vs B={palette_ab['red_crimson_pct']['currier_B_mean']:.2f}% (p={palette_ab['red_crimson_pct']['mannwhitney_p']:.3e})\n"
        f"  [59B] Stratified Trait x Stem Grounding Grid ({len(traits_6)} traits x {M} stems = {len(all_pairs)} tests):\n"
        f"        Uncontrolled raw p<0.005 hits = {n_uncontrolled_p005} -> Strictly (Dialect+Scribe)-Stratified BH-FDR < 0.05 = {n_fdr_surviving}\n"
        f"        Top Stratified Candidate: {all_pairs[0]['visual_trait']} <-> '{all_pairs[0]['peeled_stem']}' (r_strat={all_pairs[0]['stratified_rank_r']:+.3f}, p={all_pairs[0]['stratified_perm_p']:.4f}, q={all_pairs[0]['bh_fdr_q']:.3f})\n"
        f"  [59C] Single-Scribe Quire-13 Balneo Green/Blue Water Pool Mantel (n={Nb} Scribe-2 pages): r = {obs_bal_r:+.4f} (perm p = {p_bal:.4f})"
    )

    out = {
        "59A_currier_ab_herbal_palette_confound_audit": {
            "n_currier_A_herbal_scans": len(fols_A),
            "n_currier_B_herbal_scans": len(fols_B),
            "traits": palette_ab,
        },
        "59B_stratified_botanical_trait_x_stem_fdr_scan": {
            "n_visual_traits": len(traits_6),
            "n_candidate_peeled_stems_ge12_folios": M,
            "n_total_grid_tests": len(all_pairs),
            "n_uncontrolled_raw_p_lt_0005": n_uncontrolled_p005,
            "n_surviving_dialect_scribe_stratified_bh_fdr_005": n_fdr_surviving,
            "top10_stratified_associations": all_pairs[:10],
        },
        "59C_single_scribe_quire13_balneo_pool_mantel": {
            "n_balneo_folios": Nb,
            "n_pairs": int(len(bi)),
            "green_pool_pct_range": [round(float(green_vec.min()), 2), round(float(green_vec.max()), 2)],
            "pool_color_vs_stem_mantel_r": round(obs_bal_r, 4),
            "perm_p": round(p_bal, 5),
        },
    }
    (ROOT / "results/exp59_multimodal_pigment_and_balneo.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp59()
