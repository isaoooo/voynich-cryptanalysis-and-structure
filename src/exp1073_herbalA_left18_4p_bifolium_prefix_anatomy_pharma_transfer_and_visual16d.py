#!/usr/bin/env python3
"""
Exp1073 (Layer-4 Pivot — Herbal-A Left-18 4-Page Bifolium Lock Prefix Anatomy,
Cross-Section Pharma Currier-A Transfer & 16D Botanical Visual Audit):
In Exp1072, Herbal-A's post-5-confound 4-page conjoint bifolium lock was carried primarily
by Left-18 prefixes (PC1 Bif-in-Quire = 53.7%, p = 9.99e-4; Conj +0.0513 == R/V +0.0512 > BG -0.1387).
This experiment dissects:
  Part A (Prefix Anatomy & Per-Prefix Bifolium-in-Quire Decomposition):
    Identifies the exact Left-18 prefix oppositions driving both Raw and Post-5-Confound PC1
    in Scribe-1 Herbal-A (n=95), and runs a per-prefix nested SS Bifolium-in-Quire permutation
    test (2,000x leaf-block permutations, BH-FDR across 18 prefixes) to pinpoint which prefixes
    carry the 4-page bifolium lock.
  Part B (Cross-Section Transfer to Currier-A Pharma, f88-f102):
    Freezes Herbal-A's Post-5-Confound Left-18 PC1 loading vector w_HA and projects Currier-A
    Pharma folios (both Raw and Post-5-Confound) onto w_HA, testing (1) alignment with Pharma's
    own Left-18 PC1 (cosine similarity & Pearson r with 2,000x permutation p), and (2) whether
    Pharma exhibits bifolium/same-leaf R/V lock on w_HA.
  Part C (16D Botanical Visual Features & Quire-Stratified Mantel Audit):
    Tests Herbal-A Post-5-Confound Left-18 PC1 against all 16 botanical pigment/visual features
    (Spearman rho + BH-FDR m=16) and runs a 16D visual vs Left-18 Mantel test (Raw & Quire-stratified).
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import kruskal, pearsonr, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings
from exp1068_herbalA_orthogonal_r18_scale_variance_decomp_and_confound_audit import (
    leaf_num,
    nested_variance_decomp,
)


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    q = np.empty(m, dtype=float)
    prev = 1.0
    for rank_idx in range(m - 1, -1, -1):
        i = order[rank_idx]
        val = min(prev, pvals[i] * m / (rank_idx + 1))
        q[i] = val
        prev = val
    return [float(f"{v:.4e}") for v in q]


def build_left18_and_confounds(fol_list, fol_toks, left_ring, r1_s, r3_s, top50_set):
    n = len(fol_list)
    X_l18 = np.zeros((n, len(left_ring)), dtype=float)
    C_mat = np.zeros((n, 5), dtype=float)
    for i, f in enumerate(fol_list):
        ws = fol_toks[f]
        nt = max(len(ws), 1)
        lc = Counter()
        stem_c = Counter()
        rare_cnt = 0
        for w in ws:
            p, st, _ = strip_with_rings(w, r1_s, r3_s)
            lc[p] += 1
            stem_c[st] += 1
            if st not in top50_set:
                rare_cnt += 1
        for j, p in enumerate(left_ring):
            X_l18[i, j] = lc[p] / nt
        wc = Counter(ws)
        hap = sum(1 for c in wc.values() if c == 1) / max(len(wc), 1)
        C_mat[i, 0] = float(np.mean([len(w) for w in ws]))
        C_mat[i, 1] = hap
        C_mat[i, 2] = rare_cnt / nt
        C_mat[i, 3] = float(np.log(nt))
        C_mat[i, 4] = len(wc) / nt
    return X_l18, C_mat


def residualize_matrix(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    C_std = (C - C.mean(axis=0)) / (C.std(axis=0) + 1e-12)
    X_des = np.column_stack([np.ones(len(X)), C_std])
    beta, _, _, _ = np.linalg.lstsq(X_des, X, rcond=None)
    return X - X_des @ beta


def pc1_and_loadings(X: np.ndarray):
    Xc = X - X.mean(axis=0)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    w = Vt[0].copy()
    scores = Xc @ w
    var_exp = float((S[0] ** 2) / (np.sum(S ** 2) + 1e-12))
    return scores, w, var_exp


def run_exp1073() -> dict:
    print("=== Exp1073 (Layer-4 Pivot): Herbal-A Left-18 4p Bifolium Prefix Anatomy, Pharma Transfer & 16D Visuals ===")
    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([pr for pr in r1_set if pr], key=len, reverse=True)
    r3_s = sorted([sf for sf in r3_set if sf], key=len, reverse=True)
    left_ring = sorted(list(r1_set), key=lambda x: (x == "", x))
    right_ring = sorted(list(r3_set), key=lambda x: (x == "", x))

    fol_toks = defaultdict(list)
    fol_sec = {}
    for rec in lines:
        if rec.locus_class == "P":
            f = rec.folio
            ws = [t.word for t in rec.tokens if re.match(r"^[a-z]+$", t.word)]
            fol_toks[f].extend(ws)
            fol_sec[f] = fmeta[f].get("I", "?")

    # Scribe-1 Herbal-A (n=95) & Currier-A Pharma
    ha_fols = sorted(
        [f for f in fol_toks if fmeta[f].get("L") == "A" and fol_sec[f] == "H" and fmeta[f].get("H") == "1" and len(fol_toks[f]) >= 20],
        key=lambda f: (leaf_num(f), 0 if f.endswith("r") else 1),
    )
    ph_fols = sorted(
        [f for f in fol_toks if fmeta[f].get("L") == "A" and fol_sec[f] == "P" and len(fol_toks[f]) >= 20],
        key=lambda f: (leaf_num(f), 0 if f.endswith("r") else 1),
    )

    # Top-50 stems in Herbal-A (same definition as Exp1068/Exp1072)
    ha_stems = Counter()
    for f in ha_fols:
        for w in fol_toks[f]:
            _, st, _ = strip_with_rings(w, r1_s, r3_s)
            ha_stems[st] += 1
    top50_set = {s for s, _ in ha_stems.most_common(50)}

    X_ha_raw, C_ha = build_left18_and_confounds(ha_fols, fol_toks, left_ring, r1_s, r3_s, top50_set)
    X_ha_post = residualize_matrix(X_ha_raw, C_ha)

    # PC1 raw & post-5-confound
    sc_raw, w_raw, ve_raw = pc1_and_loadings(X_ha_raw)
    sc_post, w_post, ve_post = pc1_and_loadings(X_ha_post)
    # Orient consistently so 'ch' or highest-magnitude loading is positive
    idx_ch = left_ring.index("ch") if "ch" in left_ring else int(np.argmax(np.abs(w_post)))
    if w_post[idx_ch] < 0:
        w_post = -w_post
        sc_post = -sc_post
    if float(np.dot(w_raw, w_post)) < 0:
        w_raw = -w_raw
        sc_raw = -sc_raw

    r_raw_post = float(pearsonr(sc_raw, sc_post)[0])
    cos_w_raw_post = float(np.dot(w_raw, w_post) / (np.linalg.norm(w_raw) * np.linalg.norm(w_post) + 1e-12))

    # Confound R^2 on Raw Left-18 PC1
    C_std = (C_ha - C_ha.mean(axis=0)) / (C_ha.std(axis=0) + 1e-12)
    X_des = np.column_stack([np.ones(len(ha_fols)), C_std])
    beta_c, _, _, _ = np.linalg.lstsq(X_des, sc_raw, rcond=None)
    pred_c = X_des @ beta_c
    r2_5conf_on_raw_l18_pc1 = float(1.0 - np.var(sc_raw - pred_c) / (np.var(sc_raw) + 1e-12))

    # Per-prefix Bifolium-in-Quire variance decomposition (Post-5-Confound)
    prefix_rows = []
    p_bif_list = []
    for j, pref in enumerate(left_ring):
        sc_map_j = {f: float(X_ha_post[i, j]) for i, f in enumerate(ha_fols)}
        vd_j = nested_variance_decomp(ha_fols, sc_map_j, fmeta, n_perm=2000, seed=1073 + j)
        p_bif_list.append(vd_j["within_quire_bifolium_perm_p"])
        prefix_rows.append({
            "prefix": pref if pref else "<NULL>",
            "loading_post": round(float(w_post[j]), 4),
            "loading_raw": round(float(w_raw[j]), 4),
            "mean_freq_ha": round(float(X_ha_raw[:, j].mean()), 4),
            "pct_quire": vd_j["pct_between_quire"],
            "pct_bif_in_q": vd_j["pct_within_quire_between_bifolium"],
            "p_bif_in_q": vd_j["within_quire_bifolium_perm_p"],
            "conjoint_qdm_r": vd_j["conjoint_quire_demeaned_r"],
            "same_leaf_rv_r": vd_j["same_leaf_rv_r"],
        })
    q_bif_list = bh_fdr(p_bif_list)
    for row, qv in zip(prefix_rows, q_bif_list):
        row["q_bh_bif_in_q"] = qv
    prefix_rows_sorted = sorted(prefix_rows, key=lambda x: -abs(x["loading_post"]))
    n_pref_bh05 = sum(1 for r in prefix_rows if r["q_bh_bif_in_q"] < 0.05)

    # Also verify PC1 VD raw & post
    vd_pc1_raw = nested_variance_decomp(ha_fols, {f: float(sc_raw[i]) for i, f in enumerate(ha_fols)}, fmeta, n_perm=2000, seed=10730)
    vd_pc1_post = nested_variance_decomp(ha_fols, {f: float(sc_post[i]) for i, f in enumerate(ha_fols)}, fmeta, n_perm=2000, seed=10731)

    print(f"  [Part A Herbal-A Left-18 n={len(ha_fols)}] PC1 var_exp raw={ve_raw:.3f}, post={ve_post:.3f} | 5-Conf R^2 on Raw PC1={r2_5conf_on_raw_l18_pc1:.3f} | cos(w_raw,w_post)={cos_w_raw_post:+.3f}")
    print(f"    PC1 Bif-in-Q: Raw={vd_pc1_raw['pct_within_quire_between_bifolium']:.1f}% (p={vd_pc1_raw['within_quire_bifolium_perm_p']:.4f}) | Post={vd_pc1_post['pct_within_quire_between_bifolium']:.1f}% (p={vd_pc1_post['within_quire_bifolium_perm_p']:.4f})")
    print(f"    Top-6 Post-5Conf Loadings & Per-Prefix Bif-in-Q (BH-FDR<0.05: {n_pref_bh05}/18):")
    for r in prefix_rows_sorted[:6]:
        print(f"      {r['prefix']:6s}: w_post={r['loading_post']:+.3f} (freq={r['mean_freq_ha']:.3f}) | Bif-in-Q={r['pct_bif_in_q']:4.1f}% (p={r['p_bif_in_q']:.4f}, q={r['q_bh_bif_in_q']:.4f}) | Conj_r={r['conjoint_qdm_r']:+.3f}")

    # Part B: Cross-Section Transfer to Currier-A Pharma
    X_ph_raw, C_ph = build_left18_and_confounds(ph_fols, fol_toks, left_ring, r1_s, r3_s, top50_set)
    X_ph_post = residualize_matrix(X_ph_raw, C_ph)

    sc_ph_own_raw, w_ph_raw, ve_ph_raw = pc1_and_loadings(X_ph_raw)
    sc_ph_own_post, w_ph_post, ve_ph_post = pc1_and_loadings(X_ph_post)

    # Project Pharma onto frozen Herbal-A w_post (centered on Pharma mean)
    ph_proj_raw = (X_ph_raw - X_ph_raw.mean(axis=0)) @ w_post
    ph_proj_post = (X_ph_post - X_ph_post.mean(axis=0)) @ w_post

    r_ph_raw, p_ph_raw = pearsonr(ph_proj_raw, sc_ph_own_raw)
    r_ph_post, p_ph_post = pearsonr(ph_proj_post, sc_ph_own_post)
    abs_cos_raw = abs(float(np.dot(w_post, w_ph_raw) / (np.linalg.norm(w_post) * np.linalg.norm(w_ph_raw) + 1e-12)))
    abs_cos_post = abs(float(np.dot(w_post, w_ph_post) / (np.linalg.norm(w_post) * np.linalg.norm(w_ph_post) + 1e-12)))

    # Permutation p for loading-vector cosine alignment (permuting 18 prefix entries 5,000x)
    rng_b = np.random.default_rng(10732)
    ge_cos_post = 0
    for _ in range(5000):
        wp = rng_b.permutation(w_post)
        if abs(float(np.dot(wp, w_ph_post))) >= abs_cos_post:
            ge_cos_post += 1
    p_cos_post_perm = (ge_cos_post + 1) / 5001.0

    # Variance decomposition of Pharma folios on frozen w_HA (post-5-confound)
    vd_ph_post = nested_variance_decomp(ph_fols, {f: float(ph_proj_post[i]) for i, f in enumerate(ph_fols)}, fmeta, n_perm=2000, seed=10733)
    ph_hands = dict(Counter(fmeta[f].get("H", "?") for f in ph_fols))
    ph_quires = dict(Counter(fmeta[f].get("Q", "?") for f in ph_fols))

    print(
        f"  [Part B Pharma Transfer n={len(ph_fols)}, Q={ph_quires}] Post-5Conf: |cos(w_HA,w_Ph)|={abs_cos_post:.3f} (perm p={p_cos_post_perm:.4f}) | "
        f"proj vs Ph-PC1 |r|={abs(r_ph_post):.3f} (p={p_ph_post:.3e}) | Ph Bif-in-Q={vd_ph_post['pct_within_quire_between_bifolium']:.1f}% (p={vd_ph_post['within_quire_bifolium_perm_p']:.3f}), R/V_r={vd_ph_post['same_leaf_rv_r']:+.3f}"
    )

    # Part C: 16D Botanical Visual Features & Quire-Stratified Mantel
    vis_data = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))
    feat16 = vis_data["feature_names_16d"]
    vis_fols = vis_data["folios"]
    matched_idx = [i for i, f in enumerate(ha_fols) if f in vis_fols and "features_16d" in vis_fols[f]]
    m_fols = [ha_fols[i] for i in matched_idx]
    V16 = np.array([[float(vis_fols[f]["features_16d"][fn]) for fn in feat16] for f in m_fols], dtype=float)
    sc_post_m = sc_post[matched_idx]
    sc_raw_m = sc_raw[matched_idx]

    vis_rows_post, p_vis_post = [], []
    vis_rows_raw, p_vis_raw = [], []
    for j, fn in enumerate(feat16):
        rp, pp = spearmanr(sc_post_m, V16[:, j])
        rr, pr = spearmanr(sc_raw_m, V16[:, j])
        p_vis_post.append(float(pp))
        p_vis_raw.append(float(pr))
        vis_rows_post.append({"feature": fn, "spearman_rho": round(float(rp), 4), "p": float(f"{pp:.4e}")})
        vis_rows_raw.append({"feature": fn, "spearman_rho": round(float(rr), 4), "p": float(f"{pr:.4e}")})
    q_vis_post = bh_fdr(p_vis_post)
    q_vis_raw = bh_fdr(p_vis_raw)
    for row, qv in zip(vis_rows_post, q_vis_post):
        row["q_bh"] = qv
    for row, qv in zip(vis_rows_raw, q_vis_raw):
        row["q_bh"] = qv
    n_vis_post_sig = sum(1 for r in vis_rows_post if r["q_bh"] < 0.05)
    n_vis_raw_sig = sum(1 for r in vis_rows_raw if r["q_bh"] < 0.05)

    # 16D Visual vs Post-5-Confound Left-18 Multivariate Mantel (Raw & Within-Quire Stratified)
    V_std = (V16 - V16.mean(axis=0)) / (V16.std(axis=0) + 1e-12)
    L_m = X_ha_post[matched_idx]
    L_std = (L_m - L_m.mean(axis=0)) / (L_m.std(axis=0) + 1e-12)
    nm = len(m_fols)
    iu = np.triu_indices(nm, k=1)
    dv = np.linalg.norm(V_std[:, None, :] - V_std[None, :, :], axis=2)[iu]
    dl = np.linalg.norm(L_std[:, None, :] - L_std[None, :, :], axis=2)[iu]
    mantel_r = float(pearsonr(dv, dl)[0])
    # Quire-stratified permutation (2,000x)
    m_quires = [fmeta[f].get("Q", "?") for f in m_fols]
    q_idx_map = defaultdict(list)
    for idx_m, qv in enumerate(m_quires):
        q_idx_map[qv].append(idx_m)
    D_v_full = np.linalg.norm(V_std[:, None, :] - V_std[None, :, :], axis=2)
    rng_m = np.random.default_rng(10734)
    ge_m = 0
    for _ in range(2000):
        perm = np.arange(nm)
        for qv, idxs in q_idx_map.items():
            perm[idxs] = rng_m.permutation(idxs)
        dv_p = D_v_full[np.ix_(perm, perm)][iu]
        if float(pearsonr(dv_p, dl)[0]) >= mantel_r:
            ge_m += 1
    mantel_p_qstrat = (ge_m + 1) / 2001.0

    # Quire Kruskal-Wallis on Post-5-Confound Left-18 PC1
    by_q = defaultdict(list)
    for f, v_sc in zip(ha_fols, sc_post):
        by_q[fmeta[f].get("Q", "?")].append(float(v_sc))
    q_groups = [vals for vals in by_q.values() if len(vals) >= 3]
    _, p_q_kw_post = kruskal(*q_groups) if len(q_groups) >= 2 else (0.0, 1.0)
    ha_q_counts = dict(sorted(Counter(fmeta[f].get("Q", "?") for f in ha_fols).items()))

    top_vp = sorted(vis_rows_post, key=lambda x: x["p"])[0]
    print(
        f"  [Part C Visuals n={nm}] Post-5Conf BH-FDR={n_vis_post_sig}/16 (best: {top_vp['feature']} rho={top_vp['spearman_rho']:+.3f}, p={top_vp['p']:.3e}, q={top_vp['q_bh']:.3e}) | "
        f"Raw BH-FDR={n_vis_raw_sig}/16 | 16D-Visual vs L18 Mantel r={mantel_r:+.4f} (Q-strat p={mantel_p_qstrat:.4f}) | Quire KW p={p_q_kw_post:.3e}"
    )

    out = {
        "experiment": "Exp1073",
        "title": "Herbal-A Left-18 4p Bifolium Lock Prefix Anatomy, Pharma Currier-A Transfer & 16D Visual Audit",
        "sample_counts": {
            "herbalA_scribe1_n": len(ha_fols),
            "herbalA_by_quire": ha_q_counts,
            "pharma_currierA_n": len(ph_fols),
            "pharma_by_quire": ph_quires,
            "pharma_by_hand": ph_hands,
            "herbalA_visual_matched_n": nm,
        },
        "part_a_prefix_anatomy": {
            "pc1_var_exp_raw": round(ve_raw, 4),
            "pc1_var_exp_post_5conf": round(ve_post, 4),
            "r2_5confound_on_raw_l18_pc1": round(r2_5conf_on_raw_l18_pc1, 4),
            "pearson_r_raw_vs_post_pc1": round(r_raw_post, 4),
            "cos_loadings_raw_vs_post": round(cos_w_raw_post, 4),
            "pc1_vd_raw": vd_pc1_raw,
            "pc1_vd_post_5conf": vd_pc1_post,
            "n_prefixes_bif_in_q_bh_fdr_005": n_pref_bh05,
            "prefixes_sorted_by_abs_loading_post": prefix_rows_sorted,
        },
        "part_b_pharma_transfer": {
            "n_pharma_folios": len(ph_fols),
            "pharma_pc1_var_exp_raw": round(ve_ph_raw, 4),
            "pharma_pc1_var_exp_post_5conf": round(ve_ph_post, 4),
            "abs_cos_wHA_vs_wPharma_raw": round(abs_cos_raw, 4),
            "abs_cos_wHA_vs_wPharma_post_5conf": round(abs_cos_post, 4),
            "p_cos_post_5000x_prefix_perm": float(f"{p_cos_post_perm:.4e}"),
            "abs_r_proj_vs_pharma_pc1_raw": round(abs(float(r_ph_raw)), 4),
            "p_r_raw": float(f"{p_ph_raw:.4e}"),
            "abs_r_proj_vs_pharma_pc1_post_5conf": round(abs(float(r_ph_post)), 4),
            "p_r_post_5conf": float(f"{p_ph_post:.4e}"),
            "pharma_vd_on_wHA_post_5conf": vd_ph_post,
        },
        "part_c_visual16d_and_quire": {
            "n_visual_matched": nm,
            "n_visual_bh_fdr_005_post_5conf": n_vis_post_sig,
            "n_visual_bh_fdr_005_raw": n_vis_raw_sig,
            "top5_visuals_post_5conf": sorted(vis_rows_post, key=lambda x: x["p"])[:5],
            "top5_visuals_raw": sorted(vis_rows_raw, key=lambda x: x["p"])[:5],
            "mantel_16d_visual_vs_l18_post_5conf_r": round(mantel_r, 4),
            "mantel_quire_stratified_2000x_p": float(f"{mantel_p_qstrat:.4e}"),
            "quire_kw_p_post_5conf": float(f"{p_q_kw_post:.4e}"),
        },
    }
    out_path = ROOT / "results/exp1073_herbalA_left18_4p_bifolium_prefix_anatomy_pharma_transfer_and_visual16d.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")
    return out


if __name__ == "__main__":
    run_exp1073()
