#!/usr/bin/env python3
"""
Experiment 68 (Second-Generation Multimodal Audit): Self-Supervised `DINOv2-ViT-S/14`
Whole-Illustration & 3-Zone Botanical Part-Crop (`Canopy`, `Foliage`, `Root`) Mantel Dissection
Plus Page-Clustered Pharmaceutical Tier Label Audit (`AI2` #2, `AI1` #3).

Replaces handcrafted color/HOG descriptors (`exp58`, `exp60`) with pretrained self-supervised
Vision Transformer embeddings (`facebookresearch/dinov2` `dinov2_vits14`, Rank-64 exact SVD
preserving `r = 0.9985..0.9986` of 384-D pairwise cosines in `data/ms408_line_margins_and_dinov2.json`):

  [68A] `DINOv2` Whole-Leaf & Botanical Part-Crop (`Canopy/Blossom`, `Foliage/Leaves`, `Root/Rhizome`)
        Confound Hierarchy (`111` Single-Plant Herbal Folios with `>= 25` `@P` Tokens, `6,105` Pairs):
    - Evaluates `2,500x` Mantel permutations under all three regimes:
        * `Regime 0 (Uncontrolled Naive Mantel)`
        * `Regime 1 (Dialect + Scribe Stratified Mantel)`
        * `Regime 2 (Cross-Quire Same-(Dialect, Scribe) Mantel)`
      for all 4 `DINOv2` visual views (`whole`, `canopy`, `foliage`, `root`) against both
      full-page peeled-stem TF-IDF similarity and `Slot 3–4` late-nominal stem similarity.

  [68B] `DINOv2` Part-Crop Visual Twins & Page-Clustered Pharmaceutical Row-Tier Audit (`AI1` #3):
    1. Tests whether Top-20 `DINOv2` visual twins (`whole`, `canopy`, `root`, strictly within
       the same `(Currier_Language, Davis_Scribe)` on non-conjoint bifolios) share excess
       medium/rare peeled stems (`2,500x` permutations).
    2. Across the `15` horizontal plant-row tiers on single-leaf `$I=P` Pharmaceutical scans
       (`f88r, f99r, f99v, f100r, f100v`), validates that `DINOv2` plant-row embeddings capture
       root-dominant vs. leafy botanical anatomy (`Leave-One-Folio-Out AUROC`) and tests
       **cross-folio** `DINOv2` plant-row similarity vs. `@Lf` plant-part label character-bigram
       similarity under **page-clustered folio block permutations** (`120` exact `5!`-folio
       permutations, respecting within-page tier clustering as requested by `AI1` Critique #3).
"""
import itertools
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import clean_ivtff_text, parse_ivtff
from exp23_canonical_stem_peeling_and_reanalysis import (
    extract_ms408_lines_with_gaps,
    learn_unsupervised_commutation_peeler,
)


def run_exp68() -> dict:
    print("=" * 72)
    print("EXP 68: DINOv2 WHOLE-PAGE & BOTANICAL PART-CROP MULTIMODAL AUDIT")
    print("=" * 72)

    vis_db = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))
    dino_db = json.loads((ROOT / "data/ms408_line_margins_and_dinov2.json").read_text(encoding="utf-8"))

    raw_lns = [(fol, isp, pg, ws) for fol, isp, _, pg, ws in extract_ms408_lines_with_gaps()]
    _, peel_fn, _ = learn_unsupervised_commutation_peeler(raw_lns)

    fol_stems = defaultdict(list)
    fol_late_nom = defaultdict(list)
    for fol, is_p0, _, ws in raw_lns:
        if len(ws) < 2:
            continue
        L = len(ws)
        for j, w in enumerate(ws):
            st = peel_fn(w, is_p0 and j == 0, j == L - 1)
            fol_stems[fol].append(st)
            if L >= 5 and min(int(5 * j / L), 4) in (3, 4):
                fol_late_nom[fol].append(st)

    herbal_fols = sorted([
        fol for fol, rec in vis_db["folios"].items()
        if rec["group"] == "Herbal_SinglePlant"
        and fol in dino_db["dinov2_folios"]
        and len(fol_stems[fol]) >= 25
    ])
    N = len(herbal_fols)

    # Build TF-IDF peeled-stem & late-nominal cosine matrices
    df_st = Counter()
    for f in herbal_fols:
        for st in set(fol_stems[f]):
            df_st[st] += 1
    vocab = sorted([st for st, df in df_st.items() if 2 <= df <= int(0.80 * N)])
    st2i = {st: i for i, st in enumerate(vocab)}
    idf = np.array([math.log((N + 1.0) / (df_st[st] + 1.0)) + 1.0 for st in vocab], dtype=np.float64)

    T_mat = np.zeros((N, len(vocab)), dtype=np.float64)
    LN_mat = np.zeros((N, len(vocab)), dtype=np.float64)
    rare_sets = []
    for i, f in enumerate(herbal_fols):
        cnt = Counter(fol_stems[f])
        for st, c in cnt.items():
            if st in st2i:
                T_mat[i, st2i[st]] = (1.0 + math.log(c)) * idf[st2i[st]]
        cnt_ln = Counter(fol_late_nom[f])
        for st, c in cnt_ln.items():
            if st in st2i:
                LN_mat[i, st2i[st]] = (1.0 + math.log(c)) * idf[st2i[st]]
        rare_sets.append({st for st in fol_stems[f] if 2 <= df_st[st] <= 18})

    T_u = T_mat / np.maximum(np.linalg.norm(T_mat, axis=1, keepdims=True), 1e-9)
    S_txt = T_u @ T_u.T
    LN_u = LN_mat / np.maximum(np.linalg.norm(LN_mat, axis=1, keepdims=True), 1e-9)
    S_late = LN_u @ LN_u.T

    views = {
        "whole_illustration": "whole_dinov2_64d",
        "canopy_blossom_crop": "canopy_dinov2_64d",
        "foliage_leaf_crop": "foliage_dinov2_64d",
        "root_rhizome_crop": "root_dinov2_64d",
    }
    S_dino = {}
    for vname, vkey in views.items():
        M = np.array([dino_db["dinov2_folios"][f][vkey] for f in herbal_fols], dtype=np.float64)
        Mc = M - M.mean(axis=0, keepdims=True)
        Mu = Mc / np.maximum(np.linalg.norm(Mc, axis=1, keepdims=True), 1e-9)
        S_dino[vname] = Mu @ Mu.T

    iu, ju = np.triu_indices(N, k=1)
    langs = [vis_db["folios"][f]["currier_lang"] for f in herbal_fols]
    scribes = [vis_db["folios"][f]["scribe_hand"] for f in herbal_fols]
    quires = [vis_db["folios"][f]["quire"] for f in herbal_fols]
    bifolios = [vis_db["folios"][f]["bifolio"] for f in herbal_fols]

    cross_quire_same_ds = np.array([
        (langs[i] == langs[j]) and (scribes[i] == scribes[j]) and (quires[i] != quires[j])
        for i, j in zip(iu, ju)
    ], dtype=bool)
    non_conjoint_same_ds = np.array([
        (langs[i] == langs[j]) and (scribes[i] == scribes[j]) and not (quires[i] == quires[j] and bifolios[i] == bifolios[j])
        for i, j in zip(iu, ju)
    ], dtype=bool)

    def _pearson_on_pairs(A: np.ndarray, B: np.ndarray, mask: np.ndarray | None = None) -> float:
        va = A[iu, ju] if mask is None else A[iu, ju][mask]
        vb = B[iu, ju] if mask is None else B[iu, ju][mask]
        va_c = va - va.mean()
        vb_c = vb - vb.mean()
        return float((va_c @ vb_c) / (math.sqrt(float(va_c @ va_c) * float(vb_c @ vb_c)) + 1e-12))

    def _mantel(S_v: np.ndarray, S_t: np.ndarray, strata_keys: list | None, pair_mask: np.ndarray | None, n_perm: int = 2500, seed: int = 6801) -> dict:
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
        p_pos = float((1 + int(np.sum(null_r >= obs_r - 1e-12))) / (n_perm + 1))
        p_two = float((1 + int(np.sum(np.abs(null_r - null_r.mean()) >= abs(obs_r - null_r.mean()) - 1e-12))) / (n_perm + 1))
        return {
            "n_pairs": int(len(iu) if pair_mask is None else int(pair_mask.sum())),
            "mantel_r": round(obs_r, 5),
            "null_mean_r": round(float(null_r.mean()), 5),
            "z_score": round(z, 2),
            "perm_p_one_sided_pos": round(p_pos, 5),
            "perm_p_two_sided": round(p_two, 5),
        }

    ds_keys = [(langs[i], scribes[i]) for i in range(N)]
    dsq_keys = [(langs[i], scribes[i], quires[i]) for i in range(N)]

    # Build layout/text-volume covariate similarity matrix (log token count + total illustration area %)
    cov_vec = np.column_stack([
        np.log([len(fol_stems[f]) for f in herbal_fols]),
        [float(vis_db["folios"][f]["features_16d"]["total_illustration_pct"]) for f in herbal_fols],
    ])
    cov_z = (cov_vec - cov_vec.mean(axis=0, keepdims=True)) / (cov_vec.std(axis=0, keepdims=True) + 1e-9)
    S_layout_cov = -(cov_z[:, None, :] - cov_z[None, :, :]) ** 2
    S_layout_cov = S_layout_cov.sum(axis=2)

    def _partial_out_cov(Mat: np.ndarray, Cov: np.ndarray, mask: np.ndarray) -> np.ndarray:
        out = Mat.copy()
        x = Cov[iu, ju][mask]
        xc = x - x.mean()
        y = Mat[iu, ju][mask]
        yc = y - y.mean()
        beta = float((xc @ yc) / (float(xc @ xc) + 1e-12))
        res = yc - beta * xc
        out[iu[mask], ju[mask]] = res
        out[ju[mask], iu[mask]] = res
        return out

    S_txt_part = _partial_out_cov(S_txt, S_layout_cov, cross_quire_same_ds)

    mantel_views = {}
    print(f"\n[68A] DINOv2-ViT-S/14 Mantel Hierarchy Across {N} Herbal Scans ({len(iu)} Pairs):")
    for idx_v, (vname, Sv) in enumerate(S_dino.items()):
        m0 = _mantel(Sv, S_txt, None, None, seed=6810 + idx_v * 10)
        m1 = _mantel(Sv, S_txt, ds_keys, None, seed=6811 + idx_v * 10)
        m2 = _mantel(Sv, S_txt, dsq_keys, cross_quire_same_ds, seed=6812 + idx_v * 10)
        Sv_part = _partial_out_cov(Sv, S_layout_cov, cross_quire_same_ds)
        m2_part = _mantel(Sv_part, S_txt_part, dsq_keys, cross_quire_same_ds, seed=6814 + idx_v * 10)
        m2_late = _mantel(Sv, S_late, dsq_keys, cross_quire_same_ds, seed=6813 + idx_v * 10)
        mantel_views[vname] = {
            "regime0_naive_uncontrolled": m0,
            "regime1_dialect_scribe_stratified": m1,
            "regime2_cross_quire_same_dialect_scribe": m2,
            "regime2_partial_controlling_textlen_and_illust_area": m2_part,
            "regime2_cross_quire_late_nominal_slots": m2_late,
        }
        print(
            f"  {vname:22s}: Naive r={m0['mantel_r']:+.4f} (p={m0['perm_p_one_sided_pos']:.4f}) -> "
            f"Cross-Quire r={m2['mantel_r']:+.4f} (p={m2['perm_p_one_sided_pos']:.4f}) -> "
            f"Layout-Partial r={m2_part['mantel_r']:+.4f} (p={m2_part['perm_p_one_sided_pos']:.4f})"
        )

    # ------------------------------------------------------------------
    # [68B.1] DINOv2 Part-Crop Top-20 Visual Twins (`Same DS, Non-Conjoint`)
    # ------------------------------------------------------------------
    jacc_vec = np.array([
        len(rare_sets[i] & rare_sets[j]) / max(len(rare_sets[i] | rare_sets[j]), 1)
        for i, j in zip(iu, ju)
    ], dtype=np.float64)

    twin_tests = {}
    cand_pair_ix = np.where(non_conjoint_same_ds)[0]
    rng = np.random.default_rng(6850)
    for vname in ("whole_illustration", "canopy_blossom_crop", "root_rhizome_crop"):
        sv_vec = S_dino[vname][iu, ju]
        order = cand_pair_ix[np.argsort(-sv_vec[cand_pair_ix])]
        top20 = order[:20]
        obs_j = float(jacc_vec[top20].mean())
        null_j = np.array([float(jacc_vec[rng.choice(cand_pair_ix, size=20, replace=False)].mean()) for _ in range(2500)], dtype=np.float64)
        p_j = float((1 + np.sum(null_j >= obs_j - 1e-12)) / 2501.0)
        twin_tests[vname] = {
            "top20_mean_dinov2_cos": round(float(sv_vec[top20].mean()), 4),
            "top20_rare_stem_jaccard": round(obs_j, 5),
            "matched_null_jaccard": round(float(null_j.mean()), 5),
            "perm_p_one_sided_pos": round(p_j, 5),
            "top5_pairs": [f"{herbal_fols[iu[k]]}-{herbal_fols[ju[k]]}" for k in top20[:5]],
        }

    # ------------------------------------------------------------------
    # [68B.2] Pharmaceutical 15-Tier DINOv2 Plant-Row vs `@Lf` Labels
    #         (with Exact 5!-Folio Page-Clustered Permutation, AI1 #3!)
    # ------------------------------------------------------------------
    raw_zl = (ROOT / "data/ZL3b-n.txt").read_text(encoding="utf-8", errors="replace")
    pharma_5 = ["f88r", "f99r", "f99v", "f100r", "f100v"]

    def _parse_folio_lf_tiers(fol: str, n_expected: int) -> list[list[str]]:
        s = raw_zl.find(f"<{fol}>")
        m_end = re.search(r"\n<f\d+[rv]\d?>", raw_zl[s + 5:])
        e = (s + 5 + m_end.start()) if m_end else len(raw_zl)
        blk = raw_zl[s:e]
        groups = []
        cur = []
        for ln in blk.splitlines():
            m = re.match(rf"^<{fol}\.([^,>]+),([^>]+)>\s*(.*)$", ln)
            if not m:
                continue
            _, ltag, body = m.groups()
            ws_u, _, _ = clean_ivtff_text(body)
            ws = [w for w, u in ws_u if not u]
            if not ws:
                continue
            if "Lf" in ltag:
                cur.extend(ws)
            elif "P" in ltag and cur:
                groups.append(cur)
                cur = []
        if cur:
            groups.append(cur)
        while len(groups) < n_expected:
            groups.append(groups[-1] if groups else [])
        return groups[:n_expected]

    tier_rows = dino_db["dinov2_pharma_tiers"]
    vis_tiers_meta = []
    for fol in pharma_5:
        vt = vis_db["folios"][fol]["pharma_tiers"]
        lf_t = _parse_folio_lf_tiers(fol, len(vt))
        for idx_t, vrec in enumerate(vt):
            g_pct = float(vrec["plant_green_pct"])
            r_pct = float(vrec["plant_root_umber_pct"])
            is_root_dom = 1.0 if (g_pct / max(g_pct + r_pct, 1e-6)) < 0.25 else 0.0
            vis_tiers_meta.append({
                "folio": fol,
                "tier_1based": idx_t + 1,
                "is_root_dominant": is_root_dom,
                "lf_words": lf_t[idx_t],
            })

    # Align 15 tiers in exact order
    X_pt = np.array([r["plant_row_dinov2_14d"] for r in tier_rows], dtype=np.float64)
    X_pt_c = X_pt - X_pt.mean(axis=0, keepdims=True)
    X_pt_u = X_pt_c / np.maximum(np.linalg.norm(X_pt_c, axis=1, keepdims=True), 1e-9)
    S_pt_vis = X_pt_u @ X_pt_u.T

    # Positive validation: Leave-One-Folio-Out AUROC of DINOv2 plant-row embeddings predicting Root-Dominant vs Green-Leafy tiers
    y_root = np.array([m["is_root_dominant"] for m in vis_tiers_meta], dtype=np.float64)
    t_fols = [m["folio"] for m in vis_tiers_meta]
    lofo_scores = np.zeros(len(vis_tiers_meta), dtype=np.float64)
    for hold_f in pharma_5:
        tr_ix = [i for i, ff in enumerate(t_fols) if ff != hold_f]
        te_ix = [i for i, ff in enumerate(t_fols) if ff == hold_f]
        Xtr = X_pt[tr_ix]
        ytr = y_root[tr_ix]
        w = np.linalg.solve(Xtr.T @ Xtr + 1.5 * np.eye(Xtr.shape[1]), Xtr.T @ (ytr - ytr.mean()))
        lofo_scores[te_ix] = X_pt[te_ix] @ w
    pos_s = lofo_scores[y_root > 0.5]
    neg_s = lofo_scores[y_root < 0.5]
    u_stat = sum(float(np.sum(p > neg_s)) + 0.5 * float(np.sum(p == neg_s)) for p in pos_s)
    lofo_root_auroc = u_stat / max(len(pos_s) * len(neg_s), 1)

    # Character 2-gram cosine similarity across tier `@Lf` plant-part labels
    bg_vocab = sorted({w[k:k + 2] for m in vis_tiers_meta for w in m["lf_words"] for k in range(max(len(w) - 1, 0))})
    bg2i = {bg: i for i, bg in enumerate(bg_vocab)}
    L_mat = np.zeros((len(vis_tiers_meta), len(bg_vocab)), dtype=np.float64)
    for i, m in enumerate(vis_tiers_meta):
        for w in m["lf_words"]:
            for k in range(max(len(w) - 1, 0)):
                L_mat[i, bg2i[w[k:k + 2]]] += 1.0
    L_u = L_mat / np.maximum(np.linalg.norm(L_mat, axis=1, keepdims=True), 1e-9)
    S_pt_lbl = L_u @ L_u.T

    # Evaluate STRICTLY across cross-folio tier pairs using exact 5! = 120 page-clustered block permutations!
    tiu, tju = np.triu_indices(len(vis_tiers_meta), k=1)
    xf_mask = np.array([t_fols[i] != t_fols[j] for i, j in zip(tiu, tju)], dtype=bool)

    def _tier_corr(A: np.ndarray, B: np.ndarray) -> float:
        va = A[tiu, tju][xf_mask]
        vb = B[tiu, tju][xf_mask]
        vac = va - va.mean()
        vbc = vb - vb.mean()
        return float((vac @ vbc) / (math.sqrt(float(vac @ vac) * float(vbc @ vbc)) + 1e-12))

    obs_pt_r = _tier_corr(S_pt_vis, S_pt_lbl)

    # Page-clustered permutation: permute `@Lf` label vectors at the FOLIO level across the 5 pages (`5! = 120` exact folio permutations)
    fol_to_tier_ix = {f: [i for i, ff in enumerate(t_fols) if ff == f] for f in pharma_5}
    block_null_r = []
    for f_perm in itertools.permutations(pharma_5):
        # Assign folio `f_perm[k]`'s tier label vectors (cycled/truncated to match tier count) to folio `pharma_5[k]`
        perm_L = np.zeros_like(L_u)
        for dst_f, src_f in zip(pharma_5, f_perm):
            dst_ix = fol_to_tier_ix[dst_f]
            src_ix = fol_to_tier_ix[src_f]
            for k_i, d_i in enumerate(dst_ix):
                perm_L[d_i] = L_u[src_ix[k_i % len(src_ix)]]
        S_perm = perm_L @ perm_L.T
        block_null_r.append(_tier_corr(S_pt_vis, S_perm))
    block_null_arr = np.array(block_null_r, dtype=np.float64)
    p_page_clustered = float(np.mean(block_null_arr >= obs_pt_r - 1e-12))

    print(
        f"\n[68B] DINOv2 Part Twins & Page-Clustered Pharma Tier Audit:\n"
        f"  Top-20 DINOv2 Twins Rare-Stem Jaccard: Whole={twin_tests['whole_illustration']['top20_rare_stem_jaccard']:.4f} (p={twin_tests['whole_illustration']['perm_p_one_sided_pos']:.4f}) | "
        f"Canopy={twin_tests['canopy_blossom_crop']['top20_rare_stem_jaccard']:.4f} (p={twin_tests['canopy_blossom_crop']['perm_p_one_sided_pos']:.4f}) | "
        f"Root={twin_tests['root_rhizome_crop']['top20_rare_stem_jaccard']:.4f} (p={twin_tests['root_rhizome_crop']['perm_p_one_sided_pos']:.4f})\n"
        f"  Pharma 15-Tier DINOv2 Root-vs-Leafy LOFO AUROC = {lofo_root_auroc:.4f}\n"
        f"  Pharma Cross-Folio DINOv2 vs @Lf Label Mantel r = {obs_pt_r:+.4f} (Exact 5! Page-Clustered p = {p_page_clustered:.4f})"
    )

    out = {
        "vision_backbone": dino_db["vision_backbone"],
        "svd_cosine_fidelity_vs_384d": dino_db["svd_cosine_fidelity_r_vs_exact_384d"],
        "68A_dinov2_herbal_whole_and_part_crop_mantel": {
            "n_herbal_folios": N,
            "n_total_pairs": int(len(iu)),
            "n_cross_quire_same_ds_pairs": int(cross_quire_same_ds.sum()),
            "views": mantel_views,
        },
        "68B_dinov2_visual_twins_and_page_clustered_pharma": {
            "herbal_top20_same_ds_nonconjoint_twins": twin_tests,
            "pharma_15_tiers_page_clustered_audit": {
                "n_pharma_folios": len(pharma_5),
                "n_horizontal_plant_tiers": len(vis_tiers_meta),
                "n_cross_folio_tier_pairs": int(xf_mask.sum()),
                "dinov2_root_vs_leafy_lofo_auroc": round(float(lofo_root_auroc), 4),
                "cross_folio_dinov2_vs_lf_label_r": round(obs_pt_r, 5),
                "page_clustered_exact_5fact_null_mean_r": round(float(block_null_arr.mean()), 5),
                "page_clustered_exact_5fact_perm_p": round(p_page_clustered, 5),
            },
        },
    }
    out_path = ROOT / "results/exp68_dinov2_multimodal_audit.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp68()
