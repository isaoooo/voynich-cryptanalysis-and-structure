#!/usr/bin/env python3
"""
Experiment 69: Connecting `Exp67` Functional Root Roles with `Exp68` `DINOv2` Botanical Part
Crops — `100%` Grayscale Hue-Stripped Control, `R0–R2` vs. `R3–R4` Role Dissection, and
Strict Leave-One-Quire-Out (`LOQO`) Visual-to-Stem Prediction (`AI1` #6/`Exp70`, `AI2` #1).

Directly resolves the #1 question raised independently by `AI1`, `AI2`, and `AI3` on `v4.0.0`:
Is the modest cross-quire `DINOv2` `root` (`p = 0.0016`) and `foliage` (`p = 0.0072`) signal in
`exp68A` driven by residual polychrome pigment hue or genuine monochrome botanical morphology,
which functional stem role (`R0–R2` operators vs. `R3–R4` late nominals) carries it, and does
it support blind out-of-quire lexical prediction without post-hoc feature selection?

  [69A] `100%` Hue-Stripped Grayscale `DINOv2-ViT-S/14` (`root_gray` & `foliage_gray`) Mantel:
    - Converts every `root/rhizome` and `foliage/leaf` crop to single-channel luminance `L -> (L,L,L)`
      BEFORE running `DINOv2-ViT-S/14`, erasing `100%` of RGB color/pigment batch information.
    - Evaluates `Naive`, `Cross-Quire Same-(Dialect, Scribe)`, and `Layout-Partial` (`controlling for
      log(token_count) + total_illustration_pct`) Mantel tests (`2,500x` permutations).

  [69B] `Exp67 × Exp68` Functional Role Decomposition (`R0–R2` Operators vs. `R3–R4` Late Nominals):
    - Partitions `@P` stems using `exp67`'s unsupervised 5-role clustering into `R0–R2` (opener /
      early-medial operator stems) vs. `R3–R4` (late/closing nominal stems, where `82.5%` of `@L`
      labels land) and compares layout-partialed cross-quire `DINOv2` Mantel across both layers.

  [69C] Strict Leave-One-Quire-Out (`LOQO`) Same-Dialect Prose-Erased Grayscale Visual -> Stem Blind Prediction (`AI1` `Exp70`):
    - Within each Currier dialect (`A+S1` across Quires 1–7, `B+S2` across Currier-B Herbal quires),
      holds out an entire quire at a time, fits an L2 ridge map from prose-erased grayscale `(root + foliage)`
      `DINOv2` embeddings to TF-IDF stem vectors strictly on training quires, and tests on unseen
      held-out folios whether `cos(y_pred_i, y_true_i) > mean_{j != i} cos(y_pred_i, y_true_j)`.
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp23_canonical_stem_peeling_and_reanalysis import (
    extract_ms408_lines_with_gaps,
    learn_unsupervised_commutation_peeler,
)
from exp67_functional_root_roles_and_transcriber_stability import _induce_roles_from_lines


def run_exp69() -> dict:
    print("=" * 72)
    print("EXP 69: GRAYSCALE DINOv2, EXP67xEXP68 ROLE BRIDGING & LOQO VISUAL PRED")
    print("=" * 72)

    vis_db = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))
    dino_db = json.loads((ROOT / "data/ms408_line_margins_and_dinov2.json").read_text(encoding="utf-8"))

    raw_lns = [(fol, isp, pg, ws) for fol, isp, _, pg, ws in extract_ms408_lines_with_gaps()]
    peel_fn, role_map, _ = _induce_roles_from_lines(raw_lns, None, min_count=8, seed=6701)

    fol_stems = defaultdict(list)
    fol_r02 = defaultdict(list)
    fol_r34 = defaultdict(list)

    for fol, is_p0, _, ws in raw_lns:
        if len(ws) < 2:
            continue
        L = len(ws)
        for j, w in enumerate(ws):
            st = peel_fn(w, is_p0 and j == 0, j == L - 1)
            fol_stems[fol].append(st)
            if st in role_map:
                if role_map[st] <= 2:
                    fol_r02[fol].append(st)
                else:
                    fol_r34[fol].append(st)

    herbal_fols = sorted([
        fol for fol, rec in vis_db["folios"].items()
        if rec["group"] == "Herbal_SinglePlant"
        and fol in dino_db["dinov2_folios"]
        and len(fol_stems[fol]) >= 25
    ])
    N = len(herbal_fols)

    df_st = Counter()
    for f in herbal_fols:
        for st in set(fol_stems[f]):
            df_st[st] += 1
    vocab = sorted([st for st, df in df_st.items() if 2 <= df <= int(0.80 * N)])
    st2i = {st: i for i, st in enumerate(vocab)}
    idf = np.array([math.log((N + 1.0) / (df_st[st] + 1.0)) + 1.0 for st in vocab], dtype=np.float64)

    def _build_tfidf_cos(bucket_dict: dict) -> tuple[np.ndarray, np.ndarray]:
        M = np.zeros((N, len(vocab)), dtype=np.float64)
        for i, f in enumerate(herbal_fols):
            cnt = Counter(bucket_dict[f])
            for st, c in cnt.items():
                if st in st2i:
                    M[i, st2i[st]] = (1.0 + math.log(c)) * idf[st2i[st]]
        Mu = M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-9)
        return Mu, Mu @ Mu.T

    T_all_u, S_txt_all = _build_tfidf_cos(fol_stems)
    _, S_txt_r02 = _build_tfidf_cos(fol_r02)
    _, S_txt_r34 = _build_tfidf_cos(fol_r34)

    def _vis_cos(vkey: str) -> tuple[np.ndarray, np.ndarray]:
        X = np.array([dino_db["dinov2_folios"][f][vkey] for f in herbal_fols], dtype=np.float64)
        Xc = X - X.mean(axis=0, keepdims=True)
        Xu = Xc / np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-9)
        return Xu, Xu @ Xu.T

    X_rot_rgb, S_rot_rgb = _vis_cos("root_dinov2_64d")
    X_fol_rgb, S_fol_rgb = _vis_cos("foliage_dinov2_64d")
    X_rot_gray, S_rot_gray = _vis_cos("root_gray_dinov2_64d")
    X_fol_gray, S_fol_gray = _vis_cos("foliage_gray_dinov2_64d")
    X_rot_te, S_rot_te = _vis_cos("root_texterased_gray_dinov2_64d")
    X_fol_te, S_fol_te = _vis_cos("foliage_texterased_gray_dinov2_64d")

    iu, ju = np.triu_indices(N, k=1)
    r_rgb_vs_gray_root = float(np.corrcoef(S_rot_rgb[iu, ju], S_rot_gray[iu, ju])[0, 1])
    r_rgb_vs_gray_fol = float(np.corrcoef(S_fol_rgb[iu, ju], S_fol_gray[iu, ju])[0, 1])

    langs = [vis_db["folios"][f]["currier_lang"] for f in herbal_fols]
    scribes = [vis_db["folios"][f]["scribe_hand"] for f in herbal_fols]
    quires = [vis_db["folios"][f]["quire"] for f in herbal_fols]
    dsq_keys = [(langs[i], scribes[i], quires[i]) for i in range(N)]

    cross_quire_same_ds = np.array([
        (langs[i] == langs[j]) and (scribes[i] == scribes[j]) and (quires[i] != quires[j])
        for i, j in zip(iu, ju)
    ], dtype=bool)

    cov_vec = np.column_stack([
        np.log([len(fol_stems[f]) for f in herbal_fols]),
        [float(vis_db["folios"][f]["features_16d"]["total_illustration_pct"]) for f in herbal_fols],
    ])
    cov_z = (cov_vec - cov_vec.mean(axis=0, keepdims=True)) / (cov_vec.std(axis=0, keepdims=True) + 1e-9)
    S_layout_cov = -((cov_z[:, None, :] - cov_z[None, :, :]) ** 2).sum(axis=2)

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

    def _pearson_on_pairs(A: np.ndarray, B: np.ndarray, mask: np.ndarray | None = None) -> float:
        va = A[iu, ju] if mask is None else A[iu, ju][mask]
        vb = B[iu, ju] if mask is None else B[iu, ju][mask]
        vac = va - va.mean()
        vbc = vb - vb.mean()
        return float((vac @ vbc) / (math.sqrt(float(vac @ vac) * float(vbc @ vbc)) + 1e-12))

    def _mantel(S_v: np.ndarray, S_t: np.ndarray, strata_keys: list | None, pair_mask: np.ndarray | None, n_perm: int = 2500, seed: int = 6901) -> dict:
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
        return {
            "n_pairs": int(len(iu) if pair_mask is None else int(pair_mask.sum())),
            "mantel_r": round(obs_r, 5),
            "null_mean_r": round(float(null_r.mean()), 5),
            "z_score": round(z, 2),
            "perm_p_one_sided_pos": round(p_pos, 5),
        }

    S_txt_all_p = _partial_out_cov(S_txt_all, S_layout_cov, cross_quire_same_ds)
    S_txt_r02_p = _partial_out_cov(S_txt_r02, S_layout_cov, cross_quire_same_ds)
    S_txt_r34_p = _partial_out_cov(S_txt_r34, S_layout_cov, cross_quire_same_ds)

    S_rot_gray_p = _partial_out_cov(S_rot_gray, S_layout_cov, cross_quire_same_ds)
    S_fol_gray_p = _partial_out_cov(S_fol_gray, S_layout_cov, cross_quire_same_ds)
    S_rot_te_p = _partial_out_cov(S_rot_te, S_layout_cov, cross_quire_same_ds)
    S_fol_te_p = _partial_out_cov(S_fol_te, S_layout_cov, cross_quire_same_ds)
    S_rot_rgb_p = _partial_out_cov(S_rot_rgb, S_layout_cov, cross_quire_same_ds)
    S_fol_rgb_p = _partial_out_cov(S_fol_rgb, S_layout_cov, cross_quire_same_ds)

    # [69A] Grayscale (100% Hue-Stripped) & Text-Erased Grayscale DINOv2 Mantel
    gray_res = {
        "rgb_vs_grayscale_cosine_matrix_r": {
            "root_rhizome_crop": round(r_rgb_vs_gray_root, 4),
            "foliage_leaf_crop": round(r_rgb_vs_gray_fol, 4),
        },
        "root_gray_dinov2": {
            "naive": _mantel(S_rot_gray, S_txt_all, None, None, seed=6910),
            "cross_quire_same_ds": _mantel(S_rot_gray, S_txt_all, dsq_keys, cross_quire_same_ds, seed=6911),
            "layout_partial_cross_quire": _mantel(S_rot_gray_p, S_txt_all_p, dsq_keys, cross_quire_same_ds, seed=6912),
        },
        "foliage_gray_dinov2": {
            "naive": _mantel(S_fol_gray, S_txt_all, None, None, seed=6920),
            "cross_quire_same_ds": _mantel(S_fol_gray, S_txt_all, dsq_keys, cross_quire_same_ds, seed=6921),
            "layout_partial_cross_quire": _mantel(S_fol_gray_p, S_txt_all_p, dsq_keys, cross_quire_same_ds, seed=6922),
        },
        "root_texterased_gray_dinov2": {
            "cross_quire_same_ds": _mantel(S_rot_te, S_txt_all, dsq_keys, cross_quire_same_ds, seed=6925),
            "layout_partial_cross_quire": _mantel(S_rot_te_p, S_txt_all_p, dsq_keys, cross_quire_same_ds, seed=6926),
        },
        "foliage_texterased_gray_dinov2": {
            "cross_quire_same_ds": _mantel(S_fol_te, S_txt_all, dsq_keys, cross_quire_same_ds, seed=6927),
            "layout_partial_cross_quire": _mantel(S_fol_te_p, S_txt_all_p, dsq_keys, cross_quire_same_ds, seed=6928),
        },
    }

    print(
        f"\n[69A] 100% Hue-Stripped & Prose-Erased Grayscale DINOv2 Cross-Quire Mantel:\n"
        f"  Root Grayscale (Rect)       : Layout-Partial r={gray_res['root_gray_dinov2']['layout_partial_cross_quire']['mantel_r']:+.4f} (p={gray_res['root_gray_dinov2']['layout_partial_cross_quire']['perm_p_one_sided_pos']:.4f})\n"
        f"  Root Grayscale (Text-Erased): Layout-Partial r={gray_res['root_texterased_gray_dinov2']['layout_partial_cross_quire']['mantel_r']:+.4f} (p={gray_res['root_texterased_gray_dinov2']['layout_partial_cross_quire']['perm_p_one_sided_pos']:.4f})\n"
        f"  Foliage Gray   (Rect)       : Layout-Partial r={gray_res['foliage_gray_dinov2']['layout_partial_cross_quire']['mantel_r']:+.4f} (p={gray_res['foliage_gray_dinov2']['layout_partial_cross_quire']['perm_p_one_sided_pos']:.4f})\n"
        f"  Foliage Gray   (Text-Erased): Layout-Partial r={gray_res['foliage_texterased_gray_dinov2']['layout_partial_cross_quire']['mantel_r']:+.4f} (p={gray_res['foliage_texterased_gray_dinov2']['layout_partial_cross_quire']['perm_p_one_sided_pos']:.4f})"
    )

    # [69B] Role-Separated Dissection (`R0–R2` Operators vs `R3–R4` Late Nominals)
    role_bridge = {
        "root_rgb_vs_R0_R2_operators": _mantel(S_rot_rgb_p, S_txt_r02_p, dsq_keys, cross_quire_same_ds, seed=6930),
        "root_rgb_vs_R3_R4_nominals": _mantel(S_rot_rgb_p, S_txt_r34_p, dsq_keys, cross_quire_same_ds, seed=6931),
        "root_gray_vs_R0_R2_operators": _mantel(S_rot_gray_p, S_txt_r02_p, dsq_keys, cross_quire_same_ds, seed=6932),
        "root_gray_vs_R3_R4_nominals": _mantel(S_rot_gray_p, S_txt_r34_p, dsq_keys, cross_quire_same_ds, seed=6933),
        "foliage_gray_vs_R0_R2_operators": _mantel(S_fol_gray_p, S_txt_r02_p, dsq_keys, cross_quire_same_ds, seed=6934),
        "foliage_gray_vs_R3_R4_nominals": _mantel(S_fol_gray_p, S_txt_r34_p, dsq_keys, cross_quire_same_ds, seed=6935),
    }

    print("\n[69B] Exp67 x Exp68 Role-Separated Cross-Quire Layout-Partial Mantel:")
    for k, v in role_bridge.items():
        print(f"  {k:32s}: r={v['mantel_r']:+.4f} (z={v['z_score']:+.2f}, p={v['perm_p_one_sided_pos']:.4f})")

    # [69C] Strict Leave-One-Quire-Out (`LOQO`) Within-HeldOut-Quire Retrieval Test
    # Compare `cos(y_pred_i, y_true_i)` against `mean_{j in SAME held-out quire, j != i} cos(y_pred_i, y_true_j)` (zero quire-drift bias!)
    X_vis_joint = np.hstack([X_rot_te[:, :24], X_fol_te[:, :24]])
    margins_oos = []
    evaluated_folios = 0

    for ds_pair in sorted(set(zip(langs, scribes))):
        ds_ix = [i for i in range(N) if (langs[i], scribes[i]) == ds_pair]
        q_in_ds = sorted({quires[i] for i in ds_ix})
        if len(q_in_ds) < 2 or len(ds_ix) < 15:
            continue
        for hold_q in q_in_ds:
            tr_ix = [i for i in ds_ix if quires[i] != hold_q]
            te_ix = [i for i in ds_ix if quires[i] == hold_q]
            if len(tr_ix) < 10 or len(te_ix) < 3:
                continue
            Xtr = X_vis_joint[tr_ix]
            Ytr = T_all_u[tr_ix]
            mu_x = Xtr.mean(axis=0, keepdims=True)
            mu_y = Ytr.mean(axis=0, keepdims=True)
            Xc_tr = Xtr - mu_x
            Yc_tr = Ytr - mu_y
            W_ridge = np.linalg.solve(Xc_tr.T @ Xc_tr + 12.0 * np.eye(Xc_tr.shape[1]), Xc_tr.T @ Yc_tr)

            Y_pred_te = (X_vis_joint[te_ix] - mu_x) @ W_ridge + mu_y
            Y_pred_te /= np.maximum(np.linalg.norm(Y_pred_te, axis=1, keepdims=True), 1e-9)

            for m_i, f_i in enumerate(te_ix):
                self_cos = float(Y_pred_te[m_i] @ T_all_u[f_i])
                same_q_others = [Y_pred_te[m_i] @ T_all_u[o_i] for o_i in te_ix if o_i != f_i]
                other_cos = float(np.mean(same_q_others))
                margins_oos.append(self_cos - other_cos)
                evaluated_folios += 1

    margins_arr = np.array(margins_oos, dtype=np.float64)
    _, p_wilc_loqo = wilcoxon(margins_arr, alternative="greater") if len(margins_arr) >= 10 else (0.0, 1.0)
    win_pct = 100.0 * float(np.mean(margins_arr > 0.0))

    print(
        f"\n[69C] Strict LOQO Same-Dialect Prose-Erased Grayscale (Root+Foliage) -> Stem Blind Prediction ({evaluated_folios} folios):\n"
        f"  Mean Self-minus-Background Cosine Gain = {margins_arr.mean():+.5f} ({win_pct:.1f}% > 0, Wilcoxon p={p_wilc_loqo:.4f})"
    )

    out = {
        "69A_grayscale_hue_stripped_dinov2_mantel": gray_res,
        "69B_role_separated_multimodal_bridging": role_bridge,
        "69C_strict_loqo_visual_to_stem_blind_prediction": {
            "n_evaluated_herbal_folios": evaluated_folios,
            "mean_self_minus_background_cos_gain": round(float(margins_arr.mean()), 5),
            "positive_margin_folio_pct": round(win_pct, 2),
            "wilcoxon_p_greater": float(p_wilc_loqo),
        },
    }
    out_path = ROOT / "results/exp69_dinov2_grayscale_and_roles.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp69()
