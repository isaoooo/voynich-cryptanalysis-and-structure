#!/usr/bin/env python3
"""
Exp1139 (v15.246.0): f57v & f66r Alien Glyphs ({v, x, c, g}) Raw 150-dpi Physical Stroke-Skeleton
Cluster Audit — Distinct Physical Symbols vs. Scribal Allographs?

In Exp1136, 'v' was 90.9% (10/11) monopolized by f57v and 'x' concentrated in f57v (7) + f66r (5).
Here we test directly on raw 150-dpi Yale Beinecke facsimile images (zero EVA):
  - Reference distribution: Q20 Odd pages (p184, p186, p188, p190, p192, p194; pure prose)
    extracted with the Exp1137 connected-component + Zhang-Suen skeleton pipeline.
  - Negative control: Q20 Blind Even pages (p185, p187, p189, p191, p193, p195).
  - Target 1: f66r (p120.jpg, visually verified) split into Left-Margin Single-Glyph Key Column
    (x in [200, 275], y in [240, 1220]) vs Same-Page Prose Body (x in [285, 960], y in [240, 1220]).
  - Target 2: f57v (p115.jpg, visually verified) 4-concentric-ring region (r in [165, 445] around
    wheel center (695, 725)). Because ring glyphs rotate 360 deg around the wheel, we evaluate BOTH:
      (A) 6D Rotation-Invariant Topology+Shape Space (norm_skel_len, endpoints, junctions, holes,
          norm_area, fill_density) — immune to circular orientation!
      (B) Full 10D Feature Space (for upright f66r key vs prose comparison).
Measures Mahalanobis distance, nearest K=22 cluster Euclidean distance, 95%/99% outlier rates,
and topological feature shifts (Mann-Whitney U & 5,000x permutation test).
"""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import find_objects, label, uniform_filter
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp1137_raw_image_connected_component_skeleton_zero_transcription_dfa import (
    extract_page_components_and_words,
    kmeans_numpy,
    load_jpg_grayscale,
    zhang_suen_thinning,
)

IMG_DIR = ROOT / "local_data/pages_150dpi"
OUT_JSON = ROOT / "results/exp1139_f57v_f66r_raw_image_physical_skeleton_alien_glyph_audit.json"

Q20_ODD = [f"p{p:03d}.jpg" for p in (184, 186, 188, 190, 192, 194)]
Q20_EVEN = [f"p{p:03d}.jpg" for p in (185, 187, 189, 191, 193, 195)]
F57V_JPG = "p115.jpg"  # Visually verified Beinecke 57v (Image ID 1006187)
F66R_JPG = "p120.jpg"  # Visually verified Beinecke 66r (Image ID 1006192)


def extract_region_components_rotinv_and_10d(
    gray: np.ndarray,
    mask_fn,
    med_h_ref: float,
    dark_delta: float = 18.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract connected components inside a spatial region defined by mask_fn(xc, yc).
    Returns (X_rotinv_6d, X_10d) where:
      X_rotinv_6d = [skel_len/med_h, endpoints, junctions, holes, area/(med_h^2), fill]
      X_10d = [skel_len/med_h, endpoints, junctions, holes, bh/med_h, bw/bh, fill, 0.0, top_bal, left_bal]
    """
    local_mean = uniform_filter(gray, size=31)
    ink = (gray < (local_mean - dark_delta)) & (gray < 185.0)
    struct8 = np.ones((3, 3), dtype=np.int32)
    labeled, n_cc = label(ink, structure=struct8)
    if n_cc == 0:
        return np.zeros((0, 6)), np.zeros((0, 10))
    slices = find_objects(labeled)
    rows6 = []
    rows10 = []
    for cid, sl in enumerate(slices, 1):
        if sl is None:
            continue
        ys, xs = sl
        bh = ys.stop - ys.start
        bw = xs.stop - xs.start
        # Exclude large ring circles, illustrations, and tiny specks
        if bh < 5 or bw < 3 or bh > 46 or bw > 46:
            continue
        xc = 0.5 * (xs.start + xs.stop)
        yc = 0.5 * (ys.start + ys.stop)
        if not mask_fn(xc, yc):
            continue
        patch = (labeled[sl] == cid)
        area = int(patch.sum())
        if area < 12 or area > 900:
            continue

        skel = zhang_suen_thinning(patch, max_iter=10)
        skel_len = int(skel.sum())
        sp = np.pad(skel, 1, mode="constant", constant_values=0)
        nb = (
            sp[:-2, :-2] + sp[:-2, 1:-1] + sp[:-2, 2:]
            + sp[1:-1, :-2] + sp[1:-1, 2:]
            + sp[2:, :-2] + sp[2:, 1:-1] + sp[2:, 2:]
        )
        endpoints = int(((skel == 1) & (nb == 1)).sum())
        junctions = int(((skel == 1) & (nb >= 3)).sum())
        bg = np.pad((~patch).astype(np.uint8), 1, mode="constant", constant_values=1)
        _, n_bg = label(bg)
        n_holes = max(0, n_bg - 1)

        fill = area / max(1.0, float(bh * bw))
        norm_area = area / max(1.0, med_h_ref * med_h_ref)
        mid_y = max(1, bh // 2)
        mid_x = max(1, bw // 2)
        top_bal = float(patch[:mid_y, :].sum()) / max(1.0, float(area))
        left_bal = float(patch[:, :mid_x].sum()) / max(1.0, float(area))

        rows6.append([
            skel_len / max(1.0, med_h_ref),
            float(endpoints),
            float(junctions),
            float(n_holes),
            norm_area,
            fill,
        ])
        rows10.append([
            skel_len / max(1.0, med_h_ref),
            float(endpoints),
            float(junctions),
            float(n_holes),
            bh / max(1.0, med_h_ref),
            bw / max(1.0, float(bh)),
            fill,
            0.0,
            top_bal,
            left_bal,
        ])
    return (
        np.array(rows6, dtype=np.float64) if rows6 else np.zeros((0, 6)),
        np.array(rows10, dtype=np.float64) if rows10 else np.zeros((0, 10)),
    )


def fit_reference_model(X_ref: np.ndarray, k: int = 22, seed: int = 113901) -> dict:
    """Fit mean, regularized inverse covariance (Mahalanobis), and K=22 cluster centers on reference."""
    mu = X_ref.mean(axis=0)
    sd = X_ref.std(axis=0)
    sd[sd < 1e-8] = 1.0
    Z_ref = (X_ref - mu) / sd
    cov = np.cov(Z_ref, rowvar=False) + np.eye(Z_ref.shape[1]) * 1e-4
    inv_cov = np.linalg.inv(cov)
    _, centers, _, _ = kmeans_numpy(X_ref, k=k, seed=seed)

    # Reference Mahalanobis & NN-cluster distances for 95%/99% thresholds
    maha_ref = np.sqrt(np.einsum("ij,jk,ik->i", Z_ref, inv_cov, Z_ref))
    d2_ref = np.sum((Z_ref[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    nn_ref = np.sqrt(np.min(d2_ref, axis=1))
    return {
        "mu": mu,
        "sd": sd,
        "inv_cov": inv_cov,
        "centers": centers,
        "maha_p95": float(np.percentile(maha_ref, 95)),
        "maha_p99": float(np.percentile(maha_ref, 99)),
        "nn_p95": float(np.percentile(nn_ref, 95)),
        "nn_p99": float(np.percentile(nn_ref, 99)),
    }


def score_against_ref(X: np.ndarray, ref: dict) -> dict:
    Z = (X - ref["mu"]) / ref["sd"]
    maha = np.sqrt(np.einsum("ij,jk,ik->i", Z, ref["inv_cov"], Z))
    d2 = np.sum((Z[:, None, :] - ref["centers"][None, :, :]) ** 2, axis=2)
    nn = np.sqrt(np.min(d2, axis=1))
    return {
        "n_components": int(X.shape[0]),
        "mean_mahalanobis": round(float(maha.mean()), 4),
        "median_mahalanobis": round(float(np.median(maha)), 4),
        "maha_gt_p95_pct": round(100.0 * float((maha > ref["maha_p95"]).mean()), 2),
        "maha_gt_p99_pct": round(100.0 * float((maha > ref["maha_p99"]).mean()), 2),
        "mean_nn_cluster_dist": round(float(nn.mean()), 4),
        "nn_gt_p95_pct": round(100.0 * float((nn > ref["nn_p95"]).mean()), 2),
        "nn_gt_p99_pct": round(100.0 * float((nn > ref["nn_p99"]).mean()), 2),
        "mean_skel_len_norm": round(float(X[:, 0].mean()), 3),
        "mean_endpoints": round(float(X[:, 1].mean()), 3),
        "mean_junctions": round(float(X[:, 2].mean()), 3),
        "mean_holes": round(float(X[:, 3].mean()), 3),
        "pct_with_hole": round(100.0 * float((X[:, 3] >= 1).mean()), 2),
        "pct_with_junction": round(100.0 * float((X[:, 2] >= 1).mean()), 2),
        "_maha_arr": maha,
        "_nn_arr": nn,
    }


def compare_distributions(arr_a: np.ndarray, arr_b: np.ndarray, seed: int = 113911, n_perm: int = 5000) -> dict:
    """Two-sample Mann-Whitney U (greater) + 5,000x permutation test on mean difference (a - b)."""
    u_stat, mw_p = mannwhitneyu(arr_a, arr_b, alternative="greater")
    obs_diff = float(arr_a.mean() - arr_b.mean())
    pooled = np.concatenate([arr_a, arr_b])
    n_a = len(arr_a)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_perm, dtype=np.float64)
    for i in range(n_perm):
        perm = rng.permutation(pooled)
        diffs[i] = perm[:n_a].mean() - perm[n_a:].mean()
    z = (obs_diff - float(diffs.mean())) / max(1e-12, float(diffs.std()))
    perm_p = float((1 + np.sum(diffs >= obs_diff)) / (n_perm + 1))
    return {
        "mean_diff_target_minus_ctrl": round(obs_diff, 4),
        "mw_p_greater": float(mw_p),
        "perm_5000x_z": round(z, 3),
        "perm_5000x_p": round(perm_p, 6),
    }


def run_exp1139() -> dict:
    if not (IMG_DIR / F57V_JPG).exists() or not (IMG_DIR / F66R_JPG).exists():
        if OUT_JSON.exists():
            return json.loads(OUT_JSON.read_text(encoding="utf-8"))
        raise FileNotFoundError(f"Missing {F57V_JPG} or {F66R_JPG} in {IMG_DIR}")

    # Extract Q20 Odd (reference) & Q20 Even (blind negative control) using uniform med_h_ref=18.0px (150dpi)
    med_h_ref = 18.0
    prose_box = lambda xc, yc: (180 <= xc <= 1120) and (130 <= yc <= 1520)

    q20_odd_6, q20_odd_10 = [], []
    for fn in Q20_ODD:
        g = load_jpg_grayscale(IMG_DIR / fn)
        x6, x10 = extract_region_components_rotinv_and_10d(g, prose_box, med_h_ref)
        q20_odd_6.append(x6); q20_odd_10.append(x10)
    X_odd6 = np.vstack(q20_odd_6)
    X_odd10 = np.vstack(q20_odd_10)

    q20_even_6, q20_even_10 = [], []
    for fn in Q20_EVEN:
        g = load_jpg_grayscale(IMG_DIR / fn)
        x6, x10 = extract_region_components_rotinv_and_10d(g, prose_box, med_h_ref)
        q20_even_6.append(x6); q20_even_10.append(x10)
    X_even6 = np.vstack(q20_even_6)
    X_even10 = np.vstack(q20_even_10)

    # f57v (p115.jpg): 4-ring wheel centered around (695, 725), r in [165, 445], plus Ring 3 key annulus r in [275, 355]
    g57 = load_jpg_grayscale(IMG_DIR / F57V_JPG)
    cx, cy = 695.0, 725.0
    f57_allrings_mask = lambda xc, yc: (165.0 <= math.hypot(xc - cx, yc - cy) <= 445.0)
    f57_ring3_mask = lambda xc, yc: (275.0 <= math.hypot(xc - cx, yc - cy) <= 355.0)
    X_57all_6, X_57all_10 = extract_region_components_rotinv_and_10d(g57, f57_allrings_mask, med_h_ref)
    X_57r3_6, X_57r3_10 = extract_region_components_rotinv_and_10d(g57, f57_ring3_mask, med_h_ref)

    # f66r (p120.jpg): Left-Margin Vertical Single-Glyph Key Column vs Same-Page Prose Body
    g66 = load_jpg_grayscale(IMG_DIR / F66R_JPG)
    f66_key_mask = lambda xc, yc: (215.0 <= xc <= 272.0) and (255.0 <= yc <= 1180.0)
    f66_prose_mask = lambda xc, yc: (285.0 <= xc <= 960.0) and (255.0 <= yc <= 1180.0)
    X_66key_6, X_66key_10 = extract_region_components_rotinv_and_10d(g66, f66_key_mask, med_h_ref)
    X_66prose_6, X_66prose_10 = extract_region_components_rotinv_and_10d(g66, f66_prose_mask, med_h_ref)

    # Fit Reference Models on Q20 Odd
    ref6 = fit_reference_model(X_odd6, k=22, seed=113901)
    ref10 = fit_reference_model(X_odd10, k=22, seed=113902)

    # Score all groups on 6D Rotation-Invariant Space
    sc6 = {
        "Q20_BlindEven_Ctrl": score_against_ref(X_even6, ref6),
        "f57v_All4Rings": score_against_ref(X_57all_6, ref6),
        "f57v_Ring3_KeyAnnulus": score_against_ref(X_57r3_6, ref6),
        "f66r_LeftMargin_KeyCol": score_against_ref(X_66key_6, ref6),
        "f66r_SamePage_Prose": score_against_ref(X_66prose_6, ref6),
    }

    # Score upright groups on 10D Full Space (f66r key vs f66r prose & Q20 Even)
    sc10 = {
        "Q20_BlindEven_Ctrl": score_against_ref(X_even10, ref10),
        "f66r_LeftMargin_KeyCol": score_against_ref(X_66key_10, ref10),
        "f66r_SamePage_Prose": score_against_ref(X_66prose_10, ref10),
    }

    # Hypothesis tests (Mahalanobis & NN-cluster distance)
    tests_6d = {
        "f57v_All4Rings_vs_Q20Even_maha": compare_distributions(sc6["f57v_All4Rings"]["_maha_arr"], sc6["Q20_BlindEven_Ctrl"]["_maha_arr"], seed=113911),
        "f57v_All4Rings_vs_Q20Even_nn": compare_distributions(sc6["f57v_All4Rings"]["_nn_arr"], sc6["Q20_BlindEven_Ctrl"]["_nn_arr"], seed=113912),
        "f57v_Ring3_vs_Q20Even_maha": compare_distributions(sc6["f57v_Ring3_KeyAnnulus"]["_maha_arr"], sc6["Q20_BlindEven_Ctrl"]["_maha_arr"], seed=113913),
        "f57v_Ring3_vs_Q20Even_nn": compare_distributions(sc6["f57v_Ring3_KeyAnnulus"]["_nn_arr"], sc6["Q20_BlindEven_Ctrl"]["_nn_arr"], seed=113914),
        "f66r_KeyCol_vs_f66r_Prose_maha": compare_distributions(sc6["f66r_LeftMargin_KeyCol"]["_maha_arr"], sc6["f66r_SamePage_Prose"]["_maha_arr"], seed=113915),
        "f66r_KeyCol_vs_f66r_Prose_nn": compare_distributions(sc6["f66r_LeftMargin_KeyCol"]["_nn_arr"], sc6["f66r_SamePage_Prose"]["_nn_arr"], seed=113916),
    }
    tests_10d = {
        "f66r_KeyCol_vs_f66r_Prose_10D_maha": compare_distributions(sc10["f66r_LeftMargin_KeyCol"]["_maha_arr"], sc10["f66r_SamePage_Prose"]["_maha_arr"], seed=113921),
        "f66r_KeyCol_vs_f66r_Prose_10D_nn": compare_distributions(sc10["f66r_LeftMargin_KeyCol"]["_nn_arr"], sc10["f66r_SamePage_Prose"]["_nn_arr"], seed=113922),
    }

    # Strip raw numpy arrays before JSON serialization
    for d in list(sc6.values()) + list(sc10.values()):
        d.pop("_maha_arr", None)
        d.pop("_nn_arr", None)

    f57_sig = tests_6d["f57v_All4Rings_vs_Q20Even_nn"]["perm_5000x_p"] < 0.01
    f66_sig = tests_10d["f66r_KeyCol_vs_f66r_Prose_10D_nn"]["perm_5000x_p"] < 0.01
    if f57_sig and f66_sig:
        verdict = "BOTH_F57V_RINGS_AND_F66R_KEY_SHOW_PHYSICALLY_DISTINCT_OUTLIER_SHAPES"
    elif f57_sig and not f66_sig:
        verdict = "F57V_RINGS_PHYSICALLY_DISTINCT_WHILE_F66R_KEY_IS_PROSE_ALLOGRAPH"
    elif not f57_sig and f66_sig:
        verdict = "F66R_KEY_PHYSICALLY_DISTINCT_WHILE_F57V_RINGS_ARE_PROSE_ALLOGRAPHS"
    else:
        verdict = "BOTH_F57V_AND_F66R_STAY_WITHIN_PROSE_PHYSICAL_GLYPH_MANIFOLD"

    out = {
        "experiment": "Exp1139",
        "title": "f57v & f66r Alien Glyphs Raw 150-dpi Physical Stroke-Skeleton Cluster Audit",
        "reference_Q20_Odd_6pages": {
            "n_components": int(X_odd6.shape[0]),
            "rotinv_6d_maha_p95": round(ref6["maha_p95"], 4),
            "rotinv_6d_nn_p95": round(ref6["nn_p95"], 4),
            "full_10d_maha_p95": round(ref10["maha_p95"], 4),
            "full_10d_nn_p95": round(ref10["nn_p95"], 4),
        },
        "rotinv_6d_scores": sc6,
        "full_10d_scores": sc10,
        "rotinv_6d_tests": tests_6d,
        "full_10d_tests": tests_10d,
        "summary": {
            "q20_odd_ref_n": int(X_odd6.shape[0]),
            "q20_even_ctrl_6d_nn": sc6["Q20_BlindEven_Ctrl"]["mean_nn_cluster_dist"],
            "q20_even_ctrl_6d_nn_p95_pct": sc6["Q20_BlindEven_Ctrl"]["nn_gt_p95_pct"],
            "f57v_allrings_n": sc6["f57v_All4Rings"]["n_components"],
            "f57v_allrings_6d_nn": sc6["f57v_All4Rings"]["mean_nn_cluster_dist"],
            "f57v_allrings_6d_nn_p95_pct": sc6["f57v_All4Rings"]["nn_gt_p95_pct"],
            "f57v_allrings_vs_q20even_nn_z": tests_6d["f57v_All4Rings_vs_Q20Even_nn"]["perm_5000x_z"],
            "f57v_allrings_vs_q20even_nn_p": tests_6d["f57v_All4Rings_vs_Q20Even_nn"]["perm_5000x_p"],
            "f57v_ring3_n": sc6["f57v_Ring3_KeyAnnulus"]["n_components"],
            "f57v_ring3_6d_nn": sc6["f57v_Ring3_KeyAnnulus"]["mean_nn_cluster_dist"],
            "f57v_ring3_vs_q20even_nn_z": tests_6d["f57v_Ring3_vs_Q20Even_nn"]["perm_5000x_z"],
            "f57v_ring3_vs_q20even_nn_p": tests_6d["f57v_Ring3_vs_Q20Even_nn"]["perm_5000x_p"],
            "f66r_key_n": sc10["f66r_LeftMargin_KeyCol"]["n_components"],
            "f66r_key_10d_nn": sc10["f66r_LeftMargin_KeyCol"]["mean_nn_cluster_dist"],
            "f66r_prose_10d_nn": sc10["f66r_SamePage_Prose"]["mean_nn_cluster_dist"],
            "f66r_key_vs_prose_10d_nn_z": tests_10d["f66r_KeyCol_vs_f66r_Prose_10D_nn"]["perm_5000x_z"],
            "f66r_key_vs_prose_10d_nn_p": tests_10d["f66r_KeyCol_vs_f66r_Prose_10D_nn"]["perm_5000x_p"],
            "verdict": verdict,
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    res = run_exp1139()
    print("=== Exp1139 Summary ===")
    print(json.dumps(res["summary"], indent=2))
    print("\n[6D Rotation-Invariant Physical Skeleton Scores]")
    for k, v in res["rotinv_6d_scores"].items():
        print(f"  {k:24s} n={v['n_components']:5d} Maha={v['mean_mahalanobis']:.3f} (>p95:{v['maha_gt_p95_pct']:5.1f}%) NN={v['mean_nn_cluster_dist']:.3f} (>p95:{v['nn_gt_p95_pct']:5.1f}%) Holes={v['pct_with_hole']:4.1f}% Junc={v['pct_with_junction']:4.1f}%")
    print("\n[10D Full Upright Scores (f66r)]")
    for k, v in res["full_10d_scores"].items():
        print(f"  {k:24s} n={v['n_components']:5d} Maha={v['mean_mahalanobis']:.3f} (>p95:{v['maha_gt_p95_pct']:5.1f}%) NN={v['mean_nn_cluster_dist']:.3f} (>p95:{v['nn_gt_p95_pct']:5.1f}%)")
