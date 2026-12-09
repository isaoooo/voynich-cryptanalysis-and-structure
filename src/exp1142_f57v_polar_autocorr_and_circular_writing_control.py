#!/usr/bin/env python3
"""
Exp1142 (v15.247.0): f57v 4-Ring Physical Stroke-Skeleton Polar-Angle Autocorrelation
& Circular-Writing Artifact Control (Same-Scale Zodiac f70v2/f71r & Astro f67r1/f67r2).

In Exp1139, f57v's 4 concentric rings (and Ring 3 in particular) deviated significantly from
Q20 prose in 6D rotation-invariant physical stroke-skeleton space (NN z=+6.91, p=0.0002;
closed-loop hole rate 24.9% vs 56.2%). Two critical questions remained:
  1. Circular-Writing Artifact Control: Could f57v's physical deviation merely reflect the
     ergonomics of writing along a curved circular baseline (rotated hand/pen angle)?
     We extract physical ink components from:
       (a) Same-scale single-page Zodiac circular text rings (f70v2 = p129.jpg, f71r = p130.jpg;
           identical 1275x1650 150-dpi scale to f57v = p115.jpg), and
       (b) Astronomical foldout circular rings (f67r1 + f67r2 = p122.jpg),
     and compare f57v directly against these circular-writing controls in the exact same
     6D rotation-invariant Q20-Odd reference space (5,000x perm & Mann-Whitney U).
  2. Zero-Transcription Physical Periodicity in f57v Ring 3:
     Sorting each ring's physical ink components by polar angle theta in [-pi, pi), we measure
     lag-L (L=1..30 glyphs) feature-vector autocorrelation and 90-degree (4-fold) angular
     quadrant autocorrelation vs 2,000x within-ring angular permutation null to test whether
     the famous 4x13 / 17-char cyclic motif in Ring 3 is physically detectable in raw ink
     without EVA transcription.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import find_objects, label, uniform_filter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp1137_raw_image_connected_component_skeleton_zero_transcription_dfa import (
    load_jpg_grayscale,
    zhang_suen_thinning,
)
from exp1139_f57v_f66r_raw_image_physical_skeleton_alien_glyph_audit import (
    F57V_JPG,
    Q20_EVEN,
    Q20_ODD,
    extract_region_components_rotinv_and_10d,
    fit_reference_model,
    compare_distributions,
    score_against_ref,
)

IMG_DIR = ROOT / "local_data/pages_150dpi"
OUT_JSON = ROOT / "results/exp1142_f57v_polar_autocorr_and_circular_writing_control.json"

# Visually verified circular-writing controls in local_data/pages_150dpi/
F70V2_JPG = "p129.jpg"  # Single-page 150-dpi Zodiac 70v (part), Image ID 1006201
F71R_JPG = "p130.jpg"   # Single-page 150-dpi Zodiac 71r, Image ID 1006202
F67R_JPG = "p122.jpg"   # Double-page foldout Astro 67r (f67r1 left + f67r2 right), Image ID 1006194


def extract_ring_components_with_polar(
    gray: np.ndarray,
    cx: float,
    cy: float,
    r_min: float,
    r_max: float,
    med_h_ref: float = 18.0,
    dark_delta: float = 18.0,
    max_box: int = 46,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract connected components inside annulus [r_min, r_max] around (cx, cy).
    Returns (X_rotinv_6d, theta_rad, radius_px) sorted by polar angle theta in [-pi, pi).
    """
    local_mean = uniform_filter(gray, size=31)
    ink = (gray < (local_mean - dark_delta)) & (gray < 185.0)
    struct8 = np.ones((3, 3), dtype=np.int32)
    labeled, n_cc = label(ink, structure=struct8)
    if n_cc == 0:
        return np.zeros((0, 6)), np.zeros((0,)), np.zeros((0,))

    slices = find_objects(labeled)
    rows = []
    for cid, sl in enumerate(slices, 1):
        if sl is None:
            continue
        ys, xs = sl
        bh = ys.stop - ys.start
        bw = xs.stop - xs.start
        if bh < 5 or bw < 3 or bh > max_box or bw > max_box:
            continue
        xc = 0.5 * (xs.start + xs.stop)
        yc = 0.5 * (ys.start + ys.stop)
        r = math.hypot(xc - cx, yc - cy)
        if not (r_min <= r <= r_max):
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
        theta = math.atan2(yc - cy, xc - cx)
        feat = [
            skel_len / max(1.0, med_h_ref),
            float(endpoints),
            float(junctions),
            float(n_holes),
            norm_area,
            fill,
        ]
        rows.append((theta, r, feat))

    if not rows:
        return np.zeros((0, 6)), np.zeros((0,)), np.zeros((0,))
    rows.sort(key=lambda t: t[0])
    thetas = np.array([t[0] for t in rows], dtype=np.float64)
    radii = np.array([t[1] for t in rows], dtype=np.float64)
    X6 = np.array([t[2] for t in rows], dtype=np.float64)
    return X6, thetas, radii


def angular_lag_autocorrelation(
    X6: np.ndarray,
    thetas: np.ndarray,
    max_lag: int = 30,
    n_perm: int = 2000,
    seed: int = 114201,
) -> dict:
    """
    Compute circular lag-L cosine autocorrelation of standardized 6D stroke features along
    polar-angle order (L=1..max_lag) AND 90-degree (4-fold) angular quadrant correlation,
    benchmarked against 2,000x within-ring angular permutation null.
    """
    n = X6.shape[0]
    if n < 20:
        return {"n_components": n, "status": "too_few_components"}
    mu = X6.mean(axis=0)
    sd = X6.std(axis=0)
    sd[sd < 1e-8] = 1.0
    Z = (X6 - mu) / sd
    norms = np.linalg.norm(Z, axis=1, keepdims=True)
    norms[norms < 1e-8] = 1.0
    U = Z / norms  # unit vectors on S^5

    rng = np.random.default_rng(seed)
    lags = list(range(1, min(max_lag + 1, n // 2)))
    obs_by_lag = {}
    for L in lags:
        obs_by_lag[L] = float(np.mean(np.sum(U * np.roll(U, -L, axis=0), axis=1)))

    # 2000x permutation null across lags
    null_vals = {L: np.empty(n_perm, dtype=np.float64) for L in lags}
    for p in range(n_perm):
        perm_idx = rng.permutation(n)
        Up = U[perm_idx]
        for L in lags:
            null_vals[L][p] = float(np.mean(np.sum(Up * np.roll(Up, -L, axis=0), axis=1)))

    lag_table = {}
    best_lag = None
    best_z = -1e9
    for L in lags:
        nv = null_vals[L]
        m0 = float(nv.mean())
        s0 = max(1e-12, float(nv.std()))
        z = (obs_by_lag[L] - m0) / s0
        pval = float((1 + np.sum(nv >= obs_by_lag[L])) / (n_perm + 1))
        lag_table[str(L)] = {
            "obs_cos": round(obs_by_lag[L], 4),
            "null_mean": round(m0, 4),
            "z": round(z, 3),
            "p_one_sided": round(pval, 5),
        }
        if L >= 5 and z > best_z:
            best_z = z
            best_lag = L

    # 90-degree (4-fold) angular bin autocorrelation: bin circle into 52 angular slots (4x13)
    n_bins = 52
    bin_idx = np.floor(((thetas + math.pi) / (2.0 * math.pi)) * n_bins).astype(int) % n_bins
    bin_vecs = np.zeros((n_bins, 6), dtype=np.float64)
    bin_counts = np.zeros(n_bins, dtype=np.int32)
    for i, b in enumerate(bin_idx):
        bin_vecs[b] += U[i]
        bin_counts[b] += 1
    valid_b = bin_counts > 0
    bin_vecs[valid_b] /= np.maximum(1e-8, np.linalg.norm(bin_vecs[valid_b], axis=1, keepdims=True))

    def q90_corr(bv: np.ndarray, vb: np.ndarray) -> float:
        # shift by 13 bins (= 90 degrees)
        s = 13
        both = vb & np.roll(vb, -s)
        if not np.any(both):
            return 0.0
        return float(np.mean(np.sum(bv[both] * np.roll(bv, -s, axis=0)[both], axis=1)))

    obs_q90 = q90_corr(bin_vecs, valid_b)
    null_q90 = np.empty(n_perm, dtype=np.float64)
    valid_indices = np.where(valid_b)[0]
    for p in range(n_perm):
        perm_b = valid_indices.copy()
        rng.shuffle(perm_b)
        bv_p = np.zeros_like(bin_vecs)
        bv_p[valid_indices] = bin_vecs[perm_b]
        null_q90[p] = q90_corr(bv_p, valid_b)
    q90_z = (obs_q90 - float(null_q90.mean())) / max(1e-12, float(null_q90.std()))
    q90_p = float((1 + np.sum(null_q90 >= obs_q90)) / (n_perm + 1))

    return {
        "n_components": n,
        "best_lag_ge5": best_lag,
        "best_lag_ge5_z": round(best_z, 3),
        "best_lag_ge5_p": lag_table[str(best_lag)]["p_one_sided"] if best_lag is not None else 1.0,
        "lag_13": lag_table.get("13"),
        "lag_17": lag_table.get("17"),
        "quadrant_90deg_52bin_obs_cos": round(obs_q90, 4),
        "quadrant_90deg_52bin_null_mean": round(float(null_q90.mean()), 4),
        "quadrant_90deg_52bin_z": round(q90_z, 3),
        "quadrant_90deg_52bin_p": round(q90_p, 5),
        "all_lags": lag_table,
    }


def run_exp1142() -> dict:
    req = [IMG_DIR / F57V_JPG, IMG_DIR / F70V2_JPG, IMG_DIR / F71R_JPG, IMG_DIR / F67R_JPG]
    if not all(p.exists() for p in req):
        if OUT_JSON.exists():
            return json.loads(OUT_JSON.read_text(encoding="utf-8"))
        raise FileNotFoundError(f"Missing required 150-dpi raw images in {IMG_DIR}")

    med_h_ref = 18.0
    prose_box = lambda xc, yc: (180 <= xc <= 1120) and (130 <= yc <= 1520)

    # 1. Fit Q20 Odd 6-page 6D rotation-invariant reference (exact Exp1139 setup)
    q20_odd_6 = []
    for fn in Q20_ODD:
        g = load_jpg_grayscale(IMG_DIR / fn)
        x6, _ = extract_region_components_rotinv_and_10d(g, prose_box, med_h_ref)
        q20_odd_6.append(x6)
    X_odd6 = np.vstack(q20_odd_6)
    ref6 = fit_reference_model(X_odd6, k=22, seed=113901)

    q20_even_6 = []
    for fn in Q20_EVEN:
        g = load_jpg_grayscale(IMG_DIR / fn)
        x6, _ = extract_region_components_rotinv_and_10d(g, prose_box, med_h_ref)
        q20_even_6.append(x6)
    X_even6 = np.vstack(q20_even_6)

    # 2. Extract f57v 4 concentric rings separately with polar angles
    g57 = load_jpg_grayscale(IMG_DIR / F57V_JPG)
    cx57, cy57 = 695.0, 725.0
    ring_defs = {
        "f57v_Ring2_Outer": (355.0, 445.0),
        "f57v_Ring3_KeyAnnulus": (275.0, 355.0),
        "f57v_Ring4_MidInner": (225.0, 275.0),
        "f57v_Ring5_Inner": (165.0, 225.0),
    }
    ring_data = {}
    ring_autocorr = {}
    all57_X = []
    for idx, (rname, (rmin, rmax)) in enumerate(ring_defs.items()):
        X6, th, rad = extract_ring_components_with_polar(g57, cx57, cy57, rmin, rmax, med_h_ref)
        ring_data[rname] = (X6, th, rad)
        all57_X.append(X6)
        ring_autocorr[rname] = angular_lag_autocorrelation(
            X6, th, max_lag=30, n_perm=2000, seed=114210 + idx
        )
    X_57all = np.vstack(all57_X)

    # 3. Extract Circular-Writing Controls:
    # (A) Same-scale single-page Zodiac rings: f70v2 (p129.jpg) & f71r (p130.jpg)
    # Outer ring text bands (visually verified on 1275x1650 images):
    #   p129.jpg (70v): wheel centered at (705, 800), outer text ring r in [360, 455]
    #   p130.jpg (71r): wheel centered at (615, 815), outer text ring r in [375, 470]
    g70v = load_jpg_grayscale(IMG_DIR / F70V2_JPG)
    X_70v_out, th_70v, _ = extract_ring_components_with_polar(g70v, 705.0, 800.0, 360.0, 455.0, med_h_ref)
    g71r = load_jpg_grayscale(IMG_DIR / F71R_JPG)
    X_71r_out, th_71r, _ = extract_ring_components_with_polar(g71r, 615.0, 815.0, 375.0, 470.0, med_h_ref)
    X_zodiac_circ = np.vstack([X_70v_out, X_71r_out])

    # Run identical polar-angle autocorrelation on Zodiac outer rings as negative control
    ring_autocorr["Ctrl_f70v2_OuterRing"] = angular_lag_autocorrelation(
        X_70v_out, th_70v, max_lag=30, n_perm=2000, seed=114220
    )
    ring_autocorr["Ctrl_f71r_OuterRing"] = angular_lag_autocorrelation(
        X_71r_out, th_71r, max_lag=30, n_perm=2000, seed=114221
    )

    # (B) Astronomical foldout circular rings: f67r1 (left) + f67r2 (right) on p122.jpg
    # Visually verified on 1275x1650 foldout (image band y ~ 460..1260):
    #   f67r1 left wheel center ~ (385, 865), outer circular text ring r in [160, 240]
    #   f67r2 right wheel center ~ (895, 790), outer circular text ring r in [180, 255]
    # Note: foldout scale is ~0.55x single-page, so normalize with med_h_ref_fold=10.5px
    g67r = load_jpg_grayscale(IMG_DIR / F67R_JPG)
    X_67r1, _, _ = extract_ring_components_with_polar(g67r, 385.0, 865.0, 160.0, 240.0, med_h_ref=10.5, max_box=30)
    X_67r2, _, _ = extract_ring_components_with_polar(g67r, 895.0, 790.0, 180.0, 255.0, med_h_ref=10.5, max_box=30)
    X_astro_circ = np.vstack([X_67r1, X_67r2])

    # 4. Score all groups against Q20 Odd 6D Reference
    groups = {
        "Q20_BlindEven_Ctrl": X_even6,
        "Zodiac_SameScale_CircularCtrl": X_zodiac_circ,
        "Zodiac_f70v2_OuterRing": X_70v_out,
        "Zodiac_f71r_OuterRing": X_71r_out,
        "Astro_f67r1_f67r2_CircularCtrl": X_astro_circ,
        "f57v_All4Rings": X_57all,
        "f57v_Ring2_Outer": ring_data["f57v_Ring2_Outer"][0],
        "f57v_Ring3_KeyAnnulus": ring_data["f57v_Ring3_KeyAnnulus"][0],
        "f57v_Ring4_MidInner": ring_data["f57v_Ring4_MidInner"][0],
        "f57v_Ring5_Inner": ring_data["f57v_Ring5_Inner"][0],
    }
    sc6 = {k: score_against_ref(v, ref6) for k, v in groups.items()}

    # 5. Direct Statistical Tests: f57v vs Circular-Writing Controls & Circular Controls vs Q20 Even
    tests = {
        "f57v_All4Rings_vs_Zodiac_SameScale_Circular_NN": compare_distributions(
            sc6["f57v_All4Rings"]["_nn_arr"], sc6["Zodiac_SameScale_CircularCtrl"]["_nn_arr"], seed=114231
        ),
        "f57v_All4Rings_vs_Zodiac_SameScale_Circular_Maha": compare_distributions(
            sc6["f57v_All4Rings"]["_maha_arr"], sc6["Zodiac_SameScale_CircularCtrl"]["_maha_arr"], seed=114232
        ),
        "f57v_Ring3_vs_Zodiac_SameScale_Circular_NN": compare_distributions(
            sc6["f57v_Ring3_KeyAnnulus"]["_nn_arr"], sc6["Zodiac_SameScale_CircularCtrl"]["_nn_arr"], seed=114233
        ),
        "f57v_Ring3_vs_Zodiac_SameScale_Circular_Maha": compare_distributions(
            sc6["f57v_Ring3_KeyAnnulus"]["_maha_arr"], sc6["Zodiac_SameScale_CircularCtrl"]["_maha_arr"], seed=114234
        ),
        "Zodiac_SameScale_Circular_vs_Q20Even_NN": compare_distributions(
            sc6["Zodiac_SameScale_CircularCtrl"]["_nn_arr"], sc6["Q20_BlindEven_Ctrl"]["_nn_arr"], seed=114235
        ),
        "f57v_All4Rings_vs_Astro_f67r_Circular_NN": compare_distributions(
            sc6["f57v_All4Rings"]["_nn_arr"], sc6["Astro_f67r1_f67r2_CircularCtrl"]["_nn_arr"], seed=114236
        ),
    }

    def strip_arr(d: dict) -> dict:
        return {k: v for k, v in d.items() if not k.startswith("_")}

    sc6_clean = {k: strip_arr(v) for k, v in sc6.items()}

    f57_beats_circ = (
        tests["f57v_All4Rings_vs_Zodiac_SameScale_Circular_NN"]["perm_5000x_p"] < 0.01
        and tests["f57v_Ring3_vs_Zodiac_SameScale_Circular_NN"]["perm_5000x_p"] < 0.01
    )
    r3_ac = ring_autocorr["f57v_Ring3_KeyAnnulus"]
    r3_periodic = (
        r3_ac.get("quadrant_90deg_52bin_p", 1.0) < 0.05
        or (r3_ac.get("lag_13") and r3_ac["lag_13"]["p_one_sided"] < 0.05)
        or (r3_ac.get("lag_17") and r3_ac["lag_17"]["p_one_sided"] < 0.05)
    )
    verdict = (
        "F57V_DISTINCT_BEYOND_CIRCULAR_WRITING_WITH_PHYSICAL_PERIODICITY"
        if (f57_beats_circ and r3_periodic)
        else (
            "F57V_DISTINCT_BEYOND_CIRCULAR_WRITING_NO_RAW_INK_PERIODICITY"
            if f57_beats_circ
            else "F57V_EXPLAINED_BY_CIRCULAR_WRITING_ARTIFACT"
        )
    )

    out = {
        "experiment": "Exp1142",
        "title": "f57v 4-Ring Physical Stroke-Skeleton Polar-Angle Autocorrelation & Circular-Writing Control",
        "circular_writing_6d_scores": sc6_clean,
        "circular_control_tests": tests,
        "polar_angle_autocorrelation": ring_autocorr,
        "summary": {
            "f57v_allrings_6d_nn": sc6_clean["f57v_All4Rings"]["mean_nn_cluster_dist"],
            "f57v_ring3_6d_nn": sc6_clean["f57v_Ring3_KeyAnnulus"]["mean_nn_cluster_dist"],
            "zodiac_samescale_circ_n": sc6_clean["Zodiac_SameScale_CircularCtrl"]["n_components"],
            "zodiac_samescale_circ_6d_nn": sc6_clean["Zodiac_SameScale_CircularCtrl"]["mean_nn_cluster_dist"],
            "zodiac_samescale_circ_holes_pct": sc6_clean["Zodiac_SameScale_CircularCtrl"]["pct_with_hole"],
            "f57v_allrings_holes_pct": sc6_clean["f57v_All4Rings"]["pct_with_hole"],
            "astro_f67r_circ_n": sc6_clean["Astro_f67r1_f67r2_CircularCtrl"]["n_components"],
            "astro_f67r_circ_6d_nn": sc6_clean["Astro_f67r1_f67r2_CircularCtrl"]["mean_nn_cluster_dist"],
            "f57v_all_vs_zodiac_circ_nn_z": tests["f57v_All4Rings_vs_Zodiac_SameScale_Circular_NN"]["perm_5000x_z"],
            "f57v_all_vs_zodiac_circ_nn_p": tests["f57v_All4Rings_vs_Zodiac_SameScale_Circular_NN"]["perm_5000x_p"],
            "f57v_ring3_vs_zodiac_circ_nn_z": tests["f57v_Ring3_vs_Zodiac_SameScale_Circular_NN"]["perm_5000x_z"],
            "f57v_ring3_vs_zodiac_circ_nn_p": tests["f57v_Ring3_vs_Zodiac_SameScale_Circular_NN"]["perm_5000x_p"],
            "zodiac_circ_vs_q20even_nn_z": tests["Zodiac_SameScale_Circular_vs_Q20Even_NN"]["perm_5000x_z"],
            "zodiac_circ_vs_q20even_nn_p": tests["Zodiac_SameScale_Circular_vs_Q20Even_NN"]["perm_5000x_p"],
            "f57v_ring3_q90_z": r3_ac.get("quadrant_90deg_52bin_z"),
            "f57v_ring3_q90_p": r3_ac.get("quadrant_90deg_52bin_p"),
            "f57v_ring3_best_lag_ge5": r3_ac.get("best_lag_ge5"),
            "f57v_ring3_best_lag_ge5_z": r3_ac.get("best_lag_ge5_z"),
            "verdict": verdict,
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out["summary"], indent=2))
    return out


if __name__ == "__main__":
    run_exp1142()
