#!/usr/bin/env python3
"""
Exp1055 (Layer-4 Pivot — Stars Within-Leaf Persistent-Affix Trajectory Waveform:
Pooled FFT Periodicity vs AR(1) & Cross-Leaf Shared-Subspace Alignment):
In Exp1053, routing discrete natural-language topic switches onto the Affix dial exploded
affix jumps (StepCV +5.97..+11.95 vs MS 408 -1.51), proving MS 408 Stars' 13/36 persistent
affixes require an intrinsically smooth, jump-free state variable.

Here we dissect the actual within-leaf trajectories across the 11 full Stars leaves:
  Part A (Pooled FFT Spectrum & Turning-Point Rate vs 500x Matched-Length Gaussian AR(1)):
    Pools normalized FFT power spectra across all 11 leaves (common frequency bins: low/drift,
    periodic mid-band, high-band, and max peak) + turning-point rate of PC1, directly testing
    whether Stars exhibits periodic cycles/monotone ramps or is indistinguishable from AR(1).
  Part B (Cross-Leaf Subspace Alignment — Shared 1-2D Continuous Parameter vs Independent Drift):
    Extracts each leaf's own within-leaf PC1, 2D [PC1, PC2] subspace, AND Lag-1 persistent
    cross-covariance axis across all 36 affixes (and Persistent-13), measuring:
      - Mean pairwise |cos(PC1_a, PC1_b)| across all 55 leaf pairs
      - 2D principal-angle subspace overlap ||U_a^T U_b||_F / sqrt(2)
      - Leave-One-Leaf-Out (LOLO) variance & Lag-1 covariance explained by other 10 leaves' PC1/PC2
    calibrated against 1,000x per-leaf affix-permutation null!
Zero historical plaintext words are claimed.
"""
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings


def lead_sym_cov1_vec(M: np.ndarray) -> np.ndarray:
    """Leading eigenvector of symmetrized Lag-1 cross-covariance (isolates persistent AR(1) direction)."""
    C = 0.5 * (M[:-1].T @ M[1:] + M[1:].T @ M[:-1]) / max(1, len(M) - 1)
    vals, vecs = np.linalg.eigh(C)
    return vecs[:, -1]


def lead_pca_basis(M: np.ndarray, k: int = 2) -> np.ndarray:
    _, _, Vt = np.linalg.svd(M, full_matrices=False)
    return Vt[:k].T  # [D x k]


def pooled_fft_stats(series_list: list[np.ndarray]) -> dict:
    """
    Compute pooled normalized FFT power spectrum on 10 uniform frequency bins in (0, 0.5]
    across all 11 leaves, plus peak power ratio, low-freq fraction (f <= 0.125), and
    mean turning-point rate (fraction of interior steps where diff changes sign).
    """
    grid = np.linspace(0.05, 0.50, 10)
    pooled_p = np.zeros_like(grid)
    turn_rates = []
    for x in series_list:
        x = x - x.mean()
        sd = x.std()
        if sd < 1e-12:
            continue
        xn = x / sd
        freqs = np.fft.rfftfreq(len(xn), d=1.0)[1:]
        pwr = np.abs(np.fft.rfft(xn)[1:]) ** 2
        pwr = pwr / max(1e-12, pwr.sum())
        interp = np.interp(grid, freqs, pwr)
        interp /= max(1e-12, interp.sum())
        pooled_p += interp
        dx = np.diff(xn)
        if len(dx) >= 2:
            turns = np.sum(dx[:-1] * dx[1:] < 0) / (len(dx) - 1)
            turn_rates.append(float(turns))
    pooled_p /= max(1e-12, pooled_p.sum())
    return {
        "max_peak_share": float(pooled_p.max()),
        "peak_freq_cpp": float(grid[int(np.argmax(pooled_p))]),
        "low_freq_share": float(pooled_p[:3].sum()),   # f <= 0.15 cycles/para
        "mid_freq_share": float(pooled_p[3:7].sum()),  # 0.20..0.35
        "high_freq_share": float(pooled_p[7:].sum()),  # 0.40..0.50
        "turning_point_rate": float(np.mean(turn_rates)) if turn_rates else 0.0,
        "spectrum_10bin": [round(float(v), 4) for v in pooled_p],
    }


def run_exp1055() -> dict:
    print("=== Exp1055 (Layer-4 Pivot): Stars Within-Leaf Affix Trajectory FFT & Cross-Leaf Subspace Alignment ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    pref_list = sorted(list(r1_set), key=lambda x: (x == "", x))
    suf_list = sorted(list(r3_set), key=lambda x: (x == "", x))
    p_idx = {p: i for i, p in enumerate(pref_list)}
    s_idx = {s: i for i, s in enumerate(suf_list)}
    feat_names = [f"P:{p if p else 'NULL'}" for p in pref_list] + [f"S:{s if s else 'NULL'}" for s in suf_list]

    fol_paras = defaultdict(list)
    cur = None
    for r in lines:
        if r.locus_class != "P" or r.section != "S":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.is_para_start_line or cur is None or cur["folio"] != r.folio:
            if cur is not None and len(cur["ws"]) >= 8:
                fol_paras[cur["folio"]].append(cur["ws"])
            cur = {"folio": r.folio, "ws": []}
        cur["ws"].extend(ws)
    if cur is not None and len(cur["ws"]) >= 8:
        fol_paras[cur["folio"]].append(cur["ws"])

    leaf_nums = sorted({int(re.search(r"(\d+)", f).group(1)) for f in fol_paras if int(re.search(r"(\d+)", f).group(1)) >= 103})
    leaves = []
    for ln in leaf_nums:
        fr, fv = f"f{ln}r", f"f{ln}v"
        if fr not in fol_paras or fv not in fol_paras:
            continue
        pl = fol_paras[fr] + fol_paras[fv]
        V = np.zeros((len(pl), 36))
        for i, ws in enumerate(pl):
            for w in ws:
                p, _, s = strip_with_rings(w, r1_s, r3_s)
                V[i, p_idx[p] if p in p_idx else p_idx[""]] += 0.5 / len(ws)
                V[i, 18 + (s_idx[s] if s in s_idx else s_idx[""])] += 0.5 / len(ws)
        leaves.append((ln, V, V - V.mean(axis=0, keepdims=True)))

    # Part A: Pooled FFT & Turning-Point Rate on global within-leaf AR(1) PC1 vs 500x AR(1) surrogates
    M_all = np.vstack([dm for _, _, dm in leaves])
    C1_all = sum(0.5 * (dm[:-1].T @ dm[1:] + dm[1:].T @ dm[:-1]) for _, _, dm in leaves)
    vals, vecs = np.linalg.eigh(C1_all)
    u_ar1_1 = vecs[:, -1]
    u_ar1_2 = vecs[:, -2]

    pc1_series = [dm @ u_ar1_1 for _, _, dm in leaves]
    pc2_series = [dm @ u_ar1_2 for _, _, dm in leaves]

    # Estimate empirical Lag-1 phi of PC1
    cov1 = sum(float(np.dot(s[:-1], s[1:])) for s in pc1_series)
    var0 = sum(float(np.dot(s, s)) for s in pc1_series)
    phi_pc1 = float(np.clip(cov1 / max(1e-12, var0), 0.05, 0.90))
    obs_fft1 = pooled_fft_stats(pc1_series)
    obs_fft2 = pooled_fft_stats(pc2_series)

    rng = np.random.default_rng(42)
    n_sur = 500
    sur_stats = defaultdict(list)
    for _ in range(n_sur):
        s_list = []
        for s in pc1_series:
            n = len(s)
            x = np.zeros(n)
            x[0] = rng.normal(0, 1.0 / math.sqrt(1 - phi_pc1 ** 2))
            for t in range(1, n):
                x[t] = phi_pc1 * x[t - 1] + rng.normal(0, 1.0)
            s_list.append(x - x.mean())
        st = pooled_fft_stats(s_list)
        for k in ("max_peak_share", "low_freq_share", "mid_freq_share", "high_freq_share", "turning_point_rate"):
            sur_stats[k].append(st[k])

    def zp(v, arr):
        arr = np.asarray(arr)
        mu, sd = float(arr.mean()), float(max(1e-12, arr.std()))
        z = (v - mu) / sd
        p_2s = (np.sum(np.abs(arr - mu) >= abs(v - mu)) + 1) / (len(arr) + 1)
        return {"obs": round(v, 4), "ar1_null": round(mu, 4), "z": round(z, 2), "p_2s": float(f"{p_2s:.4e}")}

    part_a = {
        "n_leaves": len(leaves),
        "pc1_empirical_phi": round(phi_pc1, 4),
        "pc1_top5_loadings": [
            {"feature": feat_names[i], "loading": round(float(u_ar1_1[i]), 3)}
            for i in np.argsort(-np.abs(u_ar1_1))[:8]
        ],
        "pc1_fft_vs_ar1": {
            k: zp(obs_fft1[k], sur_stats[k])
            for k in ("max_peak_share", "low_freq_share", "mid_freq_share", "high_freq_share", "turning_point_rate")
        },
        "pc1_peak_freq_cpp": obs_fft1["peak_freq_cpp"],
        "pc1_spectrum_10bin": obs_fft1["spectrum_10bin"],
        "pc2_turning_point_rate": round(obs_fft2["turning_point_rate"], 4),
    }
    print(f"  [Part A] PC1 empirical phi={phi_pc1:.3f} | Peak freq={obs_fft1['peak_freq_cpp']:.2f} cpp")
    for k, d in part_a["pc1_fft_vs_ar1"].items():
        print(f"    {k:20s}: obs={d['obs']:.4f} vs AR1={d['ar1_null']:.4f} (z={d['z']:+.2f}, p={d['p_2s']:.3e})")

    # Part B: Cross-Leaf Subspace Alignment (36 Affixes AND Top-13 Persistent Affixes)
    # Identify Top-13 persistent affixes from pooled Lag-1 ac1
    cov_f = sum(np.sum(dm[:-1] * dm[1:], axis=0) for _, _, dm in leaves)
    var_f = sum(np.sum(dm * dm, axis=0) for _, _, dm in leaves)
    ac1_f = cov_f / np.where(var_f > 1e-12, var_f, 1.0)
    top13_idx = np.argsort(-ac1_f)[:13]

    part_b = {}
    for space_name, cols in [("All_36_Affixes", np.arange(36)), ("Persistent_13_Affixes", top13_idx)]:
        dms = [dm[:, cols] for _, _, dm in leaves]
        D_s = len(cols)
        leaf_pc1 = [lead_pca_basis(M, 1)[:, 0] for M in dms]
        leaf_pc2 = [lead_pca_basis(M, 2) for M in dms]
        leaf_ar1 = [lead_sym_cov1_vec(M) for M in dms]

        def pairwise_metrics(vecs_1d, bases_2d):
            c1, c2 = [], []
            for i in range(len(vecs_1d)):
                for j in range(i + 1, len(vecs_1d)):
                    c1.append(abs(float(np.dot(vecs_1d[i], vecs_1d[j]))))
                    c2.append(float(np.linalg.norm(bases_2d[i].T @ bases_2d[j], "fro") / math.sqrt(2.0)))
            return float(np.mean(c1)), float(np.mean(c2))

        obs_pc1_cos, obs_2d_ov = pairwise_metrics(leaf_pc1, leaf_pc2)
        obs_ar1_cos, _ = pairwise_metrics(leaf_ar1, leaf_pc2)

        # LOLO variance explained & Lag-1 covariance explained by other 10 leaves' PC1 & PC1+PC2
        lolo_var1, lolo_var2, lolo_cov1 = [], [], []
        for idx in range(len(dms)):
            train = np.vstack([dms[j] for j in range(len(dms)) if j != idx])
            B2 = lead_pca_basis(train, 2)
            C1_tr = sum(0.5 * (dms[j][:-1].T @ dms[j][1:] + dms[j][1:].T @ dms[j][:-1]) for j in range(len(dms)) if j != idx)
            _, evs = np.linalg.eigh(C1_tr)
            u1_tr = evs[:, -1]
            M_te = dms[idx]
            tot_v = float(np.sum(M_te ** 2))
            v1 = float(np.sum((M_te @ B2[:, 0]) ** 2)) / max(1e-12, tot_v)
            v2 = float(np.sum((M_te @ B2) ** 2)) / max(1e-12, tot_v)
            proj_te = M_te @ u1_tr
            c1_te = float(np.dot(proj_te[:-1], proj_te[1:])) / max(1e-12, float(np.dot(proj_te, proj_te)))
            lolo_var1.append(v1)
            lolo_var2.append(v2)
            lolo_cov1.append(c1_te)

        # 1,000x per-leaf affix-permutation null (destroys cross-leaf shared axis while keeping each leaf's spectrum!)
        null_pc1, null_2d, null_ar1 = [], [], []
        for _ in range(1000):
            perms = [rng.permutation(D_s) for _ in range(len(dms))]
            p_v1 = [leaf_pc1[i][perms[i]] for i in range(len(dms))]
            p_b2 = [leaf_pc2[i][perms[i], :] for i in range(len(dms))]
            p_a1 = [leaf_ar1[i][perms[i]] for i in range(len(dms))]
            m1, m2 = pairwise_metrics(p_v1, p_b2)
            ma, _ = pairwise_metrics(p_a1, p_b2)
            null_pc1.append(m1)
            null_2d.append(m2)
            null_ar1.append(ma)

        def zp_ge(v, arr):
            arr = np.asarray(arr)
            mu, sd = float(arr.mean()), float(max(1e-12, arr.std()))
            z = (v - mu) / sd
            p = (np.sum(arr >= v) + 1) / (len(arr) + 1)
            return {"obs": round(v, 4), "null": round(mu, 4), "z": round(z, 2), "p_ge": float(f"{p:.4e}")}

        part_b[space_name] = {
            "dim": D_s,
            "pairwise_pc1_abs_cos": zp_ge(obs_pc1_cos, null_pc1),
            "pairwise_2d_subspace_overlap": zp_ge(obs_2d_ov, null_2d),
            "pairwise_lag1_ar1_axis_abs_cos": zp_ge(obs_ar1_cos, null_ar1),
            "lolo_pc1_var_explained": round(float(np.mean(lolo_var1)), 4),
            "lolo_pc12_var_explained": round(float(np.mean(lolo_var2)), 4),
            "lolo_ar1_axis_heldout_phi": round(float(np.mean(lolo_cov1)), 4),
        }
        rb = part_b[space_name]
        print(
            f"  [Part B {space_name:21s}] Pairwise PC1 |cos|={rb['pairwise_pc1_abs_cos']['obs']:.3f} vs null {rb['pairwise_pc1_abs_cos']['null']:.3f} "
            f"(z={rb['pairwise_pc1_abs_cos']['z']:+.2f}, p={rb['pairwise_pc1_abs_cos']['p_ge']:.2e}) | "
            f"2D ov={rb['pairwise_2d_subspace_overlap']['obs']:.3f} (z={rb['pairwise_2d_subspace_overlap']['z']:+.2f}) | "
            f"AR1-axis |cos|={rb['pairwise_lag1_ar1_axis_abs_cos']['obs']:.3f} (z={rb['pairwise_lag1_ar1_axis_abs_cos']['z']:+.2f}, p={rb['pairwise_lag1_ar1_axis_abs_cos']['p_ge']:.2e}) | "
            f"LOLO Var1/12={rb['lolo_pc1_var_explained']:.3f}/{rb['lolo_pc12_var_explained']:.3f}, HeldOut phi={rb['lolo_ar1_axis_heldout_phi']:+.3f}"
        )

    out = {
        "experiment": "Exp1055",
        "title": "Stars Within-Leaf Affix Trajectory Pooled FFT Periodicity & Cross-Leaf Shared-Subspace Alignment",
        "part_a_pooled_fft_and_turns": part_a,
        "part_b_cross_leaf_subspace_alignment": part_b,
    }
    out_path = ROOT / "results/exp1055_stars_within_leaf_affix_trajectory_fft_and_subspace_alignment.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    return out


if __name__ == "__main__":
    run_exp1055()
