#!/usr/bin/env python3
"""
Exp1031 (Layer-4 Pivot — Stars 12 Full Leaves Recto->Verso Trajectory Anatomy:
Smooth Linear Drift vs Piecewise-Constant Step/Changepoint Blocks):
In Exp1029, Stars paragraphs showed strong Lag-1 chaining surviving Global Poly2 detrending
(z=+3.14..+4.11) yet vanishing under Per-Folio OLS linear detrending, plus continuity across
Same-Leaf Recto->Verso turns (p=0.014) and complete reset on Open Facing Spreads (p=0.70).

Critical Question Requested:
  Along each full Stars physical leaf (Recto + Verso concatenated, ~18-32 paragraphs per leaf),
  is the leaf trajectory:
    (H1) A SMOOTH LINEAR DRIFT from start to end of the leaf, OR
    (H2) A PIECEWISE-CONSTANT STEP / CHANGEPOINT BLOCK STRUCTURE (2 or 3 contiguous sub-blocks
         switching sharply inside the leaf)?
  We test this directly on all full Quire-20 Stars leaves (both Recto+Verso combined AND single-side
  pages) on Left-18, Top-50 Stems, Right-18, and Combined 86D using:
    1. Strictly Out-of-Sample Leave-One-Paragraph-Out (LOPO) CV MSE & R^2 comparing:
       - M0: Constant Leaf Mean
       - M1: Smooth Linear Drift (OLS line)
       - M2: 1-Changepoint 2-Block Step (optimal split t* fitted strictly on training n-1 paras)
       - M3: 2-Changepoint 3-Block Step (fitted strictly on training n-1 paras)
       plus paired Wilcoxon on per-leaf LOPO MSE (M2 vs M1, M3 vs M1)!
    2. Cross-Leaf Slope Alignment (do the 12 leaves drift in a shared direction or leaf-specific
       directions? Evaluated via mean |cos| and top-PC variance vs 2,000 sign-flip permutations).
    3. Optimal Changepoint Location Audit (does the step land at the Recto->Verso boundary, or
       interior to Recto/Verso?).
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings


def fit_best_1cp(X_tr: np.ndarray, t_tr: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Fit optimal 1-changepoint 2-block step on training indices t_tr (min 2 obs per side)."""
    best_sse = float("inf")
    best_split = 0.5
    best_m1 = X_tr.mean(axis=0)
    best_m2 = best_m1
    order = np.argsort(t_tr)
    Xs = X_tr[order]
    ts = t_tr[order]
    n = len(ts)
    # Prefix sums for O(n) evaluation
    csum = np.vstack([np.zeros((1, Xs.shape[1])), np.cumsum(Xs, axis=0)])
    csq = np.sum(Xs * Xs)
    for k in range(2, n - 1):
        s1 = csum[k]
        s2 = csum[n] - s1
        sse = csq - float(np.dot(s1, s1)) / k - float(np.dot(s2, s2)) / (n - k)
        if sse < best_sse:
            best_sse = sse
            best_split = 0.5 * (ts[k - 1] + ts[k])
            best_m1 = s1 / k
            best_m2 = s2 / (n - k)
    return best_split, best_m1, best_m2


def fit_best_2cp(X_tr: np.ndarray, t_tr: np.ndarray) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Fit optimal 2-changepoint 3-block step on training indices (min 2 obs per block)."""
    order = np.argsort(t_tr)
    Xs = X_tr[order]
    ts = t_tr[order]
    n = len(ts)
    if n < 6:
        sp, m1, m2 = fit_best_1cp(X_tr, t_tr)
        return sp, 1.01, m1, m2, m2
    csum = np.vstack([np.zeros((1, Xs.shape[1])), np.cumsum(Xs, axis=0)])
    csq = np.sum(Xs * Xs)
    best_sse = float("inf")
    best_res = (0.33, 0.67, Xs.mean(axis=0), Xs.mean(axis=0), Xs.mean(axis=0))
    for k1 in range(2, n - 3):
        s1 = csum[k1]
        p1 = float(np.dot(s1, s1)) / k1
        for k2 in range(k1 + 2, n - 1):
            s2 = csum[k2] - s1
            s3 = csum[n] - csum[k2]
            sse = csq - p1 - float(np.dot(s2, s2)) / (k2 - k1) - float(np.dot(s3, s3)) / (n - k2)
            if sse < best_sse:
                best_sse = sse
                best_res = (
                    0.5 * (ts[k1 - 1] + ts[k1]),
                    0.5 * (ts[k2 - 1] + ts[k2]),
                    s1 / k1,
                    s2 / (k2 - k1),
                    s3 / (n - k2),
                )
    return best_res


def lopo_compare_leaf(V: np.ndarray) -> dict:
    """Strictly Out-of-Sample LOPO MSE for M0 (Const), M1 (Linear), M2 (1-CP 2-Block), M3 (2-CP 3-Block)."""
    n = len(V)
    t = np.linspace(0.0, 1.0, n)
    err = {"M0_Const": 0.0, "M1_Linear": 0.0, "M2_Step2Block": 0.0, "M3_Step3Block": 0.0}
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        X_tr, t_tr = V[mask], t[mask]
        y_te, t_te = V[i], t[i]

        # M0
        p0 = X_tr.mean(axis=0)
        err["M0_Const"] += float(np.sum((y_te - p0) ** 2))

        # M1 Linear
        A = np.column_stack([np.ones_like(t_tr), t_tr])
        beta, _, _, _ = np.linalg.lstsq(A, X_tr, rcond=None)
        p1 = beta[0] + beta[1] * t_te
        err["M1_Linear"] += float(np.sum((y_te - p1) ** 2))

        # M2 1-CP 2-Block
        sp, m1, m2 = fit_best_1cp(X_tr, t_tr)
        p2 = m1 if t_te <= sp else m2
        err["M2_Step2Block"] += float(np.sum((y_te - p2) ** 2))

        # M3 2-CP 3-Block
        sp1, sp2, b1, b2, b3 = fit_best_2cp(X_tr, t_tr)
        p3 = b1 if t_te <= sp1 else (b2 if t_te <= sp2 else b3)
        err["M3_Step3Block"] += float(np.sum((y_te - p3) ** 2))

    return {k: v / n for k, v in err.items()}


def run_exp1031() -> dict:
    print("=== Exp1031 (Layer-4 Pivot): Stars 12-Leaf Trajectory — Smooth Linear Drift vs Step Changepoints ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    pref_list = sorted(list(r1_set), key=lambda x: (x == "", x))
    suf_list = sorted(list(r3_set), key=lambda x: (x == "", x))
    p_idx = {p: i for i, p in enumerate(pref_list)}
    s_idx = {s: i for i, s in enumerate(suf_list)}

    stem_cnt = Counter()
    for w in all_p_ws:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        stem_cnt[rem if rem else w] += 1
    top50 = [st for st, _ in stem_cnt.most_common(50)]
    t50_idx = {st: i for i, st in enumerate(top50)}

    paras = []
    cur = None
    for r in lines:
        if r.locus_class != "P" or r.section != "S":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.is_para_start_line or cur is None or cur["folio"] != r.folio:
            if cur is not None and len(cur["toks"]) >= 8:
                paras.append(cur)
            cur = {"folio": r.folio, "toks": []}
        for w in ws:
            p, rem, s = strip_with_rings(w, r1_s, r3_s)
            st = rem if rem else w
            cur["toks"].append((p if p in p_idx else "", st, s if s in s_idx else ""))
    if cur is not None and len(cur["toks"]) >= 8:
        paras.append(cur)

    by_fol = defaultdict(list)
    for pr in paras:
        vp, v50, vs = np.zeros(18), np.zeros(50), np.zeros(18)
        n = len(pr["toks"])
        for p, st, s in pr["toks"]:
            vp[p_idx[p]] += 1.0 / n
            if st in t50_idx:
                v50[t50_idx[st]] += 1.0 / n
            vs[s_idx[s]] += 1.0 / n
        by_fol[pr["folio"]].append({"vp": vp, "v50": v50, "vs": vs, "v86": np.concatenate([vp, v50, vs])})

    # Build full Quire-20 Recto+Verso physical leaves
    leaf_nums = sorted({int(re.search(r"(\d+)", f).group(1)) for f in by_fol if int(re.search(r"(\d+)", f).group(1)) >= 103})
    full_leaves = {}
    for ln in leaf_nums:
        fr, fv = f"f{ln}r", f"f{ln}v"
        if fr in by_fol and fv in by_fol:
            full_leaves[f"f{ln}"] = {
                "n_r": len(by_fol[fr]),
                "n_v": len(by_fol[fv]),
                "paras": by_fol[fr] + by_fol[fv],
            }

    print(f"  Found {len(full_leaves)} full Quire-20 Recto+Verso leaves: {sorted(full_leaves.keys())}")

    # 1. LOPO CV Comparison: Smooth Linear (M1) vs 2-Block Step (M2) vs 3-Block Step (M3) vs Const (M0)
    lopo_summary = {}
    for dname, key in [("Left_18", "vp"), ("Top50_Stems", "v50"), ("Right_18", "vs"), ("Combined_86D", "v86")]:
        per_leaf = []
        m0s, m1s, m2s, m3s = [], [], [], []
        cp_rel_locs = []
        rv_rel_locs = []
        for lf in sorted(full_leaves.keys()):
            V = np.array([p[key] for p in full_leaves[lf]["paras"]], dtype=float)
            res = lopo_compare_leaf(V)
            m0s.append(res["M0_Const"])
            m1s.append(res["M1_Linear"])
            m2s.append(res["M2_Step2Block"])
            m3s.append(res["M3_Step3Block"])
            # Optimal 1-CP split location on full leaf vs Recto/Verso split
            t = np.linspace(0.0, 1.0, len(V))
            sp, _, _ = fit_best_1cp(V, t)
            rv_t = (full_leaves[lf]["n_r"] - 0.5) / (len(V) - 1)
            cp_rel_locs.append(sp)
            rv_rel_locs.append(rv_t)
            winner = min(res, key=res.get)
            per_leaf.append({
                "leaf": lf,
                "n_paras": len(V),
                "M0": round(res["M0_Const"], 5),
                "M1_Linear": round(res["M1_Linear"], 5),
                "M2_Step2": round(res["M2_Step2Block"], 5),
                "M3_Step3": round(res["M3_Step3Block"], 5),
                "best_model": winner,
                "cp1_pos": round(float(sp), 3),
                "rv_boundary_pos": round(float(rv_t), 3),
            })
        m0a, m1a, m2a, m3a = map(np.array, (m0s, m1s, m2s, m3s))
        _, p_m1_vs_m0 = wilcoxon(m0a - m1a, alternative="greater")
        _, p_m2_vs_m0 = wilcoxon(m0a - m2a, alternative="greater")
        _, p_m2_vs_m1 = wilcoxon(m1a - m2a, alternative="two-sided")
        _, p_m3_vs_m1 = wilcoxon(m1a - m3a, alternative="two-sided")
        win_cnts = Counter(r["best_model"] for r in per_leaf)
        r2_m1 = float(1.0 - m1a.sum() / m0a.sum())
        r2_m2 = float(1.0 - m2a.sum() / m0a.sum())
        r2_m3 = float(1.0 - m3a.sum() / m0a.sum())
        mean_cp_dist_rv = float(np.mean(np.abs(np.array(cp_rel_locs) - np.array(rv_rel_locs))))
        lopo_summary[dname] = {
            "n_leaves": len(per_leaf),
            "lopo_r2_M1_Linear_pct": round(100.0 * r2_m1, 2),
            "lopo_r2_M2_Step2Block_pct": round(100.0 * r2_m2, 2),
            "lopo_r2_M3_Step3Block_pct": round(100.0 * r2_m3, 2),
            "p_M1_beats_M0": float(f"{p_m1_vs_m0:.4e}"),
            "p_M2_beats_M0": float(f"{p_m2_vs_m0:.4e}"),
            "p_M2_vs_M1_two_sided": float(f"{p_m2_vs_m1:.4e}"),
            "p_M3_vs_M1_two_sided": float(f"{p_m3_vs_m1:.4e}"),
            "leaf_winner_counts": dict(win_cnts),
            "mean_abs_cp1_to_rv_boundary": round(mean_cp_dist_rv, 3),
            "per_leaf": per_leaf,
        }
        print(
            f"  [LOPO {dname:12s}] R2: M1_Lin={100*r2_m1:+.2f}% (p={p_m1_vs_m0:.2e}) | "
            f"M2_Step2={100*r2_m2:+.2f}% (p={p_m2_vs_m0:.2e}) | "
            f"M3_Step3={100*r2_m3:+.2f}% | M2 vs M1 p={p_m2_vs_m1:.3f} | Wins={dict(win_cnts)}"
        )

    # 2. Cross-Leaf Slope Alignment (do the 12 leaves drift along a shared axis or leaf-specific directions?)
    rng = np.random.default_rng(42)
    slope_align = {}
    for dname, key in [("Left_18", "vp"), ("Right_18", "vs"), ("Combined_86D", "v86")]:
        slopes = []
        for lf in sorted(full_leaves.keys()):
            V = np.array([p[key] for p in full_leaves[lf]["paras"]], dtype=float)
            t = np.linspace(0.0, 1.0, len(V))
            A = np.column_stack([np.ones_like(t), t])
            beta, _, _, _ = np.linalg.lstsq(A, V, rcond=None)
            slopes.append(beta[1])
        S = np.array(slopes)  # (11, D)
        norms = np.linalg.norm(S, axis=1, keepdims=True)
        Sn = S / np.where(norms > 1e-12, norms, 1.0)
        C = Sn @ Sn.T
        iu = np.triu_indices(len(S), k=1)
        mean_signed_cos = float(np.mean(C[iu]))
        mean_abs_cos = float(np.mean(np.abs(C[iu])))
        # Random sign-flip test for directional consensus (signed cos)
        null_signed = []
        for _ in range(2000):
            flips = rng.choice([-1.0, 1.0], size=(len(S), 1))
            Cf = (Sn * flips) @ (Sn * flips).T
            null_signed.append(float(np.mean(Cf[iu])))
        null_s = np.array(null_signed)
        z_dir = float((mean_signed_cos - null_s.mean()) / max(1e-12, null_s.std()))
        p_dir = float((np.sum(null_s >= mean_signed_cos) + 1) / 2001)
        # SVD top-1 variance share of unit slopes
        _, sv, _ = np.linalg.svd(Sn, full_matrices=False)
        pc1_share = float((sv[0] ** 2) / np.sum(sv ** 2))
        slope_align[dname] = {
            "n_leaves": len(S),
            "mean_signed_cos": round(mean_signed_cos, 4),
            "mean_abs_cos": round(mean_abs_cos, 4),
            "directional_consensus_z": round(z_dir, 2),
            "directional_consensus_p": float(f"{p_dir:.4e}"),
            "slope_pc1_var_pct": round(100.0 * pc1_share, 2),
        }
        print(f"  [Slope Align {dname:12s}] signed_cos={mean_signed_cos:+.4f} (z={z_dir:+.2f}, p={p_dir:.3e}) | |cos|={mean_abs_cos:.4f} | PC1={100*pc1_share:.1f}%")

    out = {
        "experiment": "Exp1031",
        "title": "Stars Full-Leaf Recto->Verso Trajectory Anatomy: Smooth Linear Drift vs Piecewise Step Changepoints",
        "n_full_leaves": len(full_leaves),
        "lopo_smooth_vs_step_comparison": lopo_summary,
        "cross_leaf_slope_alignment": slope_align,
    }
    out_path = ROOT / "results/exp1031_stars_12leaf_trajectory_smooth_drift_vs_step_changepoints.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    return out


if __name__ == "__main__":
    run_exp1031()
