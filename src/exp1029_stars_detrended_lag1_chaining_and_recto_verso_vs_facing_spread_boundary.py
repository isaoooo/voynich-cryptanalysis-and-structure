#!/usr/bin/env python3
"""
Exp1029 (Layer-4 Pivot — Detrended Lag-1 Chaining Control & Recto->Verso vs Facing Spread Boundary Audit):
Two decisive causal controls on Exp1025's Stars paragraph chaining & recto->verso continuity:

  Part A (Requested Detrending Control — Monotonic Page Gradient vs Local Paragraph Inheritance):
    Does Lag-1 adjacent-paragraph chaining on Left-18 & Right-18 SURVIVE after subtracting:
      1. Global linear + quadratic normalized page-position trend (pos_norm in [0, 1]), AND
      2. Strict PER-FOLIO OLS linear trend (y_i - (a_f + b_f * i)) on every single folio & dial?
    Evaluated via exact 5,000-shuffle within-folio permutation test (which naturally accounts for
    detrended-residual negative bias in the null!).

  Part B (Physical Boundary Hierarchy — Same-Leaf Recto->Verso Turn vs Open Facing Spread):
    Compare boundary similarity (last para of page A vs first para of page B) against all other
    paragraphs on page B (controlling 100% for page B's mode) across:
      1. Same-Leaf Turn: fXXr -> fXXv (same physical parchment leaf)
      2. Open Facing Spread: fXXv -> f(XX+1)r (across physical leaves while book lies open)
      3. Facing Spread stratified by Same-Mode vs Different-Mode!
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings


def cos_sim(u: np.ndarray, v: np.ndarray) -> float:
    nu, nv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    if nu < 1e-12 or nv < 1e-12:
        return 0.0
    return float(np.dot(u, v) / (nu * nv))


def perm_lag1(vecs_by_fol: dict[str, np.ndarray], n_perm: int = 5000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    fols = sorted(f for f, V in vecs_by_fol.items() if len(V) >= 4)
    sim_mats = {}
    for f in fols:
        V = vecs_by_fol[f]
        norms = np.linalg.norm(V, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        Vn = V / norms
        sim_mats[f] = Vn @ Vn.T

    def calc(orders):
        l1, na = [], []
        for f in fols:
            S = sim_mats[f]
            o = orders[f]
            m = len(o)
            l1.extend(S[o[i], o[i + 1]] for i in range(m - 1))
            na.extend(S[o[i], o[j]] for i in range(m) for j in range(i + 2, m))
        return float(np.mean(l1)), float(np.mean(na)), float(np.mean(l1)) - float(np.mean(na))

    obs_l1, obs_na, obs_exc = calc({f: np.arange(len(vecs_by_fol[f])) for f in fols})
    nulls = np.empty(n_perm, dtype=float)
    for t in range(n_perm):
        _, _, nulls[t] = calc({f: rng.permutation(len(vecs_by_fol[f])) for f in fols})
    null_mu = float(nulls.mean())
    null_sd = float(max(1e-12, nulls.std()))
    z = float((obs_exc - null_mu) / null_sd)
    p_ge = float((np.sum(nulls >= obs_exc) + 1) / (n_perm + 1))
    p_two = float((np.sum(np.abs(nulls - null_mu) >= abs(obs_exc - null_mu)) + 1) / (n_perm + 1))
    return {
        "n_folios_ge4": len(fols),
        "obs_lag1_cos": round(obs_l1, 4),
        "obs_nonadj_cos": round(obs_na, 4),
        "obs_excess": round(obs_exc, 4),
        "null_mean_excess": round(null_mu, 4),
        "net_excess_above_null": round(obs_exc - null_mu, 4),
        "perm_z": round(z, 2),
        "perm_p_greater": float(f"{p_ge:.4e}"),
        "perm_p_two": float(f"{p_two:.4e}"),
    }


def run_exp1029() -> dict:
    print("=== Exp1029 (Layer-4 Pivot): Detrended Lag-1 Chaining Control & Recto->Verso vs Facing Spread ===")
    r1007 = json.loads((ROOT / "results/exp1007_top50_core_and_affix_distributional_paradigm_substitution_classes.json").read_text(encoding="utf-8"))
    r988 = json.loads((ROOT / "results/exp988_stars_25leaves_unified_mode_discrete_clusters_vs_continuous_gradient.json").read_text(encoding="utf-8"))
    stars_m1 = set(r988["k2_clusters"]["cluster_1_folios"])
    stars_m2 = set(r988["k2_clusters"]["cluster_2_folios"])

    stem_to_cls = {m: c["class_id"] for c in r1007["stem_paradigm_classes"] for m in c["members"]}
    cls_list = ["C1", "C2", "C3", "C4", "C5", "C6"]
    c_idx = {c: i for i, c in enumerate(cls_list)}

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    pref_list = sorted(list(r1_set), key=lambda x: (x == "", x))
    suf_list = sorted(list(r3_set), key=lambda x: (x == "", x))
    p_idx = {p: i for i, p in enumerate(pref_list)}
    s_idx = {s: i for i, s in enumerate(suf_list)}

    paras = []
    cur = None
    for r in lines:
        if r.locus_class != "P" or r.section != "S":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.is_para_start_line or cur is None or cur["folio"] != r.folio:
            if cur is not None:
                paras.append(cur)
            cur = {"folio": r.folio, "toks": []}
        for w in ws:
            p, rem, s = strip_with_rings(w, r1_s, r3_s)
            st = rem if rem else w
            cur["toks"].append((p if p in p_idx else "", stem_to_cls.get(st, "RARE"), s if s in s_idx else ""))
    if cur is not None:
        paras.append(cur)

    valid = [pr for pr in paras if len(pr["toks"]) >= 8]
    by_fol = defaultdict(list)
    for pr in valid:
        vp, vc, vs = np.zeros(18), np.zeros(6), np.zeros(18)
        n = len(pr["toks"])
        for p, c, s in pr["toks"]:
            vp[p_idx[p]] += 1.0 / n
            if c in c_idx:
                vc[c_idx[c]] += 1.0 / n
            vs[s_idx[s]] += 1.0 / n
        by_fol[pr["folio"]].append({"vp": vp, "vc": vc, "vs": vs, "v42": np.concatenate([vp, vc, vs])})

    # Part A: Detrending Control (Demeaned vs Global-Linear-Detrended vs Per-Folio-OLS-Linear-Detrended)
    fols_ge4 = sorted(f for f, pl in by_fol.items() if len(pl) >= 4)
    detrend_res = {}

    for dname, key in [("Left_18", "vp"), ("Center_6", "vc"), ("Right_18", "vs"), ("Combined_42D", "v42")]:
        # 1. Within-folio demeaned
        dm_by_f = {}
        for f in fols_ge4:
            V = np.array([p[key] for p in by_fol[f]], dtype=float)
            dm_by_f[f] = V - V.mean(axis=0, keepdims=True)

        # 2. Global linear + quadratic pos_norm detrending on demeaned residuals
        all_pos, all_Y = [], []
        for f in fols_ge4:
            m = len(dm_by_f[f])
            pos = np.linspace(0.0, 1.0, m)
            all_pos.append(pos)
            all_Y.append(dm_by_f[f])
        pos_cat = np.concatenate(all_pos)
        Y_cat = np.vstack(all_Y)
        X_glob = np.column_stack([np.ones_like(pos_cat), pos_cat, pos_cat ** 2])
        beta_glob, _, _, _ = np.linalg.lstsq(X_glob, Y_cat, rcond=None)
        glob_det_by_f = {}
        for f in fols_ge4:
            m = len(dm_by_f[f])
            pos = np.linspace(0.0, 1.0, m)
            Xf = np.column_stack([np.ones(m), pos, pos ** 2])
            glob_det_by_f[f] = dm_by_f[f] - Xf @ beta_glob

        # 3. Strict Per-Folio OLS linear detrending (intercept + slope fitted independently per folio!)
        pf_ols_by_f = {}
        for f in fols_ge4:
            V = np.array([p[key] for p in by_fol[f]], dtype=float)
            m = len(V)
            x = np.linspace(0.0, 1.0, m)
            Xf = np.column_stack([np.ones(m), x])
            bf, _, _, _ = np.linalg.lstsq(Xf, V, rcond=None)
            pf_ols_by_f[f] = V - Xf @ bf

        r_dm = perm_lag1(dm_by_f, n_perm=5000, seed=42)
        r_gl = perm_lag1(glob_det_by_f, n_perm=5000, seed=42)
        r_pf = perm_lag1(pf_ols_by_f, n_perm=5000, seed=42)
        detrend_res[dname] = {
            "within_folio_demeaned": r_dm,
            "global_poly2_pos_detrended": r_gl,
            "per_folio_ols_linear_detrended": r_pf,
        }
        print(
            f"  [Detrend {dname:12s}] Demeaned z={r_dm['perm_z']:+.2f} (p={r_dm['perm_p_greater']:.2e}) | "
            f"GlobPoly2 z={r_gl['perm_z']:+.2f} (p={r_gl['perm_p_greater']:.2e}) | "
            f"PerFolioOLS z={r_pf['perm_z']:+.2f} (p={r_pf['perm_p_greater']:.2e})"
        )

    # Part B: Physical Boundary Hierarchy (Same-Leaf Recto->Verso vs Open Facing Spread fXXv->f(XX+1)r)
    def leaf_num(f: str) -> int:
        return int(re.search(r"(\d+)", f).group(1))

    q20_fols = sorted([f for f in by_fol if leaf_num(f) >= 103], key=lambda f: (leaf_num(f), 0 if f.endswith("r") else 1))
    rv_pairs = []
    spread_pairs = []
    spread_same_mode = []
    spread_diff_mode = []
    for i in range(len(q20_fols) - 1):
        fa, fb = q20_fols[i], q20_fols[i + 1]
        na, nb = leaf_num(fa), leaf_num(fb)
        if na == nb and fa.endswith("r") and fb.endswith("v"):
            rv_pairs.append((fa, fb))
        elif nb == na + 1 and fa.endswith("v") and fb.endswith("r"):
            spread_pairs.append((fa, fb))
            ma = 1 if fa in stars_m1 else (2 if fa in stars_m2 else 0)
            mb = 1 if fb in stars_m1 else (2 if fb in stars_m2 else 0)
            if ma and mb and ma == mb:
                spread_same_mode.append((fa, fb))
            elif ma and mb and ma != mb:
                spread_diff_mode.append((fa, fb))

    def eval_boundary(pairs: list[tuple[str, str]]) -> dict:
        out_b = {"n_pairs": len(pairs)}
        if len(pairs) < 2:
            return out_b
        for dname, key in [("Left_18", "vp"), ("Center_6", "vc"), ("Right_18", "vs"), ("Combined_42D", "v42")]:
            bds, others = [], []
            for fa, fb in pairs:
                pa = by_fol[fa][-1][key]
                pb0 = by_fol[fb][0][key]
                bds.append(cos_sim(pa, pb0))
                if len(by_fol[fb]) >= 2:
                    others.append(float(np.mean([cos_sim(pa, by_fol[fb][k][key]) for k in range(1, len(by_fol[fb]))])))
                else:
                    others.append(cos_sim(pa, pb0))
            diffs = np.array(bds) - np.array(others)
            _, pv = wilcoxon(diffs, alternative="two-sided") if len(diffs) >= 3 and np.any(diffs != 0) else (0.0, 1.0)
            out_b[dname] = {
                "boundary_cos": round(float(np.mean(bds)), 4),
                "pageB_other_cos": round(float(np.mean(others)), 4),
                "excess": round(float(np.mean(diffs)), 4),
                "wilcoxon_p_two": float(f"{pv:.4e}"),
            }
        return out_b

    b_rv = eval_boundary(rv_pairs)
    b_sp = eval_boundary(spread_pairs)
    b_sp_same = eval_boundary(spread_same_mode)
    b_sp_diff = eval_boundary(spread_diff_mode)
    print(f"  [Boundary Same-Leaf R->V n={b_rv['n_pairs']:2d}] 42D exc={b_rv['Combined_42D']['excess']:+.4f} (p={b_rv['Combined_42D']['wilcoxon_p_two']:.3e}) | L18={b_rv['Left_18']['excess']:+.4f} | R18={b_rv['Right_18']['excess']:+.4f}")
    print(f"  [Boundary Open Spread   n={b_sp['n_pairs']:2d}] 42D exc={b_sp['Combined_42D']['excess']:+.4f} (p={b_sp['Combined_42D']['wilcoxon_p_two']:.3e}) | L18={b_sp['Left_18']['excess']:+.4f} | R18={b_sp['Right_18']['excess']:+.4f}")

    out = {
        "experiment": "Exp1029",
        "title": "Stars Detrended Lag-1 Chaining Control & Recto->Verso vs Facing Spread Boundary Audit",
        "detrended_lag1_chaining": detrend_res,
        "physical_boundary_hierarchy": {
            "same_leaf_recto_to_verso": b_rv,
            "open_facing_spread_all": b_sp,
            "open_facing_spread_same_mode": b_sp_same,
            "open_facing_spread_diff_mode": b_sp_diff,
        },
    }
    out_path = ROOT / "results/exp1029_stars_detrended_lag1_chaining_and_recto_verso_vs_facing_spread_boundary.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    return out


if __name__ == "__main__":
    run_exp1029()
