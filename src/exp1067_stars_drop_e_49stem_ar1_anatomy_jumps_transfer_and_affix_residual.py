#!/usr/bin/env python3
"""
Exp1067 (Layer-4 Pivot — Anatomy of the 3rd Independent Channel: Pure Drop-'e' 49-Stem AR(1)):
In Exp1065, pure stem-space within-leaf AR(1) (zero affixes) survived strongly even after
dropping the dominant carrier stem 'e' (Drop_e_49: Lag1Cos exc=+0.0688 z=+4.45 p=5.00e-4;
LOLO PC1 phi=+0.1146).

Here we dissect Drop_e_49 across 4 rigorous fronts:
  Part A (Driving Stems & Individual Stem Hurwicz AR(1)):
    Extracts the pooled lag-1 autocovariance PC1 (`u_stem49`) and LOLO held-out scores on Stars
    (11 full leaves, 277 paras), listing top opposing stems and per-stem Hurwicz-calibrated phi
    across all 49 stems (BH-FDR m=49).
  Part B (Strict Independence from Right-18 & Left-18 AR(1) Trajectories):
    Tests within-leaf correlation between Drop_e_49 LOLO PC1 and Right-18 (ZodiacSummer /
    StarsMode) & Left-18 (IndepAR1), AND linearly residualizes BOTH 1D Drop_e_49 LOLO PC1 and
    the full 49D Drop_e_49 matrix against Right-18 & Left-18 within each leaf before re-running
    2,000x Hurwicz order-permutation AR(1) calibration!
  Part C (Discrete Jumps vs Continuous Gaussian Walk & Time-Reversal Asymmetry):
    Tests Drop_e_49 LOLO PC1 steps and 49D step norms against 2,000x matched Gaussian AR(1)
    surrogates (Excess Kurtosis, StepCV, Top10% Energy, Skewness, Time-Reversal Asymmetry).
  Part D (Cross-Section Transfer of Frozen `u_stem49`):
    Projects Balneo, Herbal-B, Herbal-A, and Pharma paragraphs onto frozen Stars `u_stem49`
    with 2,000x Hurwicz calibration (`FolExc` and `SecExc`).
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import kurtosis, pearsonr, skew

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings
from exp1063_balneo_zodiac_vs_stars_mode_suffix_decomposition_and_hurwicz_audit import eval_axis_hurwicz
from exp1065_stars_rare_anchors_crossword_coupling_and_pure_stem49_ar1_audit import eval_pure_stem_ar1


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    q = np.zeros(m)
    prev = 1.0
    for rk_rev, idx in enumerate(order[::-1]):
        rk = m - rk_rev
        val = min(prev, pvals[idx] * m / rk)
        q[idx] = val
        prev = val
    return [float(f"{x:.4e}") for x in q]


def ar1_1d_hurwicz(series_list: list[np.ndarray], n_perm: int = 2000, seed: int = 1067) -> dict:
    rng = np.random.default_rng(seed)
    dms = [s - s.mean() for s in series_list]

    def calc_phi(arrs):
        cov = sum(float(np.dot(a[:-1], a[1:])) for a in arrs)
        var = sum(float(np.dot(a, a)) for a in arrs)
        return cov / max(1e-12, var)

    obs = calc_phi(dms)
    nulls = np.array([calc_phi([a[rng.permutation(len(a))] for a in dms]) for _ in range(n_perm)])
    mu, sd = float(nulls.mean()), float(nulls.std())
    return {
        "phi_obs": round(obs, 4),
        "hurwicz_null": round(mu, 4),
        "excess_phi": round(obs - mu, 4),
        "z": round((obs - mu) / max(1e-12, sd), 2),
        "perm_p": float(f"{(np.sum(nulls >= obs) + 1) / (n_perm + 1):.4e}"),
    }


def residualize_within_leaf(Y: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Linearly residualize Y (n x d or n,) on X (n x p) + intercept within a single leaf."""
    n = Y.shape[0]
    A = np.column_stack([np.ones(n), X])
    beta, _, _, _ = np.linalg.lstsq(A, Y, rcond=None)
    return Y - A @ beta


def run_exp1067() -> dict:
    print("=== Exp1067 (Layer-4 Pivot): Pure Drop-'e' 49-Stem AR(1) — Drivers, Affix-Residual Control, Jumps & Transfer ===")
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
    stems49 = [st for st in top50 if st != "e"]
    s49_idx = {st: i for i, st in enumerate(stems49)}

    def vec_l18(ws: list[str]) -> np.ndarray:
        v = np.zeros(18)
        n = max(1, len(ws))
        for w in ws:
            p, _, _ = strip_with_rings(w, r1_s, r3_s)
            v[p_idx[p] if p in p_idx else p_idx[""]] += 1.0 / n
        return v

    def vec_r18(ws: list[str]) -> np.ndarray:
        v = np.zeros(18)
        n = max(1, len(ws))
        for w in ws:
            _, _, s = strip_with_rings(w, r1_s, r3_s)
            v[s_idx[s] if s in s_idx else s_idx[""]] += 1.0 / n
        return v

    def vec_s49(ws: list[str]) -> np.ndarray:
        v = np.zeros(49)
        n = max(1, len(ws))
        for w in ws:
            _, rem, _ = strip_with_rings(w, r1_s, r3_s)
            st = rem if rem else w
            if st in s49_idx:
                v[s49_idx[st]] += 1.0 / n
        return v

    # Freeze Right-18 ZodiacSummer axis
    zodiac_months = [
        ("Pisces", ["f70v2"], -4.0), ("Aries", ["f70v1", "f71r"], +8.0), ("Taurus", ["f71v"], +18.0),
        ("Gemini", ["f72r1"], +23.0), ("Cancer", ["f72r2"], +21.5), ("Leo", ["f72r3"], +14.0),
        ("Virgo", ["f72v3"], +3.0), ("Libra", ["f72v2"], -8.5), ("Scorpio", ["f72v1"], -18.5),
        ("Sagittarius", ["f73r"], -23.0), ("Capricorn", ["f73v"], -21.0),
    ]
    z_vecs, z_decls = [], []
    for _, fols, decl in zodiac_months:
        ws_m = [t.word for r in lines if r.folio in fols and r.locus_class == "L" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if ws_m:
            z_vecs.append(vec_r18(ws_m))
            z_decls.append(decl)
    Z_mat = np.array(z_vecs)
    z_decl = np.array(z_decls)
    u_zod = np.array([pearsonr(Z_mat[:, d], z_decl)[0] if Z_mat[:, d].std() > 1e-12 else 0.0 for d in range(18)])
    u_zod /= max(1e-12, float(np.linalg.norm(u_zod)))

    # Parse paragraphs across sections
    sec_fol_paras = defaultdict(lambda: defaultdict(list))
    stars_fol_ws = defaultdict(list)
    cur = None
    for r in lines:
        if r.locus_class != "P":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.section == "S":
            stars_fol_ws[r.folio].extend(ws)
            sec = "Stars"
        elif r.section == "B":
            sec = "Balneo"
        elif r.section == "H" and r.language == "B":
            sec = "Herbal_B"
        elif r.section == "H" and r.language == "A":
            sec = "Herbal_A"
        elif r.section == "P":
            sec = "Pharma"
        else:
            continue
        if r.is_para_start_line or cur is None or cur["folio"] != r.folio:
            if cur is not None and len(cur["ws"]) >= 8:
                sec_fol_paras[cur["sec"]][cur["folio"]].append(cur["ws"])
            cur = {"folio": r.folio, "sec": sec, "ws": []}
        cur["ws"].extend(ws)
    if cur is not None and len(cur["ws"]) >= 8:
        sec_fol_paras[cur["sec"]][cur["folio"]].append(cur["ws"])

    # Stars Mode axis on Right-18
    s_fols = sorted(stars_fol_ws.keys())
    S_r18 = np.array([vec_r18(stars_fol_ws[f]) for f in s_fols])
    _, _, Vt_s = np.linalg.svd(S_r18 - S_r18.mean(0), full_matrices=False)
    u_stars_mode = Vt_s[0]
    if float(np.dot(u_stars_mode, u_zod)) < 0:
        u_stars_mode = -u_stars_mode

    # Stars 11 full leaves
    stars_leaves = defaultdict(list)
    for f in sorted(sec_fol_paras["Stars"].keys()):
        m = re.match(r"^f(\d+)[rv]", f)
        if m and int(m.group(1)) >= 103:
            stars_leaves[int(m.group(1))].extend(sec_fol_paras["Stars"][f])
    leaf_ids = [lf for lf in sorted(stars_leaves.keys()) if len(stars_leaves[lf]) >= 12]

    blocks_s49 = [np.array([vec_s49(p) for p in stars_leaves[lf]]) for lf in leaf_ids]
    blocks_r18 = [np.array([vec_r18(p) for p in stars_leaves[lf]]) for lf in leaf_ids]
    blocks_l18 = [np.array([vec_l18(p) for p in stars_leaves[lf]]) for lf in leaf_ids]

    dms_s49 = [M - M.mean(0, keepdims=True) for M in blocks_s49]
    dms_l18 = [M - M.mean(0, keepdims=True) for M in blocks_l18]

    # Stars Left-18 AR(1) PC1 (pooled & LOLO)
    C1_l18 = sum(0.5 * (M[:-1].T @ M[1:] + M[1:].T @ M[:-1]) for M in dms_l18)
    _, ev_l = np.linalg.eigh(C1_l18)
    u_l18 = ev_l[:, -1]
    if u_l18[p_idx[""]] < 0:
        u_l18 = -u_l18

    # Part A: Pooled u_stem49, LOLO projections & per-stem Hurwicz AR(1)
    C1_s49 = sum(0.5 * (M[:-1].T @ M[1:] + M[1:].T @ M[:-1]) for M in dms_s49)
    evals_s49, evecs_s49 = np.linalg.eigh(C1_s49)
    u_stem49 = evecs_s49[:, -1]
    if u_stem49[np.argmax(np.abs(u_stem49))] < 0:
        u_stem49 = -u_stem49

    lolo_scores = []
    for idx in range(len(dms_s49)):
        C1_tr = sum(0.5 * (dms_s49[j][:-1].T @ dms_s49[j][1:] + dms_s49[j][1:].T @ dms_s49[j][:-1]) for j in range(len(dms_s49)) if j != idx)
        _, ev_tr = np.linalg.eigh(C1_tr)
        u_tr = ev_tr[:, -1]
        if float(np.dot(u_tr, u_stem49)) < 0:
            u_tr = -u_tr
        lolo_scores.append(dms_s49[idx] @ u_tr)

    lolo_ar1 = ar1_1d_hurwicz(lolo_scores, n_perm=2000, seed=10671)

    # Per-stem Hurwicz AR(1) across all 49 stems
    per_stem = []
    raw_ps = []
    for d, st in enumerate(stems49):
        res_d = ar1_1d_hurwicz([M[:, d] for M in dms_s49], n_perm=2000, seed=1067 + d)
        per_stem.append({
            "stem": st,
            "loading": round(float(u_stem49[d]), 4),
            "phi_obs": res_d["phi_obs"],
            "excess_phi": res_d["excess_phi"],
            "z": res_d["z"],
            "perm_p": res_d["perm_p"],
        })
        raw_ps.append(res_d["perm_p"])
    qs = bh_fdr(raw_ps)
    for row, q in zip(per_stem, qs):
        row["bh_q"] = q
    n_bh_stems = sum(q < 0.05 for q in qs)
    per_stem_by_z = sorted(per_stem, key=lambda x: -x["z"])
    top_pos_load = sorted(per_stem, key=lambda x: -x["loading"])[:8]
    top_neg_load = sorted(per_stem, key=lambda x: x["loading"])[:8]

    print(f"  [Part A] Drop_e_49 LOLO PC1 Hurwicz: phi={lolo_ar1['phi_obs']:+.4f} exc={lolo_ar1['excess_phi']:+.4f} z={lolo_ar1['z']:+.2f} p={lolo_ar1['perm_p']:.4e} | BH-FDR stems={n_bh_stems}/49")
    print("    Top +load:", [(x["stem"], x["loading"]) for x in top_pos_load[:5]])
    print("    Top -load:", [(x["stem"], x["loading"]) for x in top_neg_load[:5]])
    print("    Top z stems:", [(x["stem"], x["z"], x["bh_q"]) for x in per_stem_by_z[:6]])

    # Part B: Strict Independence from Right-18 & Left-18 AR(1) Trajectories + Residualized AR(1)
    s_lolo_all = np.concatenate(lolo_scores)
    r18_zod_leaves = [(M - M.mean(0)) @ u_zod for M in blocks_r18]
    r18_mod_leaves = [(M - M.mean(0)) @ u_stars_mode for M in blocks_r18]
    l18_ar1_leaves = [(M - M.mean(0)) @ u_l18 for M in blocks_l18]

    r_zod, p_zod = pearsonr(s_lolo_all, np.concatenate(r18_zod_leaves))
    r_mod, p_mod = pearsonr(s_lolo_all, np.concatenate(r18_mod_leaves))
    r_l18, p_l18 = pearsonr(s_lolo_all, np.concatenate(l18_ar1_leaves))

    # Multivariate R^2 of s_lolo on [r18_zod, r18_mod, l18_ar1]
    X_aff_all = np.column_stack([np.concatenate(r18_zod_leaves), np.concatenate(r18_mod_leaves), np.concatenate(l18_ar1_leaves)])
    beta_m, _, _, _ = np.linalg.lstsq(np.column_stack([np.ones(len(s_lolo_all)), X_aff_all]), s_lolo_all, rcond=None)
    yhat = np.column_stack([np.ones(len(s_lolo_all)), X_aff_all]) @ beta_m
    r2_aff = float(1.0 - np.sum((s_lolo_all - yhat) ** 2) / np.sum((s_lolo_all - s_lolo_all.mean()) ** 2))

    # Linearly residualize BOTH 1D LOLO PC1 and full 49D matrix against [r18_zod, r18_mod, l18_ar1] within each leaf
    res_lolo_leaves = []
    res_s49_blocks = []
    for i in range(len(leaf_ids)):
        Xi = np.column_stack([r18_zod_leaves[i], r18_mod_leaves[i], l18_ar1_leaves[i]])
        res_lolo_leaves.append(residualize_within_leaf(lolo_scores[i], Xi))
        res_s49_blocks.append(residualize_within_leaf(dms_s49[i], Xi))

    res_lolo_ar1 = ar1_1d_hurwicz(res_lolo_leaves, n_perm=2000, seed=10672)
    res_49d_ar1 = eval_pure_stem_ar1(res_s49_blocks, n_perm=2000, seed=10673)

    print(f"  [Part B] Within-leaf corr with R18_Zod r={r_zod:+.4f} (p={p_zod:.3e}), R18_Mode r={r_mod:+.4f} (p={p_mod:.3e}), L18_AR1 r={r_l18:+.4f} (p={p_l18:.3e}), Joint R^2={r2_aff:.4f}")
    print(f"    Residualized 1D LOLO PC1 AR(1): phi={res_lolo_ar1['phi_obs']:+.4f} exc={res_lolo_ar1['excess_phi']:+.4f} z={res_lolo_ar1['z']:+.2f} p={res_lolo_ar1['perm_p']:.4e}")
    print(f"    Residualized 49D Drop_e AR(1): Lag1Cos exc={res_49d_ar1['lag1_cos_excess']:+.4f} (z={res_49d_ar1['lag1_cos_z']:+.2f}, p={res_49d_ar1['lag1_cos_perm_p']:.4e}), TracePhi exc={res_49d_ar1['trace_phi_excess']:+.4f} (z={res_49d_ar1['trace_phi_z']:+.2f})")

    # Part C: Discrete Jumps vs Continuous Gaussian Walk & Time-Reversal Asymmetry
    dx_1d = np.concatenate([np.diff(s) for s in lolo_scores])
    dv_49 = np.concatenate([np.linalg.norm(np.diff(M, axis=0), axis=1) for M in dms_s49])
    obs_exkurt = float(kurtosis(dx_1d, fisher=True))
    obs_skew = float(skew(dx_1d))
    obs_stepcv_1d = float(np.std(np.abs(dx_1d)) / max(1e-12, float(np.mean(np.abs(dx_1d)))))
    obs_stepcv_49 = float(np.std(dv_49) / max(1e-12, float(np.mean(dv_49))))
    k10 = max(1, int(0.10 * len(dx_1d)))
    obs_top10_1d = float(np.sum(np.sort(dx_1d ** 2)[-k10:]) / np.sum(dx_1d ** 2))
    obs_tr = float(np.mean(np.concatenate([s[:-1] ** 2 * s[1:] - s[:-1] * s[1:] ** 2 for s in lolo_scores])))

    # Matched stationary Gaussian AR(1) surrogate (2,000x)
    phi_hat = max(0.0, min(0.95, float(lolo_ar1["phi_obs"] + 0.05)))
    rng_j = np.random.default_rng(10674)
    n_sim = 2000
    sim_ek, sim_sk, sim_cv, sim_t10, sim_tr = [], [], [], [], []
    leaf_lens = [len(s) for s in lolo_scores]
    for _ in range(n_sim):
        s_list, dxs, trs = [], [], []
        for L in leaf_lens:
            x = np.zeros(L)
            x[0] = rng_j.normal()
            sig = np.sqrt(1.0 - phi_hat ** 2)
            for t in range(1, L):
                x[t] = phi_hat * x[t - 1] + sig * rng_j.normal()
            x -= x.mean()
            s_list.append(x)
            dxs.append(np.diff(x))
            trs.append(x[:-1] ** 2 * x[1:] - x[:-1] * x[1:] ** 2)
        d_all = np.concatenate(dxs)
        sim_ek.append(float(kurtosis(d_all, fisher=True)))
        sim_sk.append(float(skew(d_all)))
        sim_cv.append(float(np.std(np.abs(d_all)) / max(1e-12, float(np.mean(np.abs(d_all))))))
        sim_t10.append(float(np.sum(np.sort(d_all ** 2)[-k10:]) / np.sum(d_all ** 2)))
        sim_tr.append(float(np.mean(np.concatenate(trs))))

    def z_two(obs_v, arr):
        a = np.array(arr)
        mu, sd = float(a.mean()), float(a.std())
        p2 = float((np.sum(np.abs(a - mu) >= abs(obs_v - mu)) + 1) / (len(a) + 1))
        return {"obs": round(obs_v, 4), "ar1_null": round(mu, 4), "z": round((obs_v - mu) / max(1e-12, sd), 2), "p_two": float(f"{p2:.4e}")}

    jump_tests = {
        "step_1d_excess_kurtosis": z_two(obs_exkurt, sim_ek),
        "step_1d_abs_cv": z_two(obs_stepcv_1d, sim_cv),
        "step_1d_top10_energy": z_two(obs_top10_1d, sim_t10),
        "step_1d_skewness": z_two(obs_skew, sim_sk),
        "time_reversal_asym": z_two(obs_tr, sim_tr),
        "step_49d_l2_cv": round(obs_stepcv_49, 4),
    }
    print(f"  [Part C] Jumps vs Gaussian AR(1): ExKurt z={jump_tests['step_1d_excess_kurtosis']['z']:+.2f} (p={jump_tests['step_1d_excess_kurtosis']['p_two']}), StepCV z={jump_tests['step_1d_abs_cv']['z']:+.2f}, Top10E z={jump_tests['step_1d_top10_energy']['z']:+.2f}, TimeRev z={jump_tests['time_reversal_asym']['z']:+.2f}")

    # Part D: Cross-Section Transfer of Frozen Stars `u_stem49`
    transfer = {}
    for sec in ("Balneo", "Herbal_B", "Herbal_A", "Pharma"):
        blks = []
        for f in sorted(sec_fol_paras[sec].keys()):
            ps = sec_fol_paras[sec][f]
            if len(ps) >= 3:
                blks.append(np.array([vec_s49(p) for p in ps]))
        if len(blks) >= 2:
            res_t = eval_axis_hurwicz(blks, u_stem49, n_perm=2000, seed=10675)
            transfer[sec] = {
                "n_blocks": len(blks),
                "n_paras": sum(len(b) for b in blks),
                "folio_demean": res_t["folio_demean_on"],
                "section_demean": res_t["section_demean_on"],
            }
            print(f"  [Part D] Transfer -> {sec:8s} (B={len(blks):2d}, N={sum(len(b) for b in blks):3d}): FolExc={res_t['folio_demean_on']['hurwicz_excess_phi']:+.4f} (p={res_t['folio_demean_on']['perm_p']:.4e}), SecExc={res_t['section_demean_on']['excess_phi']:+.4f} (p={res_t['section_demean_on']['perm_p']:.4e})")

    out = {
        "experiment": "Exp1067",
        "title": "Pure Drop-'e' 49-Stem AR(1) — Drivers, Affix-Residual Control, Jumps & Cross-Section Transfer",
        "part_a_drivers_and_per_stem": {
            "n_leaves": len(leaf_ids),
            "n_paras": int(len(s_lolo_all)),
            "lolo_pc1_hurwicz": lolo_ar1,
            "n_stems_bh_fdr_005": int(n_bh_stems),
            "top_pos_loadings": top_pos_load,
            "top_neg_loadings": top_neg_load,
            "top_10_by_z": per_stem_by_z[:10],
        },
        "part_b_affix_independence_and_residual": {
            "within_leaf_corr_r18_zodiac": {"r": round(float(r_zod), 4), "p": float(f"{p_zod:.4e}")},
            "within_leaf_corr_r18_starsmode": {"r": round(float(r_mod), 4), "p": float(f"{p_mod:.4e}")},
            "within_leaf_corr_l18_ar1": {"r": round(float(r_l18), 4), "p": float(f"{p_l18:.4e}")},
            "joint_affix_r2_on_stem49_lolo": round(r2_aff, 4),
            "residualized_1d_lolo_ar1": res_lolo_ar1,
            "residualized_49d_ar1": res_49d_ar1,
        },
        "part_c_jumps_and_time_reversal": jump_tests,
        "part_d_cross_section_transfer": transfer,
    }
    out_path = ROOT / "results/exp1067_stars_drop_e_49stem_ar1_anatomy_jumps_transfer_and_affix_residual.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")
    return out


if __name__ == "__main__":
    run_exp1067()
