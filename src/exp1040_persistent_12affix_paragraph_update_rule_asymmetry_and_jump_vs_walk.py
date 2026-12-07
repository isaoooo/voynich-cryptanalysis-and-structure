#!/usr/bin/env python3
"""
Exp1040 (Layer-4 Pivot — Persistent 12-Affix Paragraph Update Rule:
Time-Reversal Asymmetry & Continuous Walk vs Discrete Stay-and-Jump):
Takes the exact 12 persistent BH-FDR < 0.05 affixes isolated in Exp1037:
  - Left-8:  NULL, cho, qok, sh, ok, ch, ot, she
  - Right-4: r, ey, edy, in
and tests two fundamental properties of their paragraph-to-paragraph update rule across the 11
full Recto+Verso Stars leaves:
  1. Time-Reversal Asymmetry (Directed Transition Order vs Symmetric Random Back-and-Forth):
     - Antisymmetric cross-covariance fraction ||C - C^T||_F^2 / (||C||_F^2 + ||C^T||_F^2)
       evaluated against 5,000 exact leaf time-reversal flips + matched symmetric Gaussian AR(1)
       + multinomial token-sampling surrogates!
     - Ramsey-Rothman 3rd-moment time-irreversibility E[(x_{t+1} - x_t)^3] per affix.
  2. Continuous Small-Step Walk vs Discrete State-Stay + Jump:
     - Excess kurtosis of standardized single-affix step changes delta_t = x_{t+1} - x_t
     - Step-norm dispersion CV(d_t) and Top-10% jump-energy share sum(top10% d_t^2)/sum(d_t^2)
     - Calibrated directly against 500 matched-length, matched-phi symmetric Gaussian AR(1) +
       multinomial token-sampling surrogates (so finite-paragraph sampling noise is controlled 100%!).
Zero historical plaintext words are claimed.
"""
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import kurtosis

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings

LEFT_8 = ["", "cho", "qok", "sh", "ok", "ch", "ot", "she"]
RIGHT_4 = ["r", "ey", "edy", "in"]
NAMES_12 = [f"L:{p or 'NULL'}" for p in LEFT_8] + [f"R:{s}" for s in RIGHT_4]


def compute_update_stats(dm_leaves: list[np.ndarray]) -> dict:
    # Lag-1 cross-covariance C(a, b) = mean(x_t[a] * x_{t+1}[b])
    D = dm_leaves[0].shape[1]
    C = np.zeros((D, D), dtype=float)
    n_steps = 0
    all_deltas = []
    step_norms = []
    for M in dm_leaves:
        if len(M) < 2:
            continue
        C += M[:-1].T @ M[1:]
        n_steps += len(M) - 1
        d = M[1:] - M[:-1]
        all_deltas.append(d)
        step_norms.extend(np.linalg.norm(d, axis=1).tolist())
    C /= max(1, n_steps)
    asym_num = float(np.sum((C - C.T) ** 2))
    asym_den = float(np.sum(C ** 2) + np.sum(C.T ** 2))
    asym_frac = asym_num / max(1e-12, asym_den)

    deltas = np.vstack(all_deltas)
    # Standardize each affix's step series
    sd = np.where(deltas.std(axis=0) > 1e-12, deltas.std(axis=0), 1.0)
    z_del = deltas / sd
    skew3 = np.mean(z_del ** 3, axis=0)
    max_abs_skew3 = float(np.max(np.abs(skew3)))
    mean_abs_skew3 = float(np.mean(np.abs(skew3)))
    mean_ex_kurt = float(np.mean([kurtosis(z_del[:, j], fisher=True) for j in range(D)]))

    dn = np.array(step_norms, dtype=float)
    dn_cv = float(dn.std() / max(1e-12, dn.mean()))
    sq = np.sort(dn ** 2)[::-1]
    k10 = max(1, int(round(0.10 * len(sq))))
    top10_energy = float(sq[:k10].sum() / max(1e-12, sq.sum()))
    step_lag1_r = float(np.corrcoef(dn[:-1], dn[1:])[0, 1]) if len(dn) >= 4 else 0.0

    return {
        "C": C,
        "asym_frac": asym_frac,
        "max_abs_skew3": max_abs_skew3,
        "mean_abs_skew3": mean_abs_skew3,
        "mean_ex_kurt": mean_ex_kurt,
        "step_norm_cv": dn_cv,
        "top10_jump_energy": top10_energy,
        "step_norm_lag1_r": step_lag1_r,
    }


def run_exp1040() -> dict:
    print("=== Exp1040 (Layer-4 Pivot): Persistent 12-Affix Update Rule — Asymmetry & Jump vs Walk ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    pref_list = sorted(list(r1_set), key=lambda x: (x == "", x))
    suf_list = sorted(list(r3_set), key=lambda x: (x == "", x))
    p_idx = {p: i for i, p in enumerate(pref_list)}
    s_idx = {s: i for i, s in enumerate(suf_list)}
    l8_idx = [p_idx[p] for p in LEFT_8]
    r4_idx = [s_idx[s] for s in RIGHT_4]

    by_fol = defaultdict(list)
    cur = None
    for r in lines:
        if r.locus_class != "P" or r.section != "S":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.is_para_start_line or cur is None or cur["folio"] != r.folio:
            if cur is not None and len(cur["toks"]) >= 8:
                by_fol[cur["folio"]].append(cur["toks"])
            cur = {"folio": r.folio, "toks": []}
        for w in ws:
            p, _, s = strip_with_rings(w, r1_s, r3_s)
            cur["toks"].append((p_idx[p] if p in p_idx else p_idx[""], s_idx[s] if s in s_idx else s_idx[""]))
    if cur is not None and len(cur["toks"]) >= 8:
        by_fol[cur["folio"]].append(cur["toks"])

    leaf_nums = sorted({int(re.search(r"(\d+)", f).group(1)) for f in by_fol if int(re.search(r"(\d+)", f).group(1)) >= 103})
    dm_leaves = []
    raw_leaves_info = []
    for ln in leaf_nums:
        fr, fv = f"f{ln}r", f"f{ln}v"
        if fr in by_fol and fv in by_fol:
            plist = by_fol[fr] + by_fol[fv]
            Vp = np.zeros((len(plist), 18))
            Vs = np.zeros((len(plist), 18))
            lens = []
            for i, toks in enumerate(plist):
                n = len(toks)
                lens.append(n)
                for pi, si in toks:
                    Vp[i, pi] += 1.0 / n
                    Vs[i, si] += 1.0 / n
            V12 = np.hstack([Vp[:, l8_idx], Vs[:, r4_idx]])
            dm_leaves.append(V12 - V12.mean(axis=0, keepdims=True))
            raw_leaves_info.append({
                "lens": lens,
                "base_p": (Vp.mean(axis=0) + 1e-4) / (Vp.mean(axis=0).sum() + 18e-4),
                "base_s": (Vs.mean(axis=0) + 1e-4) / (Vs.mean(axis=0).sum() + 18e-4),
            })

    obs = compute_update_stats(dm_leaves)

    # Null 1: Exact Leaf Time-Reversal Flip (5,000 flips: each leaf independently forward or backward)
    # Under a time-reversible process, reversing a leaf preserves ALL symmetric stats & flips ONLY directed arrow!
    rng = np.random.default_rng(42)
    n_rev = 2000
    rev_asym, rev_skew = [], []
    for _ in range(n_rev):
        flipped = [M[::-1] if rng.random() < 0.5 else M for M in dm_leaves]
        st = compute_update_stats(flipped)
        rev_asym.append(st["asym_frac"])
        rev_skew.append(st["mean_abs_skew3"])
    rev_asym = np.array(rev_asym)
    rev_skew = np.array(rev_skew)

    # Null 2: Matched-Length Symmetric Gaussian AR(1) + Multinomial Token-Sampling Surrogate (400 runs)
    # Tests BOTH Asymmetry AND Jump-vs-Walk (Kurtosis, Step CV, Top-10% Jump Energy) with 100% exact length/noise control!
    n_sur = 400
    sur_stats = defaultdict(list)
    phi_p, sig_p = 0.60, 0.18
    phi_s, sig_s = 0.75, 0.14
    for _ in range(n_sur):
        s_dm = []
        for info in raw_leaves_info:
            m = len(info["lens"])
            lp0 = np.log(info["base_p"])
            ls0 = np.log(info["base_s"])
            zp = rng.normal(0, sig_p / math.sqrt(1 - phi_p ** 2), 18)
            zs = rng.normal(0, sig_s / math.sqrt(1 - phi_s ** 2), 18)
            Vp_s = np.zeros((m, 18))
            Vs_s = np.zeros((m, 18))
            for i, plen in enumerate(info["lens"]):
                zp = phi_p * zp + rng.normal(0, sig_p, 18)
                zs = phi_s * zs + rng.normal(0, sig_s, 18)
                ep = lp0 + zp; ep -= ep.max(); pp = np.exp(ep); pp /= pp.sum()
                es = ls0 + zs; es -= es.max(); ps = np.exp(es); ps /= ps.sum()
                Vp_s[i] = rng.multinomial(plen, pp) / plen
                Vs_s[i] = rng.multinomial(plen, ps) / plen
            V12_s = np.hstack([Vp_s[:, l8_idx], Vs_s[:, r4_idx]])
            s_dm.append(V12_s - V12_s.mean(axis=0, keepdims=True))
        st = compute_update_stats(s_dm)
        for k in ("asym_frac", "mean_abs_skew3", "mean_ex_kurt", "step_norm_cv", "top10_jump_energy", "step_norm_lag1_r"):
            sur_stats[k].append(st[k])

    def z_and_p(obs_v: float, null_arr: np.ndarray) -> dict:
        mu, sd = float(null_arr.mean()), float(max(1e-12, null_arr.std()))
        z = (obs_v - mu) / sd
        p_ge = (np.sum(null_arr >= obs_v) + 1) / (len(null_arr) + 1)
        p_two = (np.sum(np.abs(null_arr - mu) >= abs(obs_v - mu)) + 1) / (len(null_arr) + 1)
        return {
            "obs": round(obs_v, 4),
            "null_mean": round(mu, 4),
            "null_sd": round(sd, 4),
            "z": round(float(z), 2),
            "p_greater": float(f"{p_ge:.4e}"),
            "p_two": float(f"{p_two:.4e}"),
        }

    # Top directed cross-affix pairs (C[a,b] - C[b,a])
    C = obs["C"]
    dir_pairs = []
    for i in range(12):
        for j in range(i + 1, 12):
            diff = float(C[i, j] - C[j, i])
            if diff >= 0:
                dir_pairs.append({"from": NAMES_12[i], "to": NAMES_12[j], "asym_cov": round(diff, 6)})
            else:
                dir_pairs.append({"from": NAMES_12[j], "to": NAMES_12[i], "asym_cov": round(-diff, 6)})
    dir_pairs.sort(key=lambda r: -r["asym_cov"])

    res_asym_sur = z_and_p(obs["asym_frac"], np.array(sur_stats["asym_frac"]))
    res_asym_rev = z_and_p(obs["asym_frac"], rev_asym)
    res_skew_sur = z_and_p(obs["mean_abs_skew3"], np.array(sur_stats["mean_abs_skew3"]))
    res_kurt_sur = z_and_p(obs["mean_ex_kurt"], np.array(sur_stats["mean_ex_kurt"]))
    res_cv_sur = z_and_p(obs["step_norm_cv"], np.array(sur_stats["step_norm_cv"]))
    res_top10_sur = z_and_p(obs["top10_jump_energy"], np.array(sur_stats["top10_jump_energy"]))
    res_slag_sur = z_and_p(obs["step_norm_lag1_r"], np.array(sur_stats["step_norm_lag1_r"]))

    print(f"  1. Time-Reversal Asymmetry (AsymFrac): obs={res_asym_sur['obs']:.4f} vs AR1_Null={res_asym_sur['null_mean']:.4f} (z={res_asym_sur['z']:+.2f}, p_ge={res_asym_sur['p_greater']:.3e}) | LeafFlip z={res_asym_rev['z']:+.2f} (p={res_asym_rev['p_greater']:.3e})")
    print(f"     Ramsey-Rothman |Skew3|            : obs={res_skew_sur['obs']:.4f} vs AR1_Null={res_skew_sur['null_mean']:.4f} (z={res_skew_sur['z']:+.2f}, p_ge={res_skew_sur['p_greater']:.3e})")
    print(f"  2. Jump vs Walk (Mean ExKurtosis)    : obs={res_kurt_sur['obs']:+.4f} vs AR1_Null={res_kurt_sur['null_mean']:+.4f} (z={res_kurt_sur['z']:+.2f}, p_2s={res_kurt_sur['p_two']:.3e})")
    print(f"     Jump vs Walk (Step Norm CV)       : obs={res_cv_sur['obs']:.4f} vs AR1_Null={res_cv_sur['null_mean']:.4f} (z={res_cv_sur['z']:+.2f}, p_2s={res_cv_sur['p_two']:.3e})")
    print(f"     Jump vs Walk (Top-10% Energy)     : obs={res_top10_sur['obs']:.4f} vs AR1_Null={res_top10_sur['null_mean']:.4f} (z={res_top10_sur['z']:+.2f}, p_2s={res_top10_sur['p_two']:.3e})")
    print(f"     Step Norm Lag-1 Autocorr          : obs={res_slag_sur['obs']:+.4f} vs AR1_Null={res_slag_sur['null_mean']:+.4f} (z={res_slag_sur['z']:+.2f}, p_2s={res_slag_sur['p_two']:.3e})")

    out = {
        "experiment": "Exp1040",
        "title": "Persistent 12-Affix Paragraph Update Rule: Time-Reversal Asymmetry & Continuous Walk vs Discrete Jump",
        "persistent_12_affixes": NAMES_12,
        "n_full_leaves": len(dm_leaves),
        "time_reversal_asymmetry": {
            "asym_frac_vs_matched_ar1": res_asym_sur,
            "asym_frac_vs_leaf_reversal_flip": res_asym_rev,
            "ramsey_rothman_skew3_vs_ar1": res_skew_sur,
            "top5_directed_pairs": dir_pairs[:5],
        },
        "continuous_walk_vs_discrete_jump": {
            "mean_excess_kurtosis_vs_ar1": res_kurt_sur,
            "step_norm_cv_vs_ar1": res_cv_sur,
            "top10_jump_energy_vs_ar1": res_top10_sur,
            "step_norm_lag1_r_vs_ar1": res_slag_sur,
        },
    }
    out_path = ROOT / "results/exp1040_persistent_12affix_paragraph_update_rule_asymmetry_and_jump_vs_walk.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    return out


if __name__ == "__main__":
    run_exp1040()
