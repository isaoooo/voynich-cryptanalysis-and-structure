#!/usr/bin/env python3
"""
Exp1039 (Layer-4 Pivot — Calibrated M5b Leaf-Reset AR(1) 3-Dial Closure & Residual Audit):
In Exp1034, M5_LeafReset_AR1_3Dial won #1 on 10D (d_10D=1.074), with two remaining calibration
residuals:
  1. Single uniform phi=0.78 / sigma=0.25 overshot Lag-1 z (+7.5 vs MS 408 +4.3), and
  2. Large sigma=0.25 washed out Same-Leaf R/V mode concordance (36% vs MS 408 73%).
Here we calibrate M5b_Calibrated_AR1_3Dial using the EXACT empirical dial-specific persistence
parameters from Exp1034 (phi_L=0.59, phi_T50=0.63, phi_R=0.77) and realistic innovation amplitude
(sigma_L=0.17, sigma_T50=0.17, sigma_R=0.13) across 5 independent random seeds, testing whether
M5b achieves tight 10D closure (d_10D < 0.60) and inspecting the exact remaining residuals!
Zero historical plaintext words are claimed.
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings
from exp1033_330fig_milestone_unified_3dial_leaf_trajectory_10d_showdown import measure_10d_fingerprints


def run_exp1039() -> dict:
    print("=== Exp1039 (Layer-4 Pivot): Calibrated M5b Leaf-Reset AR(1) 3-Dial 10D Closure & Residual Audit ===")
    r988 = json.loads((ROOT / "results/exp988_stars_25leaves_unified_mode_discrete_clusters_vs_continuous_gradient.json").read_text(encoding="utf-8"))
    r1034 = json.loads((ROOT / "results/exp1034_leaf_reset_ar1_3dial_10d_closure_and_half_life_phi.json").read_text(encoding="utf-8"))
    stars_m1 = set(r988["k2_clusters"]["cluster_1_folios"])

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
            p, rem, s = strip_with_rings(w, r1_s, r3_s)
            st = rem if rem else w
            cur["toks"].append((p_idx[p] if p in p_idx else p_idx[""], t50_idx.get(st, -1), s_idx[s] if s in s_idx else s_idx[""]))
    if cur is not None and len(cur["toks"]) >= 8:
        by_fol[cur["folio"]].append(cur["toks"])

    leaf_nums = sorted({int(re.search(r"(\d+)", f).group(1)) for f in by_fol if int(re.search(r"(\d+)", f).group(1)) >= 103})
    real_leaves = []
    m_ps = {1: np.ones((18, 18)) * 0.05, 2: np.ones((18, 18)) * 0.05}
    m_50 = {1: np.ones(51), 2: np.ones(51)}
    for ln in leaf_nums:
        fr, fv = f"f{ln}r", f"f{ln}v"
        if fr in by_fol and fv in by_fol:
            mode = 1 if fr in stars_m1 else 2
            real_leaves.append({"mode": mode, "recto_paras": by_fol[fr], "verso_paras": by_fol[fv]})
            for pr in by_fol[fr] + by_fol[fv]:
                for p, s50, sf in pr:
                    m_ps[mode][p, sf] += 1.0
                    m_50[mode][s50 if s50 >= 0 else 50] += 1.0
    for md in (1, 2):
        m_ps[md] /= m_ps[md].sum()
        m_50[md] /= m_50[md].sum()

    def gen_m5b(seed: int) -> list[dict]:
        rng = np.random.default_rng(seed)
        phi_l, phi_50, phi_r = 0.59, 0.63, 0.77
        sig_l, sig_50, sig_r = 0.17, 0.17, 0.13
        out_l = []
        for lf in real_leaves:
            md = lf["mode"]
            nr = len(lf["recto_paras"])
            all_lens = [len(pr) for pr in lf["recto_paras"] + lf["verso_paras"]]
            log_ps0 = np.log(m_ps[md])
            log_50_0 = np.log(m_50[md])
            st_p = rng.normal(0, sig_l / math.sqrt(1 - phi_l ** 2), 18)
            st_50 = rng.normal(0, sig_50 / math.sqrt(1 - phi_50 ** 2), 51)
            st_s = rng.normal(0, sig_r / math.sqrt(1 - phi_r ** 2), 18)
            gen_paras = []
            for plen in all_lens:
                st_p = phi_l * st_p + rng.normal(0, sig_l, 18)
                st_50 = phi_50 * st_50 + rng.normal(0, sig_50, 51)
                st_s = phi_r * st_s + rng.normal(0, sig_r, 18)
                lps = log_ps0 + st_p[:, None] + st_s[None, :]
                lps -= lps.max()
                pps = np.exp(lps).ravel(); pps /= pps.sum()
                l50 = log_50_0 + st_50
                l50 -= l50.max()
                p50 = np.exp(l50); p50 /= p50.sum()
                ps_idx = rng.choice(18 * 18, size=plen, p=pps)
                s50_draw = rng.choice(51, size=plen, p=p50)
                gen_paras.append([(int(idx // 18), int(b) if b < 50 else -1, int(idx % 18)) for idx, b in zip(ps_idx, s50_draw)])
            out_l.append({"mode": md, "recto_paras": gen_paras[:nr], "verso_paras": gen_paras[nr:]})
        return out_l

    # Evaluate across 5 independent seeds for zero-cherry-picking stability
    seed_metrics = []
    for sd in (1039, 2039, 3039, 4039, 5039):
        seed_metrics.append(measure_10d_fingerprints(gen_m5b(sd), n_perm=300, seed=42))

    keys_10 = list(seed_metrics[0].keys())
    m5b_mean = {k: round(float(np.mean([m[k] for m in seed_metrics])), 4) for k in keys_10}
    print(
        f"  M5b_Calibrated_AR1 (5-seed): Lz={m5b_mean['lag1_left_z']:+.2f} T50z={m5b_mean['lag1_top50_z']:+.2f} "
        f"Rz={m5b_mean['lag1_right_z']:+.2f} Glz={m5b_mean['globpoly2_right_z']:+.2f} "
        f"RV={m5b_mean['rv_boundary_exc']:+.3f} Sp={m5b_mean['spread_boundary_exc']:+.3f} "
        f"RVconc={m5b_mean['rv_mode_conc_pct']:.0f}% NMI={m5b_mean['pref_suf_nmi']:.3f} R2={m5b_mean['leaf_r2_right18_pct']:.1f}%"
    )

    # Re-rank all systems from Exp1034 + M5b_Calibrated_AR1
    sys_dict = {r["system"]: r["metrics"] for r in r1034["ranked_systems_10d_with_m5"]}
    sys_dict["M5b_Calibrated_AR1_3Dial"] = m5b_mean
    sys_names = list(sys_dict.keys())
    mat = np.array([[sys_dict[s][k] for k in keys_10] for s in sys_names], dtype=float)
    sds = np.where(mat.std(axis=0) > 1e-9, mat.std(axis=0), 1.0)
    ms_idx = sys_names.index("MS408_Real_Stars")
    ms_v = mat[ms_idx]
    ranked = []
    for i, s in enumerate(sys_names):
        d10 = float(np.sqrt(np.mean(((mat[i] - ms_v) / sds) ** 2)))
        ranked.append({"system": s, "d_10d": round(d10, 3), "metrics": sys_dict[s]})
    ranked.sort(key=lambda x: x["d_10d"])

    # Compute per-dimension standardized residuals for M5b vs MS408_Real_Stars
    m5b_idx = sys_names.index("M5b_Calibrated_AR1_3Dial")
    residuals = {
        k: {
            "ms408": sys_dict["MS408_Real_Stars"][k],
            "m5b_mean": m5b_mean[k],
            "std_z_diff": round(float((mat[m5b_idx, j] - ms_v[j]) / sds[j]), 2),
        }
        for j, k in enumerate(keys_10)
    }

    print("  Final 10D Showdown Ranking (with 5-seed M5b_Calibrated_AR1_3Dial):")
    for r in ranked:
        print(f"    {r['system']:28s} d_10D = {r['d_10d']:.3f}")

    out = {
        "experiment": "Exp1039",
        "title": "Calibrated M5b Leaf-Reset AR(1) 3-Dial 10D Closure (5-Seed Mean) & Residual Audit",
        "m5b_5seed_mean_metrics": m5b_mean,
        "m5b_per_dimension_residuals": residuals,
        "ranked_systems_10d_final": ranked,
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp1039_calibrated_m5b_leaf_reset_ar1_3dial_10d_closure_and_residuals.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    return out


if __name__ == "__main__":
    run_exp1039()
