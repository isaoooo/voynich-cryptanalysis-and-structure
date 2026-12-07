#!/usr/bin/env python3
"""
Exp1034 (Layer-4 Pivot — Leaf-Reset AR(1) 3-Dial Model 10D Closure & Direct AR(1) Half-Life phi):
In Exp1033, local AR(1) random walk (M4) beat all other models (d_10D=1.172) on Stars' 10D
fingerprints, missing ONLY:
  1. Resetting the AR(1) state at Open Facing Spreads (new physical leaf), and
  2. Matching the weak empirical Prefix-Suffix coupling (NMI ~ 0.10).

This experiment:
  1. Directly estimates the empirical Lag-1, Lag-2, Lag-3, Lag-4 within-leaf autocorrelation
     decay curve on MS 408 Stars (Left-18, Top-50 Stems, Right-18, Combined 86D) and fits the
     AR(1) persistence parameter phi & paragraph half-life tau_1/2 = -ln(2)/ln(phi).
  2. Tests M5_LeafReset_AR1_3Dial (resetting AR(1) state at every new physical leaf, continuing
     across Same-Leaf Recto->Verso turn, plus empirical weak Prefix-Suffix coupling) on the exact
     same 10D showdown from Exp1033!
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


def lag_decay_curve(leaves_vecs: list[np.ndarray], max_lag: int = 4, n_perm: int = 1000, seed: int = 42) -> dict:
    """Compute within-leaf demeaned Lag-1..Lag-4 cosine similarity & perm z + AR(1) phi estimate."""
    rng = np.random.default_rng(seed)
    sims = []
    for V in leaves_vecs:
        if len(V) < max_lag + 2:
            continue
        M = V - V.mean(axis=0, keepdims=True)
        nm = np.linalg.norm(M, axis=1, keepdims=True)
        Mn = M / np.where(nm > 1e-12, nm, 1.0)
        sims.append(Mn @ Mn.T)

    out_lags = {}
    obs_means = []
    null_means = []
    for k in range(1, max_lag + 1):
        def calc_k(ords):
            vals = []
            for S, o in zip(sims, ords):
                m = len(o)
                vals.extend(S[o[i], o[i + k]] for i in range(m - k))
            return float(np.mean(vals))

        obs = calc_k([np.arange(len(S)) for S in sims])
        nulls = np.array([calc_k([rng.permutation(len(S)) for S in sims]) for _ in range(n_perm)])
        mu_n = float(nulls.mean())
        sd_n = float(max(1e-12, nulls.std()))
        z = float((obs - mu_n) / sd_n)
        p_ge = float((np.sum(nulls >= obs) + 1) / (n_perm + 1))
        net = obs - mu_n
        obs_means.append(net)
        null_means.append(mu_n)
        out_lags[f"lag_{k}"] = {
            "obs_cos": round(obs, 4),
            "null_cos": round(mu_n, 4),
            "net_above_null": round(net, 4),
            "perm_z": round(z, 2),
            "p_greater": float(f"{p_ge:.4e}"),
        }

    # Estimate AR(1) phi from ratio of positive net lags (or exponential fit to net_k > 0)
    pos_k = [(k + 1, v) for k, v in enumerate(obs_means) if v > 0.005]
    if len(pos_k) >= 2:
        ks = np.array([x[0] for x in pos_k], dtype=float)
        ys = np.log(np.array([x[1] for x in pos_k], dtype=float))
        slope, _ = np.polyfit(ks, ys, 1)
        phi = float(min(0.99, max(0.05, math.exp(slope))))
        half_life = float(-math.log(2.0) / math.log(phi)) if phi < 0.99 else 99.0
    else:
        phi = 0.0
        half_life = 0.0

    return {
        "n_leaves": len(sims),
        "lags": out_lags,
        "estimated_ar1_phi": round(phi, 3),
        "estimated_half_life_paras": round(half_life, 2),
    }


def run_exp1034() -> dict:
    print("=== Exp1034 (Layer-4 Pivot): Leaf-Reset AR(1) 3-Dial Model 10D Closure & Half-Life phi ===")
    r988 = json.loads((ROOT / "results/exp988_stars_25leaves_unified_mode_discrete_clusters_vs_continuous_gradient.json").read_text(encoding="utf-8"))
    r1033 = json.loads((ROOT / "results/exp1033_330fig_milestone_unified_3dial_leaf_trajectory_10d_showdown.json").read_text(encoding="utf-8"))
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
    # Also estimate empirical joint P(prefix, suffix | mode) for realistic weak NMI (~0.10)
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

    # 1. Empirical Lag-1..4 decay curve on full Recto+Verso leaves
    def to_leaf_vecs(slot: str) -> list[np.ndarray]:
        res = []
        for lf in real_leaves:
            rows = []
            for pr in lf["recto_paras"] + lf["verso_paras"]:
                vp, v50, vs = np.zeros(18), np.zeros(50), np.zeros(18)
                n = len(pr)
                for p, s50, sf in pr:
                    vp[p] += 1.0 / n
                    if 0 <= s50 < 50:
                        v50[s50] += 1.0 / n
                    vs[sf] += 1.0 / n
                if slot == "L18":
                    rows.append(vp)
                elif slot == "T50":
                    rows.append(v50)
                elif slot == "R18":
                    rows.append(vs)
                else:
                    rows.append(np.concatenate([vp, v50, vs]))
            res.append(np.array(rows))
        return res

    decay_res = {}
    for sname in ("L18", "T50", "R18", "Combined_86D"):
        d = lag_decay_curve(to_leaf_vecs(sname), max_lag=4, n_perm=1000, seed=42)
        decay_res[sname] = d
        lstr = " | ".join(f"L{k}={d['lags'][f'lag_{k}']['net_above_null']:+.3f}(z={d['lags'][f'lag_{k}']['perm_z']:+.1f})" for k in range(1, 5))
        print(f"  [Stars Decay {sname:12s}] {lstr} -> phi={d['estimated_ar1_phi']:.3f}, half-life={d['estimated_half_life_paras']:.2f} paras")

    # 2. Generate M5_LeafReset_AR1_3Dial (resets AR(1) at EVERY new physical leaf, continues across R->V,
    #    and uses empirical weak joint P(pref, suf | mode) modulated by independent Left-18 & Right-18 AR(1) states!)
    def gen_m5_leaf_reset_ar1(phi: float = 0.78, sigma: float = 0.25, seed: int = 1034) -> list[dict]:
        rng = np.random.default_rng(seed)
        out_l = []
        for lf in real_leaves:
            md = lf["mode"]
            nr = len(lf["recto_paras"])
            all_lens = [len(pr) for pr in lf["recto_paras"] + lf["verso_paras"]]
            log_ps0 = np.log(m_ps[md])  # (18, 18) carries exact empirical weak NMI!
            log_50_0 = np.log(m_50[md])
            # RESET AR(1) state fresh at start of each physical leaf (Recto para 0)
            st_p = rng.normal(0, sigma / math.sqrt(1 - phi ** 2), 18)
            st_50 = rng.normal(0, sigma / math.sqrt(1 - phi ** 2), 51)
            st_s = rng.normal(0, sigma / math.sqrt(1 - phi ** 2), 18)
            gen_paras = []
            for plen in all_lens:
                st_p = phi * st_p + rng.normal(0, sigma, 18)
                st_50 = phi * st_50 + rng.normal(0, sigma, 51)
                st_s = phi * st_s + rng.normal(0, sigma, 18)
                # Factorized modulation on top of empirical base joint P(p, s | mode)
                lps = log_ps0 + st_p[:, None] + st_s[None, :]
                lps -= lps.max()
                pps = np.exp(lps).ravel()
                pps /= pps.sum()
                l50 = log_50_0 + st_50
                l50 -= l50.max()
                p50 = np.exp(l50)
                p50 /= p50.sum()
                ps_idx = rng.choice(18 * 18, size=plen, p=pps)
                s50_draw = rng.choice(51, size=plen, p=p50)
                gen_paras.append([(int(idx // 18), int(b) if b < 50 else -1, int(idx % 18)) for idx, b in zip(ps_idx, s50_draw)])
            out_l.append({"mode": md, "recto_paras": gen_paras[:nr], "verso_paras": gen_paras[nr:]})
        return out_l

    m5_leaves = gen_m5_leaf_reset_ar1(phi=0.78, sigma=0.25, seed=1034)
    m5_metrics = measure_10d_fingerprints(m5_leaves, n_perm=400, seed=42)
    print(
        f"  M5_LeafReset_AR1_3Dial      : Lz={m5_metrics['lag1_left_z']:+.2f} T50z={m5_metrics['lag1_top50_z']:+.2f} "
        f"Rz={m5_metrics['lag1_right_z']:+.2f} Glz={m5_metrics['globpoly2_right_z']:+.2f} "
        f"RV={m5_metrics['rv_boundary_exc']:+.3f} Sp={m5_metrics['spread_boundary_exc']:+.3f} "
        f"RVconc={m5_metrics['rv_mode_conc_pct']:.0f}% NMI={m5_metrics['pref_suf_nmi']:.3f}"
    )

    # Re-rank all 7 systems (Exp1033's 6 + M5_LeafReset_AR1_3Dial) on the exact same 10D space!
    keys_10 = r1033["keys_10d"]
    sys_dict = {r["system"]: r["metrics"] for r in r1033["ranked_systems_10d"]}
    sys_dict["M5_LeafReset_AR1_3Dial"] = m5_metrics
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
    print("  Updated 10D Showdown Ranking (with M5_LeafReset_AR1_3Dial):")
    for r in ranked:
        print(f"    {r['system']:28s} d_10D = {r['d_10d']:.3f}")

    out = {
        "experiment": "Exp1034",
        "title": "Leaf-Reset AR(1) 3-Dial Model 10D Closure & Direct AR(1) Half-Life phi Estimation",
        "stars_lag1_to_lag4_decay": decay_res,
        "m5_leaf_reset_ar1_metrics": m5_metrics,
        "ranked_systems_10d_with_m5": ranked,
    }
    out_path = ROOT / "results/exp1034_leaf_reset_ar1_3dial_10d_closure_and_half_life_phi.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    return out


if __name__ == "__main__":
    run_exp1034()
