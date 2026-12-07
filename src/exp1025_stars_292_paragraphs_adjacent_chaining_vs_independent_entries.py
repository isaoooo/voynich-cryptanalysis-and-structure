#!/usr/bin/env python3
"""
Exp1025 (Layer-4 Pivot — Stars 292 Paragraphs: Adjacent Chaining vs Independent Entries):
In Exp1022, Stars paragraphs varied continuously within each folio (no sharp discrete within-folio
clusters). Does that continuous variation reflect:
  (A) Adjacent-paragraph chaining / top-to-bottom drift down the page (lag-1 / lag-2 autocorrelation), OR
  (B) Independent entries / recipe cards placed without sequential state inheritance?

Tests:
  1. Lag-1 and Lag-2 cosine similarity (raw & within-folio demeaned) on Left-18, Center-6,
     Right-18, and Combined 42D vs Non-Adjacent same-folio pairs, evaluated by exact
     5,000-shuffle within-folio permutation test + paired folio Wilcoxon.
  2. Top-to-bottom page position gradient (Spearman rho vs normalized paragraph index in folio)
     across all 42 dial features + paragraph length (BH-FDR corrected).
  3. Cross-page recto -> verso boundary chaining (last paragraph of fXXr vs first of fXXv)
     compared against random same-mode cross-folio pairs.
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, wilcoxon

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


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    qvals = np.empty(m, dtype=float)
    prev = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        q = min(prev, pvals[idx] * m / (rank + 1))
        qvals[idx] = q
        prev = q
    return [float(x) for x in qvals]


def run_exp1025() -> dict:
    print("=== Exp1025 (Layer-4 Pivot): Stars Paragraphs Adjacent Chaining vs Independent Entries ===")
    r1007 = json.loads((ROOT / "results/exp1007_top50_core_and_affix_distributional_paradigm_substitution_classes.json").read_text(encoding="utf-8"))
    r988 = json.loads((ROOT / "results/exp988_stars_25leaves_unified_mode_discrete_clusters_vs_continuous_gradient.json").read_text(encoding="utf-8"))
    stars_m1 = set(r988["k2_clusters"]["cluster_1_folios"])
    stars_m2 = set(r988["k2_clusters"]["cluster_2_folios"])

    stem_to_cls = {m: c["class_id"] for c in r1007["stem_paradigm_classes"] for m in c["members"]}
    cls_list = ["C1", "C2", "C3", "C4", "C5", "C6"]

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    pref_list = sorted(list(r1_set), key=lambda x: (x == "", x))
    suf_list = sorted(list(r3_set), key=lambda x: (x == "", x))
    p_idx = {p: i for i, p in enumerate(pref_list)}
    c_idx = {c: i for i, c in enumerate(cls_list)}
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
            cur = {"folio": r.folio, "toks": [], "n_lines": 0}
        cur["n_lines"] += 1
        for w in ws:
            p, rem, s = strip_with_rings(w, r1_s, r3_s)
            st = rem if rem else w
            cur["toks"].append((p if p in p_idx else "", stem_to_cls.get(st, "RARE"), s if s in s_idx else ""))
    if cur is not None:
        paras.append(cur)

    # Keep paragraphs with >= 8 tokens
    valid = [pr for pr in paras if len(pr["toks"]) >= 8]
    by_fol = defaultdict(list)
    for pr in valid:
        by_fol[pr["folio"]].append(pr)

    # Build vectors
    for pr in valid:
        vp, vc, vs = np.zeros(18), np.zeros(6), np.zeros(18)
        n = len(pr["toks"])
        for p, c, s in pr["toks"]:
            vp[p_idx[p]] += 1.0 / n
            if c in c_idx:
                vc[c_idx[c]] += 1.0 / n
            vs[s_idx[s]] += 1.0 / n
        pr["vp"], pr["vc"], pr["vs"] = vp, vc, vs
        pr["v42"] = np.concatenate([vp, vc, vs])

    # Within-folio demeaned vectors
    for fol, plist in by_fol.items():
        mp = np.mean([p["vp"] for p in plist], axis=0)
        mc = np.mean([p["vc"] for p in plist], axis=0)
        ms = np.mean([p["vs"] for p in plist], axis=0)
        m42 = np.mean([p["v42"] for p in plist], axis=0)
        for p in plist:
            p["vp_dm"] = p["vp"] - mp
            p["vc_dm"] = p["vc"] - mc
            p["vs_dm"] = p["vs"] - ms
            p["v42_dm"] = p["v42"] - m42

    # 1. Adjacent Lag-1 & Lag-2 Permutation Test (5,000 shuffles within folio)
    rng = np.random.default_rng(42)
    n_perm = 5000
    fols_ge3 = sorted(f for f, pl in by_fol.items() if len(pl) >= 3)
    fols_ge4 = sorted(f for f, pl in by_fol.items() if len(pl) >= 4)

    rep_specs = [
        ("Left_Prefix_18_Raw", "vp"),
        ("Center_Class_6_Raw", "vc"),
        ("Right_Suffix_18_Raw", "vs"),
        ("Combined_42D_Raw", "v42"),
        ("Left_Prefix_18_Demeaned", "vp_dm"),
        ("Center_Class_6_Demeaned", "vc_dm"),
        ("Right_Suffix_18_Demeaned", "vs_dm"),
        ("Combined_42D_Demeaned", "v42_dm"),
    ]

    chaining_res = {}
    for name, key in rep_specs:
        # Precompute pairwise cosine similarity matrices per folio
        sim_mats = {}
        for f in fols_ge3:
            V = np.array([p[key] for p in by_fol[f]], dtype=float)
            norms = np.linalg.norm(V, axis=1, keepdims=True)
            norms = np.where(norms > 1e-12, norms, 1.0)
            Vn = V / norms
            sim_mats[f] = Vn @ Vn.T

        def eval_order(orders_dict):
            l1_all, l2_all, na_all = [], [], []
            fol_diffs = []
            for f in fols_ge3:
                S = sim_mats[f]
                ord_f = orders_dict[f]
                m = len(ord_f)
                l1 = [S[ord_f[i], ord_f[i + 1]] for i in range(m - 1)]
                l2 = [S[ord_f[i], ord_f[i + 2]] for i in range(m - 2)]
                na = [S[ord_f[i], ord_f[j]] for i in range(m) for j in range(i + 2, m)]
                l1_all.extend(l1)
                l2_all.extend(l2)
                na_all.extend(na)
                fol_diffs.append(float(np.mean(l1) - np.mean(na)))
            return float(np.mean(l1_all)), float(np.mean(l2_all)), float(np.mean(na_all)), fol_diffs

        obs_orders = {f: np.arange(len(by_fol[f])) for f in fols_ge3}
        obs_l1, obs_l2, obs_na, obs_fdiffs = eval_order(obs_orders)
        obs_exc1 = obs_l1 - obs_na
        obs_exc2 = obs_l2 - obs_na

        null_exc1 = np.empty(n_perm, dtype=float)
        null_exc2 = np.empty(n_perm, dtype=float)
        for t in range(n_perm):
            shuf = {f: rng.permutation(len(by_fol[f])) for f in fols_ge3}
            l1_t, l2_t, na_t, _ = eval_order(shuf)
            null_exc1[t] = l1_t - na_t
            null_exc2[t] = l2_t - na_t

        z1 = float((obs_exc1 - null_exc1.mean()) / max(1e-12, null_exc1.std()))
        p1_ge = float((np.sum(null_exc1 >= obs_exc1) + 1) / (n_perm + 1))
        p1_two = float((np.sum(np.abs(null_exc1 - null_exc1.mean()) >= abs(obs_exc1 - null_exc1.mean())) + 1) / (n_perm + 1))
        z2 = float((obs_exc2 - null_exc2.mean()) / max(1e-12, null_exc2.std()))
        p2_two = float((np.sum(np.abs(null_exc2 - null_exc2.mean()) >= abs(obs_exc2 - null_exc2.mean())) + 1) / (n_perm + 1))
        _, pw_fol = wilcoxon(obs_fdiffs, alternative="two-sided")

        chaining_res[name] = {
            "n_folios_ge3": len(fols_ge3),
            "lag1_cos": round(obs_l1, 4),
            "lag2_cos": round(obs_l2, 4),
            "nonadj_cos": round(obs_na, 4),
            "lag1_excess": round(obs_exc1, 4),
            "lag1_perm_z": round(z1, 2),
            "lag1_perm_p_greater": float(f"{p1_ge:.4e}"),
            "lag1_perm_p_two": float(f"{p1_two:.4e}"),
            "lag2_excess": round(obs_exc2, 4),
            "lag2_perm_z": round(z2, 2),
            "lag2_perm_p_two": float(f"{p2_two:.4e}"),
            "folio_paired_wilcoxon_p": float(f"{pw_fol:.4e}"),
            "folio_pos_frac": round(float(np.mean(np.array(obs_fdiffs) > 0)), 4),
        }
        print(f"  {name:24s}: Lag1={obs_l1:.4f} NonAdj={obs_na:.4f} Exc={obs_exc1:+.4f} (z={z1:+.2f}, p_ge={p1_ge:.3e}, p_2s={p1_two:.3e})")

    # 2. Top-to-Bottom Page Position Gradient
    pos_vals = []
    feat_mat = []
    len_lines = []
    len_toks = []
    for f in fols_ge3:
        pl = by_fol[f]
        m = len(pl)
        for i, p in enumerate(pl):
            pos_vals.append(i / (m - 1))
            feat_mat.append(p["v42_dm"])
            len_lines.append(p["n_lines"])
            len_toks.append(len(p["toks"]))
    pos_arr = np.array(pos_vals)
    feat_arr = np.array(feat_mat)
    feat_names = [f"P:{p or 'NULL'}" for p in pref_list] + cls_list + [f"S:{s or 'NULL'}" for s in suf_list]

    grad_rows = []
    raw_ps = []
    for j, fn in enumerate(feat_names):
        rho, pv = spearmanr(pos_arr, feat_arr[:, j])
        if np.isnan(rho):
            rho, pv = 0.0, 1.0
        grad_rows.append({"feature": fn, "spearman_rho": round(float(rho), 4), "p": float(f"{pv:.4e}")})
        raw_ps.append(float(pv))
    qvals = bh_fdr(raw_ps)
    for r, q in zip(grad_rows, qvals):
        r["q_bh"] = float(f"{q:.4e}")
    grad_rows.sort(key=lambda x: x["q_bh"])
    n_grad_sig = sum(1 for r in grad_rows if r["q_bh"] < 0.05)

    rho_ll, p_ll = spearmanr(pos_arr, len_lines)
    rho_lt, p_lt = spearmanr(pos_arr, len_toks)
    print(f"  Top->Bottom Gradient: {n_grad_sig}/42 features BH-FDR<0.05 (top: {grad_rows[0]['feature']} rho={grad_rows[0]['spearman_rho']} q={grad_rows[0]['q_bh']:.3e})")
    print(f"  Top->Bottom ParaLen: n_lines rho={rho_ll:+.4f} (p={p_ll:.3e}), n_tokens rho={rho_lt:+.4f} (p={p_lt:.3e})")

    # 3. Cross-Page Recto -> Verso Boundary Chaining (last para of fXXr vs first para of fXXv)
    rv_pairs = []
    for f in sorted(by_fol.keys()):
        if f.endswith("r"):
            fv = f[:-1] + "v"
            if fv in by_fol:
                rv_pairs.append((f, fv))
    rv_res = {}
    for dname, key in [("Left_Prefix_18", "vp"), ("Center_Class_6", "vc"), ("Right_Suffix_18", "vs"), ("Combined_42D", "v42")]:
        bd_sims, peer_sims = [], []
        for fr, fv in rv_pairs:
            p_last = by_fol[fr][-1][key]
            p_first = by_fol[fv][0][key]
            bd_sims.append(cos_sim(p_last, p_first))
            # Compare against all OTHER paragraphs on the same verso page (controlling 100% for verso leaf mode!)
            if len(by_fol[fv]) >= 2:
                other_v = [cos_sim(p_last, by_fol[fv][k][key]) for k in range(1, len(by_fol[fv]))]
                peer_sims.append(float(np.mean(other_v)))
            else:
                peer_sims.append(cos_sim(p_last, p_first))
        diffs = np.array(bd_sims) - np.array(peer_sims)
        _, pv = wilcoxon(diffs, alternative="two-sided")
        rv_res[dname] = {
            "n_recto_verso_pairs": len(rv_pairs),
            "boundary_cos": round(float(np.mean(bd_sims)), 4),
            "verso_other_paras_cos": round(float(np.mean(peer_sims)), 4),
            "excess": round(float(np.mean(diffs)), 4),
            "wilcoxon_p": float(f"{pv:.4e}"),
        }
        print(f"  Recto->Verso Boundary ({dname}): bd={np.mean(bd_sims):.4f} vs other_v={np.mean(peer_sims):.4f} exc={np.mean(diffs):+.4f} p={pv:.3e}")

    out = {
        "experiment": "Exp1025",
        "title": "Stars 292 Paragraphs: Adjacent Chaining vs Independent Entries (42D 3-Dial Audit)",
        "n_valid_paragraphs": len(valid),
        "n_folios_ge3_paras": len(fols_ge3),
        "n_permutations": n_perm,
        "adjacent_chaining_tests": chaining_res,
        "top_to_bottom_gradient": {
            "n_sig_bh_fdr_005": n_grad_sig,
            "top_5_features": grad_rows[:5],
            "para_n_lines_rho": round(float(rho_ll), 4),
            "para_n_lines_p": float(f"{p_ll:.4e}"),
            "para_n_tokens_rho": round(float(rho_lt), 4),
            "para_n_tokens_p": float(f"{p_lt:.4e}"),
        },
        "recto_to_verso_boundary_chaining": rv_res,
    }
    out_path = ROOT / "results/exp1025_stars_292_paragraphs_adjacent_chaining_vs_independent_entries.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    return out


if __name__ == "__main__":
    run_exp1025()
