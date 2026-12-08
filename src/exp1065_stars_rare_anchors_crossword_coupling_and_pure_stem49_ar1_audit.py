#!/usr/bin/env python3
"""
Exp1065 (Layer-4 Pivot — Stars Rare Stems & 33 Physical Anchors Cross-Word Affix Coupling
& Pure Top-50 vs Drop-e 49-Stem Hurwicz-Calibrated Within-Leaf AR(1) Audit):
In Exp1062, removing within-word orthographic co-occurrence collapsed Stars' Top-50 stem
wiring to 0/50 BH-FDR on Right-18 ZodiacSummer and 1/50 on Left-18 IndepAR1.

Here we complete the stem-layer audit in 2 parts:
  Part A (Rare Stems Rank 51+ & 33 Physical Anchors — Same-Word vs Strict Cross-Word Control):
    Tests whether pooled Rare Stems (Rank 51+) and the 33 Physical Anchors (Exp961) couple
    within leaves to Right-18 ZodiacSummer or Left-18 IndepAR1 AFTER excluding all target
    rare/anchor tokens from the paragraph's affix score! Also checks between-leaf (Mode 1 vs 2)
    vs strictly within-leaf!
  Part B (Pure Stem-Space Within-Leaf AR(1) — All Top-50 vs Drop-'e' 49-Stem vs Drop-Top5 45-Stem):
    Using ZERO affixes, tests whether Stars' pure stem space carries genuine Hurwicz-calibrated
    within-leaf AR(1) memory (2,000x within-leaf paragraph-order shuffles) once the single
    dominant carrier stem 'e' (or top-5 carriers) is removed!
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, pearsonr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings


def eval_pure_stem_ar1(raw_blocks: list[np.ndarray], n_perm: int = 2000, seed: int = 42) -> dict:
    """Hurwicz-calibrated pooled Lag-1 autocorrelation & leading AR(1) PC1 phi on pure stem matrices."""
    rng = np.random.default_rng(seed)
    dms = [V - V.mean(axis=0, keepdims=True) for V in raw_blocks]

    def pooled_cos1(mats):
        cs = []
        for M in mats:
            for i in range(len(M) - 1):
                na, nb = float(np.linalg.norm(M[i])), float(np.linalg.norm(M[i + 1]))
                if na > 1e-12 and nb > 1e-12:
                    cs.append(float(np.dot(M[i], M[i + 1]) / (na * nb)))
        return float(np.mean(cs))

    def pooled_trace_phi(mats):
        cov = sum(float(np.sum(M[:-1] * M[1:])) for M in mats)
        var = sum(float(np.sum(M * M)) for M in mats)
        return cov / max(1e-12, var)

    obs_c = pooled_cos1(dms)
    obs_p = pooled_trace_phi(dms)
    nc, np_ = [], []
    for _ in range(n_perm):
        shuf = [M[rng.permutation(len(M))] for M in dms]
        nc.append(pooled_cos1(shuf))
        np_.append(pooled_trace_phi(shuf))
    nc, np_ = np.array(nc), np.array(np_)

    # Also LOLO held-out AR(1) PC1 phi
    lolo_phis = []
    for idx in range(len(dms)):
        C1_tr = sum(0.5 * (dms[j][:-1].T @ dms[j][1:] + dms[j][1:].T @ dms[j][:-1]) for j in range(len(dms)) if j != idx)
        _, evecs = np.linalg.eigh(C1_tr)
        u1 = evecs[:, -1]
        proj = dms[idx] @ u1
        lolo_phis.append(float(np.dot(proj[:-1], proj[1:]) / max(1e-12, float(np.dot(proj, proj)))))

    return {
        "dim": int(raw_blocks[0].shape[1]),
        "lag1_cos_obs": round(obs_c, 4),
        "lag1_cos_hurwicz_null": round(float(nc.mean()), 4),
        "lag1_cos_excess": round(obs_c - float(nc.mean()), 4),
        "lag1_cos_z": round((obs_c - float(nc.mean())) / max(1e-12, float(nc.std())), 2),
        "lag1_cos_perm_p": float(f"{(np.sum(nc >= obs_c) + 1) / (n_perm + 1):.4e}"),
        "trace_phi_obs": round(obs_p, 4),
        "trace_phi_hurwicz_null": round(float(np_.mean()), 4),
        "trace_phi_excess": round(obs_p - float(np_.mean()), 4),
        "trace_phi_z": round((obs_p - float(np_.mean())) / max(1e-12, float(np_.std())), 2),
        "trace_phi_perm_p": float(f"{(np.sum(np_ >= obs_p) + 1) / (n_perm + 1):.4e}"),
        "lolo_pc1_heldout_phi": round(float(np.mean(lolo_phis)), 4),
    }


def run_exp1065() -> dict:
    print("=== Exp1065 (Layer-4 Pivot): Rare/Anchor Cross-Word Coupling & Pure Top-50 vs Drop-e 49-Stem AR(1) ===")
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
    top50_set = set(top50)
    t50_idx = {st: i for i, st in enumerate(top50)}

    r961 = json.loads((ROOT / "results/exp961_960exp_milestone_open_layer4_physical_anchor_crib_benchmark.json").read_text(encoding="utf-8"))
    anchors33 = {a["stem"] for a in r961["anchors"]}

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
            v = np.zeros(18)
            for w in ws_m:
                _, _, s = strip_with_rings(w, r1_s, r3_s)
                v[s_idx[s] if s in s_idx else s_idx[""]] += 1.0 / len(ws_m)
            z_vecs.append(v)
            z_decls.append(decl)
    Z_mat = np.array(z_vecs)
    z_decl = np.array(z_decls)
    zod_r = np.array([pearsonr(Z_mat[:, d], z_decl)[0] if Z_mat[:, d].std() > 1e-12 else 0.0 for d in range(18)])
    u_r18 = zod_r / max(1e-12, float(np.linalg.norm(zod_r)))

    # Parse Stars 11 full leaves
    fol_paras = defaultdict(list)
    cur = None
    for r in lines:
        if r.locus_class != "P" or r.section != "S":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.is_para_start_line or cur is None or cur["folio"] != r.folio:
            if cur is not None and len(cur["toks"]) >= 8:
                fol_paras[cur["folio"]].append(cur["toks"])
            cur = {"folio": r.folio, "toks": []}
        for w in ws:
            p, rem, s = strip_with_rings(w, r1_s, r3_s)
            cur["toks"].append((p_idx[p] if p in p_idx else p_idx[""], rem if rem else w, s_idx[s] if s in s_idx else s_idx[""]))
    if cur is not None and len(cur["toks"]) >= 8:
        fol_paras[cur["folio"]].append(cur["toks"])

    leaf_nums = sorted({int(re.search(r"(\d+)", f).group(1)) for f in fol_paras if int(re.search(r"(\d+)", f).group(1)) >= 103})
    leaves = [fol_paras[f"f{ln}r"] + fol_paras[f"f{ln}v"] for ln in leaf_nums if f"f{ln}r" in fol_paras and f"f{ln}v" in fol_paras]

    # Left-18 AR(1) PC1
    dms_p = []
    for pl in leaves:
        Vp = np.zeros((len(pl), 18))
        for i, toks in enumerate(pl):
            for pi, _, _ in toks:
                Vp[i, pi] += 1.0 / len(toks)
        dms_p.append(Vp - Vp.mean(axis=0, keepdims=True))
    C1_p = sum(0.5 * (M[:-1].T @ M[1:] + M[1:].T @ M[:-1]) for M in dms_p)
    _, vecs_p = np.linalg.eigh(C1_p)
    u_l18 = vecs_p[:, -1]
    if u_l18[p_idx[""]] < 0:
        u_l18 = -u_l18

    # Part A: Rare (Rank 51+) & 33 Anchors Same-Word vs Cross-Word coupling (Within-Leaf AND Between-Leaf!)
    part_a = {}
    for gname, pred in [
        ("Rare_Rank51plus", lambda st: st not in top50_set),
        ("Anchors_33", lambda st: st in anchors33),
        ("Rare_NonAnchor", lambda st: (st not in top50_set) and (st not in anchors33)),
    ]:
        wl_x, wl_rs, wl_rc, wl_ls, wl_lc = [], [], [], [], []
        all_x, all_rc = [], []
        for pl in leaves:
            fx, rs, rc, ls, lc = [], [], [], [], []
            for toks in pl:
                n_all = len(toks)
                n_g = sum(1 for _, st, _ in toks if pred(st))
                vr_a, vl_a, vr_o, vl_o, n_o = np.zeros(18), np.zeros(18), np.zeros(18), np.zeros(18), 0
                for pi, st, si in toks:
                    vr_a[si] += 1.0 / n_all
                    vl_a[pi] += 1.0 / n_all
                    if not pred(st):
                        vr_o[si] += 1.0
                        vl_o[pi] += 1.0
                        n_o += 1
                if n_o > 0:
                    vr_o /= n_o
                    vl_o /= n_o
                fx.append(n_g / n_all)
                rs.append(float(np.dot(vr_a, u_r18)))
                rc.append(float(np.dot(vr_o, u_r18)))
                ls.append(float(np.dot(vl_a, u_l18)))
                lc.append(float(np.dot(vl_o, u_l18)))
            all_x.extend(fx)
            all_rc.extend(rc)
            wl_x.extend(np.array(fx) - np.mean(fx))
            wl_rs.extend(np.array(rs) - np.mean(rs))
            wl_rc.extend(np.array(rc) - np.mean(rc))
            wl_ls.extend(np.array(ls) - np.mean(ls))
            wl_lc.extend(np.array(lc) - np.mean(lc))
        r_rs, p_rs = pearsonr(wl_x, wl_rs)
        r_rc, p_rc = pearsonr(wl_x, wl_rc)
        r_ls, p_ls = pearsonr(wl_x, wl_ls)
        r_lc, p_lc = pearsonr(wl_x, wl_lc)
        r_tot, p_tot = pearsonr(all_x, all_rc)
        part_a[gname] = {
            "total_crossword_r18_r": round(float(r_tot), 4),
            "total_crossword_r18_p": float(f"{p_tot:.3e}"),
            "within_leaf_r18_same_r": round(float(r_rs), 4),
            "within_leaf_r18_same_p": float(f"{p_rs:.3e}"),
            "within_leaf_r18_cross_r": round(float(r_rc), 4),
            "within_leaf_r18_cross_p": float(f"{p_rc:.3e}"),
            "within_leaf_l18_same_r": round(float(r_ls), 4),
            "within_leaf_l18_same_p": float(f"{p_ls:.3e}"),
            "within_leaf_l18_cross_r": round(float(r_lc), 4),
            "within_leaf_l18_cross_p": float(f"{p_lc:.3e}"),
        }
        print(
            f"  [Part A {gname:16s}] Total CrossR18 r={r_tot:+.3f} (p={p_tot:.2e}) | "
            f"WithinLeaf R18: same={r_rs:+.3f} -> cross={r_rc:+.3f} (p={p_rc:.2e}) | "
            f"L18: same={r_ls:+.3f} -> cross={r_lc:+.3f} (p={p_lc:.2e})"
        )

    # Part B: Pure Stem-Space Within-Leaf AR(1) (All Top-50 vs Drop 'e' 49-Stem vs Drop Top-5 45-Stem)
    raw_50 = []
    for pl in leaves:
        V = np.zeros((len(pl), 50))
        for i, toks in enumerate(pl):
            for _, st, _ in toks:
                if st in t50_idx:
                    V[i, t50_idx[st]] += 1.0 / len(toks)
        raw_50.append(V)

    e_idx = t50_idx["e"]
    mask_no_e = [i for i in range(50) if i != e_idx]
    mask_no_top5 = list(range(5, 50))

    part_b = {}
    for bname, cols in [
        ("Pure_Top50_Stems", list(range(50))),
        ("Drop_e_49_Stems", mask_no_e),
        ("Drop_Top5_45_Stems", mask_no_top5),
    ]:
        blks = [V[:, cols] for V in raw_50]
        res = eval_pure_stem_ar1(blks, n_perm=2000, seed=42)
        part_b[bname] = res
        print(
            f"  [Part B {bname:19s}] Lag1Cos exc={res['lag1_cos_excess']:+.4f} (z={res['lag1_cos_z']:+.2f}, p={res['lag1_cos_perm_p']:.2e}) | "
            f"TracePhi exc={res['trace_phi_excess']:+.4f} (z={res['trace_phi_z']:+.2f}, p={res['trace_phi_perm_p']:.2e}) | "
            f"LOLO PC1 phi={res['lolo_pc1_heldout_phi']:+.4f}"
        )

    out = {
        "experiment": "Exp1065",
        "title": "Stars Rare/33-Anchor Cross-Word Coupling & Pure Top-50 vs Drop-e 49-Stem Hurwicz-Calibrated AR(1)",
        "part_a_rare_and_anchor_crossword": part_a,
        "part_b_pure_stem_ar1": part_b,
    }
    out_path = ROOT / "results/exp1065_stars_rare_anchors_crossword_coupling_and_pure_stem49_ar1_audit.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    return out


if __name__ == "__main__":
    run_exp1065()
