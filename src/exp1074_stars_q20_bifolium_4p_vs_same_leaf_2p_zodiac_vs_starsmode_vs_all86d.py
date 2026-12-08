#!/usr/bin/env python3
"""
Exp1074 (Layer-4 Pivot — Stars Quire-20 4-Page Conjoint Bifolium vs 2-Page Same-Leaf R/V Reconciliation:
Continuous Zodiac Axis vs Stars-Native Mode 1/2 Axis vs Left-18 vs Full 86D & B=6 Power Audit):
In Exp1071, Stars_Q20 (n=23 folios, 6 bifolia, 12 leaves) showed NULL within-quire bifolium variance
on Right-18 ZodiacSummer (30.0%, p=0.524). Yet earlier discrete analyses noted 4-page bifolium mode
locking in Quire 20. This experiment directly reconciles the two:
  Part A (4-Representation Conjoint 4p vs Same-Leaf 2p vs Non-Conjoint BG Comparison on Q20):
    Evaluates ALL 23 Q20 folios (6 bifolia: f103/116, f104/115, f105/114, f106/113, f107/112, f108/111)
    across:
      1) Right18_ZodiacSummer (1D frozen @Lz axis),
      2) Right18_StarsMode_PC1 (1D Stars-native Right-18 PC1 & binary Mode 1/2),
      3) Left18_PC1 (1D Stars-native Left-18 PC1),
      4) Full All_86D (Right-18 + Left-18 + Top-50 multivariate cosine & PC1),
    plus Right_18 (18D), Left_18 (18D), Top_50 (50D) multivariate cosines with 5,000x leaf-block
    permutations testing H1 (R/V > BG), H2 (Conj > BG), and H3 (direct R/V - Conj difference!).
  Part B (Sheet-by-Sheet Audit of All 6 Q20 Bifolia & B=6 Statistical Power Simulation):
    Lists exact leaf scores & binary Mode 1/2 concordance for every single Q20 bifolium (B1..B6),
    and runs a 2,000x Monte Carlo power simulation on B=6 bifolia / 12 leaves across true bifolium
    variance shares (20%, 40%, 60%, 80%) to separate low-N power limitation from genuine 2p R/V
    dominance or partial-sheet 4p locking.
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings
from exp1068_herbalA_orthogonal_r18_scale_variance_decomp_and_confound_audit import (
    leaf_num,
    nested_variance_decomp,
)


def cosine_sim_matrix(X: np.ndarray) -> np.ndarray:
    Xc = X - X.mean(axis=0)
    norms = np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-12
    Xn = Xc / norms
    return Xn @ Xn.T


def q20_multivariate_3tier(fols, X, fmeta, n_perm=5000, seed=1074):
    S = cosine_sim_matrix(X)
    n = len(fols)
    leaves = [leaf_num(f) for f in fols]
    bifs = [fmeta[f].get("B", "?") for f in fols]

    def calc_means(leaf_bifs):
        rv_vals, cj_vals, bg_vals = [], [], []
        for i in range(n):
            for j in range(i + 1, n):
                if leaves[i] == leaves[j]:
                    rv_vals.append(S[i, j])
                elif leaf_bifs[leaves[i]] == leaf_bifs[leaves[j]]:
                    cj_vals.append(S[i, j])
                else:
                    bg_vals.append(S[i, j])
        return float(np.mean(rv_vals)), float(np.mean(cj_vals)), float(np.mean(bg_vals)), len(rv_vals), len(cj_vals), len(bg_vals)

    uniq_leaves = sorted(set(leaves))
    obs_leaf_bifs = {}
    for f, l, b in zip(fols, leaves, bifs):
        obs_leaf_bifs[l] = b

    obs_rv, obs_cj, obs_bg, n_rv, n_cj, n_bg = calc_means(obs_leaf_bifs)
    obs_rv_ex = obs_rv - obs_bg
    obs_cj_ex = obs_cj - obs_bg
    obs_rv_minus_cj = obs_rv - obs_cj

    rng = np.random.default_rng(seed)
    b_arr = np.array([obs_leaf_bifs[l] for l in uniq_leaves])
    # Leaf-block permutation: permute bifolium labels across the 12 physical leaves
    # (for R/V > BG, permute folio labels across all 23 folios; for Conj > BG and R/V - Conj, permute bifolium labels across 12 leaves!)
    ge_cj_bg = 0
    for _ in range(n_perm):
        bp = rng.permutation(b_arr)
        lb = {l: bp[k] for k, l in enumerate(uniq_leaves)}
        _, cj_p, bg_p, _, _, _ = calc_means(lb)
        if (cj_p - bg_p) >= obs_cj_ex:
            ge_cj_bg += 1

    # Within-bifolium 4-folio permutation for H3 (R/V > Conj):
    # Under H0 (a 4-page bifolium is uniform across its 4 pages), permuting folios INSIDE each bifolium
    # makes Same-Leaf R/V and Conjoint Diff-Leaf exchangeable!
    bif_to_fidxs = defaultdict(list)
    for idx_f, b in enumerate(bifs):
        bif_to_fidxs[b].append(idx_f)
    ge_rv_minus_cj = 0
    for _ in range(n_perm):
        perm = np.arange(n)
        for b, fidxs in bif_to_fidxs.items():
            perm[fidxs] = rng.permutation(fidxs)
        Sp = S[np.ix_(perm, perm)]
        rv_p_v, cj_p_v = [], []
        for i in range(n):
            for j in range(i + 1, n):
                if leaves[i] == leaves[j]:
                    rv_p_v.append(Sp[i, j])
                elif obs_leaf_bifs[leaves[i]] == obs_leaf_bifs[leaves[j]]:
                    cj_p_v.append(Sp[i, j])
        if (float(np.mean(rv_p_v)) - float(np.mean(cj_p_v))) >= obs_rv_minus_cj:
            ge_rv_minus_cj += 1

    # Folio-level permutation for R/V > BG
    ge_rv_bg = 0
    for _ in range(n_perm):
        perm = rng.permutation(n)
        Sp = S[np.ix_(perm, perm)]
        rv_p_vals, bg_p_vals = [], []
        for i in range(n):
            for j in range(i + 1, n):
                if leaves[i] == leaves[j]:
                    rv_p_vals.append(Sp[i, j])
                elif obs_leaf_bifs[leaves[i]] != obs_leaf_bifs[leaves[j]]:
                    bg_p_vals.append(Sp[i, j])
        if (float(np.mean(rv_p_vals)) - float(np.mean(bg_p_vals))) >= obs_rv_ex:
            ge_rv_bg += 1

    return {
        "n_rv_pairs": n_rv,
        "n_conjoint_pairs": n_cj,
        "n_nonconjoint_pairs": n_bg,
        "cos_same_leaf_rv": round(obs_rv, 4),
        "cos_conjoint_diff_leaf": round(obs_cj, 4),
        "cos_nonconjoint_bg": round(obs_bg, 4),
        "rv_minus_bg": round(obs_rv_ex, 4),
        "p_rv_gt_bg_folio_perm": float(f"{(ge_rv_bg + 1) / (n_perm + 1):.4e}"),
        "conjoint_minus_bg": round(obs_cj_ex, 4),
        "p_conjoint_gt_bg_leaf_perm": float(f"{(ge_cj_bg + 1) / (n_perm + 1):.4e}"),
        "rv_minus_conjoint": round(obs_rv_minus_cj, 4),
        "p_rv_gt_conjoint_within_bif_perm": float(f"{(ge_rv_minus_cj + 1) / (n_perm + 1):.4e}"),
    }


def simulate_b6_power(n_sim=2000, n_perm_inner=200, seed=10749):
    """Power of within-quire Bifolium-in-Quire leaf-block permutation at B=6 bifolia (12 leaves, 23 folios)."""
    rng = np.random.default_rng(seed)
    # 6 bifolia, 2 leaves each = 12 leaves; 11 leaves have 2 folios (r/v) and 1 leaf has 1 folio (f116r) -> 23 folios
    # Model: y_{b,l,s} = u_b + v_{b,l} + e_{b,l,s} where var(u_b) = f_bif, var(v_{b,l}) = (1 - f_bif)*0.6, var(e) = (1 - f_bif)*0.4
    leaf_bifs = np.repeat(np.arange(6), 2)
    results = {}
    for f_bif in [0.20, 0.40, 0.60, 0.80]:
        f_leaf = (1.0 - f_bif) * 0.6
        f_rv = (1.0 - f_bif) * 0.4
        n_sig = 0
        obs_shares = []
        for _ in range(n_sim):
            u = rng.normal(0, np.sqrt(f_bif), size=6)
            v = rng.normal(0, np.sqrt(f_leaf), size=12)
            # Leaf means (averaged over 2 folios for 11 leaves, 1 folio for leaf 11)
            leaf_means = np.empty(12)
            for l in range(12):
                k = 1 if l == 11 else 2
                leaf_means[l] = u[leaf_bifs[l]] + v[l] + rng.normal(0, np.sqrt(f_rv / k))
            gm = leaf_means.mean()
            ss_tot = float(np.sum((leaf_means - gm) ** 2)) + 1e-12
            # Observed bifolium share of leaf variance
            ss_bif = 0.0
            for b in range(6):
                bm = leaf_means[leaf_bifs == b].mean()
                ss_bif += 2.0 * (bm - gm) ** 2
            share_obs = ss_bif / ss_tot
            obs_shares.append(share_obs)
            # Exact / MC leaf-block permutation p
            ge = 0
            for _ in range(n_perm_inner):
                bp = rng.permutation(leaf_bifs)
                ss_p = 0.0
                for b in range(6):
                    bm = leaf_means[bp == b].mean()
                    ss_p += 2.0 * (bm - gm) ** 2
                if (ss_p / ss_tot) >= share_obs:
                    ge += 1
            if (ge + 1) / (n_perm_inner + 1) < 0.05:
                n_sig += 1
        results[f"true_bif_var_{int(f_bif*100)}pct"] = {
            "true_bif_var_share": f_bif,
            "mean_sample_bif_share_of_leaf_var": round(float(np.mean(obs_shares)), 4),
            "power_alpha_005": round(n_sig / n_sim, 4),
        }
    return results


def run_exp1074() -> dict:
    print("=== Exp1074 (Layer-4 Pivot): Stars Q20 4p Bifolium vs 2p R/V Reconciliation (Zodiac vs StarsMode vs 86D) & Power ===")
    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([pr for pr in r1_set if pr], key=len, reverse=True)
    r3_s = sorted([sf for sf in r3_set if sf], key=len, reverse=True)
    left_ring = sorted(list(r1_set), key=lambda x: (x == "", x))
    right_ring = sorted(list(r3_set), key=lambda x: (x == "", x))

    fol_toks = defaultdict(list)
    fol_sec = {}
    for rec in lines:
        if rec.locus_class == "P":
            f = rec.folio
            ws = [t.word for t in rec.tokens if re.match(r"^[a-z]+$", t.word)]
            fol_toks[f].extend(ws)
            fol_sec[f] = fmeta[f].get("I", "?")

    q20_fols = sorted(
        [f for f in fol_toks if fmeta[f].get("Q") == "T" and len(fol_toks[f]) >= 20],
        key=lambda f: (leaf_num(f), 0 if f.endswith("r") else 1),
    )
    if len(q20_fols) < 20:
        q20_fols = sorted(
            [f for f in fol_toks if fol_sec[f] == "S" and leaf_num(f) >= 103 and len(fol_toks[f]) >= 20],
            key=lambda f: (leaf_num(f), 0 if f.endswith("r") else 1),
        )

    # Top-50 stems in Q20
    q20_stems = Counter()
    for f in q20_fols:
        for w in fol_toks[f]:
            _, st, _ = strip_with_rings(w, r1_s, r3_s)
            q20_stems[st] += 1
    top50 = [s for s, _ in q20_stems.most_common(50)]

    n = len(q20_fols)
    X_r18 = np.zeros((n, len(right_ring)), dtype=float)
    X_l18 = np.zeros((n, len(left_ring)), dtype=float)
    X_t50 = np.zeros((n, 50), dtype=float)
    for i, f in enumerate(q20_fols):
        ws = fol_toks[f]
        nt = max(len(ws), 1)
        lc, rc, sc = Counter(), Counter(), Counter()
        for w in ws:
            p, st, s = strip_with_rings(w, r1_s, r3_s)
            lc[p] += 1
            rc[s] += 1
            sc[st] += 1
        for j, s in enumerate(right_ring):
            X_r18[i, j] = rc[s] / nt
        for j, p in enumerate(left_ring):
            X_l18[i, j] = lc[p] / nt
        for j, st in enumerate(top50):
            X_t50[i, j] = sc[st] / nt

    X_86 = np.hstack([X_r18, X_l18, X_t50])

    # 1D Axes: freeze Right-18 ZodiacSummer axis from @Lz labels (exact Exp1061/1071 definition)
    s_idx = {s: i for i, s in enumerate(right_ring)}
    zodiac_months = [
        ("Pisces", ["f70v2"], -4.0), ("Aries", ["f70v1", "f71r"], +8.0), ("Taurus", ["f71v"], +18.0),
        ("Gemini", ["f72r1"], +23.0), ("Cancer", ["f72r2"], +21.5), ("Leo", ["f72r3"], +14.0),
        ("Virgo", ["f72v3"], +3.0), ("Libra", ["f72v2"], -8.5), ("Scorpio", ["f72v1"], -18.5),
        ("Sagittarius", ["f73r"], -23.0), ("Capricorn", ["f73v"], -21.0),
    ]
    z_vecs, z_decls = [], []
    for _, zfs, decl in zodiac_months:
        ws_m = [t.word for r in lines if r.folio in zfs and r.locus_class == "L" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if ws_m:
            vz = np.zeros(len(right_ring))
            for w in ws_m:
                _, _, sf = strip_with_rings(w, r1_s, r3_s)
                vz[s_idx[sf] if sf in s_idx else s_idx[""]] += 1.0 / len(ws_m)
            z_vecs.append(vz)
            z_decls.append(decl)
    Z_mat = np.array(z_vecs)
    Z_c = Z_mat - Z_mat.mean(axis=0)
    _, _, Vt_z = np.linalg.svd(Z_c, full_matrices=False)
    z_vec = Vt_z[0].copy()
    if float(pearsonr(Z_c @ z_vec, z_decls)[0]) < 0:
        z_vec = -z_vec
    sc_zodiac_pc1 = (X_r18 - X_r18.mean(axis=0)) @ z_vec
    z_decl = np.array(z_decls)
    u_zod_decl = np.array([pearsonr(Z_mat[:, d], z_decl)[0] if Z_mat[:, d].std() > 1e-12 else 0.0 for d in range(len(right_ring))])
    u_zod_decl /= max(1e-12, float(np.linalg.norm(u_zod_decl)))
    sc_zodiac_decl = (X_r18 - X_r18.mean(axis=0)) @ u_zod_decl
    sc_zodiac = sc_zodiac_pc1

    # Stars-native Right-18 PC1 (Mode 1/2 axis)
    Xr_c = X_r18 - X_r18.mean(axis=0)
    _, _, Vt_r = np.linalg.svd(Xr_c, full_matrices=False)
    sc_r18_mode = Xr_c @ Vt_r[0]
    if float(pearsonr(sc_r18_mode, sc_zodiac)[0]) < 0:
        sc_r18_mode = -sc_r18_mode

    # Stars-native Left-18 PC1
    Xl_c = X_l18 - X_l18.mean(axis=0)
    _, _, Vt_l = np.linalg.svd(Xl_c, full_matrices=False)
    sc_l18_pc1 = Xl_c @ Vt_l[0]

    # Stars-native All-86D PC1 (standardized by block variance or raw freq)
    X86_c = X_86 - X_86.mean(axis=0)
    _, _, Vt_86 = np.linalg.svd(X86_c, full_matrices=False)
    sc_86_pc1 = X86_c @ Vt_86[0]
    if float(pearsonr(sc_86_pc1, sc_r18_mode)[0]) < 0:
        sc_86_pc1 = -sc_86_pc1

    r_zod_vs_mode = float(pearsonr(sc_zodiac, sc_r18_mode)[0])
    r_mode_vs_86 = float(pearsonr(sc_r18_mode, sc_86_pc1)[0])

    part_a_1d = {}
    for name, arr in [
        ("Right18_ZodiacDeclCorr_Exp1071_1D", sc_zodiac_decl),
        ("Right18_ZodiacPC1_1D", sc_zodiac_pc1),
        ("Right18_StarsMode_PC1_1D", sc_r18_mode),
        ("Left18_StarsPC1_1D", sc_l18_pc1),
        ("All86D_StarsPC1_1D", sc_86_pc1),
    ]:
        vd = nested_variance_decomp(q20_fols, {f: float(arr[i]) for i, f in enumerate(q20_fols)}, fmeta, n_perm=5000, seed=10741)
        part_a_1d[name] = vd
        print(
            f"  [1D {name:25s}] Bif={vd['pct_within_quire_between_bifolium']:5.1f}% (p={vd['within_quire_bifolium_perm_p']:.4f}) | "
            f"Leaf={vd['pct_within_bifolium_between_leaf']:5.1f}% | R/V={vd['pct_within_leaf_rv']:4.1f}% | "
            f"Conj_r={vd['conjoint_quire_demeaned_r']:+.3f} (p={vd['conjoint_quire_demeaned_p']:.3f}) | R/V_r={vd['same_leaf_rv_r']:+.3f} (p={vd['same_leaf_rv_p']:.3f})"
        )

    part_a_mv = {}
    for name, Xm in [
        ("Right_18", X_r18),
        ("Left_18", X_l18),
        ("Top_50", X_t50),
        ("All_86D", X_86),
    ]:
        res = q20_multivariate_3tier(q20_fols, Xm, fmeta, n_perm=5000, seed=10742)
        part_a_mv[name] = res
        print(
            f"  [MV {name:10s}] R/V={res['cos_same_leaf_rv']:+.4f} (p={res['p_rv_gt_bg_folio_perm']:.4f}) | "
            f"Conj={res['cos_conjoint_diff_leaf']:+.4f} (p={res['p_conjoint_gt_bg_leaf_perm']:.4f}) | "
            f"BG={res['cos_nonconjoint_bg']:+.4f} | R/V-Conj={res['rv_minus_conjoint']:+.4f} (p={res['p_rv_gt_conjoint_within_bif_perm']:.4f})"
        )

    # Part B: Sheet-by-Sheet Audit of all 6 Q20 Bifolia
    by_bif = defaultdict(lambda: defaultdict(list))
    for i, f in enumerate(q20_fols):
        b = fmeta[f].get("B", "?")
        l = leaf_num(f)
        by_bif[b][l].append((f, float(sc_zodiac[i]), float(sc_r18_mode[i]), float(sc_86_pc1[i])))

    sheet_audit = []
    n_mode_concordant_sheets = 0
    n_zod_concordant_sheets = 0
    for b in sorted(by_bif.keys(), key=lambda x: int(x) if str(x).isdigit() else 99):
        l_entries = []
        for l in sorted(by_bif[b].keys()):
            recs = by_bif[b][l]
            zm = float(np.mean([r[1] for r in recs]))
            mm = float(np.mean([r[2] for r in recs]))
            a86 = float(np.mean([r[3] for r in recs]))
            l_entries.append({
                "leaf": f"f{l}",
                "folios": [r[0] for r in recs],
                "zodiac_mean": round(zm, 4),
                "stars_mode_mean": round(mm, 4),
                "all86d_pc1_mean": round(a86, 4),
                "stars_mode_sign": "+" if mm >= 0 else "-",
                "zodiac_sign": "+" if zm >= 0 else "-",
            })
        if len(l_entries) == 2:
            mode_same = l_entries[0]["stars_mode_sign"] == l_entries[1]["stars_mode_sign"]
            zod_same = l_entries[0]["zodiac_sign"] == l_entries[1]["zodiac_sign"]
            if mode_same:
                n_mode_concordant_sheets += 1
            if zod_same:
                n_zod_concordant_sheets += 1
        else:
            mode_same, zod_same = None, None
        sheet_audit.append({
            "bifolium_B": b,
            "leaves": l_entries,
            "stars_mode_sign_concordant": mode_same,
            "zodiac_sign_concordant": zod_same,
        })
        if len(l_entries) == 2:
            print(
                f"  [Sheet B={b}] {l_entries[0]['leaf']} (mode={l_entries[0]['stars_mode_mean']:+.3f}, zod={l_entries[0]['zodiac_mean']:+.3f}) <-> "
                f"{l_entries[1]['leaf']} (mode={l_entries[1]['stars_mode_mean']:+.3f}, zod={l_entries[1]['zodiac_mean']:+.3f}) | "
                f"ModeSame={mode_same}, ZodSame={zod_same}"
            )

    power_sim = simulate_b6_power(n_sim=2000, n_perm_inner=200, seed=10749)
    print("  [Part B Power Simulation B=6 bifolia / 12 leaves]:")
    for k, v_p in power_sim.items():
        print(f"    {k}: mean_obs_share={v_p['mean_sample_bif_share_of_leaf_var']:.3f}, power(alpha=0.05)={v_p['power_alpha_005']:.3f}")

    out = {
        "experiment": "Exp1074",
        "title": "Stars Quire-20 4p Conjoint Bifolium vs 2p Same-Leaf R/V Reconciliation (Zodiac vs StarsMode vs 86D) & B=6 Power Audit",
        "sample_counts": {
            "n_folios": len(q20_fols),
            "n_bifolia": len(by_bif),
            "n_leaves": sum(len(v_l) for v_l in by_bif.values()),
            "folios": q20_fols,
            "pearson_r_zodiac_vs_starsmode": round(r_zod_vs_mode, 4),
            "pearson_r_starsmode_vs_all86d_pc1": round(r_mode_vs_86, 4),
        },
        "part_a_1d_axes": part_a_1d,
        "part_a_multivariate_cosines": part_a_mv,
        "part_b_sheet_by_sheet_audit": {
            "n_sheets": len(sheet_audit),
            "n_stars_mode_sign_concordant": n_mode_concordant_sheets,
            "n_zodiac_sign_concordant": n_zod_concordant_sheets,
            "sheets": sheet_audit,
        },
        "part_b_power_simulation_b6": power_sim,
    }
    out_path = ROOT / "results/exp1074_stars_q20_bifolium_4p_vs_same_leaf_2p_zodiac_vs_starsmode_vs_all86d.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")
    return out


if __name__ == "__main__":
    run_exp1074()
