#!/usr/bin/env python3
"""
Exp1066 (Layer-4 Pivot — Anatomy of Herbal-A's Currier-A Bifolium 2-Mode Axis:
3-Dial Decomposition, Currier-B Axis Comparison, Pharma Transfer & 16D Visual/Quire Audit):
In Exp1061, the frozen Zodiac Summer/Winter Right-18 axis governed ALL Currier B bimodal
sections (Herbal-B AUROC=0.969, Stars AUROC=0.807), whereas Herbal-A (95 folios, all Scribe 1,
40/42 same-leaf lock) was 100% orthogonal NULL (AUROC=0.541, p=0.499).

Here we dissect Herbal-A's Currier-A bifolium 2-mode axis across 3 fronts:
  Part A (3-Dial Decomposition & Alignment with Currier B Axes):
    Quantifies how much of Herbal-A's K=2 mode lives in Left-18, Top-50, and Right-18 (AUROC &
    top opposing drivers), and directly aligns Herbal-A's Left-18 and Right-18 mode axes with
    Currier B's frozen axes (ZodiacSummer, StarsMode, Stars Left-18 IndepAR1).
  Part B (Currier-A Pharma Transfer):
    Projects Pharma (f88-f102) folios & paragraphs onto Herbal-A's frozen K=2 mode axis,
    testing (1) whether Pharma's own folio PC1 aligns with Herbal-A's mode axis, (2) where
    Pharma sits on Herbal-A's axis (Mode 1 vs Mode 2 bridge), and (3) whether Pharma paragraphs
    show Hurwicz-calibrated AR(1) memory along Herbal-A's axis!
  Part C (16D Botanical Visual Features & Quire/Folio Physical Order):
    Tests all 16 botanical visual features (BH-FDR m=16) AND physical Quire/folio order
    against Herbal-A's continuous K=2 mode score!
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import kruskal, mannwhitneyu, pearsonr, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings
from exp1056_stars_within_leaf_ar1_vs_bifolium_mode_and_zodiac_axis_alignment import align_vectors
from exp1063_balneo_zodiac_vs_stars_mode_suffix_decomposition_and_hurwicz_audit import eval_axis_hurwicz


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


def run_exp1066() -> dict:
    print("=== Exp1066 (Layer-4 Pivot): Herbal-A Bifolium 2-Mode Anatomy, Pharma Transfer & 16D Visual/Quire Audit ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    pref_list = sorted(list(r1_set), key=lambda x: (x == "", x))
    suf_list = sorted(list(r3_set), key=lambda x: (x == "", x))
    p_idx = {p: i for i, p in enumerate(pref_list)}
    s_idx = {s: i for i, s in enumerate(suf_list)}
    p_names = [p if p else "<NULL>" for p in pref_list]
    s_names = [s if s else "<NULL>" for s in suf_list]

    stem_cnt = Counter()
    for w in all_p_ws:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        stem_cnt[rem if rem else w] += 1
    top50 = [st for st, _ in stem_cnt.most_common(50)]
    t50_idx = {st: i for i, st in enumerate(top50)}

    def vec_parts(ws: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        vl, vt, vr = np.zeros(18), np.zeros(50), np.zeros(18)
        n = max(1, len(ws))
        for w in ws:
            p, rem, s = strip_with_rings(w, r1_s, r3_s)
            vl[p_idx[p] if p in p_idx else p_idx[""]] += 1.0 / n
            vr[s_idx[s] if s in s_idx else s_idx[""]] += 1.0 / n
            st = rem if rem else w
            if st in t50_idx:
                vt[t50_idx[st]] += 1.0 / n
        return vl, vt, vr, np.concatenate([vl, vt, vr])

    # Collect Herbal-A, Pharma, Stars
    ha_ws, ph_ws, st_ws = defaultdict(list), defaultdict(list), defaultdict(list)
    ha_quire = {}
    ph_paras = defaultdict(list)
    st_paras = defaultdict(list)
    cur = None
    for r in lines:
        if r.locus_class != "P":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.section == "H" and r.language == "A":
            ha_ws[r.folio].extend(ws)
            ha_quire[r.folio] = r.quire
        elif r.section == "P":
            ph_ws[r.folio].extend(ws)
            if r.is_para_start_line or cur is None or cur["folio"] != r.folio:
                if cur is not None and cur["sec"] == "P" and len(cur["ws"]) >= 8:
                    ph_paras[cur["folio"]].append(cur["ws"])
                cur = {"folio": r.folio, "sec": "P", "ws": []}
            cur["ws"].extend(ws)
        elif r.section == "S":
            st_ws[r.folio].extend(ws)
            if r.is_para_start_line or cur is None or cur["folio"] != r.folio:
                if cur is not None and cur["sec"] == "S" and len(cur["ws"]) >= 8:
                    st_paras[cur["folio"]].append(cur["ws"])
                cur = {"folio": r.folio, "sec": "S", "ws": []}
            cur["ws"].extend(ws)
    if cur is not None and len(cur["ws"]) >= 8:
        (ph_paras if cur["sec"] == "P" else st_paras)[cur["folio"]].append(cur["ws"])

    # Build Herbal-A K=2 mode axis (86D PCA PC1 on all 95 Herbal-A folios)
    ha_fols = sorted(f for f in ha_ws if len(ha_ws[f]) >= 20)
    ha_parts = [vec_parts(ha_ws[f]) for f in ha_fols]
    L_ha = np.array([x[0] for x in ha_parts])
    T_ha = np.array([x[1] for x in ha_parts])
    R_ha = np.array([x[2] for x in ha_parts])
    C_ha = np.array([x[3] for x in ha_parts])
    C_ha_mu = C_ha.mean(axis=0)
    C_ha_dm = C_ha - C_ha_mu
    _, _, Vt_ha = np.linalg.svd(C_ha_dm, full_matrices=False)
    u_ha_86 = Vt_ha[0].copy()
    ha_pc1 = C_ha_dm @ u_ha_86
    # Orient so Mode B (Currier-B-leaning / Pharma-bridge mode) is POSITIVE: S:y or S:ol
    if np.mean(R_ha[ha_pc1 >= 0, s_idx["y"]]) < np.mean(R_ha[ha_pc1 < 0, s_idx["y"]]):
        u_ha_86 = -u_ha_86
        ha_pc1 = -ha_pc1
    m_pos = ha_pc1 >= 0

    ha_l_diff = L_ha[m_pos].mean(axis=0) - L_ha[~m_pos].mean(axis=0)
    ha_t_diff = T_ha[m_pos].mean(axis=0) - T_ha[~m_pos].mean(axis=0)
    ha_r_diff = R_ha[m_pos].mean(axis=0) - R_ha[~m_pos].mean(axis=0)

    # Dial-specific AUROCs on Herbal-A's K=2 label
    dial_aurocs = {}
    for dname, M_d, d_vec in [("Left_18", L_ha, ha_l_diff), ("Top_50", T_ha, ha_t_diff), ("Right_18", R_ha, ha_r_diff)]:
        sc = (M_d - M_d.mean(axis=0)) @ (d_vec / max(1e-12, float(np.linalg.norm(d_vec))))
        u_st, p_mw = mannwhitneyu(sc[m_pos], sc[~m_pos], alternative="two-sided")
        auroc = max(u_st / (np.sum(m_pos) * np.sum(~m_pos)), 1.0 - u_st / (np.sum(m_pos) * np.sum(~m_pos)))
        r_d, p_d = pearsonr(sc, ha_pc1)
        dial_aurocs[dname] = {"auroc": round(float(auroc), 4), "mw_p": float(f"{p_mw:.3e}"), "r_with_86d_pc1": round(abs(float(r_d)), 4)}
        print(f"  [Part A Dial {dname:8s}] AUROC={auroc:.3f} (MW p={p_mw:.2e}) | |r| with 86D PC1 = {abs(r_d):.3f}")

    top_l = sorted([(p_names[i], round(float(ha_l_diff[i]), 4)) for i in range(18)], key=lambda x: -abs(x[1]))[:5]
    top_r = sorted([(s_names[i], round(float(ha_r_diff[i]), 4)) for i in range(18)], key=lambda x: -abs(x[1]))[:5]
    top_t = sorted([(top50[i], round(float(ha_t_diff[i]), 4)) for i in range(50)], key=lambda x: -abs(x[1]))[:5]
    print(f"    Top Left-18 drivers : {top_l}")
    print(f"    Top Right-18 drivers: {top_r}")
    print(f"    Top Top-50 drivers  : {top_t}")

    # Align Herbal-A Left-18 & Right-18 with Currier B frozen axes (ZodiacSummer, StarsMode, Stars Left-18 AR1)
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
            z_vecs.append(vec_parts(ws_m)[2])
            z_decls.append(decl)
    Z_mat = np.array(z_vecs)
    u_zod = np.array([pearsonr(Z_mat[:, d], np.array(z_decls))[0] if Z_mat[:, d].std() > 1e-12 else 0.0 for d in range(18)])

    F_s = np.array([vec_parts(st_ws[f])[2] for f in sorted(st_ws)])
    F_s_dm = F_s - F_s.mean(axis=0)
    _, _, Vt_s = np.linalg.svd(F_s_dm, full_matrices=False)
    u_st_mode = Vt_s[0]

    leaf_nums = sorted({int(re.search(r"(\d+)", f).group(1)) for f in st_paras if int(re.search(r"(\d+)", f).group(1)) >= 103})
    dms_st_l = []
    for ln in leaf_nums:
        fr, fv = f"f{ln}r", f"f{ln}v"
        if fr in st_paras and fv in st_paras:
            Vp = np.array([vec_parts(ws)[0] for ws in (st_paras[fr] + st_paras[fv])])
            dms_st_l.append(Vp - Vp.mean(axis=0, keepdims=True))
    C1_st_l = sum(0.5 * (M[:-1].T @ M[1:] + M[1:].T @ M[:-1]) for M in dms_st_l)
    _, ev_l = np.linalg.eigh(C1_st_l)
    u_st_l18 = ev_l[:, -1]

    align_cb = {
        "HA_Right18_vs_ZodiacSummer": align_vectors(ha_r_diff, u_zod),
        "HA_Right18_vs_StarsMode": align_vectors(ha_r_diff, u_st_mode),
        "HA_Left18_vs_StarsLeft18AR1": align_vectors(ha_l_diff, u_st_l18),
    }
    for k, d in align_cb.items():
        print(f"  [Part A Align] {k:28s}: |cos|={d['abs_cos']:.3f} (angle={d['angle_deg']}°, p={d['perm_p_2s']:.2e})")

    # Part B: Currier-A Pharma Transfer
    ph_fols = sorted(f for f in ph_ws if len(ph_ws[f]) >= 20)
    C_ph = np.array([vec_parts(ph_ws[f])[3] for f in ph_fols])
    ph_on_ha = (C_ph - C_ha_mu) @ u_ha_86
    C_ph_dm = C_ph - C_ph.mean(axis=0, keepdims=True)
    _, _, Vt_ph = np.linalg.svd(C_ph_dm, full_matrices=False)
    ph_pc1 = C_ph_dm @ Vt_ph[0]
    r_ph_ha, p_ph_ha = pearsonr(ph_pc1, ph_on_ha)
    u_ph_cos = abs(float(np.dot(Vt_ph[0], u_ha_86)))

    ph_para_blks = [np.array([vec_parts(ws)[3] for ws in pl]) for _, pl in sorted(ph_paras.items()) if len(pl) >= 3]
    ph_hurw = eval_axis_hurwicz(ph_para_blks, u_ha_86, n_perm=2000, seed=42)
    part_b = {
        "n_pharma_folios": len(ph_fols),
        "pharma_mean_on_ha_axis": round(float(ph_on_ha.mean()), 4),
        "ha_mode_pos_mean": round(float(ha_pc1[m_pos].mean()), 4),
        "ha_mode_neg_mean": round(float(ha_pc1[~m_pos].mean()), 4),
        "pharma_pc1_vs_ha_axis_abs_cos": round(u_ph_cos, 4),
        "pharma_pc1_vs_ha_proj_abs_r": round(abs(float(r_ph_ha)), 4),
        "pharma_pc1_vs_ha_proj_p": float(f"{p_ph_ha:.4e}"),
        "pharma_para_hurwicz_on_ha_axis": ph_hurw["folio_demean_on"],
    }
    print(
        f"  [Part B Pharma n={len(ph_fols)}] mean={part_b['pharma_mean_on_ha_axis']:+.4f} (HA +mode={part_b['ha_mode_pos_mean']:+.4f} / -mode={part_b['ha_mode_neg_mean']:+.4f}) | "
        f"Pharma PC1 vs HA |r|={part_b['pharma_pc1_vs_ha_proj_abs_r']:.3f} (p={p_ph_ha:.2e}) | "
        f"Para HurwExc={ph_hurw['folio_demean_on']['hurwicz_excess_phi']:+.3f} (p={ph_hurw['folio_demean_on']['perm_p']:.2e})"
    )

    # Part C: Herbal-A 2 Modes vs 16D Botanical Visual Features & Quire/Folio Order
    vis_data = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))
    feat16 = vis_data["feature_names_16d"]
    vis_fols = vis_data["folios"]
    matched = [(f, float(pc)) for f, pc in zip(ha_fols, ha_pc1) if f in vis_fols and "features_16d" in vis_fols[f]]
    pc_m = np.array([x[1] for x in matched])
    vis_rows, p_vis = [], []
    for fn in feat16:
        fv = np.array([float(vis_fols[f]["features_16d"][fn]) for f, _ in matched])
        rho, pv = spearmanr(pc_m, fv)
        p_vis.append(float(pv))
        vis_rows.append({"feature": fn, "spearman_rho": round(float(rho), 4), "p": float(f"{pv:.3e}")})
    q_vis = bh_fdr(p_vis)
    for row, qv in zip(vis_rows, q_vis):
        row["q_bh"] = qv
    n_vis_sig = sum(1 for r in vis_rows if r["q_bh"] < 0.05)

    # Folio order & Quire Kruskal-Wallis
    fnums = [int(re.search(r"(\d+)", f).group(1)) for f in ha_fols]
    r_ord, p_ord = spearmanr(fnums, ha_pc1)
    by_q = defaultdict(list)
    for f, pc in zip(ha_fols, ha_pc1):
        by_q[ha_quire[f]].append(float(pc))
    q_groups = [v for v in by_q.values() if len(v) >= 3]
    _, p_q_kw = kruskal(*q_groups) if len(q_groups) >= 2 else (0.0, 1.0)
    top_v = sorted(vis_rows, key=lambda x: x["p"])[0]
    print(f"  [Part C Visuals n={len(matched)}] BH-FDR={n_vis_sig}/16 (best: {top_v['feature']} rho={top_v['spearman_rho']:+.3f}, q={top_v['q_bh']:.2e})")
    print(f"  [Part C Quire/Order] Folio-num rho={r_ord:+.3f} (p={p_ord:.2e}) | Quire KW p={p_q_kw:.2e}")

    out = {
        "experiment": "Exp1066",
        "title": "Herbal-A Currier-A Bifolium 2-Mode Anatomy: 3-Dial Breakdown, Pharma Transfer & 16D Visual/Quire Audit",
        "part_a_3dial_anatomy": {
            "dial_aurocs": dial_aurocs,
            "top_left18": top_l,
            "top_right18": top_r,
            "top_top50": top_t,
            "currierB_axis_alignments": align_cb,
        },
        "part_b_pharma_transfer": part_b,
        "part_c_visuals_and_quire": {
            "n_visual_folios": len(matched),
            "n_visual_bh_fdr_005": n_vis_sig,
            "min_visual_q": min(q_vis),
            "top5_visuals": sorted(vis_rows, key=lambda x: x["p"])[:5],
            "folio_order_rho": round(float(r_ord), 4),
            "folio_order_p": float(f"{p_ord:.4e}"),
            "quire_kruskal_p": float(f"{p_q_kw:.4e}"),
        },
    }
    out_path = ROOT / "results/exp1066_herbalA_bimodal_3dial_anatomy_pharma_transfer_and_visual_quire_audit.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    return out


if __name__ == "__main__":
    run_exp1066()
