#!/usr/bin/env python3
"""
Exp1056 (Layer-4 Pivot — Direct Axis Alignment: Stars Within-Leaf AR(1) Affix Axis
vs Stars Bifolium Mode 1<->2 Axis vs Zodiac 12-Month Solar Declination Axis):
In Exp1053, MS 408 Stars' persistent 13/36 affix AR(1) walk required an intrinsically smooth,
jump-free continuous state variable. Here we directly align the Stars within-leaf AR(1)
affix variation axes (PC1 & PC2, strictly within-leaf demeaned) against TWO concrete axes
already established in MS 408:
  1. Stars_Bifolium_Mode1_vs_Mode2: Between-leaf discrete Mode 1 (V:e/-edy) vs Mode 2 (V:a)
     axis across all 25 Stars folios (Exp988/989).
  2. Zodiac_12Month_SolarDecl:      Smooth continuous physical Solar Declination axis across
     all 12 Zodiac months on @Lz nymph labels (Exp754/764).

We test alignment in Left-18, Right-18, and Combined-36 affix spaces (cosine, Pearson r,
Spearman rho, 10,000x permutation p), AND test whether projecting Stars' within-leaf
trajectories onto the Bifolium-Mode axis vs its orthogonal complement carries the AR(1) memory!
Zero historical plaintext words are claimed.
"""
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings


def align_vectors(u: np.ndarray, v: np.ndarray, n_perm: int = 10000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    nu, nv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    cos = float(np.dot(u, v) / max(1e-12, nu * nv))
    r, pr = pearsonr(u, v)
    rho, prho = spearmanr(u, v)
    # 10,000x two-sided permutation test on |cos|
    abs_cos = abs(cos)
    ge = 0
    for _ in range(n_perm):
        vp = v[rng.permutation(len(v))]
        c = abs(float(np.dot(u, vp) / max(1e-12, nu * nv)))
        if c >= abs_cos:
            ge += 1
    p_perm = (ge + 1) / (n_perm + 1)
    return {
        "cos": round(cos, 4),
        "abs_cos": round(abs_cos, 4),
        "angle_deg": round(math.degrees(math.acos(min(1.0, max(-1.0, abs_cos)))), 1),
        "pearson_r": round(float(r), 4),
        "pearson_p": float(f"{pr:.4e}"),
        "spearman_rho": round(float(rho), 4),
        "spearman_p": float(f"{prho:.4e}"),
        "perm_p_2s": float(f"{p_perm:.4e}"),
    }


def run_exp1056() -> dict:
    print("=== Exp1056 (Layer-4 Pivot): Stars Within-Leaf AR(1) Axis vs Bifolium Mode 1/2 vs Zodiac Solar Declination ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    pref_list = sorted(list(r1_set), key=lambda x: (x == "", x))
    suf_list = sorted(list(r3_set), key=lambda x: (x == "", x))
    p_idx = {p: i for i, p in enumerate(pref_list)}
    s_idx = {s: i for i, s in enumerate(suf_list)}
    feat_names = [f"P:{p if p else 'NULL'}" for p in pref_list] + [f"S:{s if s else 'NULL'}" for s in suf_list]

    def vec36(ws: list[str]) -> np.ndarray:
        v = np.zeros(36)
        n = max(1, len(ws))
        for w in ws:
            p, _, s = strip_with_rings(w, r1_s, r3_s)
            v[p_idx[p] if p in p_idx else p_idx[""]] += 0.5 / n
            v[18 + (s_idx[s] if s in s_idx else s_idx[""])] += 0.5 / n
        return v

    # 1. Stars within-leaf demeaned paragraph trajectories (11 full leaves) & folio vectors (all Stars folios)
    fol_paras = defaultdict(list)
    fol_words = defaultdict(list)
    cur = None
    for r in lines:
        if r.locus_class != "P" or r.section != "S":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        fol_words[r.folio].extend(ws)
        if r.is_para_start_line or cur is None or cur["folio"] != r.folio:
            if cur is not None and len(cur["ws"]) >= 8:
                fol_paras[cur["folio"]].append(cur["ws"])
            cur = {"folio": r.folio, "ws": []}
        cur["ws"].extend(ws)
    if cur is not None and len(cur["ws"]) >= 8:
        fol_paras[cur["folio"]].append(cur["ws"])

    leaf_nums = sorted({int(re.search(r"(\d+)", f).group(1)) for f in fol_paras if int(re.search(r"(\d+)", f).group(1)) >= 103})
    dms = []
    for ln in leaf_nums:
        fr, fv = f"f{ln}r", f"f{ln}v"
        if fr not in fol_paras or fv not in fol_paras:
            continue
        pl = fol_paras[fr] + fol_paras[fv]
        V = np.array([vec36(ws) for ws in pl])
        dms.append(V - V.mean(axis=0, keepdims=True))

    # 2. Stars Bifolium Mode 1 vs Mode 2 axis (from Exp988/989 folio PC1 across all 25 Stars folios)
    stars_fols = sorted(fol_words.keys())
    F_mat = np.array([vec36(fol_words[f]) for f in stars_fols])
    F_dm = F_mat - F_mat.mean(axis=0, keepdims=True)
    _, _, Vt_fol = np.linalg.svd(F_dm, full_matrices=False)
    scores_fol = F_dm @ Vt_fol[0]
    # Orient Mode axis so S:edy is positive (Mode 1 = V:e/-edy pole)
    edy_col = 18 + s_idx["edy"]
    mode_axis_36 = Vt_fol[0].copy()
    if mode_axis_36[edy_col] < 0:
        mode_axis_36 = -mode_axis_36
        scores_fol = -scores_fol
    # Also compute explicit Mode1 - Mode2 mean difference vector
    m1_mask = scores_fol >= 0
    mode_diff_36 = F_mat[m1_mask].mean(axis=0) - F_mat[~m1_mask].mean(axis=0)

    # 3. Zodiac 12-Month Solar Declination axis on @Lz nymph labels (exact Exp754 month map)
    zodiac_months = [
        ("Pisces", ["f70v2"], -4.0),
        ("Aries", ["f70v1", "f71r"], +8.0),
        ("Taurus", ["f71v"], +18.0),
        ("Gemini", ["f72r1"], +23.0),
        ("Cancer", ["f72r2"], +21.5),
        ("Leo", ["f72r3"], +14.0),
        ("Virgo", ["f72v3"], +3.0),
        ("Libra", ["f72v2"], -8.5),
        ("Scorpio", ["f72v1"], -18.5),
        ("Sagittarius", ["f73r"], -23.0),
        ("Capricorn", ["f73v"], -21.0),
    ]
    z_vecs = []
    z_decls = []
    for _, fols, decl in zodiac_months:
        ws_m = []
        for r in lines:
            if r.folio in fols and r.locus_class == "L":
                ws_m.extend(t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word))
        if ws_m:
            z_vecs.append(vec36(ws_m))
            z_decls.append(decl)
    Z_mat = np.array(z_vecs)
    z_decl_arr = np.array(z_decls)
    zodiac_axis_36 = np.zeros(36)
    for d in range(36):
        if Z_mat[:, d].std() > 1e-12:
            r_d, _ = pearsonr(Z_mat[:, d], z_decl_arr)
            zodiac_axis_36[d] = float(r_d)

    # Evaluate alignment in Combined-36, Left-18, and Right-18
    out_spaces = {}
    for sname, sl in [("Combined_36", slice(0, 36)), ("Left_18", slice(0, 18)), ("Right_18", slice(18, 36))]:
        # Within-leaf AR(1) leading PC1 & PC2 from symmetrized Lag-1 cross-covariance
        C1 = sum(0.5 * (dm[:, sl][:-1].T @ dm[:, sl][1:] + dm[:, sl][1:].T @ dm[:, sl][:-1]) for dm in dms)
        _, evecs = np.linalg.eigh(C1)
        ar1_pc1 = evecs[:, -1]
        ar1_pc2 = evecs[:, -2]
        # Also standard within-leaf PCA PC1
        M_pool = np.vstack([dm[:, sl] for dm in dms])
        _, _, Vt_w = np.linalg.svd(M_pool, full_matrices=False)
        within_pca1 = Vt_w[0]

        m_ax = mode_diff_36[sl]
        z_ax = zodiac_axis_36[sl]

        # Project within-leaf trajectories onto Mode axis vs Orthogonal complement -> compare Lag-1 phi!
        m_unit = m_ax / max(1e-12, float(np.linalg.norm(m_ax)))
        c_on, v_on, c_ort, v_ort = 0.0, 0.0, 0.0, 0.0
        for dm in dms:
            M = dm[:, sl]
            proj = M @ m_unit
            orth = M - np.outer(proj, m_unit)
            c_on += float(np.dot(proj[:-1], proj[1:]))
            v_on += float(np.dot(proj, proj))
            c_ort += float(np.sum(orth[:-1] * orth[1:]))
            v_ort += float(np.sum(orth * orth))
        phi_on_mode = c_on / max(1e-12, v_on)
        phi_orth_mode = c_ort / max(1e-12, v_ort)
        var_share_on_mode = v_on / max(1e-12, v_on + v_ort)

        res_s = {
            "ar1_pc1_vs_bifolium_mode": align_vectors(ar1_pc1, m_ax),
            "ar1_pc2_vs_bifolium_mode": align_vectors(ar1_pc2, m_ax),
            "within_pca1_vs_bifolium_mode": align_vectors(within_pca1, m_ax),
            "ar1_pc1_vs_zodiac_decl": align_vectors(ar1_pc1, z_ax),
            "ar1_pc2_vs_zodiac_decl": align_vectors(ar1_pc2, z_ax),
            "bifolium_mode_vs_zodiac_decl": align_vectors(m_ax, z_ax),
            "within_leaf_phi_on_mode_axis": round(phi_on_mode, 4),
            "within_leaf_phi_orthogonal_to_mode": round(phi_orth_mode, 4),
            "within_leaf_var_share_on_mode_axis": round(var_share_on_mode, 4),
        }
        out_spaces[sname] = res_s
        print(
            f"  [{sname:11s}] AR1_PC1 vs BifolMode: |cos|={res_s['ar1_pc1_vs_bifolium_mode']['abs_cos']:.3f} "
            f"(angle={res_s['ar1_pc1_vs_bifolium_mode']['angle_deg']}°, p={res_s['ar1_pc1_vs_bifolium_mode']['perm_p_2s']:.2e}) | "
            f"AR1_PC1 vs ZodiacDecl: |cos|={res_s['ar1_pc1_vs_zodiac_decl']['abs_cos']:.3f} (p={res_s['ar1_pc1_vs_zodiac_decl']['perm_p_2s']:.2e}) | "
            f"BifolMode vs Zodiac: |cos|={res_s['bifolium_mode_vs_zodiac_decl']['abs_cos']:.3f} (p={res_s['bifolium_mode_vs_zodiac_decl']['perm_p_2s']:.2e}) | "
            f"phi(OnMode)={phi_on_mode:+.3f} vs phi(Orth)={phi_orth_mode:+.3f}"
        )

    out = {
        "experiment": "Exp1056",
        "title": "Direct Axis Alignment: Stars Within-Leaf AR(1) Axis vs Stars Bifolium Mode 1<->2 vs Zodiac 12-Month Solar Declination",
        "spaces": out_spaces,
    }
    out_path = ROOT / "results/exp1056_stars_within_leaf_ar1_vs_bifolium_mode_and_zodiac_axis_alignment.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    return out


if __name__ == "__main__":
    run_exp1056()
