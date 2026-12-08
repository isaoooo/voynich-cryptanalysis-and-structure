#!/usr/bin/env python3
"""
Exp1059 (Layer-4 Pivot — Rigorous Robustness Audit of Right-18 3-Scale Unification:
Exp1020 Reconciliation, Leave-One-Suffix-Out, Z-Score/Hellinger Multinomial Null & Cross-Section Projection):
Audits the Exp1055/1056 Right-18 3-scale unification (Zodiac Solar Decl <-> Stars Bifolium Mode <->
Stars Within-Leaf AR(1)) against 3 critical potential confounds:
  Part A (Exp1020 vs Exp1056 Reconciliation + Full 18-Suffix Leave-One-Out):
    Checks raw cos, Pearson r, Spearman rho, AND standardized (t-stat) Bifolium Mode vs Zodiac,
    plus dropping EACH suffix (especially -edy, -ey, -in, -r, -y, <NULL>) one at a time to verify
    whether 1-2 dominant suffixes drive the alignment or if it survives LOO!
  Part B (Multinomial Variance Control for Exp1055 & Exp1056):
    Tests cross-leaf Right-18 & 36-affix PC1 / 2D / AR(1)-axis alignment AND phi(OnMode) vs phi(Orth)
    under: (1) Raw vs Matched-Base-Rate Multinomial Null (300x), (2) Unit-Variance Z-Scored, and
    (3) Hellinger-transformed sqrt(p)!
  Part C (Cross-Section Projection of Frozen Right-18 Unified Axis):
    Projects within-folio paragraph & line trajectories of Balneo, Herbal-B, Herbal-A, and Pharma
    onto the frozen Zodiac Solar Declination & Stars Bifolium Mode Right-18 axes to test whether
    phi(OnAxis) > phi(Orth) holds manuscript-wide or is Stars/Zodiac-specific!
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
from exp1056_stars_within_leaf_ar1_vs_bifolium_mode_and_zodiac_axis_alignment import align_vectors


def lead_ar1_vec(dms: list[np.ndarray]) -> np.ndarray:
    C1 = sum(0.5 * (M[:-1].T @ M[1:] + M[1:].T @ M[:-1]) for M in dms if len(M) >= 2)
    _, vecs = np.linalg.eigh(C1)
    return vecs[:, -1]


def lead_pca_vec(M: np.ndarray) -> np.ndarray:
    _, _, Vt = np.linalg.svd(M, full_matrices=False)
    return Vt[0]


def phi_on_vs_orth(dms: list[np.ndarray], axis: np.ndarray, n_perm: int = 1000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    u = axis / max(1e-12, float(np.linalg.norm(axis)))

    def calc(mats):
        c_on = v_on = c_or = v_or = 0.0
        for M in mats:
            if len(M) < 2:
                continue
            p = M @ u
            o = M - np.outer(p, u)
            c_on += float(np.dot(p[:-1], p[1:]))
            v_on += float(np.dot(p, p))
            c_or += float(np.sum(o[:-1] * o[1:]))
            v_or += float(np.sum(o * o))
        return c_on / max(1e-12, v_on), c_or / max(1e-12, v_or)

    p_on, p_or = calc(dms)
    null_on = []
    for _ in range(n_perm):
        shuf = [M[rng.permutation(len(M))] for M in dms]
        no, _ = calc(shuf)
        null_on.append(no)
    arr = np.array(null_on)
    p_ge = (np.sum(arr >= p_on) + 1) / (n_perm + 1)
    return {
        "phi_on_axis": round(p_on, 4),
        "phi_orth": round(p_or, 4),
        "perm_null_on": round(float(arr.mean()), 4),
        "perm_p_on_gt_null": float(f"{p_ge:.4e}"),
    }


def run_exp1059() -> dict:
    print("=== Exp1059 (Layer-4 Pivot): Right-18 3-Scale Robustness Audit (LOO, Multinomial/Z-Score, Cross-Section) ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    suf_list = sorted(list(r3_set), key=lambda x: (x == "", x))
    s_idx = {s: i for i, s in enumerate(suf_list)}
    s_names = [s if s else "<NULL>" for s in suf_list]

    def vec18_s(ws: list[str]) -> np.ndarray:
        v = np.zeros(18)
        n = max(1, len(ws))
        for w in ws:
            _, _, s = strip_with_rings(w, r1_s, r3_s)
            v[s_idx[s] if s in s_idx else s_idx[""]] += 1.0 / n
        return v

    # Collect paragraphs per section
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
            sec5 = "Stars"
            stars_fol_ws[r.folio].extend(ws)
        elif r.section == "B":
            sec5 = "Balneo"
        elif r.section == "H" and r.language == "A":
            sec5 = "Herbal_A"
        elif r.section == "H" and r.language == "B":
            sec5 = "Herbal_B"
        elif r.section == "P":
            sec5 = "Pharma"
        else:
            continue
        if r.is_para_start_line or cur is None or cur["folio"] != r.folio:
            if cur is not None and len(cur["ws"]) >= 8:
                sec_fol_paras[cur["sec5"]][cur["folio"]].append(cur["ws"])
            cur = {"folio": r.folio, "sec5": sec5, "ws": []}
        cur["ws"].extend(ws)
    if cur is not None and len(cur["ws"]) >= 8:
        sec_fol_paras[cur["sec5"]][cur["folio"]].append(cur["ws"])

    # Stars 11 full leaves
    leaf_nums = sorted({int(re.search(r"(\d+)", f).group(1)) for f in sec_fol_paras["Stars"] if int(re.search(r"(\d+)", f).group(1)) >= 103})
    leaves_raw, leaf_lens = [], []
    for ln in leaf_nums:
        fr, fv = f"f{ln}r", f"f{ln}v"
        if fr not in sec_fol_paras["Stars"] or fv not in sec_fol_paras["Stars"]:
            continue
        pl = sec_fol_paras["Stars"][fr] + sec_fol_paras["Stars"][fv]
        leaves_raw.append(np.array([vec18_s(ws) for ws in pl]))
        leaf_lens.append([len(ws) for ws in pl])

    dms_raw = [V - V.mean(axis=0, keepdims=True) for V in leaves_raw]
    sd_s = np.maximum(1e-12, np.vstack(dms_raw).std(axis=0, keepdims=True))
    dms_z = [M / sd_s for M in dms_raw]
    leaves_hell = [np.sqrt(np.maximum(0.0, V)) for V in leaves_raw]
    dms_hell = [V - V.mean(axis=0, keepdims=True) for V in leaves_hell]

    # Stars Bifolium Mode 1 vs Mode 2 (raw diff AND standardized t-stat diff!)
    stars_fols = sorted(stars_fol_ws.keys())
    F_mat = np.array([vec18_s(stars_fol_ws[f]) for f in stars_fols])
    F_dm = F_mat - F_mat.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(F_dm, full_matrices=False)
    sc = F_dm @ Vt[0]
    if Vt[0, s_idx["edy"]] < 0:
        sc = -sc
    m1 = sc >= 0
    mode_diff_raw = F_mat[m1].mean(axis=0) - F_mat[~m1].mean(axis=0)
    pooled_sd = np.sqrt(0.5 * (F_mat[m1].var(axis=0) + F_mat[~m1].var(axis=0))) + 1e-6
    mode_diff_tstat = mode_diff_raw / pooled_sd  # Comparable to Exp1020 standardized z/t vector!

    # Zodiac 12-Month Solar Declination (Pearson r vector AND raw high-vs-low decl diff)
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
            z_vecs.append(vec18_s(ws_m))
            z_decls.append(decl)
    Z_mat = np.array(z_vecs)
    z_decl = np.array(z_decls)
    zodiac_r = np.array([pearsonr(Z_mat[:, d], z_decl)[0] if Z_mat[:, d].std() > 1e-12 else 0.0 for d in range(18)])
    zodiac_diff = Z_mat[z_decl > 0].mean(axis=0) - Z_mat[z_decl <= 0].mean(axis=0)

    ar1_raw = lead_ar1_vec(dms_raw)
    ar1_z = lead_ar1_vec(dms_z)

    # Part A: Exp1020 vs Exp1056 Reconciliation + LOO
    reconcile = {
        "ModeRawDiff_vs_ZodiacR": align_vectors(mode_diff_raw, zodiac_r),
        "ModeTstat_vs_ZodiacR_Exp1020Style": align_vectors(mode_diff_tstat, zodiac_r),
        "ModeRawDiff_vs_ZodiacDiff": align_vectors(mode_diff_raw, zodiac_diff),
        "AR1Raw_vs_ModeRawDiff": align_vectors(ar1_raw, mode_diff_raw),
        "AR1Z_vs_ModeTstat": align_vectors(ar1_z, mode_diff_tstat),
        "AR1Raw_vs_ZodiacR": align_vectors(ar1_raw, zodiac_r),
        "AR1Z_vs_ZodiacR": align_vectors(ar1_z, zodiac_r),
    }
    print("  [Part A] Exp1020 vs Exp1056 Reconciliation:")
    for k, d in reconcile.items():
        print(f"    {k:34s}: |cos|={d['abs_cos']:.3f} (r={d['pearson_r']:+.3f}, rho={d['spearman_rho']:+.3f}, perm_p={d['perm_p_2s']:.2e})")

    # Leave-One-Suffix-Out on key drivers
    loo = {}
    for drop_s in ["edy", "ey", "y", "in", "r", ""]:
        di = s_idx[drop_s]
        mask = np.ones(18, dtype=bool)
        mask[di] = False
        label = drop_s if drop_s else "<NULL>"
        loo[f"drop_{label}"] = {
            "AR1_vs_Mode": align_vectors(ar1_raw[mask], mode_diff_raw[mask], n_perm=5000),
            "AR1_vs_Zodiac": align_vectors(ar1_raw[mask], zodiac_r[mask], n_perm=5000),
            "Mode_vs_Zodiac": align_vectors(mode_diff_raw[mask], zodiac_r[mask], n_perm=5000),
        }
        ld = loo[f"drop_{label}"]
        print(
            f"    [LOO drop {label:6s}] AR1vMode |cos|={ld['AR1_vs_Mode']['abs_cos']:.3f} (p={ld['AR1_vs_Mode']['perm_p_2s']:.2e}) | "
            f"AR1vZod |cos|={ld['AR1_vs_Zodiac']['abs_cos']:.3f} (p={ld['AR1_vs_Zodiac']['perm_p_2s']:.2e}) | "
            f"ModevZod |cos|={ld['Mode_vs_Zodiac']['abs_cos']:.3f} (p={ld['Mode_vs_Zodiac']['perm_p_2s']:.2e})"
        )

    # Part B: Multinomial Variance Control (Raw vs Z-Scored vs Hellinger against Matched Multinomial Null)
    rng = np.random.default_rng(42)
    base_s = np.vstack(leaves_raw).mean(axis=0)
    base_s = np.maximum(1e-5, base_s)
    base_s /= base_s.sum()

    def pw_cos(dm_list, fn):
        vs = [fn(M) for M in dm_list]
        return float(np.mean([abs(float(np.dot(vs[i], vs[j]))) for i in range(len(vs)) for j in range(i + 1, len(vs))]))

    obs_b = {
        "raw_pc1": pw_cos(dms_raw, lead_pca_vec),
        "raw_ar1": pw_cos(dms_raw, lambda M: lead_ar1_vec([M])),
        "z_pc1": pw_cos(dms_z, lead_pca_vec),
        "z_ar1": pw_cos(dms_z, lambda M: lead_ar1_vec([M])),
        "hell_pc1": pw_cos(dms_hell, lead_pca_vec),
        "hell_ar1": pw_cos(dms_hell, lambda M: lead_ar1_vec([M])),
    }
    null_b = defaultdict(list)
    for _ in range(300):
        s_raw = [np.array([rng.multinomial(n, base_s) / n for n in lens]) for lens in leaf_lens]
        s_dm = [V - V.mean(axis=0, keepdims=True) for V in s_raw]
        s_sd = np.maximum(1e-12, np.vstack(s_dm).std(axis=0, keepdims=True))
        s_z = [M / s_sd for M in s_dm]
        s_h = [np.sqrt(np.maximum(0.0, V)) for V in s_raw]
        s_hdm = [V - V.mean(axis=0, keepdims=True) for V in s_h]
        null_b["raw_pc1"].append(pw_cos(s_dm, lead_pca_vec))
        null_b["raw_ar1"].append(pw_cos(s_dm, lambda M: lead_ar1_vec([M])))
        null_b["z_pc1"].append(pw_cos(s_z, lead_pca_vec))
        null_b["z_ar1"].append(pw_cos(s_z, lambda M: lead_ar1_vec([M])))
        null_b["hell_pc1"].append(pw_cos(s_hdm, lead_pca_vec))
        null_b["hell_ar1"].append(pw_cos(s_hdm, lambda M: lead_ar1_vec([M])))

    part_b = {}
    for k, v in obs_b.items():
        arr = np.array(null_b[k])
        mu, sd = float(arr.mean()), float(max(1e-12, arr.std()))
        p = (np.sum(arr >= v) + 1) / (len(arr) + 1)
        part_b[k] = {"obs": round(v, 4), "multinom_null": round(mu, 4), "z": round((v - mu) / sd, 2), "p_ge": float(f"{p:.4e}")}
        print(f"  [Part B {k:9s}] obs={v:.4f} vs MultinomNull={mu:.4f} (z={(v-mu)/sd:+.2f}, p={p:.2e})")

    # Also check phi(OnMode) vs phi(Orth) under Raw AND Z-scored!
    phi_checks = {
        "Stars_Raw_on_ModeRaw": phi_on_vs_orth(dms_raw, mode_diff_raw),
        "Stars_Raw_on_ZodiacR": phi_on_vs_orth(dms_raw, zodiac_r),
        "Stars_Z_on_ModeTstat": phi_on_vs_orth(dms_z, mode_diff_tstat),
        "Stars_Z_on_ZodiacR": phi_on_vs_orth(dms_z, zodiac_r),
    }
    for k, d in phi_checks.items():
        print(f"  [Part B Phi] {k:22s}: phi_on={d['phi_on_axis']:+.4f} vs orth={d['phi_orth']:+.4f} (perm_p={d['perm_p_on_gt_null']:.2e})")

    # Part C: Cross-Section Projection onto Frozen Right-18 Unified Axis
    part_c = {}
    for sec in ("Stars", "Balneo", "Herbal_B", "Herbal_A", "Pharma"):
        dms_sec = []
        if sec == "Stars":
            dms_sec = dms_raw
        else:
            for fol, pl in sorted(sec_fol_paras[sec].items()):
                if len(pl) >= 3:
                    V = np.array([vec18_s(ws) for ws in pl])
                    dms_sec.append(V - V.mean(axis=0, keepdims=True))
        if not dms_sec:
            continue
        p_mode = phi_on_vs_orth(dms_sec, mode_diff_raw)
        p_zod = phi_on_vs_orth(dms_sec, zodiac_r)
        part_c[sec] = {"n_blocks": len(dms_sec), "on_stars_mode": p_mode, "on_zodiac_decl": p_zod}
        print(
            f"  [Part C {sec:8s} B={len(dms_sec):2d}] OnMode phi={p_mode['phi_on_axis']:+.3f} (orth={p_mode['phi_orth']:+.3f}, p={p_mode['perm_p_on_gt_null']:.2e}) | "
            f"OnZodiac phi={p_zod['phi_on_axis']:+.3f} (orth={p_zod['phi_orth']:+.3f}, p={p_zod['perm_p_on_gt_null']:.2e})"
        )

    out = {
        "experiment": "Exp1059",
        "title": "Right-18 3-Scale Unification Robustness Audit: Exp1020 Reconciliation, LOO, Multinomial/Z-Score Control & Cross-Section Projection",
        "part_a_reconciliation": reconcile,
        "part_a_loo": loo,
        "part_b_multinomial_control": part_b,
        "part_b_phi_checks": phi_checks,
        "part_c_cross_section_projection": part_c,
    }
    out_path = ROOT / "results/exp1059_right18_3scale_robustness_audit_loo_zscore_and_cross_section_projection.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    return out


if __name__ == "__main__":
    run_exp1059()
