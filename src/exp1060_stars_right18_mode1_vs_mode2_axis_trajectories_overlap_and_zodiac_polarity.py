#!/usr/bin/env python3
"""
Exp1060 (Layer-4 Pivot — Stars Mode 1 vs Mode 2 Paragraph Trajectories on the Unified Right-18 Axis:
Explicit Zodiac Summer/Winter Polarity, Overlap vs Separation & Boundary Mean-Reversion):
Following Exp1056's discovery that ONE continuous Right-18 suffix axis unifies Zodiac 12-Month
Solar Declination, Stars Bifolium Mode 1<->2, and Stars Within-Leaf AR(1), we map ALL 277
paragraphs of the 11 full Stars leaves AND all 11 Zodiac months onto this single oriented axis:
  Part A (Explicit Zodiac Polarity):
    Orients the unified Right-18 axis so High Solar Declination (Summer: Gemini +23 deg) is
    POSITIVE (+) and Low Solar Declination (Winter: Sagittarius -23 deg) is NEGATIVE (-), and
    explicitly identifies which Stars Mode (Mode 1 = V:e/-edy vs Mode 2 = V:a) corresponds to
    Summer (+) vs Winter (-)!
  Part B (Paragraph-Level Separation vs Overlap):
    Computes Mode 1 vs Mode 2 paragraph distribution mean, SD, Cohen's d, AUROC, and exact
    histogram overlap % along the unified Right-18 axis.
  Part C (Within-Leaf Boundary Dynamics & Mean Reversion):
    Tests whether Mode 1 and Mode 2 leaves differ in within-leaf variance, AR(1) phi,
    Recto->Verso signed shift, and mean-reversion slope (dx_t vs x_t - leaf_mean), checking
    for hard boundary reflection vs unconstrained Gaussian AR(1) around two shifted leaf anchors.
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, pearsonr, skew

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings


def run_exp1060() -> dict:
    print("=== Exp1060 (Layer-4 Pivot): Stars Mode 1/2 Trajectories on Unified Right-18 Axis & Zodiac Polarity ===")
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

    # 1. Zodiac 12-Month Solar Declination axis (explicitly oriented: Summer +23 deg = POSITIVE!)
    zodiac_months = [
        ("Pisces", ["f70v2"], -4.0), ("Aries", ["f70v1", "f71r"], +8.0), ("Taurus", ["f71v"], +18.0),
        ("Gemini", ["f72r1"], +23.0), ("Cancer", ["f72r2"], +21.5), ("Leo", ["f72r3"], +14.0),
        ("Virgo", ["f72v3"], +3.0), ("Libra", ["f72v2"], -8.5), ("Scorpio", ["f72v1"], -18.5),
        ("Sagittarius", ["f73r"], -23.0), ("Capricorn", ["f73v"], -21.0),
    ]
    z_vecs, z_decls, z_names = [], [], []
    for mname, fols, decl in zodiac_months:
        ws_m = [t.word for r in lines if r.folio in fols and r.locus_class == "L" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if ws_m:
            z_vecs.append(vec18_s(ws_m))
            z_decls.append(decl)
            z_names.append(mname)
    Z_mat = np.array(z_vecs)
    z_decl = np.array(z_decls)
    # Unit vector of Zodiac Solar Declination correlations (POSITIVE = Summer/High Declination!)
    zod_r = np.array([pearsonr(Z_mat[:, d], z_decl)[0] if Z_mat[:, d].std() > 1e-12 else 0.0 for d in range(18)])
    u_zod_summer = zod_r / max(1e-12, float(np.linalg.norm(zod_r)))

    # 2. Stars folios & paragraphs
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

    # Assign Mode 1 (V:e/-edy pole) vs Mode 2 (V:a pole) identically to Exp989/1056
    stars_fols = sorted(fol_words.keys())
    F_mat = np.array([vec18_s(fol_words[f]) for f in stars_fols])
    F_mu = F_mat.mean(axis=0)
    F_dm = F_mat - F_mu
    _, _, Vt = np.linalg.svd(F_dm, full_matrices=False)
    mode_vec = Vt[0].copy()
    if mode_vec[s_idx["edy"]] < 0:
        mode_vec = -mode_vec
    fol_mode = {f: ("Mode1_Ve_edy" if float(np.dot(F_dm[i], mode_vec)) >= 0 else "Mode2_Va") for i, f in enumerate(stars_fols)}

    # Check explicit signed alignment of Mode 1 (V:e/-edy) vs Zodiac Summer (+)
    mode1_minus_mode2 = F_mat[[fol_mode[f] == "Mode1_Ve_edy" for f in stars_fols]].mean(axis=0) - F_mat[[fol_mode[f] == "Mode2_Va" for f in stars_fols]].mean(axis=0)
    signed_cos = float(np.dot(mode1_minus_mode2, u_zod_summer) / max(1e-12, float(np.linalg.norm(mode1_minus_mode2))))
    signed_r, signed_p = pearsonr(mode1_minus_mode2, u_zod_summer)

    # Top signed suffix drivers on Summer (+) vs Winter (-)
    top_summer = sorted([(s_names[i], round(float(u_zod_summer[i]), 3), round(float(mode1_minus_mode2[i]), 4)) for i in range(18)], key=lambda x: -x[1])
    print(f"  [Part A] Signed Alignment (Mode1_Ve_edy - Mode2_Va) vs Zodiac Summer (+23°): cos={signed_cos:+.4f}, r={signed_r:+.4f} (p={signed_p:.2e})")
    polarity_verdict = (
        "Mode2_Va == Zodiac_Summer (+HighDecl) & Mode1_Ve_edy == Zodiac_Winter (-LowDecl)"
        if signed_cos < 0
        else "Mode1_Ve_edy == Zodiac_Summer (+HighDecl) & Mode2_Va == Zodiac_Winter (-LowDecl)"
    )
    print(f"  [Part A] Polarity Mapping: {polarity_verdict}")
    print(f"    Summer (+) top suffixes: {top_summer[:4]}")
    print(f"    Winter (-) top suffixes: {top_summer[-4:][::-1]}")

    # Project all 277 paragraphs of the 11 full Stars leaves onto BOTH u_zod_summer AND mode_vec (oriented Summer +)
    u_mode_summer = mode_vec if np.dot(mode_vec, u_zod_summer) >= 0 else -mode_vec

    leaf_nums = sorted({int(re.search(r"(\d+)", f).group(1)) for f in fol_paras if int(re.search(r"(\d+)", f).group(1)) >= 103})
    m1_z_scores, m2_z_scores = [], []
    m1_m_scores, m2_m_scores = [], []
    leaf_summaries = []
    dx_by_mode = {"Mode1_Ve_edy": ([], []), "Mode2_Va": ([], [])}  # (x_centered, dx)
    rv_shift_by_mode = {"Mode1_Ve_edy": [], "Mode2_Va": []}

    for ln in leaf_nums:
        fr, fv = f"f{ln}r", f"f{ln}v"
        if fr not in fol_paras or fv not in fol_paras:
            continue
        pl_r, pl_v = fol_paras[fr], fol_paras[fv]
        pl = pl_r + pl_v
        V = np.array([vec18_s(ws) for ws in pl]) - F_mu
        z_sc = V @ u_zod_summer
        m_sc = V @ u_mode_summer
        md = fol_mode[fr]
        if md == "Mode1_Ve_edy":
            m1_z_scores.extend(z_sc)
            m1_m_scores.extend(m_sc)
        else:
            m2_z_scores.extend(z_sc)
            m2_m_scores.extend(m_sc)
        # Within-leaf dynamics on Mode-oriented Summer axis
        xc = m_sc - m_sc.mean()
        phi_l = float(np.dot(xc[:-1], xc[1:]) / max(1e-12, float(np.dot(xc, xc))))
        dx_by_mode[md][0].extend(xc[:-1])
        dx_by_mode[md][1].extend(np.diff(xc))
        rv_shift = float(m_sc[len(pl_r):].mean() - m_sc[:len(pl_r)].mean())
        rv_shift_by_mode[md].append(rv_shift)
        leaf_summaries.append({
            "leaf": f"f{ln}",
            "mode": md,
            "n_paras": len(pl),
            "mean_on_mode_summer_axis": round(float(m_sc.mean()), 4),
            "sd_within_leaf": round(float(m_sc.std()), 4),
            "within_leaf_phi": round(phi_l, 3),
            "rv_shift_v_minus_r": round(rv_shift, 4),
        })

    def dist_stats(a, b):
        a, b = np.asarray(a), np.asarray(b)
        u_stat, p_mw = mannwhitneyu(a, b, alternative="two-sided")
        auroc = max(u_stat / (len(a) * len(b)), 1.0 - u_stat / (len(a) * len(b)))
        sp = np.sqrt(0.5 * (a.var() + b.var()))
        cohen_d = float((b.mean() - a.mean()) / max(1e-12, sp))
        # Histogram overlap % across 20 shared bins
        lo, hi = min(a.min(), b.min()), max(a.max(), b.max())
        ha, _ = np.histogram(a, bins=20, range=(lo, hi), density=False)
        hb, _ = np.histogram(b, bins=20, range=(lo, hi), density=False)
        ov_pct = 100.0 * float(np.minimum(ha / len(a), hb / len(b)).sum())
        return {
            "n_mode1": len(a),
            "n_mode2": len(b),
            "mode1_mean": round(float(a.mean()), 4),
            "mode1_sd": round(float(a.std()), 4),
            "mode1_skew": round(float(skew(a)), 3),
            "mode2_mean": round(float(b.mean()), 4),
            "mode2_sd": round(float(b.std()), 4),
            "mode2_skew": round(float(skew(b)), 3),
            "cohen_d": round(cohen_d, 3),
            "auroc": round(float(auroc), 4),
            "hist_overlap_pct": round(ov_pct, 1),
            "mw_p": float(f"{p_mw:.4e}"),
        }

    part_b = {
        "on_zodiac_summer_axis": dist_stats(m1_z_scores, m2_z_scores),
        "on_mode_summer_axis": dist_stats(m1_m_scores, m2_m_scores),
    }
    print(
        f"  [Part B] Mode1 vs Mode2 Paras on ZodiacSummer: M1={part_b['on_zodiac_summer_axis']['mode1_mean']:+.4f} vs M2={part_b['on_zodiac_summer_axis']['mode2_mean']:+.4f} "
        f"(d={part_b['on_zodiac_summer_axis']['cohen_d']:+.2f}, AUROC={part_b['on_zodiac_summer_axis']['auroc']:.3f}, Overlap={part_b['on_zodiac_summer_axis']['hist_overlap_pct']}%, p={part_b['on_zodiac_summer_axis']['mw_p']:.2e})"
    )
    print(
        f"  [Part B] Mode1 vs Mode2 Paras on ModeSummer  : M1={part_b['on_mode_summer_axis']['mode1_mean']:+.4f} vs M2={part_b['on_mode_summer_axis']['mode2_mean']:+.4f} "
        f"(d={part_b['on_mode_summer_axis']['cohen_d']:+.2f}, AUROC={part_b['on_mode_summer_axis']['auroc']:.3f}, Overlap={part_b['on_mode_summer_axis']['hist_overlap_pct']}%, p={part_b['on_mode_summer_axis']['mw_p']:.2e})"
    )

    # Part C: Mean reversion slope (dx vs x - leaf_mean) & asymmetry of pull-back
    part_c = {}
    for md in ("Mode1_Ve_edy", "Mode2_Va"):
        xc = np.asarray(dx_by_mode[md][0])
        dx = np.asarray(dx_by_mode[md][1])
        slope = float(np.polyfit(xc, dx, 1)[0])
        r_mr, p_mr = pearsonr(xc, dx)
        # Check reflection asymmetry: mean(dx | xc > 0) vs mean(dx | xc < 0)
        pull_pos = float(dx[xc > 0].mean()) if np.any(xc > 0) else 0.0
        pull_neg = float(dx[xc < 0].mean()) if np.any(xc < 0) else 0.0
        part_c[md] = {
            "n_steps": len(xc),
            "mean_reversion_slope": round(slope, 3),
            "r_reversion": round(float(r_mr), 4),
            "p_reversion": float(f"{p_mr:.4e}"),
            "pull_when_above_leaf_mean": round(pull_pos, 4),
            "pull_when_below_leaf_mean": round(pull_neg, 4),
            "mean_rv_shift_v_minus_r": round(float(np.mean(rv_shift_by_mode[md])), 4),
        }
        print(
            f"  [Part C {md:12s}] Reversion slope={slope:+.3f} (r={r_mr:+.3f}, p={p_mr:.2e}) | "
            f"Pull(+/-)={pull_pos:+.4f}/{pull_neg:+.4f} | R->V shift={part_c[md]['mean_rv_shift_v_minus_r']:+.4f}"
        )

    out = {
        "experiment": "Exp1060",
        "title": "Stars Mode 1 vs Mode 2 Paragraph Trajectories on Unified Right-18 Axis: Explicit Zodiac Polarity, Overlap & Mean Reversion",
        "part_a_zodiac_polarity": {
            "signed_cos_mode1_minus_mode2_vs_zodiac_summer": round(signed_cos, 4),
            "signed_r": round(float(signed_r), 4),
            "signed_p": float(f"{signed_p:.4e}"),
            "polarity_verdict": polarity_verdict,
            "top_summer_plus_suffixes": top_summer[:5],
            "top_winter_minus_suffixes": top_summer[-5:][::-1],
        },
        "part_b_paragraph_separation_and_overlap": part_b,
        "part_c_within_leaf_dynamics": part_c,
        "leaf_summaries": leaf_summaries,
    }
    out_path = ROOT / "results/exp1060_stars_right18_mode1_vs_mode2_axis_trajectories_overlap_and_zodiac_polarity.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    return out


if __name__ == "__main__":
    run_exp1060()
