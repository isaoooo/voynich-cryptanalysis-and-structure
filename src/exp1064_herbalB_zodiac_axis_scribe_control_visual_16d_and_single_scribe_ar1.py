#!/usr/bin/env python3
"""
Exp1064 (Layer-4 Pivot — Dissecting Herbal-B's AUROC=0.969 on Frozen Zodiac Summer/Winter Axis:
Scribe-Controlled Decomposition, Scribe-Controlled 16D Visual Audit & Single-Scribe Hurwicz AR(1)):
In Exp1061, Herbal-B's K=2 modes separated on the frozen @Lz Zodiac Summer/Winter axis at
AUROC=0.969 (PC1 |r|=0.897, p=3.47e-12), and in Exp1063 Herbal-B showed Hurwicz-calibrated
within-folio AR(1) memory (Mode FolExc=+0.262, p=0.017).

Here we dissect Herbal-B (32 folios) along 3 strict controls:
  Part A (Scribe vs Within-Scribe Mode): Cross-tabulates Herbal-B's ZodiacSummer score and K=2
         modes by Davis scribe hand (Scribe 2 vs Scribe 3 vs Scribe 5), testing whether the
         separation is purely between scribes OR persists strictly WITHIN single scribes!
  Part B (Scribe-Controlled 16D Visual Feature Audit): Tests all 16 botanical visual features
         from ms408_folio_visual_descriptors.json against Herbal-B's ZodiacSummer score AFTER
         residualizing both variables by scribe hand (BH-FDR m=16)!
  Part C (Single-Scribe Hurwicz-Calibrated AR(1)): Re-runs Exp1063's 2,000x order-permutation
         Hurwicz calibration strictly inside single-scribe Herbal-B subsets!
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


def run_exp1064() -> dict:
    print("=== Exp1064 (Layer-4 Pivot): Herbal-B Zodiac Axis — Scribe Control, 16D Visuals & Single-Scribe AR(1) ===")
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

    def vec18_s(ws: list[str]) -> np.ndarray:
        v = np.zeros(18)
        n = max(1, len(ws))
        for w in ws:
            _, _, s = strip_with_rings(w, r1_s, r3_s)
            v[s_idx[s] if s in s_idx else s_idx[""]] += 1.0 / n
        return v

    def vec86(ws: list[str]) -> np.ndarray:
        vl, vt, vr = np.zeros(18), np.zeros(50), np.zeros(18)
        n = max(1, len(ws))
        for w in ws:
            p, rem, s = strip_with_rings(w, r1_s, r3_s)
            vl[p_idx[p] if p in p_idx else p_idx[""]] += 1.0 / n
            vr[s_idx[s] if s in s_idx else s_idx[""]] += 1.0 / n
            st = rem if rem else w
            if st in t50_idx:
                vt[t50_idx[st]] += 1.0 / n
        return np.concatenate([vl, vt, vr])

    # Freeze Zodiac Summer/Winter axis & Stars Mode axis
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
    u_zod = np.array([pearsonr(Z_mat[:, d], z_decl)[0] if Z_mat[:, d].std() > 1e-12 else 0.0 for d in range(18)])
    u_zod /= max(1e-12, float(np.linalg.norm(u_zod)))

    stars_fol_ws = defaultdict(list)
    hb_fol_ws = defaultdict(list)
    hb_fol_hand = {}
    hb_fol_paras = defaultdict(list)
    cur = None
    for r in lines:
        if r.locus_class != "P":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.section == "S":
            stars_fol_ws[r.folio].extend(ws)
        elif r.section == "H" and r.language == "B":
            hb_fol_ws[r.folio].extend(ws)
            hb_fol_hand[r.folio] = r.hand
            if r.is_para_start_line or cur is None or cur["folio"] != r.folio:
                if cur is not None and len(cur["ws"]) >= 8:
                    hb_fol_paras[cur["folio"]].append(cur["ws"])
                cur = {"folio": r.folio, "ws": []}
            cur["ws"].extend(ws)
    if cur is not None and len(cur["ws"]) >= 8:
        hb_fol_paras[cur["folio"]].append(cur["ws"])

    # Stars Mode axis (Summer +)
    F_s = np.array([vec18_s(stars_fol_ws[f]) for f in sorted(stars_fol_ws)])
    F_s_dm = F_s - F_s.mean(axis=0, keepdims=True)
    _, _, Vt_s = np.linalg.svd(F_s_dm, full_matrices=False)
    sc_s = F_s_dm @ Vt_s[0]
    if Vt_s[0, s_idx["edy"]] < 0:
        sc_s = -sc_s
    m1_s = sc_s >= 0
    u_mode = F_s[~m1_s].mean(axis=0) - F_s[m1_s].mean(axis=0)
    u_mode /= max(1e-12, float(np.linalg.norm(u_mode)))

    # Part A: Herbal-B K=2 modes & ZodiacSummer score by Scribe hand
    hb_fols = sorted(f for f in hb_fol_ws if len(hb_fol_ws[f]) >= 20)
    M86 = np.array([vec86(hb_fol_ws[f]) for f in hb_fols])
    M86_dm = M86 - M86.mean(axis=0, keepdims=True)
    _, _, Vt_hb = np.linalg.svd(M86_dm, full_matrices=False)
    hb_pc1 = M86_dm @ Vt_hb[0]
    # Orient PC1 positively with u_zod
    V18_hb = np.array([vec18_s(hb_fol_ws[f]) for f in hb_fols])
    hb_zod = (V18_hb - V18_hb.mean(axis=0, keepdims=True)) @ u_zod
    if pearsonr(hb_pc1, hb_zod)[0] < 0:
        hb_pc1 = -hb_pc1

    by_hand = defaultdict(list)
    hand_mode_ct = defaultdict(lambda: {"Summer": 0, "Winter": 0})
    for f, zsc, pc in zip(hb_fols, hb_zod, hb_pc1):
        h = hb_fol_hand[f]
        by_hand[h].append((f, float(zsc), float(pc)))
        hand_mode_ct[h]["Summer" if pc >= 0 else "Winter"] += 1

    hands_ge3 = [h for h in sorted(by_hand) if len(by_hand[h]) >= 3]
    kw_stat, kw_p = kruskal(*[[x[1] for x in by_hand[h]] for h in hands_ge3]) if len(hands_ge3) >= 2 else (0.0, 1.0)
    # Compute scribe R^2 on hb_zod
    tot_ss = float(np.sum(hb_zod ** 2))
    within_ss = sum(float(np.sum((np.array([x[1] for x in by_hand[h]]) - np.mean([x[1] for x in by_hand[h]])) ** 2)) for h in by_hand)
    scribe_r2 = 1.0 - within_ss / max(1e-12, tot_ss)

    part_a = {
        "n_folios": len(hb_fols),
        "scribe_r2_on_zodiac": round(scribe_r2, 4),
        "kruskal_across_scribes_p": float(f"{kw_p:.4e}"),
        "by_scribe": {},
    }
    print(f"  [Part A] Herbal-B (n={len(hb_fols)}): Scribe R^2 on ZodiacSummer = {scribe_r2:.3f} (KW p={kw_p:.2e})")
    for h in sorted(by_hand):
        zvals = [x[1] for x in by_hand[h]]
        pvals = [x[2] for x in by_hand[h]]
        r_in, p_in = pearsonr(pvals, zvals) if len(zvals) >= 4 else (0.0, 1.0)
        part_a["by_scribe"][f"Hand_{h}"] = {
            "n_folios": len(zvals),
            "n_summer_mode": hand_mode_ct[h]["Summer"],
            "n_winter_mode": hand_mode_ct[h]["Winter"],
            "zodiac_mean": round(float(np.mean(zvals)), 4),
            "zodiac_sd": round(float(np.std(zvals)), 4),
            "within_scribe_pc1_vs_zodiac_r": round(float(r_in), 4),
            "within_scribe_pc1_vs_zodiac_p": float(f"{p_in:.4e}"),
        }
        print(
            f"    Hand {h} (n={len(zvals):2d}, Sum/Win={hand_mode_ct[h]['Summer']}/{hand_mode_ct[h]['Winter']}): "
            f"Zod={np.mean(zvals):+.4f}+/-{np.std(zvals):.4f} | Within-scribe PC1 vs Zod r={r_in:+.3f} (p={p_in:.2e})"
        )

    # Part B: Scribe-Controlled 16D Botanical Visual Features vs Herbal-B ZodiacSummer Score
    vis_data = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))
    feat16 = vis_data["feature_names_16d"]
    vis_fols = vis_data["folios"]
    matched = [(f, float(zsc), hb_fol_hand[f]) for f, zsc in zip(hb_fols, hb_zod) if f in vis_fols and "features_16d" in vis_fols[f]]

    # Scribe-residualize ZodiacSummer
    h_mu_z = defaultdict(list)
    for _, zsc, h in matched:
        h_mu_z[h].append(zsc)
    h_mu_z = {h: float(np.mean(v)) for h, v in h_mu_z.items()}
    z_raw = np.array([zsc for _, zsc, _ in matched])
    z_res = np.array([zsc - h_mu_z[h] for _, zsc, h in matched])

    vis_rows = []
    p_raw_list, p_ctrl_list = [], []
    for fn in feat16:
        fv = np.array([float(vis_fols[f]["features_16d"][fn]) for f, _, _ in matched])
        h_mu_f = defaultdict(list)
        for val, (_, _, h) in zip(fv, matched):
            h_mu_f[h].append(val)
        h_mu_f = {h: float(np.mean(v)) for h, v in h_mu_f.items()}
        f_res = np.array([val - h_mu_f[h] for val, (_, _, h) in zip(fv, matched)])
        rr, pr = spearmanr(z_raw, fv)
        rc, pc = spearmanr(z_res, f_res)
        p_raw_list.append(float(pr))
        p_ctrl_list.append(float(pc))
        vis_rows.append({"feature": fn, "raw_rho": round(float(rr), 4), "raw_p": float(f"{pr:.3e}"), "ctrl_rho": round(float(rc), 4), "ctrl_p": float(f"{pc:.3e}")})
    q_raw = bh_fdr(p_raw_list)
    q_ctrl = bh_fdr(p_ctrl_list)
    for row, qr, qc in zip(vis_rows, q_raw, q_ctrl):
        row["raw_q"] = qr
        row["ctrl_q"] = qc
    n_raw_sig = sum(1 for r in vis_rows if r["raw_q"] < 0.05)
    n_ctrl_sig = sum(1 for r in vis_rows if r["ctrl_q"] < 0.05)
    top_ctrl = sorted(vis_rows, key=lambda x: x["ctrl_p"])[0]
    print(f"  [Part B] 16D Visuals (n={len(matched)}): Raw BH-FDR={n_raw_sig}/16 | Scribe-Controlled BH-FDR={n_ctrl_sig}/16 (best: {top_ctrl['feature']} rho={top_ctrl['ctrl_rho']:+.3f}, p={top_ctrl['ctrl_p']:.2e}, q={top_ctrl['ctrl_q']:.2e})")

    # Part C: Single-Scribe Hurwicz-Calibrated AR(1) Memory in Herbal-B
    part_c = {}
    for h_lbl, h_filter in [("All_HerbalB", None), ("Scribe2_Only", "2"), ("Scribe3_Only", "3")]:
        blks = [
            np.array([vec18_s(ws) for ws in pl])
            for f, pl in sorted(hb_fol_paras.items())
            if len(pl) >= 3 and (h_filter is None or hb_fol_hand[f] == h_filter)
        ]
        if len(blks) < 2:
            part_c[h_lbl] = {"n_blocks": len(blks), "note": "insufficient_blocks"}
            print(f"  [Part C {h_lbl:12s}] B={len(blks)} (insufficient)")
            continue
        rm = eval_axis_hurwicz(blks, u_mode, n_perm=2000, seed=42)
        rz = eval_axis_hurwicz(blks, u_zod, n_perm=2000, seed=42)
        part_c[h_lbl] = {"n_blocks": len(blks), "on_stars_mode": rm, "on_zodiac": rz}
        print(
            f"  [Part C {h_lbl:12s} B={len(blks):2d}] Mode FolExc={rm['folio_demean_on']['hurwicz_excess_phi']:+.3f} (p={rm['folio_demean_on']['perm_p']:.2e}) | "
            f"Zodiac FolExc={rz['folio_demean_on']['hurwicz_excess_phi']:+.3f} (p={rz['folio_demean_on']['perm_p']:.2e})"
        )

    out = {
        "experiment": "Exp1064",
        "title": "Herbal-B Zodiac Summer/Winter Axis: Scribe-Controlled Decomposition, 16D Visual Audit & Single-Scribe Hurwicz AR(1)",
        "part_a_scribe_decomposition": part_a,
        "part_b_visual_16d_scribe_controlled": {
            "n_matched_folios": len(matched),
            "n_raw_bh_fdr_005": n_raw_sig,
            "n_ctrl_bh_fdr_005": n_ctrl_sig,
            "min_ctrl_q": min(q_ctrl),
            "features": sorted(vis_rows, key=lambda x: x["ctrl_p"]),
        },
        "part_c_single_scribe_ar1": part_c,
    }
    out_path = ROOT / "results/exp1064_herbalB_zodiac_axis_scribe_control_visual_16d_and_single_scribe_ar1.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    return out


if __name__ == "__main__":
    run_exp1064()
