#!/usr/bin/env python3
"""
Exp1061 (Layer-4 Pivot — Frozen Zodiac Summer/Winter Right-18 Axis Across All 226 Folios,
Physical Quire 20/13 Bifolium Geometry & Cross-Section Bimodal Mode Scope):
In Exp1060, we established the explicit signed polarity of the unified Right-18 suffix axis:
  Zodiac Summer (+23 deg Gemini: -in, -r, -ar, -iin) == Stars Mode 2 (V:a)
  Zodiac Winter (-23 deg Sagitt: -edy, -ey, -dy, -y) == Stars Mode 1 (V:e/-edy)

Here we freeze u_zod_summer (trained STRICTLY on @Lz Zodiac nymph labels, zero prose leakage)
and project the ENTIRE manuscript onto it:
  Part A: All 226 prose folios (7 sections) + 6 physical diagram label classes.
  Part B: Physical quire geometry in Quire 20 (Stars f103..f116) and Quire 13 (Balneo f75..f84)
          — testing outer-to-inner bifolium nesting order AND conjoint bifolium concordance.
  Part C: Cross-section bimodal mode scope — testing whether the independent K=2 bifolium modes
          of Stars, Herbal-A, Herbal-B, and Cosmo/Rosettes separate on frozen u_zod_summer or are
          orthogonal (NULL) to it!
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, pearsonr, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings


def run_exp1061() -> dict:
    print("=== Exp1061 (Layer-4 Pivot): Frozen Zodiac Summer/Winter Axis — 226 Folios, Quire 20/13 & Bimodal Scope ===")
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

    # 1. Freeze u_zod_summer STRICTLY on @Lz Zodiac labels (zero prose leakage)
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
    zod_r = np.array([pearsonr(Z_mat[:, d], z_decl)[0] if Z_mat[:, d].std() > 1e-12 else 0.0 for d in range(18)])
    u_zod_summer = zod_r / max(1e-12, float(np.linalg.norm(zod_r)))

    # 2. Collect all folios (prose + all words for diagram sections) and 6 label classes
    fol_ws = defaultdict(list)
    fol_meta = {}
    label_pools = defaultdict(list)
    for r in lines:
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.locus_class == "L":
            lt = re.sub(r"^[@+*=~&]+", "", r.locus_type)
            label_pools[lt].extend(ws)
        if r.locus_class == "P" or r.section in ("A", "Z", "C"):
            fol_ws[r.folio].extend(ws)
            if r.folio not in fol_meta:
                if r.section == "H":
                    sec = "Herbal_A" if r.language == "A" else ("Herbal_B" if r.language == "B" else "Herbal_Other")
                else:
                    sec = {"S": "Stars", "B": "Balneo", "P": "Pharma", "A": "Astro", "Z": "Zodiac", "C": "Cosmo"}.get(r.section, r.section)
                fol_meta[r.folio] = {"sec": sec, "quire": r.quire, "hand": r.hand}

    # Global centering baseline (mean across all folios)
    all_fols = sorted(fol_ws.keys())
    all_v18 = np.array([vec18_s(fol_ws[f]) for f in all_fols])
    g_mu = all_v18.mean(axis=0)
    fol_zscore = {f: float(np.dot(vec18_s(fol_ws[f]) - g_mu, u_zod_summer)) for f in all_fols}

    # Part A: Section & Label-Class rankings on frozen Zodiac Summer (+) / Winter (-) axis
    sec_scores = defaultdict(list)
    for f in all_fols:
        sec_scores[fol_meta[f]["sec"]].append(fol_zscore[f])
    part_a_secs = {}
    for sec in ("Herbal_A", "Pharma", "Astro", "Zodiac", "Cosmo", "Herbal_B", "Stars", "Balneo"):
        vals = sec_scores.get(sec, [])
        if vals:
            part_a_secs[sec] = {"n_folios": len(vals), "mean": round(float(np.mean(vals)), 4), "sd": round(float(np.std(vals)), 4)}
            print(f"  [Part A Sec] {sec:10s} (n={len(vals):3d}): ZodiacSummer={part_a_secs[sec]['mean']:+.4f} +/- {part_a_secs[sec]['sd']:.4f}")

    part_a_labels = {}
    for lt in ("Lf", "Lc", "Lt", "Ln", "Lz", "Ls"):
        if label_pools[lt]:
            sc = float(np.dot(vec18_s(label_pools[lt]) - g_mu, u_zod_summer))
            part_a_labels[lt] = {"n_tokens": len(label_pools[lt]), "score": round(sc, 4)}
            print(f"  [Part A Lbl] @{lt:3s} (tok={len(label_pools[lt]):3d}): ZodiacSummer={sc:+.4f}")

    # Part B: Physical Quire 20 (Stars f103..f116) & Quire 13 (Balneo f75..f84) Geometry
    def quire_geometry(leaf_list: list[int], bifolia_pairs: list[tuple[int, int]]) -> dict:
        # Leaf-level mean (recto+verso)
        l_sc = {}
        for ln in leaf_list:
            vals = [fol_zscore[f] for f in (f"f{ln}r", f"f{ln}v") if f in fol_zscore]
            if vals:
                l_sc[ln] = float(np.mean(vals))
        ordered_lns = sorted(l_sc.keys())
        # Linear folio order correlation
        r_lin, p_lin = spearmanr(ordered_lns, [l_sc[ln] for ln in ordered_lns])
        # Outer-to-inner nesting depth (0=outermost bifolium .. max=innermost)
        depth = {}
        for d, (a, b) in enumerate(bifolia_pairs):
            depth[a] = d
            depth[b] = d
        d_lns = [ln for ln in ordered_lns if ln in depth]
        r_nest, p_nest = spearmanr([depth[ln] for ln in d_lns], [l_sc[ln] for ln in d_lns]) if len(d_lns) >= 4 else (0.0, 1.0)
        # Conjoint bifolium abs diff vs non-conjoint pairs
        conj_d, nonc_d = [], []
        conj_set = {tuple(sorted(p)) for p in bifolia_pairs}
        for i in range(len(ordered_lns)):
            for j in range(i + 1, len(ordered_lns)):
                a, b = ordered_lns[i], ordered_lns[j]
                diff = abs(l_sc[a] - l_sc[b])
                if (a, b) in conj_set:
                    conj_d.append(diff)
                else:
                    nonc_d.append(diff)
        _, p_conj = mannwhitneyu(conj_d, nonc_d, alternative="less") if (len(conj_d) >= 3 and len(nonc_d) >= 3) else (0, 1.0)
        return {
            "n_leaves": len(ordered_lns),
            "linear_order_rho": round(float(r_lin), 4),
            "linear_order_p": float(f"{p_lin:.4e}"),
            "nesting_outer_to_inner_rho": round(float(r_nest), 4),
            "nesting_outer_to_inner_p": float(f"{p_nest:.4e}"),
            "conjoint_mean_abs_diff": round(float(np.mean(conj_d)), 4) if conj_d else None,
            "nonconjoint_mean_abs_diff": round(float(np.mean(nonc_d)), 4) if nonc_d else None,
            "p_conjoint_closer": float(f"{p_conj:.4e}"),
            "leaf_scores": {f"f{ln}": round(l_sc[ln], 4) for ln in ordered_lns},
        }

    # Standard Quire 20 (7 bifolia: 103-116, 104-115, 105-114, 106-113, 107-112, 108-111, 109-110; 109/110 missing)
    q20_bifolia = [(103, 116), (104, 115), (105, 114), (106, 113), (107, 112), (108, 111)]
    # Standard Quire 13 (5 bifolia: 75-84, 76-83, 77-82, 78-81, 79-80)
    q13_bifolia = [(75, 84), (76, 83), (77, 82), (78, 81), (79, 80)]
    part_b = {
        "Quire20_Stars": quire_geometry(list(range(103, 117)), q20_bifolia),
        "Quire13_Balneo": quire_geometry(list(range(75, 85)), q13_bifolia),
    }
    for qn, d in part_b.items():
        print(
            f"  [Part B {qn:14s}] Linear rho={d['linear_order_rho']:+.3f} (p={d['linear_order_p']:.2e}) | "
            f"Nesting rho={d['nesting_outer_to_inner_rho']:+.3f} (p={d['nesting_outer_to_inner_p']:.2e}) | "
            f"Conjoint diff={d['conjoint_mean_abs_diff']} vs NonConj={d['nonconjoint_mean_abs_diff']} (p={d['p_conjoint_closer']:.2e})"
        )

    # Part C: Cross-Section Bimodal K=2 Modes Projected onto Frozen Zodiac Summer/Winter Axis
    part_c = {}
    for sec in ("Stars", "Herbal_A", "Herbal_B", "Cosmo"):
        sfols = [f for f in all_fols if fol_meta[f]["sec"] == sec and len(fol_ws[f]) >= 20]
        if len(sfols) < 6:
            continue
        # Extract section's own unsupervised K=2 mode via 86D PCA PC1 split (exact Exp988/990/1001 method)
        M86 = np.array([vec86(fol_ws[f]) for f in sfols])
        M86_dm = M86 - M86.mean(axis=0, keepdims=True)
        _, _, Vt = np.linalg.svd(M86_dm, full_matrices=False)
        pc1 = M86_dm @ Vt[0]
        g1 = [fol_zscore[f] for f, s in zip(sfols, pc1) if s >= 0]
        g2 = [fol_zscore[f] for f, s in zip(sfols, pc1) if s < 0]
        u_st, p_mw = mannwhitneyu(g1, g2, alternative="two-sided")
        auroc = max(u_st / (len(g1) * len(g2)), 1.0 - u_st / (len(g1) * len(g2)))
        sp = np.sqrt(0.5 * (np.var(g1) + np.var(g2)))
        cd = abs(float((np.mean(g1) - np.mean(g2)) / max(1e-12, sp)))
        r_pc1_zod, p_pc1_zod = pearsonr(pc1, [fol_zscore[f] for f in sfols])
        part_c[sec] = {
            "n_folios": len(sfols),
            "n_modeA": len(g1),
            "n_modeB": len(g2),
            "modeA_zodiac_mean": round(float(np.mean(g1)), 4),
            "modeB_zodiac_mean": round(float(np.mean(g2)), 4),
            "cohen_d": round(cd, 3),
            "auroc": round(float(auroc), 4),
            "mw_p": float(f"{p_mw:.4e}"),
            "pc1_vs_zodiac_abs_r": round(abs(float(r_pc1_zod)), 4),
            "pc1_vs_zodiac_p": float(f"{p_pc1_zod:.4e}"),
        }
        print(
            f"  [Part C Bimodal {sec:9s}] n={len(sfols):2d} ({len(g1)}/{len(g2)}): "
            f"ModeA={part_c[sec]['modeA_zodiac_mean']:+.4f} vs ModeB={part_c[sec]['modeB_zodiac_mean']:+.4f} "
            f"(d={cd:.2f}, AUROC={auroc:.3f}, MW p={p_mw:.2e} | PC1 |r|={abs(r_pc1_zod):.3f}, p={p_pc1_zod:.2e})"
        )

    out = {
        "experiment": "Exp1061",
        "title": "Frozen Zodiac Summer/Winter Right-18 Axis: All 226 Folios, Quire 20/13 Geometry & Cross-Section Bimodal Mode Scope",
        "part_a_sections": part_a_secs,
        "part_a_labels": part_a_labels,
        "part_b_quire_geometry": part_b,
        "part_c_bimodal_mode_scope": part_c,
    }
    out_path = ROOT / "results/exp1061_frozen_zodiac_summer_winter_226folio_quire_and_bimodal_mode_map.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    return out


if __name__ == "__main__":
    run_exp1061()
