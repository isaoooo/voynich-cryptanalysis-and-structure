#!/usr/bin/env python3
"""
Exp1077 (Layer-4 Pivot — Stars Q20 Discordant Sheet B5 [f107/f112] & Direct Mechanism Test of
2-Page R/V Lock: Boundary-Crossing AR(1) Memory [r_last <-> v_first] vs Whole-Leaf Static Anchor [r_first <-> v_last]):
In Exp1074, Stars Q20 (n=23 folios, 6 bifolia) showed strict 2p R/V (+0.4735) > 4p Conj (+0.2109) > BG (-0.0944)
(within-bifolium perm p = 0.0010), with sheet B5 (f107/f112) as the discordant sheet on both ZodiacPC1 and ModePC1.
This experiment isolates WHY 2p R/V is strictly stronger than 4p Conj:
  Part A (Direct Test: Boundary-Adjacent r_last<->v_first vs Distant Same-Leaf r_first<->v_last vs Cross-Leaf BG):
    On the 11 complete R/V leaves of Q20 (f103..f115, excluding f116 which has no verso), extracts
    paragraph-level vectors (min_tokens >= 10) in Right_18, Left_18, and All_86D, and compares:
      1) Boundary-adjacent cross-side pair: r_last <-> v_first (and last-2 of recto vs first-2 of verso),
      2) Distant cross-side pair on SAME leaf: r_first <-> v_last (and first-2 of recto vs last-2 of verso),
      3) Cross-leaf background (same-bifolium conjoint leaves vs different-bifolium leaves).
    Runs exact paired sign-flip permutation (2^11 = 2,048 exact flips) testing:
      - H_AR1:    sim(r_last, v_first) > sim(r_first, v_last)  [boundary-crossing AR(1) memory],
      - H_Anchor: sim(r_first, v_last) > sim(cross-leaf BG)    [whole-leaf static baseline anchor].
  Part B (Sheet-by-Sheet Transition Jump Audit: B5 f107/f112 vs Concordant 5 Sheets):
    Compares within-page step |Delta|, r_last->v_first boundary step, and conjoint leaf-mean gap across
    all 6 Q20 bifolia (B1..B6), pinpointing where B5 (f107/f112) diverges.
Zero historical plaintext words are claimed.
"""
import itertools
import json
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
from exp1068_herbalA_orthogonal_r18_scale_variance_decomp_and_confound_audit import leaf_num


def cos_sim(u: np.ndarray, v: np.ndarray) -> float:
    return float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))


def exact_sign_flip_p(diffs: list[float]) -> float:
    """Exact one-sided sign-flip permutation p-value (for n <= 14; 2^11 = 2,048 exact flips)."""
    arr = np.array(diffs, dtype=float)
    obs = float(arr.mean())
    n = len(arr)
    ge = 0
    total = 1 << n
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        if float(np.dot(arr, signs) / n) >= obs - 1e-15:
            ge += 1
    return ge / total


def run_exp1077() -> dict:
    print("=== Exp1077 (Layer-4 Pivot): Stars Q20 B5 Audit & 2p R/V Mechanism (Boundary AR(1) vs Whole-Leaf Anchor) ===")
    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([pr for pr in r1_set if pr], key=len, reverse=True)
    r3_s = sorted([sf for sf in r3_set if sf], key=len, reverse=True)
    left_ring = sorted(list(r1_set), key=lambda x: (x == "", x))
    right_ring = sorted(list(r3_set), key=lambda x: (x == "", x))
    p_idx = {p: i for i, p in enumerate(left_ring)}
    s_idx = {s: i for i, s in enumerate(right_ring)}

    # Collect Q20 paragraphs per folio
    fol_paras = defaultdict(list)
    cur_ws, cur_f = [], None
    for rec in lines:
        if rec.locus_class != "P":
            continue
        f = rec.folio
        if fmeta[f].get("Q") != "T" and not (fmeta[f].get("I") == "S" and leaf_num(f) >= 103):
            continue
        if rec.is_para_start_line or f != cur_f:
            if cur_ws and cur_f is not None and len(cur_ws) >= 10:
                fol_paras[cur_f].append(cur_ws)
            cur_ws = []
            cur_f = f
        cur_ws.extend([t.word for t in rec.tokens if re.match(r"^[a-z]+$", t.word)])
    if cur_ws and cur_f is not None and len(cur_ws) >= 10:
        fol_paras[cur_f].append(cur_ws)

    # Top-50 stems in Q20
    q20_stems = Counter()
    for f, ps in fol_paras.items():
        for ws in ps:
            for w in ws:
                _, st, _ = strip_with_rings(w, r1_s, r3_s)
                q20_stems[st] += 1
    top50 = [s for s, _ in q20_stems.most_common(50)]
    st_idx = {s: i for i, s in enumerate(top50)}

    def para_vecs(ws: list[str]):
        nt = max(len(ws), 1)
        vr = np.zeros(18, dtype=float)
        vl = np.zeros(18, dtype=float)
        vs = np.zeros(50, dtype=float)
        for w in ws:
            pr, st, sf = strip_with_rings(w, r1_s, r3_s)
            vl[p_idx[pr] if pr in p_idx else p_idx[""]] += 1.0 / nt
            vr[s_idx[sf] if sf in s_idx else s_idx[""]] += 1.0 / nt
            if st in st_idx:
                vs[st_idx[st]] += 1.0 / nt
        return vr, vl, np.concatenate([vr, vl, vs])

    # Build centered paragraph vectors across all Q20 paragraphs
    all_keys = []
    raw_r, raw_l, raw_86 = [], [], []
    for f in sorted(fol_paras.keys(), key=lambda x: (leaf_num(x), 0 if x.endswith("r") else 1)):
        for k, ws in enumerate(fol_paras[f]):
            vr, vl, v86 = para_vecs(ws)
            all_keys.append((f, k))
            raw_r.append(vr)
            raw_l.append(vl)
            raw_86.append(v86)

    M_r = np.array(raw_r) - np.mean(raw_r, axis=0)
    M_l = np.array(raw_l) - np.mean(raw_l, axis=0)
    M_86 = np.array(raw_86) - np.mean(raw_86, axis=0)

    # Map folio -> list of centered paragraph vectors for each space
    spaces = {"Right_18": M_r, "Left_18": M_l, "All_86D": M_86}
    fol_pvecs = {sp: defaultdict(list) for sp in spaces}
    for idx_k, (f, _) in enumerate(all_keys):
        for sp, Mat in spaces.items():
            fol_pvecs[sp][f].append(Mat[idx_k])

    # Complete R/V leaves (both r and v present with >= 2 paragraphs each)
    complete_leaves = sorted(
        {leaf_num(f) for f in fol_paras if f"f{leaf_num(f)}r" in fol_paras and f"f{leaf_num(f)}v" in fol_paras}
    )

    part_a = {}
    for sp in ["Right_18", "Left_18", "All_86D"]:
        pvecs = fol_pvecs[sp]
        # Per-leaf metrics on the 11 complete leaves:
        # 1) single-para boundary (r_last <-> v_first) vs single-para distant (r_first <-> v_last)
        # 2) 2-para block boundary (mean of last 2 of r <-> mean of first 2 of v) vs distant (first 2 of r <-> last 2 of v)
        # 3) cross-leaf same-bifolium vs diff-bifolium background (mean of r_first/v_last vs other leaves' paras)
        b1_list, d1_list = [], []
        b2_list, d2_list = [], []
        bg_diffbif_list, bg_samebif_list = [], []
        within_page_adj_list = []

        for l in complete_leaves:
            fr, fv = f"f{l}r", f"f{l}v"
            pr_l, pv_l = pvecs[fr], pvecs[fv]
            b1 = cos_sim(pr_l[-1], pv_l[0])
            d1 = cos_sim(pr_l[0], pv_l[-1])
            b2 = cos_sim(np.mean(pr_l[-2:], axis=0), np.mean(pv_l[:2], axis=0))
            d2 = cos_sim(np.mean(pr_l[:2], axis=0), np.mean(pv_l[-2:], axis=0))
            b1_list.append(b1)
            d1_list.append(d1)
            b2_list.append(b2)
            d2_list.append(d2)

            # Within-page adjacent paragraphs on this leaf
            w_adj = [cos_sim(pr_l[i], pr_l[i + 1]) for i in range(len(pr_l) - 1)] + [
                cos_sim(pv_l[i], pv_l[i + 1]) for i in range(len(pv_l) - 1)
            ]
            within_page_adj_list.append(float(np.mean(w_adj)))

            # Background: compare (first-2 of r, last-2 of v) against random/all 2-para ends of OTHER leaves
            my_b = fmeta[fr].get("B", "?")
            sb_sims, db_sims = [], []
            u_r2 = np.mean(pr_l[:2], axis=0)
            u_v2 = np.mean(pv_l[-2:], axis=0)
            for l2 in complete_leaves:
                if l2 == l:
                    continue
                fr2, fv2 = f"f{l2}r", f"f{l2}v"
                o_r2 = np.mean(pvecs[fr2][:2], axis=0)
                o_v2 = np.mean(pvecs[fv2][-2:], axis=0)
                s_val = 0.5 * (cos_sim(u_r2, o_v2) + cos_sim(u_v2, o_r2))
                if fmeta[fr2].get("B", "?") == my_b:
                    sb_sims.append(s_val)
                else:
                    db_sims.append(s_val)
            bg_samebif_list.append(float(np.mean(sb_sims)) if sb_sims else 0.0)
            bg_diffbif_list.append(float(np.mean(db_sims)) if db_sims else 0.0)

        diff_b1_d1 = [b - d for b, d in zip(b1_list, d1_list)]
        diff_b2_d2 = [b - d for b, d in zip(b2_list, d2_list)]
        diff_d2_bg = [d - bg for d, bg in zip(d2_list, bg_diffbif_list)]
        diff_d2_sb = [d - sb for d, sb in zip(d2_list, bg_samebif_list)]

        p_ar1_1p = exact_sign_flip_p(diff_b1_d1)
        p_ar1_2p = exact_sign_flip_p(diff_b2_d2)
        p_anc_vs_bg = exact_sign_flip_p(diff_d2_bg)
        p_anc_vs_sb = exact_sign_flip_p(diff_d2_sb)

        part_a[sp] = {
            "n_complete_leaves": len(complete_leaves),
            "within_page_adj_mean": round(float(np.mean(within_page_adj_list)), 4),
            "boundary_1p_rlast_vfirst_mean": round(float(np.mean(b1_list)), 4),
            "distant_1p_rfirst_vlast_mean": round(float(np.mean(d1_list)), 4),
            "delta_1p_boundary_minus_distant": round(float(np.mean(diff_b1_d1)), 4),
            "p_exact_signflip_1p_boundary_gt_distant": float(f"{p_ar1_1p:.4e}"),
            "boundary_2p_block_mean": round(float(np.mean(b2_list)), 4),
            "distant_2p_block_mean": round(float(np.mean(d2_list)), 4),
            "delta_2p_boundary_minus_distant": round(float(np.mean(diff_b2_d2)), 4),
            "p_exact_signflip_2p_boundary_gt_distant": float(f"{p_ar1_2p:.4e}"),
            "cross_leaf_same_bif_2p_mean": round(float(np.mean(bg_samebif_list)), 4),
            "cross_leaf_diff_bif_bg_2p_mean": round(float(np.mean(bg_diffbif_list)), 4),
            "delta_distant_same_leaf_minus_bg": round(float(np.mean(diff_d2_bg)), 4),
            "p_exact_signflip_distant_gt_bg": float(f"{p_anc_vs_bg:.4e}"),
            "delta_distant_same_leaf_minus_same_bif": round(float(np.mean(diff_d2_sb)), 4),
            "p_exact_signflip_distant_gt_same_bif": float(f"{p_anc_vs_sb:.4e}"),
        }
        print(
            f"  [Part A {sp:8s} n={len(complete_leaves)}] 1p: Bound={part_a[sp]['boundary_1p_rlast_vfirst_mean']:+.4f} vs Dist={part_a[sp]['distant_1p_rfirst_vlast_mean']:+.4f} (p={p_ar1_1p:.4f}) | "
            f"2p: Bound={part_a[sp]['boundary_2p_block_mean']:+.4f} vs Dist={part_a[sp]['distant_2p_block_mean']:+.4f} (p={p_ar1_2p:.4f}) | "
            f"Dist vs DiffBif-BG={part_a[sp]['cross_leaf_diff_bif_bg_2p_mean']:+.4f} (p={p_anc_vs_bg:.4e}) | Dist vs SameBif={part_a[sp]['cross_leaf_same_bif_2p_mean']:+.4f} (p={p_anc_vs_sb:.4f})"
        )

    # Part B: Sheet-by-Sheet Transition Audit (All-86D) comparing B5 (f107/f112) vs 5 Concordant Sheets
    pvecs86 = fol_pvecs["All_86D"]
    by_bif = defaultdict(list)
    for f in sorted(fol_paras.keys(), key=lambda x: (leaf_num(x), 0 if x.endswith("r") else 1)):
        by_bif[fmeta[f].get("B", "?")].append(f)

    sheets_b = []
    for b in sorted(by_bif.keys(), key=lambda x: int(x) if str(x).isdigit() else 99):
        fs = by_bif[b]
        l_nums = sorted({leaf_num(f) for f in fs})
        # Folio mean vectors
        f_means = {f: np.mean(pvecs86[f], axis=0) for f in fs}
        rv_sims = []
        for l in l_nums:
            if f"f{l}r" in f_means and f"f{l}v" in f_means:
                rv_sims.append(cos_sim(f_means[f"f{l}r"], f_means[f"f{l}v"]))
        conj_sims = []
        if len(l_nums) == 2:
            l1, l2 = l_nums
            for f1 in [x for x in fs if leaf_num(x) == l1]:
                for f2 in [x for x in fs if leaf_num(x) == l2]:
                    conj_sims.append(cos_sim(f_means[f1], f_means[f2]))
        # Within-page & R->V boundary step norms (L2 distance between consecutive paragraphs)
        wp_steps, rv_steps = [], []
        for l in l_nums:
            fr, fv = f"f{l}r", f"f{l}v"
            if fr in pvecs86:
                for i in range(len(pvecs86[fr]) - 1):
                    wp_steps.append(float(np.linalg.norm(pvecs86[fr][i + 1] - pvecs86[fr][i])))
            if fv in pvecs86:
                for i in range(len(pvecs86[fv]) - 1):
                    wp_steps.append(float(np.linalg.norm(pvecs86[fv][i + 1] - pvecs86[fv][i])))
            if fr in pvecs86 and fv in pvecs86:
                rv_steps.append(float(np.linalg.norm(pvecs86[fv][0] - pvecs86[fr][-1])))
        entry = {
            "bifolium_B": b,
            "leaves": [f"f{l}" for l in l_nums],
            "n_folios": len(fs),
            "n_paras": sum(len(pvecs86[f]) for f in fs),
            "mean_rv_cos_all86d": round(float(np.mean(rv_sims)), 4) if rv_sims else None,
            "mean_conjoint_cos_all86d": round(float(np.mean(conj_sims)), 4) if conj_sims else None,
            "mean_within_page_step_l2": round(float(np.mean(wp_steps)), 4) if wp_steps else None,
            "mean_rv_boundary_step_l2": round(float(np.mean(rv_steps)), 4) if rv_steps else None,
        }
        sheets_b.append(entry)
        print(
            f"  [Part B Sheet B={b} {entry['leaves']}] R/V_cos={entry['mean_rv_cos_all86d']:+.3f} | "
            f"Conj_cos={entry['mean_conjoint_cos_all86d']:+.3f} | WithinPage_L2={entry['mean_within_page_step_l2']:.3f} | RV_Bound_L2={entry['mean_rv_boundary_step_l2']:.3f}"
        )

    out = {
        "experiment": "Exp1077",
        "title": "Stars Q20 B5 Discordant Sheet Audit & 2p R/V Lock Mechanism (Boundary AR(1) vs Whole-Leaf Static Anchor)",
        "sample_counts": {
            "n_q20_folios": len(fol_paras),
            "n_q20_paragraphs_ge10tok": len(all_keys),
            "n_complete_rv_leaves": len(complete_leaves),
            "complete_rv_leaves": [f"f{l}" for l in complete_leaves],
        },
        "part_a_boundary_ar1_vs_leaf_anchor": part_a,
        "part_b_sheet_by_sheet_all86d": sheets_b,
    }
    out_path = ROOT / "results/exp1077_stars_q20_b5_discordant_sheet_and_rv_boundary_ar1_vs_leaf_anchor.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")
    return out


if __name__ == "__main__":
    run_exp1077()
