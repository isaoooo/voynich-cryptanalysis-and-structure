#!/usr/bin/env python3
"""
Exp1109: Resolving Contradiction #1 — Do MS 408's Sole Surviving Botanical Visual Hits
(Exp323/328: vertical_paint_centroid & root_to_canopy_ratio vs Arch1/Arch2 & RF:t/G:t/RF:h/P:ch;
Exp446/451/468: w0 S:ol vs green_foliage_pct on Scribe-1 Herbal-A n=87)
Survive Exp1081's 3 Raw-Image Ink Features + Left-18 PC1 + 4-Page Bifolium Fixed Effects?

Protocol on Scribe-1 Currier-A Herbal (n=87 folios, OCR-verified raw 150dpi images):
  - Extracts Exp1081's exact 3 raw-image writing-ink features (ink_luminance_drop, ink_warmth_rb,
    ink_hue_rg) and post-5-confound Left-18 PC1 across all 87 folios.
  - Tests 4 progressive control tiers (Partial Spearman + 2,000x Within-Quire / Within-Bifolium
    Stratified Permutation + BH-FDR):
      Tier 0 (Baseline Exp323/328/446): Within-Quire centering + Layout (n_tokens, total_paint_pct)
      Tier 1 (+ Raw Ink 3D): Tier 0 + (ink_luminance_drop, ink_warmth_rb, ink_hue_rg)
      Tier 2 (+ Ink 3D + Left-18 PC1): Tier 1 + Left-18 PC1
      Tier 3 (+ 4-Page Bifolium Fixed Effects + Ink 3D + Left-18 PC1): Strictly within-bifolium
             demeaning (removing 100% of 4-page sheet / ink-batch / session effects) + Layout +
             Ink 3D + Left-18 PC1 + 2,000x within-bifolium permutation!
  - Evaluates:
      Part 1: Exp323 (4 pairs: Arch1/Arch2 x vert_centroid / root_to_canopy)
      Part 2: Exp328 (4 headline drivers RF:t, G:t, RF:h, P:ch + full 22x2=44 BH-FDR scan)
      Part 3: Exp446/451/468 (w0 S:ol vs green_foliage_pct + medial S:ol control)

Graceful fallback if local_data/pages_150dpi/ is absent (CI-safe).
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots
from exp305_all_label_types_5slot_physical_taxonomy import _bh_fdr
from exp313_90fig_milestone_unified_5slot_physical_functional_rulebook import RULEBOOK_22
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings
from exp1068_herbalA_orthogonal_r18_scale_variance_decomp_and_confound_audit import leaf_num
from exp1081_herbalA_scribe1_raw_image_ink_pigment_layout_4p_lock_and_prefix_audit import (
    load_rgb_image,
    extract_herbal_page_features,
)

OUT_JSON = ROOT / "results" / "exp1109_herbalA_exp323_328_446_ink_and_bifolium_confound_closure.json"


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def _demean_by_group(arr: np.ndarray, groups: list[str]) -> np.ndarray:
    out = arr.astype(float).copy()
    gmap: dict[str, list[int]] = defaultdict(list)
    for i, g in enumerate(groups):
        gmap[g].append(i)
    for idxs in gmap.values():
        out[idxs] -= float(np.mean(out[idxs]))
    return out


def _residualize(y: np.ndarray, X_cov: np.ndarray) -> np.ndarray:
    if X_cov.shape[1] == 0:
        return y - float(np.mean(y))
    A = np.column_stack([np.ones(len(y)), X_cov])
    beta, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    return y - A @ beta


def _stratified_perm_p(
    x_res: np.ndarray,
    y_res: np.ndarray,
    groups: list[str],
    n_perm: int = 2000,
    seed: int = 1109,
) -> dict:
    r_obs, p_asym = spearmanr(x_res, y_res)
    r_obs = float(r_obs) if np.isfinite(r_obs) else 0.0
    p_asym = float(p_asym) if np.isfinite(p_asym) else 1.0

    # Pre-rank for fast exact Spearman permutation
    rx = rankdata(x_res)
    rx = rx - rx.mean()
    rx_norm = float(np.linalg.norm(rx)) + 1e-12
    ry = rankdata(y_res)
    ry = ry - ry.mean()
    ry_norm = float(np.linalg.norm(ry)) + 1e-12

    gmap: dict[str, list[int]] = defaultdict(list)
    for i, g in enumerate(groups):
        gmap[g].append(i)
    g_idxs = [np.array(idxs, dtype=int) for idxs in gmap.values() if len(idxs) >= 2]

    rng = np.random.default_rng(seed)
    ge_cnt = 0
    for _ in range(n_perm):
        ry_p = ry.copy()
        for idxs in g_idxs:
            ry_p[idxs] = rng.permutation(ry_p[idxs])
        r_p = float(np.dot(rx, ry_p) / (rx_norm * ry_norm))
        if abs(r_p) >= abs(r_obs) - 1e-12:
            ge_cnt += 1
    p_perm = float((1 + ge_cnt) / (n_perm + 1))
    return {
        "r": round(r_obs, 4),
        "p_asym": round(p_asym, 6),
        "p_perm": round(p_perm, 5),
    }


def _eval_4_tiers(
    x_raw: np.ndarray,
    y_raw: np.ndarray,
    quires: list[str],
    bifolia: list[str],
    cov_layout: np.ndarray,
    cov_ink3: np.ndarray,
    cov_l18: np.ndarray,
    seed: int = 1109,
) -> dict:
    # Rank-transform continuous variables (matching Exp323/328/446 partial Spearman)
    xr = rankdata(x_raw)
    yr = rankdata(y_raw)
    c_lay = np.column_stack([rankdata(cov_layout[:, j]) for j in range(cov_layout.shape[1])])
    c_ink = np.column_stack([rankdata(cov_ink3[:, j]) for j in range(cov_ink3.shape[1])])
    c_l18 = rankdata(cov_l18).reshape(-1, 1)

    # Demean within Quire for Tiers 0, 1, 2
    xq = _demean_by_group(xr, quires)
    yq = _demean_by_group(yr, quires)
    lay_q = np.column_stack([_demean_by_group(c_lay[:, j], quires) for j in range(c_lay.shape[1])])
    ink_q = np.column_stack([_demean_by_group(c_ink[:, j], quires) for j in range(c_ink.shape[1])])
    l18_q = _demean_by_group(c_l18[:, 0], quires).reshape(-1, 1)

    t0 = _stratified_perm_p(_residualize(xq, lay_q), _residualize(yq, lay_q), quires, seed=seed)
    t1_cov = np.column_stack([lay_q, ink_q])
    t1 = _stratified_perm_p(_residualize(xq, t1_cov), _residualize(yq, t1_cov), quires, seed=seed + 1)
    t2_cov = np.column_stack([lay_q, ink_q, l18_q])
    t2 = _stratified_perm_p(_residualize(xq, t2_cov), _residualize(yq, t2_cov), quires, seed=seed + 2)

    # Tier 3: Strictly within-Bifolium (4-page sheet) fixed effects + Layout + Ink 3D + Left-18 PC1
    # Only folios in bifolia with >=2 pages contribute non-zero variation; permute strictly within bifolia
    xb = _demean_by_group(xr, bifolia)
    yb = _demean_by_group(yr, bifolia)
    lay_b = np.column_stack([_demean_by_group(c_lay[:, j], bifolia) for j in range(c_lay.shape[1])])
    ink_b = np.column_stack([_demean_by_group(c_ink[:, j], bifolia) for j in range(c_ink.shape[1])])
    l18_b = _demean_by_group(c_l18[:, 0], bifolia).reshape(-1, 1)
    t3_cov = np.column_stack([lay_b, ink_b, l18_b])
    t3 = _stratified_perm_p(_residualize(xb, t3_cov), _residualize(yb, t3_cov), bifolia, seed=seed + 3)

    # Also Tier 3b: Within-Bifolium fixed effects + Layout ONLY (isolating bifolium FE before ink/L18)
    t3_fe_only = _stratified_perm_p(_residualize(xb, lay_b), _residualize(yb, lay_b), bifolia, seed=seed + 4)

    return {
        "T0_Quire_Layout": t0,
        "T1_Plus_Ink3D": t1,
        "T2_Plus_Ink3D_L18": t2,
        "T3a_BifoliumFE_Layout": t3_fe_only,
        "T3b_BifoliumFE_Ink3D_L18": t3,
    }


def run_exp1109() -> dict:
    print("=== Exp1109: Exp323/328 & Exp446 Visual Hits vs Exp1081 Raw Ink 3D + Left-18 PC1 + 4p Bifolium FE ===")
    img_dir = ROOT / "local_data/pages_150dpi"
    map_path = ROOT / "local_data/folio_pdf_map.json"
    if not (img_dir / "p004.jpg").exists() or not map_path.exists():
        print("  [SKIP] local_data/pages_150dpi/ not found; returning graceful stub.")
        return {"experiment": "Exp1109", "status": "skipped_no_local_data"}

    pdf_map_raw = json.loads(map_path.read_text(encoding="utf-8"))
    def folio_to_pdf(f: str) -> int | None:
        if f == "f1r":
            return 4
        if f in pdf_map_raw:
            return int(pdf_map_raw[f]) + 2
        return None

    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    r318 = json.loads((ROOT / "results/exp318_quire20_239_recipes_unsupervised_5slot_clustering.json").read_text(encoding="utf-8"))
    vdesc = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    v_folios = vdesc.get("folios", {})

    lines_obj, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    all_p_ws = [t.word for r in lines_obj if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    left_ring = sorted(list(r1_set), key=lambda x: (x == "", x))
    p_idx = {p: i for i, p in enumerate(left_ring)}

    feats_22 = [r[1] for r in RULEBOOK_22]
    f2i = {ft: i for i, ft in enumerate(feats_22)}
    arch_names = ["Archetype_0", "Archetype_1", "Archetype_2"]
    arch_vecs = {a: np.array(r318["k3_archetype_profiles"][a]["mean_22feat_raw"], dtype=float) for a in arch_names}
    mean_arch = np.mean([arch_vecs[a] for a in arch_names], axis=0)

    folio_words = defaultdict(list)
    folio_w0 = defaultdict(list)
    folio_med = defaultdict(list)
    folio_lines = defaultdict(list)
    folio_meta = {}
    for ln in lines_obj:
        if ln.section == "H" and "P" in str(ln.locus_type or ""):
            ws = [t.word for t in ln.tokens if re.match(r"^[a-z]+$", t.word)]
            if not ws:
                continue
            folio_words[ln.folio].extend(ws)
            folio_w0[ln.folio].append(ws[0])
            if len(ws) > 1:
                folio_med[ln.folio].extend(ws[1:])
            folio_lines[ln.folio].append(ln)
            folio_meta[ln.folio] = (str(ln.language), str(ln.hand), str(ln.quire))

    # Exact Exp323/328/446 Scribe-1 Herbal-A cohort (n=87)
    s1_folios = sorted(
        (
            f for f in folio_words
            if f in v_folios and len(folio_words[f]) >= 20 and folio_meta[f][0] == "A" and folio_meta[f][1] == "1"
        ),
        key=lambda x: (leaf_num(x), 0 if x.endswith("r") else 1),
    )

    valid_fols = []
    img_feats_list = []
    M_l18, l18_confs = [], []
    feat22_mat = []
    arch1_vals, arch2_vals = [], []
    w0_sol_vals, med_sol_vals = [], []
    vis_vert, vis_rc, vis_green, vis_paint, vis_illus = [], [], [], [], []
    n_tok_arr, n_line_arr = [], []

    for f in s1_folios:
        pdf_p = folio_to_pdf(f)
        img_path = img_dir / f"p{pdf_p:03d}.jpg" if pdf_p is not None else None
        if img_path is None or not img_path.exists():
            continue
        rgb = load_rgb_image(img_path)
        imf = extract_herbal_page_features(rgb)
        if imf is None:
            continue

        ws = folio_words[f]
        nt = len(ws)
        v22 = np.zeros(len(feats_22), dtype=float)
        for w in ws:
            p, g, v, rf, s = _extract_5slots(w, sub_map)
            for tag in (p, g, v, rf, s):
                if tag in f2i:
                    v22[f2i[tag]] += 1.0 / nt
        feat22_mat.append(v22)
        vc = v22 - mean_arch
        arch1_vals.append(_cos(vc, arch_vecs["Archetype_1"] - mean_arch))
        arch2_vals.append(_cos(vc, arch_vecs["Archetype_2"] - mean_arch))

        # Exp446 w0 S:ol & medial S:ol
        w0s = folio_w0[f]
        meds = folio_med[f]
        w0_sol_vals.append(sum(1 for w in w0s if _extract_5slots(w, sub_map)[4] == "S:ol") / max(len(w0s), 1))
        med_sol_vals.append(sum(1 for w in meds if _extract_5slots(w, sub_map)[4] == "S:ol") / max(len(meds), 1))

        # Exp1081 Left-18 vector & 5 surface confounds
        vl = np.zeros(18, dtype=float)
        for w in ws:
            pr, _, _ = strip_with_rings(w, r1_s, r3_s)
            vl[p_idx[pr] if pr in p_idx else p_idx[""]] += 1.0 / nt
        M_l18.append(vl)
        n_p0 = sum(1 for rec in folio_lines[f] if rec.is_para_start_line)
        n_w0 = len(folio_lines[f])
        l18_confs.append([np.log(nt), float(np.mean([len(w) for w in ws])), n_p0 / nt, n_w0 / nt, 1.0 if f.endswith("r") else 0.0])

        vd = v_folios[f]["features_16d"]
        vis_vert.append(float(vd["vertical_paint_centroid"]))
        vis_rc.append(float(vd["root_to_canopy_ratio"]))
        vis_green.append(float(vd["green_foliage_pct"]))
        vis_paint.append(float(vd["total_illustration_pct"]))
        vis_illus.append(float(vd["total_illustration_pct"]))
        n_tok_arr.append(float(nt))
        n_line_arr.append(float(n_w0))
        img_feats_list.append(imf)
        valid_fols.append(f)

    n_f = len(valid_fols)
    print(f"  Matched Scribe-1 Herbal-A cohort with raw 150dpi images: {n_f}/{len(s1_folios)}")

    # Compute Exp1081 Left-18 PC1
    M_l18 = np.array(M_l18)
    X_c = np.column_stack([np.ones(n_f), np.array(l18_confs)])
    beta_c, _, _, _ = np.linalg.lstsq(X_c, M_l18, rcond=None)
    M_l18_res = M_l18 - X_c @ beta_c
    _, _, vt = np.linalg.svd(M_l18_res, full_matrices=False)
    pc1_l18 = M_l18_res @ vt[0]
    if "cho" in p_idx and vt[0][p_idx["cho"]] < 0:
        pc1_l18 = -pc1_l18

    quires = [str(fmeta[f].get("Q", "?")) for f in valid_fols]
    bifolia = [f"{fmeta[f].get('Q', '?')}:{fmeta[f].get('B', '?')}" for f in valid_fols]
    n_unique_quires = len(set(quires))
    n_unique_bifolia = len(set(bifolia))
    bif_sizes = defaultdict(int)
    for b in bifolia:
        bif_sizes[b] += 1
    n_multi_bifolia = sum(1 for c in bif_sizes.values() if c >= 2)
    n_folios_in_multi_bifolia = sum(c for c in bif_sizes.values() if c >= 2)

    cov_ink3 = np.array([[d["ink_luminance_drop"], d["ink_warmth_rb"], d["ink_hue_rg"]] for d in img_feats_list], dtype=float)
    cov_lay_323 = np.column_stack([np.array(n_tok_arr), np.array(vis_paint)])
    cov_lay_446 = np.column_stack([np.array(n_line_arr), np.array(vis_illus)])

    feat22_mat = np.array(feat22_mat)
    arch1_vals = np.array(arch1_vals)
    arch2_vals = np.array(arch2_vals)
    w0_sol_vals = np.array(w0_sol_vals)
    med_sol_vals = np.array(med_sol_vals)
    vis_vert = np.array(vis_vert)
    vis_rc = np.array(vis_rc)
    vis_green = np.array(vis_green)

    # Diagnostic: Do visual features themselves correlate with Ink 3D or Left-18 PC1?
    diag_vis_vs_ink = {}
    for vname, varr in [("vertical_paint_centroid", vis_vert), ("root_to_canopy_ratio", vis_rc), ("green_foliage_pct", vis_green)]:
        sub = {}
        for j, iname in enumerate(["ink_luminance_drop", "ink_warmth_rb", "ink_hue_rg"]):
            rv, pv = spearmanr(_demean_by_group(rankdata(varr), quires), _demean_by_group(rankdata(cov_ink3[:, j]), quires))
            sub[iname] = {"r_wq": round(float(rv), 4), "p_wq": round(float(pv), 5)}
        rv_l, pv_l = spearmanr(_demean_by_group(rankdata(varr), quires), _demean_by_group(rankdata(pc1_l18), quires))
        sub["Left18_PC1"] = {"r_wq": round(float(rv_l), 4), "p_wq": round(float(pv_l), 5)}
        diag_vis_vs_ink[vname] = sub

    # Part 1: Exp323 (4 pairs: Arch1/Arch2 x vert_centroid / root_to_canopy)
    part1_exp323 = {}
    pairs_323 = [
        ("Arch1_vs_vert_centroid", arch1_vals, vis_vert),
        ("Arch1_vs_root_to_canopy", arch1_vals, vis_rc),
        ("Arch2_vs_vert_centroid", arch2_vals, vis_vert),
        ("Arch2_vs_root_to_canopy", arch2_vals, vis_rc),
    ]
    for idx, (pname, x, y) in enumerate(pairs_323):
        part1_exp323[pname] = _eval_4_tiers(x, y, quires, bifolia, cov_lay_323, cov_ink3, pc1_l18, seed=11090 + idx * 10)

    # Part 2: Exp328 (4 headline drivers + full 22x2=44 BH-FDR scan across all 4 tiers)
    headline_328 = ["RF:t", "G:t", "RF:h", "P:ch"]
    part2_headline = {}
    all_44_rows = []
    for fi, fname in enumerate(feats_22):
        for vname, varr in [("vert_centroid", vis_vert), ("root_to_canopy", vis_rc)]:
            res_4t = _eval_4_tiers(feat22_mat[:, fi], varr, quires, bifolia, cov_lay_323, cov_ink3, pc1_l18, seed=12000 + fi * 20 + (0 if vname == "vert_centroid" else 10))
            row = {"feature": fname, "visual": vname, "tiers": res_4t}
            all_44_rows.append(row)
            if fname in headline_328:
                part2_headline[f"{fname}_vs_{vname}"] = res_4t

    # Apply BH-FDR across all 44 pairs for each tier (both p_asym and p_perm)
    tier_names = ["T0_Quire_Layout", "T1_Plus_Ink3D", "T2_Plus_Ink3D_L18", "T3a_BifoliumFE_Layout", "T3b_BifoliumFE_Ink3D_L18"]
    part2_fdr_summary = {}
    for tn in tier_names:
        p_as = [r["tiers"][tn]["p_asym"] for r in all_44_rows]
        p_pm = [r["tiers"][tn]["p_perm"] for r in all_44_rows]
        q_as = _bh_fdr(p_as)
        q_pm = _bh_fdr(p_pm)
        surv_as = []
        surv_pm = []
        for r, qa, qp in zip(all_44_rows, q_as, q_pm):
            r["tiers"][tn]["q_asym_44"] = round(float(qa), 5)
            r["tiers"][tn]["q_perm_44"] = round(float(qp), 5)
            if qa < 0.05:
                surv_as.append(f"{r['feature']}_vs_{r['visual']} (r={r['tiers'][tn]['r']:+.3f}, q={qa:.4f})")
            if qp < 0.05:
                surv_pm.append(f"{r['feature']}_vs_{r['visual']} (r={r['tiers'][tn]['r']:+.3f}, q={qp:.4f})")
        part2_fdr_summary[tn] = {
            "n_surviving_bh_fdr_005_asym": len(surv_as),
            "n_surviving_bh_fdr_005_perm": len(surv_pm),
            "survivors_asym": surv_as,
            "survivors_perm": surv_pm,
        }

    # Part 3: Exp446/451/468 (w0 S:ol vs green_foliage_pct + medial S:ol control)
    part3_exp446 = {
        "w0_S_ol_vs_green_foliage": _eval_4_tiers(w0_sol_vals, vis_green, quires, bifolia, cov_lay_446, cov_ink3, pc1_l18, seed=13000),
        "medial_S_ol_vs_green_foliage_ctrl": _eval_4_tiers(med_sol_vals, vis_green, quires, bifolia, cov_lay_446, cov_ink3, pc1_l18, seed=13010),
    }

    res = {
        "experiment": "Exp1109",
        "title": "Herbal-A Scribe-1 Sole Visual Hits (Exp323/328 & Exp446/451/468) Under Exp1081 Raw Ink 3D, Left-18 PC1, and 4-Page Bifolium Fixed Effects",
        "cohort": {
            "n_folios": n_f,
            "n_quires": n_unique_quires,
            "n_bifolia_total": n_unique_bifolia,
            "n_bifolia_ge2_pages": n_multi_bifolia,
            "n_folios_in_ge2_bifolia": n_folios_in_multi_bifolia,
        },
        "diagnostic_visual_vs_ink3d_and_l18_within_quire": diag_vis_vs_ink,
        "part1_exp323_archetypes_4pairs": part1_exp323,
        "part2_exp328_44pair_bh_fdr_summary": part2_fdr_summary,
        "part2_exp328_headline_drivers": part2_headline,
        "part3_exp446_w0_sol_vs_green_foliage": part3_exp446,
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n--- PART 1: EXP323 (Arch1/Arch2 x vert_centroid / root_to_canopy) ---")
    for k, v in part1_exp323.items():
        print(f"  {k:26s} | T0={v['T0_Quire_Layout']['r']:+.3f}(p={v['T0_Quire_Layout']['p_perm']:.4f}) | T1_Ink={v['T1_Plus_Ink3D']['r']:+.3f}(p={v['T1_Plus_Ink3D']['p_perm']:.4f}) | T2_InkL18={v['T2_Plus_Ink3D_L18']['r']:+.3f}(p={v['T2_Plus_Ink3D_L18']['p_perm']:.4f}) | T3a_BifFE={v['T3a_BifoliumFE_Layout']['r']:+.3f}(p={v['T3a_BifoliumFE_Layout']['p_perm']:.4f}) | T3b_Full={v['T3b_BifoliumFE_Ink3D_L18']['r']:+.3f}(p={v['T3b_BifoliumFE_Ink3D_L18']['p_perm']:.4f})")

    print("\n--- PART 2: EXP328 (44-PAIR BH-FDR<0.05 SURVIVORS BY TIER) ---")
    for tn in tier_names:
        s = part2_fdr_summary[tn]
        print(f"  {tn:26s}: asym={s['n_surviving_bh_fdr_005_asym']}/44 | perm={s['n_surviving_bh_fdr_005_perm']}/44 | {s['survivors_perm'][:4]}")

    print("\n--- PART 3: EXP446 (w0 S:ol vs green_foliage_pct) ---")
    for k, v in part3_exp446.items():
        print(f"  {k:34s} | T0={v['T0_Quire_Layout']['r']:+.3f}(p={v['T0_Quire_Layout']['p_perm']:.4f}) | T1_Ink={v['T1_Plus_Ink3D']['r']:+.3f}(p={v['T1_Plus_Ink3D']['p_perm']:.4f}) | T2_InkL18={v['T2_Plus_Ink3D_L18']['r']:+.3f}(p={v['T2_Plus_Ink3D_L18']['p_perm']:.4f}) | T3a_BifFE={v['T3a_BifoliumFE_Layout']['r']:+.3f}(p={v['T3a_BifoliumFE_Layout']['p_perm']:.4f}) | T3b_Full={v['T3b_BifoliumFE_Ink3D_L18']['r']:+.3f}(p={v['T3b_BifoliumFE_Ink3D_L18']['p_perm']:.4f})")
    print(f"Saved -> {OUT_JSON.relative_to(ROOT)}")
    return res


if __name__ == "__main__":
    run_exp1109()
