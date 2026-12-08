#!/usr/bin/env python3
"""
Exp1081 (Layer-4 Direct Raw Image x Physical Production Unit Audit — Herbal-A Scribe-1 95 Folios):
Extracts 12 physical production features directly from local_data/pages_150dpi/ raw 150dpi RGB
images for Scribe-1 Herbal-A (n=95 folios; using OCR-verified folio_pdf_map+2 & f1r=p004):
  - Ink batch (3): ink_luminance_drop, ink_warmth_rb, ink_hue_rg (on thin writing strokes outside paint),
  - Botanical pigment batch (5): green, blue, red, brown pigment fractions & total paint area,
  - Layout density (2): text_area_frac, line_density,
  - Parchment sheet physics (2, built-in physical positive control): parchment_L, parchment_yellow.
Tests via within-quire 2,000x bifolium-pair permutation:
  Part A: Do physical image features themselves lock at the 4-page bifolium (sheet) level?
  Part B: Does the Herbal-A 4-page Left-18 prefix lock (cho-/<NULL> vs y-/da-, Exp1073/1078)
          correlate with ink batch, pigment batch, layout, or parchment tone, and does it survive
          full OLS residualization of all 12 physical image features?
Graceful fallback: if local_data/pages_150dpi/ is absent, exits cleanly without failing tests.
Zero historical plaintext words are claimed.
"""
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import ndimage, stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings
from exp1068_herbalA_orthogonal_r18_scale_variance_decomp_and_confound_audit import leaf_num


def load_rgb_image(img_path: Path, w: int = 1275, h: int = 1650) -> np.ndarray:
    try:
        from PIL import Image
        with Image.open(img_path) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8)
    except ImportError:
        raw = subprocess.check_output(
            ["ffmpeg", "-v", "error", "-i", str(img_path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        )
        return np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 3))


def bh_fdr(pvals: list[float]) -> list[float]:
    n = len(pvals)
    if n == 0:
        return []
    order = np.argsort(pvals)
    qvals = np.empty(n, dtype=float)
    prev = 1.0
    for rank in range(n - 1, -1, -1):
        idx = order[rank]
        val = min(prev, pvals[idx] * n / (rank + 1))
        qvals[idx] = val
        prev = val
    return [float(x) for x in qvals]


def extract_herbal_page_features(rgb: np.ndarray) -> dict:
    """Extract 12 physical production features from a 1275x1650 Herbal-A scan (downsampled 2x for speed & stability)."""
    # Downsample 2x -> 825x637 (still ~75dpi, super crisp for ink strokes & pigments, 4x faster)
    ds = rgb[::2, ::2, :].astype(np.float32)
    # Central parchment frame excluding Beinecke header & outer black border
    crop = ds[105:765, 95:545, :]
    R, G, B = crop[:, :, 0], crop[:, :, 1], crop[:, :, 2]
    L = 0.299 * R + 0.587 * G + 0.114 * B

    # Parchment valid mask (exclude dark scan border / deep gutter shadow L < 85)
    valid = L > 85.0
    if valid.sum() < 5000:
        return None
    L_val = L[valid]
    # Clean parchment background: pixels in 65th..92nd brightness percentile
    p65, p92 = float(np.percentile(L_val, 65)), float(np.percentile(L_val, 92))
    bg_mask = valid & (L >= p65) & (L <= p92)
    R_bg = float(np.median(R[bg_mask]))
    G_bg = float(np.median(G[bg_mask]))
    B_bg = float(np.median(B[bg_mask]))
    L_bg = float(np.median(L[bg_mask]))

    # Relative deviations from this page's own clean parchment
    l_drop = L_bg - L
    d_rg = (R - G) - (R_bg - G_bg)
    d_gr = -d_rg
    d_br = (B - R) - (B_bg - R_bg)
    d_rb = (R - B) - (R_bg - B_bg)

    # Dark/marked pixels relative to parchment
    dark = valid & (l_drop > 18.0)
    # Local 9x9 density separates solid painted botanical regions (>= 0.55) from thin writing-ink strokes (< 0.45)
    local_fill = ndimage.uniform_filter(dark.astype(np.float32), size=9)

    # 1. Botanical pigment channels (on valid parchment)
    green_m = valid & (l_drop > 12.0) & (d_gr > 4.5)
    blue_m = valid & (l_drop > 12.0) & (d_br > 8.0) & (~green_m)
    red_m = valid & (l_drop > 10.0) & (d_rg > 14.0) & (d_rb > 18.0) & (~green_m) & (~blue_m)
    brown_m = valid & (l_drop > 24.0) & (local_fill >= 0.52) & (~green_m) & (~blue_m) & (~red_m)
    paint_any = green_m | blue_m | red_m | brown_m

    n_val = float(valid.sum())
    pigment_green = float(green_m.sum() / n_val)
    pigment_blue = float(blue_m.sum() / n_val)
    pigment_red = float(red_m.sum() / n_val)
    pigment_brown = float(brown_m.sum() / n_val)
    total_paint = float(paint_any.sum() / n_val)

    # 2. Writing-ink strokes: thin dark strokes outside painted blobs (dilate paint by 3px to avoid paint edges)
    paint_dil = ndimage.binary_dilation(paint_any, iterations=2)
    ink_m = valid & (l_drop > 22.0) & (local_fill < 0.48) & (~paint_dil)
    if ink_m.sum() >= 80:
        ink_l_drop = float(np.median(l_drop[ink_m]))
        ink_warmth_rb = float(np.median(d_rb[ink_m]))
        ink_hue_rg = float(np.median(d_rg[ink_m]))
    else:
        ink_l_drop, ink_warmth_rb, ink_hue_rg = 0.0, 0.0, 0.0

    # 3. Layout density
    text_area_frac = float(ink_m.sum() / n_val)
    row_ink_density = ink_m.mean(axis=1)
    line_density = float((row_ink_density > 0.025).mean())

    return {
        "ink_luminance_drop": round(ink_l_drop, 3),
        "ink_warmth_rb": round(ink_warmth_rb, 3),
        "ink_hue_rg": round(ink_hue_rg, 3),
        "pigment_green_frac": round(pigment_green, 5),
        "pigment_blue_frac": round(pigment_blue, 5),
        "pigment_red_frac": round(pigment_red, 5),
        "pigment_brown_frac": round(pigment_brown, 5),
        "total_paint_area_frac": round(total_paint, 5),
        "text_area_frac": round(text_area_frac, 5),
        "line_density": round(line_density, 4),
        "parchment_L": round(L_bg, 2),
        "parchment_yellow": round(R_bg - B_bg, 2),
        "n_ink_pixels": int(ink_m.sum()),
    }


def within_quire_bifolium_lock(vals: np.ndarray, quires: list[str], bifolia: list[str], leaves: list[int], n_perm: int = 2000, seed: int = 1081) -> dict:
    """Exact Exp1073/1078 within-quire 4-page bifolium variance share (Bif-in-Q) & conjoint leaf r."""
    rng = np.random.default_rng(seed)
    # Leaf-level means (since a bifolium pairs two leaves; permuting leaves within each quire tests 4p sheet lock!)
    leaf_vals = defaultdict(list)
    leaf_q, leaf_b = {}, {}
    for v, q, b, lf in zip(vals, quires, bifolia, leaves):
        leaf_vals[lf].append(float(v))
        leaf_q[lf] = q
        leaf_b[lf] = b

    q_leaves = defaultdict(list)
    for lf in sorted(leaf_vals.keys()):
        q_leaves[leaf_q[lf]].append(lf)

    def calc_stats(b_assign: dict) -> tuple[float, float]:
        ss_within_q = 0.0
        ss_bif = 0.0
        c_x, c_y = [], []
        for q, lfs in q_leaves.items():
            if len(lfs) < 2:
                continue
            lv = np.array([np.mean(leaf_vals[lf]) for lf in lfs])
            qm = lv.mean()
            ss_within_q += float(np.sum((lv - qm) ** 2))
            by_b = defaultdict(list)
            for lf, v in zip(lfs, lv):
                by_b[b_assign[lf]].append(v)
            for b_vs in by_b.values():
                if len(b_vs) >= 1:
                    bm = float(np.mean(b_vs))
                    ss_bif += len(b_vs) * (bm - qm) ** 2
                if len(b_vs) == 2:
                    c_x.append(b_vs[0] - qm)
                    c_y.append(b_vs[1] - qm)
        bif_frac = ss_bif / max(ss_within_q, 1e-12)
        if len(c_x) >= 3:
            # Symmetrized conjoint r
            a = np.array(c_x + c_y)
            b = np.array(c_y + c_x)
            conj_r = float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 1e-12 else 0.0
        else:
            conj_r = 0.0
        return bif_frac, conj_r

    obs_frac, obs_r = calc_stats(leaf_b)
    ge = 0
    for _ in range(n_perm):
        perm_b = dict(leaf_b)
        for q, lfs in q_leaves.items():
            bs = [leaf_b[lf] for lf in lfs]
            rng.shuffle(bs)
            for lf, nb in zip(lfs, bs):
                perm_b[lf] = nb
        pf, _ = calc_stats(perm_b)
        if pf >= obs_frac - 1e-15:
            ge += 1
    return {
        "n_leaves": len(leaf_vals),
        "bif_in_q_pct": round(100.0 * obs_frac, 2),
        "conj_r": round(obs_r, 4),
        "p_perm": float(f"{(ge + 1) / (n_perm + 1):.4e}"),
    }


def run_exp1081() -> dict:
    print("=== Exp1081 (Layer-4 Raw Image x Physical Unit): Herbal-A Scribe-1 Ink/Pigment/Parchment 4p Lock & Prefix Audit ===")
    img_dir = ROOT / "local_data/pages_150dpi"
    map_path = ROOT / "local_data/folio_pdf_map.json"
    if not (img_dir / "p004.jpg").exists() or not map_path.exists():
        print("  [SKIP] local_data/pages_150dpi/ or folio_pdf_map.json not found; returning graceful stub.")
        return {"experiment": "Exp1081", "status": "skipped_no_local_data"}

    pdf_map_raw = json.loads(map_path.read_text(encoding="utf-8"))
    # OCR-verified mapping: f1r = p004, and all other Herbal-A folios = folio_pdf_map[f] + 2
    def folio_to_pdf(f: str) -> int | None:
        if f == "f1r":
            return 4
        if f in pdf_map_raw:
            return int(pdf_map_raw[f]) + 2
        return None

    # 1. Parse Herbal-A Scribe-1 (n=95 folios) & compute post-5-confound Left-18 PC1 (exact Exp1073/1078)
    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    left_ring = sorted(list(r1_set), key=lambda x: (x == "", x))
    p_idx = {p: i for i, p in enumerate(left_ring)}

    fol_lines = defaultdict(list)
    for r in lines:
        if r.locus_class == "P" and r.section == "H" and r.language == "A" and r.hand == "1":
            fol_lines[r.folio].append(r)

    fols = sorted(fol_lines.keys(), key=lambda x: (leaf_num(x), 0 if x.endswith("r") else 1))
    M_l18, confounds = [], []
    valid_fols = []
    img_feats_list = []
    missing_imgs = []

    for f in fols:
        pdf_p = folio_to_pdf(f)
        img_path = img_dir / f"p{pdf_p:03d}.jpg" if pdf_p is not None else None
        if img_path is None or not img_path.exists():
            missing_imgs.append(f)
            continue
        rgb = load_rgb_image(img_path)
        feats = extract_herbal_page_features(rgb)
        if feats is None:
            missing_imgs.append(f)
            continue

        # Text features + 5 surface confounds (log_tok, mean_wlen, p0_frac, w0_frac, recto_flag)
        ws_all = []
        n_p0, n_w0, n_lines = 0, 0, 0
        for rec in fol_lines[f]:
            w_line = [t.word for t in rec.tokens if re.match(r"^[a-z]+$", t.word)]
            if not w_line:
                continue
            n_lines += 1
            n_w0 += 1
            if rec.is_para_start_line:
                n_p0 += 1
            ws_all.extend(w_line)
        nt = max(len(ws_all), 1)
        vl = np.zeros(18, dtype=float)
        for w in ws_all:
            pr, _, _ = strip_with_rings(w, r1_s, r3_s)
            vl[p_idx[pr] if pr in p_idx else p_idx[""]] += 1.0 / nt
        M_l18.append(vl)
        confounds.append([
            np.log(nt),
            float(np.mean([len(w) for w in ws_all])),
            n_p0 / nt,
            n_w0 / nt,
            1.0 if f.endswith("r") else 0.0,
        ])
        valid_fols.append(f)
        img_feats_list.append(feats)

    print(f"  Herbal-A Scribe-1 images extracted: {len(valid_fols)}/{len(fols)} (missing={missing_imgs})")
    M_l18 = np.array(M_l18)
    X_conf = np.column_stack([np.ones(len(valid_fols)), np.array(confounds)])
    # Residualize 5 surface confounds out of Left-18
    beta_c, _, _, _ = np.linalg.lstsq(X_conf, M_l18, rcond=None)
    M_l18_res = M_l18 - X_conf @ beta_c
    _, _, vt = np.linalg.svd(M_l18_res, full_matrices=False)
    pc1_l18 = M_l18_res @ vt[0]
    # Orient so cho- loading is positive
    if "cho" in p_idx and vt[0][p_idx["cho"]] < 0:
        pc1_l18 = -pc1_l18

    quires = [fmeta[f].get("Q", "?") for f in valid_fols]
    bifolia = [fmeta[f].get("B", "?") for f in valid_fols]
    leaves = [leaf_num(f) for f in valid_fols]

    feat_names = [
        "ink_luminance_drop", "ink_warmth_rb", "ink_hue_rg",
        "pigment_green_frac", "pigment_blue_frac", "pigment_red_frac", "pigment_brown_frac", "total_paint_area_frac",
        "text_area_frac", "line_density",
        "parchment_L", "parchment_yellow",
    ]
    F_mat = np.array([[d[fn] for fn in feat_names] for d in img_feats_list], dtype=float)
    F_std = (F_mat - F_mat.mean(axis=0)) / (F_mat.std(axis=0) + 1e-12)

    # 2. Part A: 4-page bifolium lock of each physical image feature & Left-18 PC1 baseline
    l18_base_lock = within_quire_bifolium_lock(pc1_l18, quires, bifolia, leaves, n_perm=2000, seed=1081)
    print(f"  [Baseline Left-18 PC1 (n={len(valid_fols)})] Bif-in-Q = {l18_base_lock['bif_in_q_pct']:.1f}%, Conj_r = {l18_base_lock['conj_r']:+.3f}, p = {l18_base_lock['p_perm']:.4f}")

    part_a_locks = {}
    p_locks = []
    for i, fn in enumerate(feat_names):
        res_l = within_quire_bifolium_lock(F_mat[:, i], quires, bifolia, leaves, n_perm=2000, seed=1100 + i)
        part_a_locks[fn] = res_l
        p_locks.append(res_l["p_perm"])
    q_locks = bh_fdr(p_locks)
    for fn, ql in zip(feat_names, q_locks):
        part_a_locks[fn]["q_bh"] = round(ql, 4)
        r = part_a_locks[fn]
        print(f"  [Part A 4p Lock] {fn:22s}: Bif-in-Q={r['bif_in_q_pct']:5.1f}%, Conj_r={r['conj_r']:+.3f}, p={r['p_perm']:.4f}, q_BH={r['q_bh']:.4f}")

    # 3. Part B: Direct correlation of Left-18 PC1 vs each physical image feature (pooled & within-quire)
    # Within-quire centering
    q_groups = defaultdict(list)
    for idx, q in enumerate(quires):
        q_groups[q].append(idx)
    pc1_wq = pc1_l18.copy()
    F_wq = F_std.copy()
    for idxs in q_groups.values():
        pc1_wq[idxs] -= pc1_wq[idxs].mean()
        F_wq[idxs] -= F_wq[idxs].mean(axis=0)

    part_b_corrs = []
    for i, fn in enumerate(feat_names):
        r_pool, p_pool = stats.pearsonr(pc1_l18, F_mat[:, i])
        r_wq, p_wq = stats.pearsonr(pc1_wq, F_wq[:, i])
        part_b_corrs.append({
            "feature": fn,
            "r_pooled": round(float(r_pool), 4), "p_pooled": float(f"{p_pool:.4e}"),
            "r_within_quire": round(float(r_wq), 4), "p_within_quire": float(f"{p_wq:.4e}"),
        })
    q_bp = bh_fdr([c["p_pooled"] for c in part_b_corrs])
    q_bw = bh_fdr([c["p_within_quire"] for c in part_b_corrs])
    for c, qp, qw in zip(part_b_corrs, q_bp, q_bw):
        c["q_bh_pooled"] = round(qp, 4)
        c["q_bh_within_quire"] = round(qw, 4)
    n_bh_corr_pool = sum(1 for c in part_b_corrs if c["q_bh_pooled"] < 0.05)
    n_bh_corr_wq = sum(1 for c in part_b_corrs if c["q_bh_within_quire"] < 0.05)
    print(f"  [Part B Corr Left-18 PC1 x 12 Image Feats] BH-FDR<0.05: pooled={n_bh_corr_pool}/12, within-quire={n_bh_corr_wq}/12")
    for c in sorted(part_b_corrs, key=lambda z: z["p_within_quire"])[:4]:
        print(f"    {c['feature']:22s}: r_wq={c['r_within_quire']:+.4f} (p={c['p_within_quire']:.4f}, q={c['q_bh_within_quire']:.4f}) | r_pool={c['r_pooled']:+.4f} (p={c['p_pooled']:.4f})")

    # 4. Part C: Full OLS residualization of Left-18 PC1 on (a) Ink-3D, (b) Pigment-5D, (c) All-12D Physical Features
    groups_ols = {
        "Ink_3D": [0, 1, 2],
        "Pigment_5D": [3, 4, 5, 6, 7],
        "Parchment_2D": [10, 11],
        "All_12D_Physical": list(range(12)),
    }
    part_c_resid = {}
    for gname, cols in groups_ols.items():
        X_g = np.column_stack([np.ones(len(valid_fols)), F_std[:, cols]])
        b_g, _, _, _ = np.linalg.lstsq(X_g, pc1_l18, rcond=None)
        pred = X_g @ b_g
        r2 = float(1.0 - np.sum((pc1_l18 - pred) ** 2) / np.sum((pc1_l18 - pc1_l18.mean()) ** 2))
        resid = pc1_l18 - pred
        lock_r = within_quire_bifolium_lock(resid, quires, bifolia, leaves, n_perm=2000, seed=1200 + len(part_c_resid))
        part_c_resid[gname] = {
            "n_predictors": len(cols),
            "r2_explained_of_l18_pc1": round(r2, 4),
            "post_resid_bif_in_q_pct": lock_r["bif_in_q_pct"],
            "post_resid_conj_r": lock_r["conj_r"],
            "post_resid_p_perm": lock_r["p_perm"],
        }
        print(
            f"  [Part C Resid {gname:16s}] R^2={r2*100:5.1f}% | Post-resid Bif-in-Q={lock_r['bif_in_q_pct']:5.1f}%, "
            f"Conj_r={lock_r['conj_r']:+.3f}, p={lock_r['p_perm']:.4f}"
        )

    # Spot-check sample pages
    spot = {f: img_feats_list[valid_fols.index(f)] for f in ["f1r", "f2r", "f9r", "f25r", "f45r"] if f in valid_fols}

    out = {
        "experiment": "Exp1081",
        "title": "Herbal-A Scribe-1 Raw Image Physical Production Features (Ink/Pigment/Layout/Parchment): 4-Page Bifolium Lock & Independence from Left-18 Prefix Lock",
        "coverage": {
            "n_scribe1_herbalA_total": len(fols),
            "n_images_extracted": len(valid_fols),
            "missing_folios": missing_imgs,
            "mean_ink_pixels_per_page": round(float(np.mean([d["n_ink_pixels"] for d in img_feats_list])), 1),
        },
        "baseline_left18_pc1_lock": l18_base_lock,
        "part_a_physical_feature_4p_locks": part_a_locks,
        "n_physical_4p_locks_bh_fdr": sum(1 for r in part_a_locks.values() if r["q_bh"] < 0.05),
        "part_b_left18_vs_physical_corrs": part_b_corrs,
        "n_corr_bh_fdr_pooled": n_bh_corr_pool,
        "n_corr_bh_fdr_within_quire": n_bh_corr_wq,
        "part_c_post_physical_residual_4p_lock": part_c_resid,
        "spot_check_pages": spot,
    }
    out_path = ROOT / "results/exp1081_herbalA_scribe1_raw_image_ink_pigment_layout_4p_lock_and_prefix_audit.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")
    return out


if __name__ == "__main__":
    run_exp1081()
