#!/usr/bin/env python3
"""
Exp1086 (Layer-4 Raw Image x Pharma f88-f102):
Extracts jar-band pigment features (left 22% jar column), plant/root-band pigment features (right
78% botanical tiers), and strict text-line-masked writing ink (3 features, 14px paint exclusion +
horizontal stroke-crossing text rows) from all 16 OCR-verified Pharma folios (f88r..f102v2 across
p162..p183, with exact panel bboxes for foldouts p163/p165/p179/p181 and explicit is_foldout control).
Tests (5,000x Freedman-Lane partial permutation controlling is_foldout + BH-FDR + full-res subset):
  1) Visual jar/plant pigments & text-masked ink vs @Lc/@Lf label divergence and Pharma prose,
  2) Direct replication of Exp1081: does Pharma text-masked ink correlate with Herbal-A's frozen
     Left-18 PC1 (cho-/<NULL> vs y-/da-) or Pharma's own Left-18 PC1?
Graceful fallback if local_data/pages_150dpi/ is absent.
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

# 100% OCR & visually verified Pharma 16-folio specs: (folio, pdf_page, is_foldout, bbox=(x0,y0,x1,y1) in 1275x1650)
PHARMA_16_SPECS = [
    ("f88r",   162, 0, (175, 210, 1085, 1510)),
    ("f88v",   163, 1, (130, 650,  440, 1065)),
    ("f89r1",  163, 1, (440, 650,  740, 1065)),
    ("f89r2",  163, 1, (740, 650, 1140, 1065)),
    ("f89v2",  164, 0, (185, 210, 1080, 1510)),
    ("f89v1",  165, 1, (160, 560,  640, 1150)),
    ("f99r",   176, 0, (175, 210, 1085, 1510)),
    ("f99v",   177, 0, (195, 210, 1095, 1510)),
    ("f100r",  178, 0, (175, 210, 1085, 1510)),
    ("f100v",  179, 1, (135, 610,  525, 1110)),
    ("f101r",  179, 1, (525, 610, 1140, 1110)),
    ("f101v",  180, 0, (190, 210, 1095, 1510)),
    ("f102r1", 181, 1, (540, 560,  860, 1150)),
    ("f102r2", 181, 1, (860, 560, 1140, 1150)),
    ("f102v2", 182, 0, (190, 210, 1095, 1510)),
    ("f102v1", 183, 0, (190, 210, 1095, 1510)),
]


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


def extract_pharma_panel_features(rgb: np.ndarray, bbox: tuple[int, int, int, int], is_foldout: int) -> dict:
    x0, y0, x1, y1 = bbox
    crop = rgb[y0:y1, x0:x1, :]
    if not is_foldout:
        crop = crop[::2, ::2, :]  # uniform ~75dpi scale for single pages
    crop = crop.astype(np.float32)
    H, W, _ = crop.shape
    R, G, B = crop[:, :, 0], crop[:, :, 1], crop[:, :, 2]
    L = 0.299 * R + 0.587 * G + 0.114 * B

    valid = L > 85.0
    if valid.sum() < 2000:
        return None
    L_val = L[valid]
    p68, p92 = float(np.percentile(L_val, 68)), float(np.percentile(L_val, 92))
    bg_mask = valid & (L >= p68) & (L <= p92)
    R_bg = float(np.median(R[bg_mask]))
    G_bg = float(np.median(G[bg_mask]))
    B_bg = float(np.median(B[bg_mask]))
    L_bg = float(np.median(L[bg_mask]))

    l_drop = L_bg - L
    d_rg = (R - G) - (R_bg - G_bg)
    d_gr = -d_rg
    d_br = (B - R) - (B_bg - R_bg)
    d_rb = (R - B) - (R_bg - B_bg)

    dark = valid & (l_drop > (14.0 if is_foldout else 20.0))
    local_fill = ndimage.uniform_filter(dark.astype(np.float32), size=(5 if is_foldout else 9))

    green_m = valid & (l_drop > 10.0) & (d_gr > 4.0)
    blue_m = valid & (l_drop > 10.0) & (d_br > 7.5) & (~green_m)
    red_m = valid & (l_drop > 9.0) & (d_rg > 12.0) & (d_rb > 15.0) & (~green_m) & (~blue_m)
    brown_m = valid & (l_drop > 22.0) & (local_fill >= 0.50) & (~green_m) & (~blue_m) & (~red_m)
    paint_any = green_m | blue_m | red_m | brown_m

    # Jar column = left 22% of panel; Plant/root tiers = right 78% of panel
    jx = int(0.22 * W)
    j_val = float(max(valid[:, :jx].sum(), 1))
    p_val = float(max(valid[:, jx:].sum(), 1))

    jar_red = float(red_m[:, :jx].sum() / j_val)
    jar_green = float(green_m[:, :jx].sum() / j_val)
    jar_blue = float(blue_m[:, :jx].sum() / j_val)
    plant_green = float(green_m[:, jx:].sum() / p_val)
    plant_red = float(red_m[:, jx:].sum() / p_val)
    plant_brown = float(brown_m[:, jx:].sum() / p_val)

    # Strict text-line-masked writing ink (dilate paint + horizontal stroke-crossing text rows)
    paint_dil = ndimage.binary_dilation(paint_any, iterations=(3 if is_foldout else 7))
    thr = 14.0 if is_foldout else 21.0
    thin_cand = valid & (l_drop > thr) & (local_fill < 0.46) & (~paint_dil)
    crossings = np.sum((~thin_cand[:, :-1]) & thin_cand[:, 1:], axis=1)
    sm_cross = ndimage.uniform_filter1d(crossings.astype(np.float32), size=(5 if is_foldout else 7))
    min_cr = 5.0 if is_foldout else 8.0
    text_rows = sm_cross >= min_cr
    if text_rows.sum() < 15:
        text_rows = sm_cross >= max(min_cr - 3.0, 2.5)
    ink_m = thin_cand & text_rows[:, None]
    if ink_m.sum() < 40:
        ink_m = thin_cand
    if ink_m.sum() < 20:
        ink_m = valid & (l_drop > 10.0) & (~paint_any)
    if ink_m.sum() < 10:
        ink_m = valid & (l_drop > np.percentile(l_drop[valid], 90))

    ink_l = float(np.median(l_drop[ink_m]))
    ink_rb = float(np.median(d_rb[ink_m]))
    ink_rg = float(np.median(d_rg[ink_m]))

    return {
        "ink_luminance_drop": round(ink_l, 3),
        "ink_warmth_rb": round(ink_rb, 3),
        "ink_hue_rg": round(ink_rg, 3),
        "ink_warmth_ratio": round(ink_rb / max(ink_l, 1.0), 4),
        "jar_red_frac": round(jar_red, 5),
        "jar_green_frac": round(jar_green, 5),
        "jar_blue_frac": round(jar_blue, 5),
        "plant_green_frac": round(plant_green, 5),
        "plant_red_frac": round(plant_red, 5),
        "plant_brown_frac": round(plant_brown, 5),
        "n_text_ink_px": int(ink_m.sum()),
    }


def partial_corr_perm(x: np.ndarray, y: np.ndarray, z: np.ndarray, n_perm: int = 5000, seed: int = 1086) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    Xz = np.column_stack([np.ones(len(x)), z])
    rx = x - Xz @ np.linalg.lstsq(Xz, x, rcond=None)[0]
    ry = y - Xz @ np.linalg.lstsq(Xz, y, rcond=None)[0]
    dn = float(np.linalg.norm(rx) * np.linalg.norm(ry)) + 1e-12
    r_obs = float(np.dot(rx, ry) / dn)
    ge = sum(1 for _ in range(n_perm) if abs(float(np.dot(rx, rng.permutation(ry)) / dn)) >= abs(r_obs) - 1e-15)
    return r_obs, (ge + 1) / (n_perm + 1)


def run_exp1086() -> dict:
    print("=== Exp1086 (Layer-4 Raw Image x Pharma f88-f102): Jar/Plant Pigments, Text Ink & Herbal-A Left-18 Transfer ===")
    img_dir = ROOT / "local_data/pages_150dpi"
    if not (img_dir / "p162.jpg").exists():
        print("  [SKIP] local_data/pages_150dpi/ not found; returning graceful stub.")
        return {"experiment": "Exp1086", "status": "skipped_no_local_data"}

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    left_ring = sorted(list(r1_set), key=lambda x: (x == "", x))
    p_idx = {p: i for i, p in enumerate(left_ring)}

    def vec18_p(ws):
        v = np.zeros(18); n = max(1, len(ws))
        for w in ws:
            p, _, _ = strip_with_rings(w, r1_s, r3_s)
            v[p_idx[p] if p in p_idx else p_idx[""]] += 1.0 / n
        return v

    # Train FROZEN Herbal-A Scribe-1 Left-18 PC1 (cho-/<NULL> vs y-/da-)
    ha_ws = defaultdict(list)
    ph_p_ws = defaultdict(list)
    ph_lc_ws = defaultdict(list)
    ph_lf_ws = defaultdict(list)
    for r in lines:
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.locus_class == "P" and r.section == "H" and r.language == "A" and r.hand == "1":
            ha_ws[r.folio].extend(ws)
        elif r.section == "P":
            if r.locus_class == "P":
                ph_p_ws[r.folio].extend(ws)
            elif r.locus_class == "L":
                if "Lc" in r.locus_type:
                    ph_lc_ws[r.folio].extend(ws)
                elif "Lf" in r.locus_type:
                    ph_lf_ws[r.folio].extend(ws)

    M_ha = np.array([vec18_p(ws) for ws in ha_ws.values()])
    ha_mu = M_ha.mean(axis=0)
    _, _, vt_ha = np.linalg.svd(M_ha - ha_mu, full_matrices=False)
    u_ha_l18 = vt_ha[0].copy()
    if "cho" in p_idx and u_ha_l18[p_idx["cho"]] < 0:
        u_ha_l18 = -u_ha_l18

    # Pharma's own Left-18 PC1 across the 16 folios
    ph_fols = [f for f, *_ in PHARMA_16_SPECS]
    M_ph = np.array([vec18_p(ph_p_ws[f]) for f in ph_fols])
    _, _, vt_ph = np.linalg.svd(M_ph - M_ph.mean(axis=0), full_matrices=False)
    ph_l18_own = (M_ph - M_ph.mean(axis=0)) @ vt_ph[0]

    # Extract image features for all 16 Pharma folios
    img_cache = {}
    records = []
    for idx, (fol, pdf_p, is_fold, bbox) in enumerate(PHARMA_16_SPECS):
        if pdf_p not in img_cache:
            img_cache[pdf_p] = load_rgb_image(img_dir / f"p{pdf_p:03d}.jpg")
        feats = extract_pharma_panel_features(img_cache[pdf_p], bbox, is_fold)
        ws_p = ph_p_ws[fol]
        ws_lc = ph_lc_ws[fol]
        ws_lf = ph_lf_ws[fol]
        ws_lbl = ws_lc + ws_lf
        ha_proj = float(np.dot(vec18_p(ws_p) - ha_mu, u_ha_l18)) if ws_p else 0.0
        lc_share = len(ws_lc) / max(len(ws_lbl), 1)
        lbl_rl_end = sum(1 for w in ws_lbl if w.endswith(("r", "l"))) / max(len(ws_lbl), 1)
        lbl_mean_len = float(np.mean([len(w) for w in ws_lbl])) if ws_lbl else 0.0
        rec = {
            "folio": fol, "pdf_page": pdf_p, "is_foldout": is_fold,
            "quire": fmeta[fol].get("Q", "?"),
            "n_prose": len(ws_p), "n_lc": len(ws_lc), "n_lf": len(ws_lf),
            "ha_frozen_l18_score": round(ha_proj, 4),
            "pharma_own_l18_pc1": round(float(ph_l18_own[idx]), 4),
            "lc_label_share": round(lc_share, 4),
            "lbl_rl_end_rate": round(lbl_rl_end, 4),
            "lbl_mean_len": round(lbl_mean_len, 3),
            **feats,
        }
        records.append(rec)
    print(f"  Extracted all {len(records)}/16 Pharma folios (single-page={sum(1-r['is_foldout'] for r in records)}, foldout={sum(r['is_foldout'] for r in records)})")

    # Test 7 visual features x 4 text targets (controlling is_foldout + full-res 8 single-page subset)
    vis_feats = ["ink_luminance_drop", "ink_warmth_rb", "ink_hue_rg", "ink_warmth_ratio", "jar_red_frac", "plant_green_frac", "plant_brown_frac"]
    txt_targs = ["ha_frozen_l18_score", "pharma_own_l18_pc1", "lc_label_share", "lbl_rl_end_rate"]
    folds = np.array([r["is_foldout"] for r in records], dtype=float)
    full_idx = [i for i, r in enumerate(records) if r["is_foldout"] == 0]

    tests = []
    for vf in vis_feats:
        x = np.array([r[vf] for r in records], dtype=float)
        for tt in txt_targs:
            y = np.array([r[tt] for r in records], dtype=float)
            r_part, p_part = partial_corr_perm(x, y, folds, n_perm=5000, seed=1086 + len(tests))
            r_f8, p_f8 = stats.pearsonr(x[full_idx], y[full_idx]) if np.std(x[full_idx]) > 1e-12 and np.std(y[full_idx]) > 1e-12 else (0.0, 1.0)
            tests.append({
                "visual_feature": vf, "text_target": tt, "n": len(records),
                "r_partial_ctrl_foldout": round(r_part, 4), "p_partial": float(f"{p_part:.4e}"),
                "r_fullres8": round(float(r_f8), 4), "p_fullres8": float(f"{p_f8:.4e}"),
            })
    qs = bh_fdr([t["p_partial"] for t in tests])
    for t, q in zip(tests, qs):
        t["q_bh"] = round(q, 4)
    n_bh = sum(1 for t in tests if t["q_bh"] < 0.05)
    print(f"  Pharma Visual x Text tests ({len(tests)}): BH-FDR<0.05 = {n_bh}/{len(tests)}")
    for t in sorted(tests, key=lambda z: z["p_partial"])[:8]:
        print(f"    {t['visual_feature']:18s} x {t['text_target']:20s}: r_part={t['r_partial_ctrl_foldout']:+.3f} (p={t['p_partial']:.4f}, q={t['q_bh']:.4f}) | full8 r={t['r_fullres8']:+.3f} (p={t['p_fullres8']:.3f})")

    # Direct @Lc vs @Lf lexical contrast summary
    all_lc = [w for ws in ph_lc_ws.values() for w in ws]
    all_lf = [w for ws in ph_lf_ws.values() for w in ws]
    lc_rl = sum(1 for w in all_lc if w.endswith(("r", "l")))
    lf_rl = sum(1 for w in all_lf if w.endswith(("r", "l")))
    _, p_lclf_rl = stats.fisher_exact([[lc_rl, len(all_lc) - lc_rl], [lf_rl, len(all_lf) - lf_rl]])
    _, p_lclf_len = stats.mannwhitneyu([len(w) for w in all_lc], [len(w) for w in all_lf])
    lc_lf_summary = {
        "n_lc": len(all_lc), "n_lf": len(all_lf),
        "lc_rl_end_pct": round(100.0 * lc_rl / max(len(all_lc), 1), 2),
        "lf_rl_end_pct": round(100.0 * lf_rl / max(len(all_lf), 1), 2),
        "p_fisher_rl": float(f"{p_lclf_rl:.4e}"),
        "lc_mean_len": round(float(np.mean([len(w) for w in all_lc])), 3),
        "lf_mean_len": round(float(np.mean([len(w) for w in all_lf])), 3),
        "p_mw_len": float(f"{p_lclf_len:.4e}"),
    }
    print(f"  @Lc (n={len(all_lc)}) vs @Lf (n={len(all_lf)}): -r/-l {lc_lf_summary['lc_rl_end_pct']}% vs {lc_lf_summary['lf_rl_end_pct']}% (p={p_lclf_rl:.3e}) | len {lc_lf_summary['lc_mean_len']} vs {lc_lf_summary['lf_mean_len']} (p={p_lclf_len:.3e})")

    spot = {r["folio"]: {k: r[k] for k in ("pdf_page", "is_foldout", "ink_luminance_drop", "ink_warmth_rb", "jar_red_frac", "plant_green_frac", "n_text_ink_px")}
            for r in records if r["folio"] in ("f88r", "f88v", "f99r", "f100r", "f101r", "f102v1")}

    out = {
        "experiment": "Exp1086",
        "title": "Pharma f88-f102 Raw Image Audit (Jar/Plant Pigments & Text-Masked Ink) vs @Lc/@Lf Labels & Herbal-A Frozen Left-18",
        "n_folios": len(records),
        "n_single_page": int(sum(1 - r["is_foldout"] for r in records)),
        "n_foldout": int(sum(r["is_foldout"] for r in records)),
        "n_bh_fdr_005": n_bh,
        "visual_vs_text_tests": tests,
        "lc_vs_lf_lexical_summary": lc_lf_summary,
        "spot_check_samples": spot,
    }
    out_path = ROOT / "results/exp1086_pharma_f88_f102_raw_image_jar_plant_ink_and_lc_lf_label_audit.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")
    return out


if __name__ == "__main__":
    run_exp1086()
