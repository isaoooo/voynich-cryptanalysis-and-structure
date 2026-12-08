#!/usr/bin/env python3
"""
Exp1083 (Layer-4 Raw Image x Zodiac 12 Medallions):
Extracts annular Voynich-text-only writing ink (masking out the central medallion r < 0.28*R_max
to exclude later non-Voynich month-name glosses & zodiac animal drawings, plus masking dilated
painted blobs) and diagram pigments from all 12 Zodiac folios (f70v2..f73v, OCR/visually verified
across p128..p135 including exact panel bounding boxes on foldouts p131 & p132).
Tests whether Zodiac solar-declination a/e mode (u_zod_summer & dec_deg) tracks writing-ink batches
or pigments, explicitly separating:
  1) Linear binding/page order (1..12) vs round-trip solar declination curve (Summer <-> Winter),
  2) Partial correlation controlling for BOTH page order AND foldout scan scale (5,000x perm + BH-FDR),
  3) Full-resolution single-page 6-folio subset (f70v2, f70v1, f71r, f72v1, f73r, f73v).
Graceful fallback: if local_data/pages_150dpi/ is absent, exits cleanly without failing tests.
Zero historical plaintext words are claimed.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage, stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings

# Visually verified (folio, sign, dec_deg, pdf_page, is_foldout, bbox=(x0,y0,x1,y1) in 1275x1650)
ZODIAC_12_SPECS = [
    ("f70v2", "Pisces",      -4.0,  128, 0, (210, 380, 1060, 1260)),
    ("f70v1", "Aries_1",     +8.0,  129, 0, (200, 280, 1080, 1380)),
    ("f71r",  "Aries_2",     +8.0,  130, 0, (175, 310, 1060, 1320)),
    ("f71v",  "Taurus",     +18.0,  131, 1, (150, 710,  385, 1015)),
    ("f72r1", "Gemini",     +23.0,  131, 1, (390, 710,  625, 1015)),
    ("f72r2", "Cancer",     +21.5,  131, 1, (625, 710,  835, 1015)),
    ("f72r3", "Leo",        +14.0,  131, 1, (835, 710, 1100, 1015)),
    ("f72v3", "Virgo",       +3.0,  132, 1, (295, 570,  725, 1140)),
    ("f72v2", "Libra",       -8.5,  132, 1, (735, 570, 1115, 1140)),
    ("f72v1", "Scorpio",    -18.5,  133, 0, (215, 290, 1105, 1340)),
    ("f73r",  "Sagittarius",-23.0,  134, 0, (190, 280, 1090, 1360)),
    ("f73v",  "Capricorn",  -21.0,  135, 0, (200, 280, 1090, 1360)),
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


def extract_zodiac_medallion_features(rgb: np.ndarray, bbox: tuple[int, int, int, int], is_foldout: int) -> dict:
    """
    Extract annular Voynich-text ink (excluding central medallion r < 0.28*R_max where later month-name
    glosses & central zodiac animals sit) and pigment ratios from a Zodiac medallion crop.
    """
    x0, y0, x1, y1 = bbox
    crop = rgb[y0:y1, x0:x1, :].astype(np.float32)
    H, W, _ = crop.shape
    R, G, B = crop[:, :, 0], crop[:, :, 1], crop[:, :, 2]
    L = 0.299 * R + 0.587 * G + 0.114 * B

    valid = L > 85.0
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

    # Radial coordinates from medallion center
    yy, xx = np.mgrid[0:H, 0:W]
    cy, cx = H / 2.0, W / 2.0
    rmax = 0.48 * min(H, W)
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2) / max(rmax, 1.0)

    # Annulus excludes central medallion (r < 0.30) containing later month glosses & zodiac animal
    annulus = valid & (rr >= 0.30) & (rr <= 0.98)

    # Pigment masks inside annulus
    green_m = annulus & (l_drop > 10.0) & (d_gr > 4.0)
    blue_m = annulus & (l_drop > 10.0) & (d_br > 7.0) & (~green_m)
    red_m = annulus & (l_drop > 9.0) & (d_rg > 12.0) & (d_rb > 15.0) & (~green_m) & (~blue_m)
    paint_any = green_m | blue_m | red_m
    dil_iter = 2 if is_foldout else 5
    paint_dil = ndimage.binary_dilation(paint_any, iterations=dil_iter)

    # Thin writing strokes inside annulus outside paint
    thr = 14.0 if is_foldout else 20.0
    dark = annulus & (l_drop > thr)
    ksize = 5 if is_foldout else 9
    local_fill = ndimage.uniform_filter(dark.astype(np.float32), size=ksize)
    ink_m = annulus & (l_drop > thr) & (local_fill < 0.45) & (~paint_dil)
    if ink_m.sum() < 50:
        ink_m = annulus & (l_drop > max(thr - 5.0, 8.0)) & (~paint_dil)

    ink_l = float(np.median(l_drop[ink_m]))
    ink_rb = float(np.median(d_rb[ink_m]))
    ink_rg = float(np.median(d_rg[ink_m]))
    n_ann = float(max(annulus.sum(), 1))

    return {
        "ink_luminance_drop": round(ink_l, 3),
        "ink_warmth_rb": round(ink_rb, 3),
        "ink_hue_rg": round(ink_rg, 3),
        "ink_warmth_ratio": round(ink_rb / max(ink_l, 1.0), 4),
        "ink_hue_ratio": round(ink_rg / max(ink_l, 1.0), 4),
        "pigment_red_frac": round(float(red_m.sum() / n_ann), 5),
        "pigment_green_frac": round(float(green_m.sum() / n_ann), 5),
        "pigment_blue_frac": round(float(blue_m.sum() / n_ann), 5),
        "parchment_L": round(L_bg, 2),
        "n_annulus_ink_px": int(ink_m.sum()),
    }


def partial_corr_perm(x: np.ndarray, y: np.ndarray, Z: np.ndarray, n_perm: int = 5000, seed: int = 1083) -> tuple[float, float]:
    """Partial Pearson r(x, y | Z) with 5,000x Freedman-Lane residual permutation (two-sided)."""
    rng = np.random.default_rng(seed)
    X_z = np.column_stack([np.ones(len(x)), Z]) if Z.ndim == 2 else np.column_stack([np.ones(len(x)), Z[:, None]])
    bx, _, _, _ = np.linalg.lstsq(X_z, x, rcond=None)
    by, _, _, _ = np.linalg.lstsq(X_z, y, rcond=None)
    rx = x - X_z @ bx
    ry = y - X_z @ by
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry)) + 1e-12
    r_obs = float(np.dot(rx, ry) / denom)
    ge = 0
    for _ in range(n_perm):
        ry_p = rng.permutation(ry)
        if abs(float(np.dot(rx, ry_p) / denom)) >= abs(r_obs) - 1e-15:
            ge += 1
    return r_obs, (ge + 1) / (n_perm + 1)


def run_exp1083() -> dict:
    print("=== Exp1083 (Layer-4 Raw Image x Zodiac 12): Annular Voynich Ink & Pigment vs Solar Declination & Page Order ===")
    img_dir = ROOT / "local_data/pages_150dpi"
    if not (img_dir / "p128.jpg").exists():
        print("  [SKIP] local_data/pages_150dpi/ not found; returning graceful stub.")
        return {"experiment": "Exp1083", "status": "skipped_no_local_data"}

    # 1. Compute each Zodiac folio's actual Right-18 Summer-Winter score from @L labels
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    right_ring = sorted(list(r3_set), key=lambda x: (x == "", x))
    s_idx = {s: i for i, s in enumerate(right_ring)}

    def vec18_s(ws):
        v = np.zeros(18); n = max(1, len(ws))
        for w in ws:
            _, _, s = strip_with_rings(w, r1_s, r3_s)
            v[s_idx[s] if s in s_idx else s_idx[""]] += 1.0 / n
        return v

    # Compute folio-level @L a/(a+e) ratio directly too!
    fol_lbls = {f: [] for f, *_ in ZODIAC_12_SPECS}
    for r in lines:
        if r.locus_class == "L" and r.folio in fol_lbls:
            fol_lbls[r.folio].extend([t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)])

    z_vecs = np.array([vec18_s(fol_lbls[f]) for f, *_ in ZODIAC_12_SPECS])
    decls = np.array([d for _, _, d, *_ in ZODIAC_12_SPECS], dtype=float)
    zod_r = np.array([stats.pearsonr(z_vecs[:, d], decls)[0] if z_vecs[:, d].std() > 1e-12 else 0.0 for d in range(18)])
    u_zod = zod_r / max(1e-12, float(np.linalg.norm(zod_r)))
    z_mu = z_vecs.mean(axis=0)

    # 2. Extract annular image features for all 12 Zodiac medallions
    img_cache = {}
    records = []
    for order_i, (fol, sign, dec, pdf_p, is_fold, bbox) in enumerate(ZODIAC_12_SPECS, 1):
        if pdf_p not in img_cache:
            img_cache[pdf_p] = load_rgb_image(img_dir / f"p{pdf_p:03d}.jpg")
        feats = extract_zodiac_medallion_features(img_cache[pdf_p], bbox, is_fold)
        ws = fol_lbls[fol]
        a_cnt = sum(w.count("a") for w in ws)
        e_cnt = sum(w.count("e") for w in ws)
        ae_ratio = a_cnt / max(a_cnt + e_cnt, 1)
        r18_sc = float(np.dot(vec18_s(ws) - z_mu, u_zod))
        rec = {
            "order": order_i, "folio": fol, "sign": sign, "dec_deg": dec,
            "pdf_page": pdf_p, "is_foldout": is_fold, "n_labels": len(ws),
            "ae_ratio": round(ae_ratio, 4), "r18_zod_score": round(r18_sc, 4),
            **feats,
        }
        records.append(rec)
        print(
            f"  #{order_i:2d} {fol:5s} ({sign:11s} dec={dec:+5.1f} fold={is_fold}): a/(a+e)={ae_ratio:.3f} | "
            f"ink_L={feats['ink_luminance_drop']:5.1f} warm={feats['ink_warmth_rb']:+5.1f} ratio={feats['ink_warmth_ratio']:+.3f} px={feats['n_annulus_ink_px']}"
        )

    # 3. Statistical tests: 8 visual features vs (1) dec_deg raw, (2) page_order raw,
    #    (3) partial dec_deg | (page_order + is_foldout), (4) partial ae_ratio | (page_order + is_foldout),
    #    (5) full-resolution 6-folio single-page subset!
    feat_names = [
        "ink_luminance_drop", "ink_warmth_rb", "ink_hue_rg",
        "ink_warmth_ratio", "ink_hue_ratio",
        "pigment_red_frac", "pigment_green_frac", "pigment_blue_frac",
    ]
    orders = np.array([r["order"] for r in records], dtype=float)
    folds = np.array([r["is_foldout"] for r in records], dtype=float)
    ae_arr = np.array([r["ae_ratio"] for r in records], dtype=float)
    Z_ctrl = np.column_stack([orders, folds])

    # Confirm text a/(a+e) itself tracks dec_deg strongly even controlling page_order & foldout!
    r_ae_dec_part, p_ae_dec_part = partial_corr_perm(ae_arr, decls, Z_ctrl, n_perm=5000, seed=1083)
    print(f"  [Positive Text Control] a/(a+e) vs dec_deg | (order, foldout): r_part={r_ae_dec_part:+.4f}, p={p_ae_dec_part:.4f}")

    full_idx = [i for i, r in enumerate(records) if r["is_foldout"] == 0]
    tests = []
    for fn in feat_names:
        x = np.array([r[fn] for r in records], dtype=float)
        r_dec, p_dec = stats.pearsonr(x, decls)
        r_ord, p_ord = stats.pearsonr(x, orders)
        r_part_dec, p_part_dec = partial_corr_perm(x, decls, Z_ctrl, n_perm=5000, seed=1100 + len(tests))
        r_part_ae, p_part_ae = partial_corr_perm(x, ae_arr, Z_ctrl, n_perm=5000, seed=1200 + len(tests))
        # Full-res 6 single-page subset (partial controlling order)
        r_f6, p_f6 = partial_corr_perm(x[full_idx], decls[full_idx], orders[full_idx], n_perm=5000, seed=1300 + len(tests))
        tests.append({
            "feature": fn,
            "r_raw_dec": round(float(r_dec), 4), "p_raw_dec": float(f"{p_dec:.4e}"),
            "r_raw_page_order": round(float(r_ord), 4), "p_raw_page_order": float(f"{p_ord:.4e}"),
            "r_partial_dec_ctrl_order_fold": round(float(r_part_dec), 4), "p_partial_dec": float(f"{p_part_dec:.4e}"),
            "r_partial_ae_ctrl_order_fold": round(float(r_part_ae), 4), "p_partial_ae": float(f"{p_part_ae:.4e}"),
            "r_fullres6_dec_ctrl_order": round(float(r_f6), 4), "p_fullres6_dec": float(f"{p_f6:.4e}"),
        })

    q_pd = bh_fdr([t["p_partial_dec"] for t in tests])
    q_pa = bh_fdr([t["p_partial_ae"] for t in tests])
    for t, qd, qa in zip(tests, q_pd, q_pa):
        t["q_bh_partial_dec"] = round(qd, 4)
        t["q_bh_partial_ae"] = round(qa, 4)
        print(
            f"  {t['feature']:20s}: raw_dec r={t['r_raw_dec']:+.3f} | order r={t['r_raw_page_order']:+.3f} | "
            f"part_dec r={t['r_partial_dec_ctrl_order_fold']:+.3f} (p={t['p_partial_dec']:.3f}, q={qd:.3f}) | "
            f"part_ae r={t['r_partial_ae_ctrl_order_fold']:+.3f} (p={t['p_partial_ae']:.3f}) | full6 r={t['r_fullres6_dec_ctrl_order']:+.3f} (p={t['p_fullres6_dec']:.3f})"
        )

    n_bh_dec = sum(1 for t in tests if t["q_bh_partial_dec"] < 0.05)
    n_bh_ae = sum(1 for t in tests if t["q_bh_partial_ae"] < 0.05)

    out = {
        "experiment": "Exp1083",
        "title": "Zodiac 12-Medallion Annular Voynich-Text Ink & Pigment Audit vs Solar Declination, a/e Mode, and Binding Order",
        "text_positive_control_ae_vs_dec_partial": {"r": round(r_ae_dec_part, 4), "p": float(f"{p_ae_dec_part:.4e}")},
        "n_bh_fdr_partial_dec": n_bh_dec,
        "n_bh_fdr_partial_ae": n_bh_ae,
        "feature_tests": tests,
        "per_medallion_records": records,
    }
    out_path = ROOT / "results/exp1083_zodiac_12folio_text_masked_ink_pigment_vs_solar_declination_and_page_order.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")
    return out


if __name__ == "__main__":
    run_exp1083()
