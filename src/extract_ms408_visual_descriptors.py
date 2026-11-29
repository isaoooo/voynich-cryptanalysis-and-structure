#!/usr/bin/env python3
"""
Deterministic Multimodal Feature Extractor for Yale Beinecke MS 408 Scan PDF
(`data/ms408_folio_visual_descriptors.json`).

Extracts objective, parchment-normalized computer-vision descriptors directly from the
embedded RGB JPEG (`DCTDecode`) scan streams of the public-domain Yale Beinecke MS 408 PDF:
  - Covers `137` verified 1-to-1 single-leaf illustrated pages (zero foldout-slicing heuristics):
      * `112` Single-Plant Herbal folios (`f1v..f56v` [Quires 1–7], `f65r, f65v`, `f87r, f87v`)
      * `20` Single-Scribe Balneological folios (`f75r..f84v` [Quire 13, Scribe 2, Currier B])
      * `5` Non-foldout Single-Leaf Pharmaceutical folios (`f88r, f99r, f99v, f100r, f100v` [`$F=a/b`])
  - Computes for each folio:
      1. `features_16d`: 16 parchment-normalized colorimetry, 3-zone vertical botanical anatomy,
         morphological root/leaf edge complexity, and polychromatic hue-entropy metrics.
      2. `spatial_opponent_32d`: L2-normalized `4 (vertical bands) x 2 (left/right) x 4
         (ink-removed paint density, R-G opponent, B-Y opponent, edge gradient)` layout-color
         patch embedding for multiscale visual similarity (`exp58` Mantel test).
      3. `ink_shape_24d`: Paint-stripped, hue-invariant botanical silhouette, 8-sector radial
         contour profile, and 8-bin non-text pen-ink orientation histogram (`HOG`) (`exp60A`).
      4. `text_ink_optics`: Local inter-glyph Weber ink contrast (`Left L1`, `Mid`, `Right L-1`,
         and `Top Half` vs. `Bottom Half` prose bands) outside a 6px illustration exclusion halo (`exp60B`).
      5. `pharma_tiers` (for `Pharma_SingleLeaf` pages): Horizontal row-tier colorimetry separating
         left-margin apothecary containers (`x < 22%`) from right-side plant/root rows (`x >= 22%`) (`exp61`).

Usage (only needed when regenerating `data/ms408_folio_visual_descriptors.json` from raw PDF):
    python3 src/extract_ms408_visual_descriptors.py --pdf path/to/voynich-manuscript.pdf
"""
import argparse
import hashlib
import io
import json
import math
import re
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff

FEATURE_NAMES_16D = [
    "blue_pigment_pct",
    "red_crimson_pct",
    "green_foliage_pct",
    "dark_root_umber_pct",
    "top_canopy_paint_pct",
    "mid_foliage_paint_pct",
    "bot_root_paint_pct",
    "root_to_canopy_ratio",
    "canopy_blossom_color_pct",
    "horiz_paint_right_minus_left_pct",
    "leaf_edge_serration_ratio",
    "root_branching_edge_ratio",
    "total_illustration_pct",
    "vertical_paint_centroid",
    "horizontal_paint_std",
    "pigment_hue_entropy_bits",
]

INK_SHAPE_NAMES_24D = [
    "radial_r0", "radial_r1", "radial_r2", "radial_r3",
    "radial_r4", "radial_r5", "radial_r6", "radial_r7",
    "hog_bin0", "hog_bin1", "hog_bin2", "hog_bin3",
    "hog_bin4", "hog_bin5", "hog_bin6", "hog_bin7",
    "bbox_aspect_h_over_w",
    "solidity_area_over_bbox",
    "top_third_shape_share",
    "mid_third_shape_share",
    "bot_third_shape_share",
    "canopy_to_mid_width_ratio",
    "root_to_mid_width_ratio",
    "contour_perim_over_sqrt_area",
]

# Exact horizontal illustration row bands `[y0_frac, y1_frac]` for the 5 non-foldout `$F=a/b` Pharma scans
PHARMA_SINGLE_LEAF_TIER_BANDS = {
    "f88r": [(0.03, 0.24), (0.33, 0.52), (0.58, 0.74)],
    "f99r": [(0.02, 0.16), (0.24, 0.37), (0.46, 0.58), (0.68, 0.85)],
    "f99v": [(0.02, 0.16), (0.24, 0.38), (0.48, 0.61), (0.72, 0.94)],
    "f100r": [(0.03, 0.30), (0.43, 0.68)],
    "f100v": [(0.04, 0.34), (0.35, 0.62)],
}


def build_verified_single_leaf_scan_table(fmeta: dict) -> list[dict]:
    """
    Exact codicologically verified 1-to-1 mapping from MS 408 folio IDs to 1-based scan
    stream indices in the 213-stream Yale Beinecke MS 408 PDF:
      - Streams 1–2: front cover & inside pastedown
      - Streams 3–24: `f1r..f11v` (`2*n + 1` recto, `2*n + 2` verso; `f1r=3` is text-only `$I=T`)
      - Leaf `f12` missing -> Streams 25–114: `f13r..f57v` (`2*n - 1` recto, `2*n` verso)
      - Streams 115–116: `f58r, f58v` (`$I=S` text-only)
      - Leaves `f59..f64` missing -> Streams 117–118: `f65r, f65v` (`$I=H` Herbal)
      - Streams 135–154: `f75r..f84v` (`20` consecutive Balneological `$I=B` pages before `f85r1=155`)
      - Streams 159–160: `f87r, f87v` (`$I=H` Late Herbal single leaves after `<fRos>` foldout)
      - Streams 161, 175, 176, 177, 179: `f88r, f99r, f99v, f100r, f100v` (`5` non-foldout `$F=a/b`
        single-leaf Pharmaceutical `$I=P` pages; `f88v` is photographed unfolded in 3-panel stream 162)
    """
    rows = []
    # Quires 1–7 Herbals (`f1v..f56v`)
    for n in range(1, 57):
        if n == 12:
            continue
        for side in ("r", "v"):
            fol = f"f{n}{side}"
            m = fmeta.get(fol, {})
            if m.get("I") != "H":
                continue
            pno = (2 * n + (1 if side == "r" else 2)) if n <= 11 else (2 * n - (1 if side == "r" else 0))
            rows.append({"folio": fol, "scan_stream_1based": pno, "group": "Herbal_SinglePlant"})

    # Additional verified single-leaf Herbals (`f65r, f65v, f87r, f87v`)
    for fol, pno in (("f65r", 117), ("f65v", 118), ("f87r", 159), ("f87v", 160)):
        if fmeta.get(fol, {}).get("I") == "H":
            rows.append({"folio": fol, "scan_stream_1based": pno, "group": "Herbal_SinglePlant"})

    # Quire 13 Balneological (`f75r..f84v`, 20 consecutive single-leaf pages -> streams 135..154)
    for idx, n in enumerate(range(75, 85)):
        for s_off, side in enumerate(("r", "v")):
            fol = f"f{n}{side}"
            pno = 135 + 2 * idx + s_off
            if fmeta.get(fol, {}).get("I") == "B":
                rows.append({"folio": fol, "scan_stream_1based": pno, "group": "Balneo_Pools_Nymphs"})

    # Verified 1-to-1 single-leaf non-foldout Pharmaceutical pages (`$I=P`, `$F=a/b`, aspect W/H in 0.72..0.76)
    for fol, pno in (("f88r", 161), ("f99r", 175), ("f99v", 176), ("f100r", 177), ("f100v", 179)):
        if fmeta.get(fol, {}).get("I") == "P":
            rows.append({"folio": fol, "scan_stream_1based": pno, "group": "Pharma_SingleLeaf"})
    return rows


def _box_erode_k(mask: np.ndarray, k: int) -> np.ndarray:
    m = mask.astype(np.uint8)
    H, W = m.shape
    r = k // 2
    pad = np.pad(m, r, mode="constant", constant_values=0)
    acc = np.zeros((H, W), dtype=np.int32)
    for dy in range(k):
        for dx in range(k):
            acc += pad[dy:dy + H, dx:dx + W]
    return acc == (k * k)


def _box_dilate_k(mask: np.ndarray, k: int) -> np.ndarray:
    m = mask.astype(np.uint8)
    H, W = m.shape
    r = k // 2
    pad = np.pad(m, r, mode="constant", constant_values=0)
    acc = np.zeros((H, W), dtype=np.int32)
    for dy in range(k):
        for dx in range(k):
            acc += pad[dy:dy + H, dx:dx + W]
    return acc > 0


def _box_erode_dilate_open_5x5(mask: np.ndarray) -> np.ndarray:
    """Pure-NumPy exact 5x5 binary morphological opening (`dilate(erode(mask))`)."""
    return _box_dilate_k(_box_erode_k(mask, 5), 5)


def _extract_ink_shape_24d(g_crop: np.ndarray, paint: np.ndarray) -> list[float]:
    """
    Paint-stripped, hue-invariant botanical shape & pen-ink contour vector (`24D`).
    Erases all RGB chromatic identity (`red/blue/green` collapsed into binary `1`) while
    incorporating unpainted botanical pen-ink contours outside horizontal prose text rows.
    """
    H, W = g_crop.shape
    loc_v = np.percentile(g_crop, 82, axis=1, keepdims=True)
    dark_stroke = (loc_v - g_crop) > 22.0

    # Identify horizontal prose text rows (`10px` strips with rapid ink transitions & sparse paint)
    prose_row_mask = np.zeros((H, W), dtype=bool)
    for by in range(0, H - 10, 10):
        bi = dark_stroke[by:by + 10, :] & (~paint[by:by + 10, :])
        trans = float(np.sum((~bi[:, :-1]) & bi[:, 1:], axis=1).mean())
        p_frac = float(paint[by:by + 10, :].mean())
        if trans >= 8.0 and p_frac < 0.18:
            prose_row_mask[by:by + 10, :] = True

    # Non-prose botanical pen-ink outlines (3x3 opened to drop isolated parchment specks)
    non_prose_ink = _box_dilate_k(_box_erode_k(dark_stroke & (~prose_row_mask), 3), 3)
    # Closed binary silhouette combining colorless paint + unpainted botanical ink outlines
    sil = _box_erode_k(_box_dilate_k(paint | non_prose_ink, 5), 5)

    sy, sx = np.where(sil)
    area = float(len(sy))
    if area < 40.0:
        return [0.0] * 24

    cy, cx = float(sy.mean()), float(sx.mean())
    scale = math.sqrt(area)

    # Boundary contour of colorless silhouette + internal botanical ink strokes inside silhouette
    s_u8 = sil.astype(np.int8)
    b_edge = np.zeros_like(sil)
    b_edge[:-1, :] |= (s_u8[:-1, :] != s_u8[1:, :])
    b_edge[:, :-1] |= (s_u8[:, :-1] != s_u8[:, 1:])
    ey, ex = np.where(b_edge)

    # 1. 8-sector radial contour distance profile around centroid (`0..2*pi`, scale-normalized)
    if len(ey) >= 16:
        ang = np.arctan2(ey - cy, ex - cx)
        rad = np.sqrt((ey - cy) ** 2 + (ex - cx) ** 2) / max(scale, 1.0)
        radial_8 = []
        edges_a = np.linspace(-math.pi, math.pi, 9)
        for bi in range(8):
            m_sec = (ang >= edges_a[bi]) & (ang < edges_a[bi + 1] if bi < 7 else ang <= edges_a[bi + 1])
            radial_8.append(float(rad[m_sec].mean()) if int(m_sec.sum()) >= 2 else float(rad.mean()))
    else:
        radial_8 = [0.5] * 8

    # 2. 8-bin unsigned Orientation Histogram (`HOG`, `0..pi`) on pure binary silhouette + botanical ink strokes
    bot_ink_canvas = sil.astype(np.float64) + 0.6 * (dark_stroke & sil).astype(np.float64)
    gx = np.diff(bot_ink_canvas, axis=1, prepend=bot_ink_canvas[:, :1])
    gy = np.diff(bot_ink_canvas, axis=0, prepend=bot_ink_canvas[:1, :])
    gmag = np.sqrt(gx * gx + gy * gy)
    active_g = gmag > 0.15
    if int(active_g.sum()) >= 20:
        ori = np.mod(np.arctan2(gy[active_g], gx[active_g]), math.pi)
        hist, _ = np.histogram(ori, bins=8, range=(0.0, math.pi), weights=gmag[active_g])
        hog_8 = [float(v) for v in (hist + 0.5) / float(hist.sum() + 4.0)]
    else:
        hog_8 = [0.125] * 8

    # 3. 8 pure geometric ratios (aspect, solidity, vertical distribution, width taper, contour complexity)
    ymin, ymax = int(sy.min()), int(sy.max())
    xmin, xmax = int(sx.min()), int(sx.max())
    bh = max(ymax - ymin + 1, 1)
    bw = max(xmax - xmin + 1, 1)
    aspect = min(float(bh) / float(bw), 4.0) / 2.0
    solidity = area / float(bh * bw)

    h1, h2 = H // 3, (2 * H) // 3
    s_top = float(sil[:h1].sum()) / area
    s_mid = float(sil[h1:h2].sum()) / area
    s_bot = float(sil[h2:].sum()) / area

    def _zone_width(z_mask: np.ndarray) -> float:
        row_w = z_mask.sum(axis=1)
        pos = row_w[row_w > 0]
        return float(np.percentile(pos, 75)) if len(pos) >= 3 else 1.0

    w_top = _zone_width(sil[:h1])
    w_mid = max(_zone_width(sil[h1:h2]), 4.0)
    w_bot = _zone_width(sil[h2:])
    canopy_taper = min(w_top / w_mid, 3.0) / 1.5
    root_taper = min(w_bot / w_mid, 3.0) / 1.5
    perim_comp = min(float(b_edge.sum()) / max(scale, 1.0), 25.0) / 10.0

    raw_24 = radial_8 + hog_8 + [
        aspect, solidity, s_top, s_mid, s_bot, canopy_taper, root_taper, perim_comp
    ]
    return [round(float(x), 5) for x in raw_24]


def _extract_text_ink_optics(g_crop: np.ndarray, paint: np.ndarray) -> dict:
    """
    Measures local inter-glyph Weber optical ink contrast `(V_vellum85 - I_ink) / V_vellum85`
    and horizontal stroke transition density across clean full-span prose bands outside a
    13x13 (`r=6`) illustration exclusion halo.
    """
    halo = _box_dilate_k(paint, 13)
    H, W = g_crop.shape
    lstats = []
    for by in range(0, H - 10, 10):
        gb = g_crop[by:by + 10, :]
        bh = halo[by:by + 10, :]
        loc_v = np.percentile(gb, 82, axis=1, keepdims=True)
        bi = (~bh) & ((loc_v - gb) > 22.0)
        trans = float(np.sum((~bi[:, :-1]) & bi[:, 1:], axis=1).mean())
        cols = np.where(bi.any(axis=0))[0]
        if trans >= 8.0 and len(cols) >= 25 and (cols[-1] - cols[0]) >= 130:
            xa, xb = int(cols[0]), int(cols[-1]) + 1
            # Skip prose lines whose right end abuts an illustration halo (`L-1` wraps around plant)
            if xb + 4 < W and bh[:, xb:xb + 4].any():
                continue
            sp = xb - xa
            c1, c2 = xa + int(0.20 * sp), xa + int(0.80 * sp)

            def _zone_weber(z_g: np.ndarray, z_h: np.ndarray) -> float | None:
                valid = z_g[~z_h]
                if len(valid) < 40:
                    return None
                v85 = float(np.percentile(valid, 85))
                strokes = valid[valid < v85 - 20.0]
                if len(strokes) < 8:
                    return None
                return 100.0 * (v85 - float(strokes.mean())) / max(v85, 1.0)

            cl = _zone_weber(gb[:, xa:c1], bh[:, xa:c1])
            cm = _zone_weber(gb[:, c1:c2], bh[:, c1:c2])
            cr = _zone_weber(gb[:, c2:xb], bh[:, c2:xb])
            ca = _zone_weber(gb[:, xa:xb], bh[:, xa:xb])
            if cl is not None and cm is not None and cr is not None and ca is not None:
                mm = bi[:, c1:c2]
                mr = bi[:, c2:xb]
                tr_m = 100.0 * float(np.sum((~mm[:, :-1]) & mm[:, 1:])) / float(max(c2 - c1, 1) * 10)
                tr_r = 100.0 * float(np.sum((~mr[:, :-1]) & mr[:, 1:])) / float(max(xb - c2, 1) * 10)
                lstats.append((cl, cm, cr, ca, tr_m, tr_r))

    if len(lstats) < 2:
        return {
            "n_clean_prose_bands": len(lstats),
            "left_l1_weber_pct": None,
            "mid_weber_pct": None,
            "right_lm1_weber_pct": None,
            "right_minus_mid_weber_pct": None,
            "bot_minus_top_weber_pct": None,
            "mid_transitions_per_100px": None,
            "right_lm1_transitions_per_100px": None,
        }

    mid_idx = max(len(lstats) // 2, 1)
    top_w = float(np.mean([x[3] for x in lstats[:mid_idx]]))
    bot_w = float(np.mean([x[3] for x in lstats[mid_idx:]])) if len(lstats) >= 4 else None
    return {
        "n_clean_prose_bands": len(lstats),
        "left_l1_weber_pct": round(float(np.mean([x[0] for x in lstats])), 4),
        "mid_weber_pct": round(float(np.mean([x[1] for x in lstats])), 4),
        "right_lm1_weber_pct": round(float(np.mean([x[2] for x in lstats])), 4),
        "right_minus_mid_weber_pct": round(float(np.mean([x[2] - x[1] for x in lstats])), 4),
        "bot_minus_top_weber_pct": round(bot_w - top_w, 4) if bot_w is not None else None,
        "mid_transitions_per_100px": round(float(np.mean([x[4] for x in lstats])), 4),
        "right_lm1_transitions_per_100px": round(float(np.mean([x[5] for x in lstats])), 4),
    }


def _extract_pharma_tiers(
    fol: str, is_blue: np.ndarray, is_red: np.ndarray, is_green: np.ndarray, is_umber: np.ndarray
) -> list[dict]:
    bands = PHARMA_SINGLE_LEAF_TIER_BANDS.get(fol, [])
    H, W = is_green.shape
    jx = int(0.22 * W)
    out = []
    for tidx, (y0f, y1f) in enumerate(bands):
        ya, yb = int(y0f * H), int(y1f * H)
        jar_red = 100.0 * float(is_red[ya:yb, :jx].mean())
        jar_blu = 100.0 * float(is_blue[ya:yb, :jx].mean())
        jar_grn = 100.0 * float(is_green[ya:yb, :jx].mean())
        jar_tot = 100.0 * float((is_red[ya:yb, :jx] | is_blue[ya:yb, :jx] | is_green[ya:yb, :jx] | is_umber[ya:yb, :jx]).mean())
        plt_grn = 100.0 * float(is_green[ya:yb, jx:].mean())
        plt_umb = 100.0 * float(is_umber[ya:yb, jx:].mean())
        plt_red = 100.0 * float(is_red[ya:yb, jx:].mean())
        grn_share = plt_grn / max(plt_grn + plt_umb, 1e-6)
        out.append({
            "tier_1based": tidx + 1,
            "y_band_frac": [y0f, y1f],
            "jar_total_paint_pct": round(jar_tot, 4),
            "jar_red_pct": round(jar_red, 4),
            "jar_blue_pct": round(jar_blu, 4),
            "jar_green_pct": round(jar_grn, 4),
            "plant_green_pct": round(plt_grn, 4),
            "plant_root_umber_pct": round(plt_umb, 4),
            "plant_red_pct": round(plt_red, 4),
            "plant_green_over_green_plus_root": round(grn_share, 4),
        })
    return out


def extract_folio_visual_vector(rgb: np.ndarray, fol: str = "") -> tuple[dict, list[float], list[float], dict, list[dict]]:
    """Deterministic parchment-normalized visual extraction using pure NumPy + PIL."""
    from PIL import Image

    # Downsample to deterministic `(W=512, H=680)` canonical resolution via BILINEAR
    pil_im = Image.fromarray(rgb).resize((512, 680), resample=Image.Resampling.BILINEAR)
    arr = np.asarray(pil_im, dtype=np.float64)
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    # Trim dark scanner border around parchment leaf
    parch = gray > 95.0
    xs = np.where(parch.mean(axis=0) > 0.50)[0]
    ys = np.where(parch.mean(axis=1) > 0.50)[0]
    x0, x1 = (int(xs[0]) + 12, int(xs[-1]) - 12) if len(xs) >= 80 else (24, 488)
    y0, y1 = (int(ys[0]) + 12, int(ys[-1]) - 12) if len(ys) >= 80 else (24, 656)
    crop = arr[y0:y1, x0:x1]
    g_crop = gray[y0:y1, x0:x1]
    H, W, _ = crop.shape

    R, G, B = crop[:, :, 0], crop[:, :, 1], crop[:, :, 2]
    bg_R, bg_G, bg_B = float(np.median(R)), float(np.median(G)), float(np.median(B))
    dR, dG, dB = R - bg_R, G - bg_G, B - bg_B

    # Chromatic & morphologically-opened root masks relative to local vellum background
    is_blue = ((dB - dR) > 15.0) & ((dB - dG) > 3.5) & (R < bg_R - 14.0)
    is_red = ((dR - dG) > 13.5) & ((dR - dB) > 11.5) & (G < bg_G - 16.0)
    is_green = ((dG - dR) > 9.5) & ((dG - dB) > 7.5) & (R < bg_R - 16.0)
    is_dark_raw = (R < bg_R - 34.0) & (G < bg_G - 34.0) & (B < bg_B - 34.0) & (~is_blue) & (~is_red) & (~is_green)
    is_umber = _box_erode_dilate_open_5x5(is_dark_raw)
    paint = is_blue | is_red | is_green | is_umber

    h1, h2 = H // 3, (2 * H) // 3
    w_mid = W // 2
    top_p = float(paint[:h1].mean())
    mid_p = float(paint[h1:h2].mean())
    bot_p = float(paint[h2:].mean())
    canopy_blossom = float((is_blue[:h1] | is_red[:h1]).mean())
    lr_asym = 100.0 * (float(paint[:, w_mid:].mean()) - float(paint[:, :w_mid].mean()))

    # Boundary perimeter pixels (`paint != neighbor`) to measure leaf serration & root branching complexity
    p_u8 = paint.astype(np.int8)
    edge_mask = np.zeros_like(paint)
    edge_mask[:-1, :] |= (p_u8[:-1, :] != p_u8[1:, :])
    edge_mask[:, :-1] |= (p_u8[:, :-1] != p_u8[:, 1:])

    foliage_zone = paint[:h2]
    foliage_edges = edge_mask[:h2] & foliage_zone
    leaf_serr = float(foliage_edges.sum()) / math.sqrt(float(foliage_zone.sum()) + 25.0)

    root_zone = paint[h2:]
    root_edges = edge_mask[h2:] & root_zone
    root_branch = float(root_edges.sum()) / math.sqrt(float(root_zone.sum()) + 25.0)

    py, px = np.where(paint)
    if len(py) >= 20:
        v_cent = float(np.mean(py / max(H - 1, 1)))
        h_std = float(np.std(px / max(W - 1, 1)))
    else:
        v_cent, h_std = 0.5, 0.2

    # 8-bin chromatic angle entropy on painted pixels (`atan2(B - G, R - G)`)
    if int(paint.sum()) >= 30:
        ang = np.arctan2(dB[paint] - dG[paint], dR[paint] - dG[paint])
        hist, _ = np.histogram(ang, bins=8, range=(-math.pi, math.pi))
        probs = (hist + 0.5) / float(hist.sum() + 4.0)
        hue_h = float(-np.sum(probs * np.log2(probs)))
    else:
        hue_h = 0.0

    feats = {
        "blue_pigment_pct": round(100.0 * float(is_blue.mean()), 4),
        "red_crimson_pct": round(100.0 * float(is_red.mean()), 4),
        "green_foliage_pct": round(100.0 * float(is_green.mean()), 4),
        "dark_root_umber_pct": round(100.0 * float(is_umber.mean()), 4),
        "top_canopy_paint_pct": round(100.0 * top_p, 4),
        "mid_foliage_paint_pct": round(100.0 * mid_p, 4),
        "bot_root_paint_pct": round(100.0 * bot_p, 4),
        "root_to_canopy_ratio": round((bot_p + 0.004) / (top_p + 0.004), 4),
        "canopy_blossom_color_pct": round(100.0 * canopy_blossom, 4),
        "horiz_paint_right_minus_left_pct": round(lr_asym, 4),
        "leaf_edge_serration_ratio": round(leaf_serr, 4),
        "root_branching_edge_ratio": round(root_branch, 4),
        "total_illustration_pct": round(100.0 * float(paint.mean()), 4),
        "vertical_paint_centroid": round(v_cent, 4),
        "horizontal_paint_std": round(h_std, 4),
        "pigment_hue_entropy_bits": round(hue_h, 4),
    }

    # 32D (`4 vertical bands x 2 horizontal halves x 4 channels`) opponent-color & edge patch embedding
    gx = np.abs(np.diff(g_crop, axis=1, prepend=g_crop[:, :1]))
    gy = np.abs(np.diff(g_crop, axis=0, prepend=g_crop[:1, :]))
    grad = np.sqrt(gx * gx + gy * gy)
    rg_opp = (dR - dG) / 40.0
    by_opp = (dB - 0.5 * (dR + dG)) / 40.0

    patch_vec = []
    yb = np.linspace(0, H, 5, dtype=int)
    xb = [0, W // 2, W]
    for bi in range(4):
        for bj in range(2):
            sl = (slice(yb[bi], yb[bi + 1]), slice(xb[bj], xb[bj + 1]))
            pm = paint[sl]
            p_cov = float(pm.mean())
            rg_m = float(rg_opp[sl][pm].mean()) if int(pm.sum()) >= 10 else 0.0
            by_m = float(by_opp[sl][pm].mean()) if int(pm.sum()) >= 10 else 0.0
            ed_m = float((grad[sl] * pm).mean()) / 20.0
            patch_vec.extend([p_cov * 4.0, rg_m, by_m, ed_m])

    pv = np.array(patch_vec, dtype=np.float64)
    pv = pv / max(float(np.linalg.norm(pv)), 1e-9)

    ink_24 = _extract_ink_shape_24d(g_crop, paint)
    optics = _extract_text_ink_optics(g_crop, paint)
    ptiers = _extract_pharma_tiers(fol, is_blue, is_red, is_green, is_umber) if fol in PHARMA_SINGLE_LEAF_TIER_BANDS else []
    return feats, [round(float(x), 5) for x in pv], ink_24, optics, ptiers


def extract_from_pdf(pdf_path: Path, out_json: Path) -> dict:
    from PIL import Image

    _, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    raw = pdf_path.read_bytes()
    pdf_sha256 = hashlib.sha256(raw).hexdigest()

    # Extract all embedded scan JPEGs (> 20 KB)
    sois = [m.start() for m in re.finditer(b"\xff\xd8\xff", raw)]
    streams = []
    for idx, s in enumerate(sois):
        lim = sois[idx + 1] if idx + 1 < len(sois) else len(raw)
        e = raw.rfind(b"\xff\xd9", s, lim)
        if e > s and (e + 2 - s) > 20000:
            streams.append(raw[s:e + 2])

    if len(streams) != 213:
        raise RuntimeError(f"Expected 213 embedded scan streams in Beinecke MS 408 PDF, found {len(streams)}")

    table = build_verified_single_leaf_scan_table(fmeta)
    records = {}
    for row in table:
        fol = row["folio"]
        sno = row["scan_stream_1based"]
        im = Image.open(io.BytesIO(streams[sno - 1])).convert("RGB")
        rgb = np.asarray(im, dtype=np.uint8)
        feats, pvec, ink24, optics, ptiers = extract_folio_visual_vector(rgb, fol=fol)
        m = fmeta.get(fol, {})
        rec = {
            "scan_stream_1based": sno,
            "group": row["group"],
            "section": m.get("I", "?"),
            "currier_lang": m.get("L", "?"),
            "scribe_hand": m.get("H", "?"),
            "quire": m.get("Q", "?"),
            "bifolio": m.get("B", "?"),
            "native_scan_wh": [int(im.size[0]), int(im.size[1])],
            "features_16d": feats,
            "spatial_opponent_32d": pvec,
            "ink_shape_24d": ink24,
            "text_ink_optics": optics,
        }
        if ptiers:
            rec["pharma_tiers"] = ptiers
        records[fol] = rec

    out = {
        "source_description": "Public-domain Yale Beinecke Rare Book and Manuscript Library MS 408 high-resolution digital facsimile PDF (213 embedded RGB JPEG scan streams).",
        "source_pdf_sha256": pdf_sha256,
        "n_streams_in_pdf": len(streams),
        "n_extracted_folios": len(records),
        "feature_names_16d": FEATURE_NAMES_16D,
        "ink_shape_names_24d": INK_SHAPE_NAMES_24D,
        "folios": records,
    }
    out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Extracted {len(records)} folios -> {out_json.name} ({round(out_json.stat().st_size / 1024, 1)} KB)")
    return out


def main():
    ap = argparse.ArgumentParser(description="Extract deterministic MS 408 folio visual descriptors from Beinecke scan PDF.")
    ap.add_argument("--pdf", required=True, help="Path to Yale Beinecke MS 408 scan PDF")
    ap.add_argument("--out", default=str(ROOT / "data/ms408_folio_visual_descriptors.json"), help="Output JSON path")
    args = ap.parse_args()
    extract_from_pdf(Path(args.pdf), Path(args.out))


if __name__ == "__main__":
    main()
