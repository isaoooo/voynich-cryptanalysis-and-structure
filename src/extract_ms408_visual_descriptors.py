#!/usr/bin/env python3
"""
Deterministic Multimodal Feature Extractor for Yale Beinecke MS 408 Scan PDF
(`data/ms408_folio_visual_descriptors.json`).

Extracts objective, parchment-normalized computer-vision descriptors directly from the
embedded RGB JPEG (`DCTDecode`) scan streams of the public-domain Yale Beinecke MS 408 PDF:
  - Covers all `133` verified 1-to-1 single-leaf illustrated pages:
      * `113` Single-Plant Herbal folios (`f1v..f56v` [Quires 1–7], `f65r, f65v`, `f87r, f87v`)
      * `20` Single-Scribe Balneological folios (`f75r..f84v` [Quire 13, Scribe 2, Currier B])
  - Computes for each folio:
      1. `features_16d`: 16 parchment-normalized colorimetry, 3-zone vertical botanical anatomy,
         morphological root/leaf edge complexity, and polychromatic hue-entropy metrics.
      2. `spatial_opponent_32d`: L2-normalized `4 (vertical bands) x 2 (left/right) x 4
         (ink-removed paint density, R-G opponent, B-Y opponent, edge gradient)` layout-color
         patch embedding for multiscale visual similarity (`exp58` Mantel test).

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
    return rows


def _box_erode_dilate_open_5x5(mask: np.ndarray) -> np.ndarray:
    """Pure-NumPy exact 5x5 binary morphological opening (`dilate(erode(mask))`) — zero OpenCV ambiguity!"""
    m = mask.astype(np.uint8)
    H, W = m.shape
    # Erode: all 25 neighbors in 5x5 window must be 1
    pad_e = np.pad(m, 2, mode="constant", constant_values=0)
    acc_e = np.zeros((H, W), dtype=np.int32)
    for dy in range(5):
        for dx in range(5):
            acc_e += pad_e[dy:dy + H, dx:dx + W]
    eroded = (acc_e == 25).astype(np.uint8)
    # Dilate: any of 25 neighbors in 5x5 window is 1
    pad_d = np.pad(eroded, 2, mode="constant", constant_values=0)
    acc_d = np.zeros((H, W), dtype=np.int32)
    for dy in range(5):
        for dx in range(5):
            acc_d += pad_d[dy:dy + H, dx:dx + W]
    return acc_d > 0


def extract_folio_visual_vector(rgb: np.ndarray) -> tuple[dict, list[float]]:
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

    # Boundary perimeter pixels (`paint != neighbor`) to measure leaf serration & root branching complexity!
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
    gx = np.abs(np.diff(gray[y0:y1, x0:x1], axis=1, prepend=gray[y0:y1, x0:x0 + 1]))
    gy = np.abs(np.diff(gray[y0:y1, x0:x1], axis=0, prepend=gray[y0:y0 + 1, x0:x1]))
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
    return feats, [round(float(x), 5) for x in pv]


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
        feats, pvec = extract_folio_visual_vector(rgb)
        m = fmeta.get(fol, {})
        records[fol] = {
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
        }

    out = {
        "source_description": "Public-domain Yale Beinecke Rare Book and Manuscript Library MS 408 high-resolution digital facsimile PDF (213 embedded RGB JPEG scan streams).",
        "source_pdf_sha256": pdf_sha256,
        "n_streams_in_pdf": len(streams),
        "n_extracted_folios": len(records),
        "feature_names_16d": FEATURE_NAMES_16D,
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
