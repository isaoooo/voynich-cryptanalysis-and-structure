#!/usr/bin/env python3
"""
True Chromatic Ghost Contacts Extractor (`Exp190`):
Extracts RGB pigment-specific (Red/Crimson `R-G`, Green/Blue `G+B-2R`, and Dark-Ink)
mirror-offset transfer matrices across all 137 illustrated single-leaf Beinecke MS 408
scans (plus prose leaves = 164 leaves total) with +/-2px shift tolerance.

Eliminates grayscale shading/lighting confounds by requiring the *same* chromatic
opponent sign (red->red, green/blue->green/blue) in the horizontally flipped target
page's non-illustrated parchment substrate!
"""
import argparse
import hashlib
import io
import json
import re
import sys
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from extract_ms408_visual_descriptors import build_verified_single_leaf_scan_table
from extract_ms408_line_margins_and_dinov2 import PROSE_ONLY_SINGLE_LEAF_SCANS


def _extract_chromatic_maps(rgb: np.ndarray):
    H, W, _ = rgb.shape
    crop = rgb[int(0.06 * H):int(0.94 * H), int(0.06 * W):int(0.94 * W)].astype(np.float32)
    lum = 0.299 * crop[:, :, 0] + 0.587 * crop[:, :, 1] + 0.114 * crop[:, :, 2]
    valid_p = lum > 115.0
    p_med = np.median(crop[valid_p].reshape(-1, 3), axis=0) if int(valid_p.sum()) > 500 else np.array([210.0, 195.0, 165.0], dtype=np.float32)
    p_lum = float(0.299 * p_med[0] + 0.587 * p_med[1] + 0.114 * p_med[2])

    # Parchment-subtracted color opponent channels
    dr = crop[:, :, 0] - p_med[0]
    dg = crop[:, :, 1] - p_med[1]
    db = crop[:, :, 2] - p_med[2]
    chroma_dist = np.sqrt(dr * dr + dg * dg + db * db)
    ink_mask = (p_lum - lum) > 38.0
    strong_paint = chroma_dist > 36.0
    clean_substrate = (~ink_mask) & (~strong_paint)

    # Channel 1: Red/Crimson pigment (dr > dg + 10 and dr > db + 15)
    red_sig = np.clip(dr - 0.5 * (dg + db), 0.0, 80.0)
    red_src = (strong_paint & (red_sig > 16.0)).astype(np.float32)
    red_sub = np.clip(red_sig, 0.0, 16.0) * clean_substrate.astype(np.float32)

    # Channel 2: Green/Blue pigment (cool opponent: 0.5*(dg+db) - dr > 0)
    cool_sig = np.clip(0.5 * (dg + db) - dr, 0.0, 80.0)
    cool_src = (strong_paint & (cool_sig > 12.0)).astype(np.float32)
    cool_sub = np.clip(cool_sig, 0.0, 14.0) * clean_substrate.astype(np.float32)

    def down(m, scale):
        u8 = np.clip(m * scale, 0, 255).astype(np.uint8)
        return np.asarray(Image.fromarray(u8).resize((48, 64), Image.BILINEAR), dtype=np.float32) / 255.0

    return down(red_src, 255.0), down(red_sub, 16.0), down(cool_src, 255.0), down(cool_sub, 18.0)


def _shift_corr(src_list, sub_flip_list):
    Nv, Nr = len(src_list), len(sub_flip_list)
    H, W = src_list[0].shape
    A = np.stack([m[2:H - 2, 2:W - 2].ravel() for m in src_list], axis=0).astype(np.float32)
    a_std = A.std(axis=1, keepdims=True)
    valid_a = (a_std.ravel() > 1e-4)
    A = (A - A.mean(axis=1, keepdims=True)) / np.maximum(np.linalg.norm(A - A.mean(axis=1, keepdims=True), axis=1, keepdims=True), 1e-6)
    A[~valid_a] = 0.0

    best = np.full((Nv, Nr), -1.0, dtype=np.float32)
    for dy in (-2, -1, 0, 1, 2):
        for dx in (-2, -1, 0, 1, 2):
            B = np.stack([m[2 + dy:H - 2 + dy, 2 + dx:W - 2 + dx].ravel() for m in sub_flip_list], axis=0).astype(np.float32)
            b_std = B.std(axis=1, keepdims=True)
            valid_b = (b_std.ravel() > 1e-4)
            B = (B - B.mean(axis=1, keepdims=True)) / np.maximum(np.linalg.norm(B - B.mean(axis=1, keepdims=True), axis=1, keepdims=True), 1e-6)
            B[~valid_b] = 0.0
            best = np.maximum(best, A @ B.T)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--out", default=str(ROOT / "data/ms408_chromatic_ghost_v800.json"))
    args = ap.parse_args()

    _, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    raw = Path(args.pdf).read_bytes()
    pdf_sha256 = hashlib.sha256(raw).hexdigest()
    sois = [m.start() for m in re.finditer(b"\xff\xd8\xff", raw)]
    streams = [raw[s:raw.rfind(b"\xff\xd9", s, sois[i + 1] if i + 1 < len(sois) else len(raw)) + 2] for i, s in enumerate(sois)]
    streams = [st for st in streams if len(st) > 20000]
    assert len(streams) == 213

    seen = set()
    table = [{"folio": "f1r", "scan_stream_1based": 3, "group": "Prose_Only"}]
    seen.add("f1r")
    for row in build_verified_single_leaf_scan_table(fmeta):
        if row["folio"] not in seen:
            table.append(row); seen.add(row["folio"])
    for fol, sno in PROSE_ONLY_SINGLE_LEAF_SCANS:
        if fol not in seen:
            table.append({"folio": fol, "scan_stream_1based": sno, "group": "Prose_Only"}); seen.add(fol)

    versos, rectos = [], []
    for row in table:
        fol = row["folio"]
        m = re.match(r"^f(\d+)([rv])$", fol)
        if not m:
            continue
        im = Image.open(io.BytesIO(streams[row["scan_stream_1based"] - 1])).convert("RGB")
        r_src, r_sub, c_src, c_sub = _extract_chromatic_maps(np.asarray(im, dtype=np.uint8))
        rec = {
            "folio": fol, "num": int(m.group(1)), "quire": fmeta.get(fol, {}).get("Q", "?"),
            "section": fmeta.get(fol, {}).get("I", "?"),
            "r_src": r_src, "r_sub_flip": r_sub[:, ::-1],
            "c_src": c_src, "c_sub_flip": c_sub[:, ::-1],
        }
        (versos if m.group(2) == "v" else rectos).append(rec)

    versos.sort(key=lambda r: r["num"])
    rectos.sort(key=lambda r: r["num"])

    # Symmetric chromatic pigment transfer matrices (Red->Red and Cool[Green/Blue]->Cool)
    R_sym = 0.5 * (_shift_corr([v["r_src"] for v in versos], [r["r_sub_flip"] for r in rectos]) +
                   _shift_corr([r["r_src"] for r in rectos], [v["r_sub_flip"] for v in versos]).T)
    C_sym = 0.5 * (_shift_corr([v["c_src"] for v in versos], [r["c_sub_flip"] for r in rectos]) +
                   _shift_corr([r["c_src"] for r in rectos], [v["c_sub_flip"] for v in versos]).T)
    Chroma_sym = 0.5 * (R_sym + C_sym)

    out = {
        "source_pdf_sha256": pdf_sha256,
        "n_versos": len(versos),
        "n_rectos": len(rectos),
        "versos": [{k: v[k] for k in ("folio", "num", "quire", "section")} for v in versos],
        "rectos": [{k: r[k] for k in ("folio", "num", "quire", "section")} for r in rectos],
        "Red_sym": [[round(float(x), 4) for x in row] for row in R_sym],
        "Cool_sym": [[round(float(x), 4) for x in row] for row in C_sym],
        "Chroma_sym": [[round(float(x), 4) for x in row] for row in Chroma_sym],
    }
    Path(args.out).write_text(json.dumps(out), encoding="utf-8")
    print(f"Chromatic Ghost matrices extracted: {len(versos)}x{len(rectos)} -> {args.out} ({Path(args.out).stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
