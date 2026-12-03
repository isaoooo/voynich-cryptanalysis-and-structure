#!/usr/bin/env python3
"""
Full 81x83 (6,642-Pair) High-Pass Chromatic & Dark Ghost Contact Scanner (`Exp195`).

Applies 9x9 local-mean high-pass filtering (on 64x88 maps, +/-2px shift tolerance)
across ALL 6,642 cross-leaf `(verso, recto)` pairs in Yale Beinecke MS 408 to test
whether ANY non-adjacent cross-quire pair survives layout-confound removal as a true
physical rebinding / ghost-contact candidate.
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
from extract_highpass_forensics import _box_blur


def _extract_hp_64x88(rgb: np.ndarray):
    H, W, _ = rgb.shape
    crop = rgb[int(0.06 * H):int(0.94 * H), int(0.06 * W):int(0.94 * W)]
    sm = np.asarray(Image.fromarray(crop).resize((64, 88), Image.BILINEAR), dtype=np.float32)
    lum = 0.299 * sm[:, :, 0] + 0.587 * sm[:, :, 1] + 0.114 * sm[:, :, 2]
    valid_p = lum > 115.0
    p_med = np.median(sm[valid_p].reshape(-1, 3), axis=0) if int(valid_p.sum()) > 100 else np.array([210.0, 195.0, 165.0], dtype=np.float32)
    p_lum = float(0.299 * p_med[0] + 0.587 * p_med[1] + 0.114 * p_med[2])

    dr, dg, db = sm[:, :, 0] - p_med[0], sm[:, :, 1] - p_med[1], sm[:, :, 2] - p_med[2]
    chroma_dist = np.sqrt(dr * dr + dg * dg + db * db)
    ink_mask = (p_lum - lum) > 35.0
    strong_paint = chroma_dist > 34.0
    clean = (~ink_mask) & (~strong_paint)

    dark_src = (ink_mask | strong_paint).astype(np.float32)
    dark_sub = np.clip(p_lum - lum, 0.0, 26.0) * clean.astype(np.float32)
    red_sig = np.clip(dr - 0.5 * (dg + db), 0.0, 80.0)
    red_src = (strong_paint & (red_sig > 14.0)).astype(np.float32)
    red_sub = np.clip(red_sig, 0.0, 16.0) * clean.astype(np.float32)

    return (
        dark_src - _box_blur(dark_src, r=4),
        dark_sub - _box_blur(dark_sub, r=4),
        red_src - _box_blur(red_src, r=4),
        red_sub - _box_blur(red_sub, r=4),
    )


def _vec_shift_corr(src_list, sub_flip_list, ms: int = 2):
    Nv, Nr = len(src_list), len(sub_flip_list)
    H, W = src_list[0].shape
    A = np.stack([m[ms:H - ms, ms:W - ms].ravel() for m in src_list], axis=0).astype(np.float32)
    na = np.linalg.norm(A, axis=1, keepdims=True)
    A = np.where(na > 1e-5, A / np.maximum(na, 1e-5), 0.0)
    best = np.full((Nv, Nr), -1.0, dtype=np.float32)
    for dy in range(-ms, ms + 1):
        for dx in range(-ms, ms + 1):
            B = np.stack([m[ms + dy:H - ms + dy, ms + dx:W - ms + dx].ravel() for m in sub_flip_list], axis=0).astype(np.float32)
            nb = np.linalg.norm(B, axis=1, keepdims=True)
            B = np.where(nb > 1e-5, B / np.maximum(nb, 1e-5), 0.0)
            best = np.maximum(best, A @ B.T)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--out", default=str(ROOT / "data/ms408_full_highpass_matrix_v820.json"))
    args = ap.parse_args()

    _, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    raw = Path(args.pdf).read_bytes()
    pdf_sha256 = hashlib.sha256(raw).hexdigest()
    sois = [m.start() for m in re.finditer(b"\xff\xd8\xff", raw)]
    streams = [raw[s:raw.rfind(b"\xff\xd9", s, sois[i + 1] if i + 1 < len(sois) else len(raw)) + 2] for i, s in enumerate(sois)]
    streams = [st for st in streams if len(st) > 20000]
    assert len(streams) == 213

    seen = set()
    table = [{"folio": "f1r", "scan_stream_1based": 3}]
    seen.add("f1r")
    for row in build_verified_single_leaf_scan_table(fmeta):
        if row["folio"] not in seen:
            table.append({"folio": row["folio"], "scan_stream_1based": row["scan_stream_1based"]}); seen.add(row["folio"])
    for fol, sno in PROSE_ONLY_SINGLE_LEAF_SCANS:
        if fol not in seen:
            table.append({"folio": fol, "scan_stream_1based": sno}); seen.add(fol)

    versos, rectos = [], []
    for row in table:
        fol = row["folio"]
        m = re.match(r"^f(\d+)([rv])$", fol)
        if not m:
            continue
        im = Image.open(io.BytesIO(streams[row["scan_stream_1based"] - 1])).convert("RGB")
        ds, dsub, rs, rsub = _extract_hp_64x88(np.asarray(im, dtype=np.uint8))
        rec = {
            "folio": fol, "num": int(m.group(1)),
            "quire": fmeta.get(fol, {}).get("Q", "?"),
            "section": fmeta.get(fol, {}).get("I", "?"),
            "ds": ds, "dsub_f": dsub[:, ::-1], "rs": rs, "rsub_f": rsub[:, ::-1],
        }
        (versos if m.group(2) == "v" else rectos).append(rec)

    versos.sort(key=lambda r: r["num"])
    rectos.sort(key=lambda r: r["num"])

    D_sym = 0.5 * (_vec_shift_corr([v["ds"] for v in versos], [r["dsub_f"] for r in rectos]) +
                   _vec_shift_corr([r["ds"] for r in rectos], [v["dsub_f"] for v in versos]).T)
    R_sym = 0.5 * (_vec_shift_corr([v["rs"] for v in versos], [r["rsub_f"] for r in rectos]) +
                   _vec_shift_corr([r["rs"] for r in rectos], [v["rsub_f"] for v in versos]).T)

    out = {
        "source_pdf_sha256": pdf_sha256,
        "versos": [{k: v[k] for k in ("folio", "num", "quire", "section")} for v in versos],
        "rectos": [{k: r[k] for k in ("folio", "num", "quire", "section")} for r in rectos],
        "HP_Dark_sym": [[round(float(x), 4) for x in row] for row in D_sym],
        "HP_Red_sym": [[round(float(x), 4) for x in row] for row in R_sym],
    }
    Path(args.out).write_text(json.dumps(out), encoding="utf-8")
    print(f"Full 81x83 High-Pass matrices saved -> {args.out} ({Path(args.out).stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
