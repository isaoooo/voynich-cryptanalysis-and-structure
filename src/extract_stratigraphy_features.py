#!/usr/bin/env python3
"""
Deterministic Codex Event Stratigraphy Feature Extractor for MS 408 (`Exp184`).

Extracts two physical-forensic feature sets directly from the 213 embedded RGB JPEG
scan streams of the public-domain Yale Beinecke MS 408 PDF:
  1. Facing-Page Mirror-Offset Transfer (`184A`):
     For all 164 verified single-leaf pages, computes 48x64 coarse ink/paint source maps
     and subtle non-ink parchment stain/offset residual maps, then measures the mirror-
     flipped cross-correlation between facing openings (`f_k v` <-> horizontally flipped
     `f_{k+1} r`) vs. non-facing pairs within the same quire.
  2. Ink-vs-Paint Overlap Stratigraphy (`184B`):
     Across all 137 illustrated single-leaf pages, compares the RGB chroma and hue-shift
     of dark pen-ink strokes overlapping pigment regions (`overlap_ink`) vs. dark pen-ink
     strokes on clean unpainted parchment (`clean_ink`) to quantify paint-over-ink vs.
     ink-over-paint order across Herbal A, Herbal B, Balneological, and Pharmaceutical leaves.
"""
import argparse
import hashlib
import io
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from extract_ms408_visual_descriptors import build_verified_single_leaf_scan_table
from extract_ms408_line_margins_and_dinov2 import PROSE_ONLY_SINGLE_LEAF_SCANS


def _extract_page_maps(rgb: np.ndarray):
    """Returns (source_dark_48x64, residual_stain_48x64, overlap_stats_dict)."""
    H, W, _ = rgb.shape
    # Crop outer 6% scanner border
    y0, y1 = int(0.06 * H), int(0.94 * H)
    x0, x1 = int(0.06 * W), int(0.94 * W)
    crop = rgb[y0:y1, x0:x1]
    cf = crop.astype(np.float32)
    lum = 0.299 * cf[:, :, 0] + 0.587 * cf[:, :, 1] + 0.114 * cf[:, :, 2]
    chroma = cf.max(axis=2) - cf.min(axis=2)

    valid_p = lum > 115.0
    p_med = np.median(cf[valid_p].reshape(-1, 3), axis=0) if int(valid_p.sum()) > 500 else np.array([210.0, 195.0, 165.0], dtype=np.float32)
    p_lum = float(0.299 * p_med[0] + 0.587 * p_med[1] + 0.114 * p_med[2])
    p_chroma = float(p_med.max() - p_med.min())

    # Strong dark ink strokes vs colored pigment regions
    ink_mask = (p_lum - lum) > 38.0
    chroma_dist = np.sqrt(((cf - p_med) ** 2).sum(axis=2))
    paint_mask = (chroma_dist > 38.0) & (~ink_mask)

    # Dilate paint mask by 3px to find ink strokes directly intersecting/bounded by pigment
    pm = paint_mask.astype(np.uint8)
    pad = np.pad(pm, 2, mode="constant")
    p_dil = (
        pad[:-4, :-4] + pad[:-4, 2:-2] + pad[:-4, 4:]
        + pad[2:-2, :-4] + pad[2:-2, 2:-2] + pad[2:-2, 4:]
        + pad[4:, :-4] + pad[4:, 2:-2] + pad[4:, 4:]
    ) > 0

    overlap_ink = ink_mask & p_dil
    clean_ink = ink_mask & (~p_dil)
    n_ov = int(overlap_ink.sum())
    n_cl = int(clean_ink.sum())
    n_pa = int(paint_mask.sum())

    if n_ov >= 80 and n_cl >= 200 and n_pa >= 300:
        ov_chroma = float(chroma[overlap_ink].mean())
        cl_chroma = float(chroma[clean_ink].mean())
        pa_chroma = float(chroma[paint_mask].mean())
        ov_lum = float(lum[overlap_ink].mean())
        cl_lum = float(lum[clean_ink].mean())
        # Fractional chroma bleed onto ink relative to paint chroma
        bleed_ratio = (ov_chroma - cl_chroma) / max(pa_chroma - cl_chroma, 1.0)
        strat = {
            "n_overlap_px": n_ov,
            "n_clean_ink_px": n_cl,
            "overlap_ink_chroma": round(ov_chroma, 3),
            "clean_ink_chroma": round(cl_chroma, 3),
            "paint_chroma": round(pa_chroma, 3),
            "chroma_excess_ov_minus_clean": round(ov_chroma - cl_chroma, 3),
            "lum_excess_ov_minus_clean": round(ov_lum - cl_lum, 3),
            "paint_over_ink_bleed_ratio": round(float(bleed_ratio), 4),
        }
    else:
        strat = None

    # Downsample to 48x64 for mirror-offset correlation:
    # source = strong dark/pigment density; residual = subtle darkening (0..28 lum drop, zeroing strong ink/paint)
    src_map = (ink_mask | paint_mask).astype(np.float32)
    subtle = np.clip(p_lum - lum, 0.0, 28.0) * (~(ink_mask | paint_mask)).astype(np.float32)
    src_sm = np.asarray(Image.fromarray((src_map * 255).astype(np.uint8)).resize((48, 64), Image.BILINEAR), dtype=np.float32) / 255.0
    sub_sm = np.asarray(Image.fromarray((subtle * 8).astype(np.uint8)).resize((48, 64), Image.BILINEAR), dtype=np.float32) / 255.0
    return src_sm, sub_sm, strat


def _mirror_offset_corr(src_a: np.ndarray, sub_b: np.ndarray) -> float:
    """Correlation between page A's ink/paint source and horizontally-flipped page B's subtle stain map."""
    b_flip = sub_b[:, ::-1]
    a = src_a.ravel()
    b = b_flip.ravel()
    if a.std() < 1e-6 or b.std() < 1e-6:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--out", default=str(ROOT / "data/ms408_stratigraphy_descriptors_v780.json"))
    args = ap.parse_args()

    _, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    raw = Path(args.pdf).read_bytes()
    pdf_sha256 = hashlib.sha256(raw).hexdigest()

    sois = [m.start() for m in re.finditer(b"\xff\xd8\xff", raw)]
    streams = []
    for idx, s in enumerate(sois):
        lim = sois[idx + 1] if idx + 1 < len(sois) else len(raw)
        e = raw.rfind(b"\xff\xd9", s, lim)
        if e > s and (e + 2 - s) > 20000:
            streams.append(raw[s:e + 2])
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

    src_maps, sub_maps, folio_strat = {}, {}, {}
    for row in table:
        fol = row["folio"]
        im = Image.open(io.BytesIO(streams[row["scan_stream_1based"] - 1])).convert("RGB")
        rgb = np.asarray(im, dtype=np.uint8)
        sm, sub, st = _extract_page_maps(rgb)
        src_maps[fol] = sm
        sub_maps[fol] = sub
        m = fmeta.get(fol, {})
        if st is not None:
            folio_strat[fol] = {
                "group": row["group"],
                "section": m.get("I", "?"),
                "currier_lang": m.get("L", "?"),
                "quire": m.get("Q", "?"),
                **st,
            }

    # Build mirror-offset correlation for all within-quire (verso, recto) pairs
    by_quire_v = defaultdict(list)
    by_quire_r = defaultdict(list)
    for fol in src_maps:
        q = fmeta.get(fol, {}).get("Q", "?")
        if q == "?":
            continue
        m = re.match(r"^f(\d+)([rv])$", fol)
        if not m:
            continue
        num, side = int(m.group(1)), m.group(2)
        if side == "v":
            by_quire_v[q].append((num, fol))
        else:
            by_quire_r[q].append((num, fol))

    vr_pairs = []
    for q in sorted(by_quire_v.keys()):
        vs = sorted(by_quire_v[q])
        rs = sorted(by_quire_r[q])
        for nv, fv in vs:
            for nr, fr in rs:
                if nv == nr:
                    continue  # same leaf (bleed-through, not facing opening)
                # Symmetric facing-page mirror-offset correlation
                c1 = _mirror_offset_corr(src_maps[fv], sub_maps[fr])
                c2 = _mirror_offset_corr(src_maps[fr], sub_maps[fv])
                vr_pairs.append({
                    "quire": q,
                    "verso": fv, "recto": fr,
                    "verso_num": nv, "recto_num": nr,
                    "is_facing_opening": (nr == nv + 1),
                    "mirror_offset_corr": round(0.5 * (c1 + c2), 5),
                })

    out = {
        "source_pdf_sha256": pdf_sha256,
        "n_folios_scanned": len(src_maps),
        "n_vr_within_quire_pairs": len(vr_pairs),
        "n_illustrated_overlap_folios": len(folio_strat),
        "within_quire_vr_mirror_pairs": vr_pairs,
        "illustrated_ink_paint_overlap": folio_strat,
    }
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Stratigraphy extracted: {len(vr_pairs)} VR pairs, {len(folio_strat)} overlap folios -> {args.out}")


if __name__ == "__main__":
    main()
