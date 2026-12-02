#!/usr/bin/env python3
"""
Deterministic Pure-Parchment Patch & Physical Texture Extractor for MS 408 (`Exp181`).

Extracts text-free, paint-free, border-free pure parchment substrate patches (up to 4
112x112 RGB patches per folio) + 16D physical parchment descriptors (chromaticity,
yellowing, Sobel fiber anisotropy, high-frequency grain/follicle energy, mottled
spatial variance, and stain/defect fraction) from the public-domain Yale Beinecke
MS 408 scan PDF across all 162 codicologically verified single-leaf pages.
"""
import argparse
import hashlib
import io
import json
import math
import re
import sys
import tarfile
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from extract_ms408_visual_descriptors import build_verified_single_leaf_scan_table
from extract_ms408_line_margins_and_dinov2 import PROSE_ONLY_SINGLE_LEAF_SCANS

PARCHMENT_PHYS_NAMES_16D = [
    "mean_r", "mean_g", "mean_b",
    "std_r", "std_g", "std_b",
    "luminance_mean", "luminance_std",
    "yellowing_rg_minus_b", "red_green_opponent",
    "sobel_gx_energy", "sobel_gy_energy", "fiber_anisotropy_log_ratio",
    "highfreq_laplacian_grain",
    "patch_to_patch_mottle_std",
    "local_stain_defect_pct",
]


def _extract_pure_parchment_patches_and_phys(rgb: np.ndarray, patch_size: int = 112, n_patches: int = 4):
    """
    Finds the `n_patches` cleanest pure-parchment windows (minimal ink, minimal paint,
    zero black-scanner background) spread across the 4 quadrants/margins of a leaf.
    """
    H, W, _ = rgb.shape
    rf = rgb[:, :, 0].astype(np.float32)
    gf = rgb[:, :, 1].astype(np.float32)
    bf = rgb[:, :, 2].astype(np.float32)
    lum = 0.299 * rf + 0.587 * gf + 0.114 * bf

    # Identify scanner dark background (exterior border)
    bg_mask = lum < 75.0
    # Estimate leaf parchment baseline color from bright interior pixels
    inner = rgb[int(0.08 * H):int(0.92 * H), int(0.08 * W):int(0.92 * W)]
    ilum = 0.299 * inner[:, :, 0] + 0.587 * inner[:, :, 1] + 0.114 * inner[:, :, 2]
    valid_p = ilum > 110.0
    if int(valid_p.sum()) < 500:
        p_med = np.array([210.0, 195.0, 165.0], dtype=np.float32)
    else:
        p_med = np.median(inner[valid_p].reshape(-1, 3), axis=0).astype(np.float32)
    p_lum = float(0.299 * p_med[0] + 0.587 * p_med[1] + 0.114 * p_med[2])

    # Ink / dark stroke mask + chroma-deviant paint mask
    ink_mask = (p_lum - lum) > 22.0
    chroma_dist = np.sqrt((rf - p_med[0]) ** 2 + (gf - p_med[1]) ** 2 + (bf - p_med[2]) ** 2)
    paint_mask = chroma_dist > 34.0
    impure = bg_mask | ink_mask | paint_mask

    # Candidate grid across the leaf (avoiding outermost 4% scanner edge)
    ps = min(patch_size, H // 4, W // 4)
    y0_lim, y1_lim = int(0.04 * H), H - int(0.04 * H) - ps
    x0_lim, x1_lim = int(0.04 * W), W - int(0.04 * W) - ps
    step = max(ps // 2, 24)

    cands = []
    for y in range(y0_lim, max(y0_lim + 1, y1_lim), step):
        for x in range(x0_lim, max(x0_lim + 1, x1_lim), step):
            imp = float(impure[y:y + ps, x:x + ps].mean())
            bgf = float(bg_mask[y:y + ps, x:x + ps].mean())
            if bgf > 0.005:
                continue
            # Prefer clean margin / substrate patches with zero ink/paint
            cy = (y + ps / 2.0) / H
            cx = (x + ps / 2.0) / W
            quad = (0 if cy < 0.5 else 2) + (0 if cx < 0.5 else 1)
            cands.append((imp, quad, y, x))

    cands.sort(key=lambda t: t[0])
    chosen = []
    used_quads = set()
    # First pass: pick cleanest non-overlapping patch from distinct quadrants
    for imp, quad, y, x in cands:
        if quad in used_quads:
            continue
        if any(abs(y - cy) < ps * 0.8 and abs(x - cx) < ps * 0.8 for _, _, cy, cx in chosen):
            continue
        chosen.append((imp, quad, y, x))
        used_quads.add(quad)
        if len(chosen) >= n_patches:
            break
    # Second pass: fill remaining slots with cleanest non-overlapping patches anywhere
    if len(chosen) < n_patches:
        for imp, quad, y, x in cands:
            if any(abs(y - cy) < ps * 0.8 and abs(x - cx) < ps * 0.8 for _, _, cy, cx in chosen):
                continue
            chosen.append((imp, quad, y, x))
            if len(chosen) >= n_patches:
                break

    patches = []
    patch_lums = []
    gx_list, gy_list, lap_list, stain_list = [], [], [], []
    rgb_samples = []
    for imp, quad, y, x in chosen:
        crop = rgb[y:y + ps, x:x + ps]
        if ps != patch_size:
            crop = np.asarray(Image.fromarray(crop).resize((patch_size, patch_size), Image.BICUBIC), dtype=np.uint8)
        patches.append(crop)
        cf = crop.astype(np.float32)
        rgb_samples.append(cf.reshape(-1, 3))
        clum = 0.299 * cf[:, :, 0] + 0.587 * cf[:, :, 1] + 0.114 * cf[:, :, 2]
        patch_lums.append(float(clum.mean()))
        # Sobel-like fiber anisotropy
        gx = np.abs(clum[:, 2:] - clum[:, :-2])
        gy = np.abs(clum[2:, :] - clum[:-2, :])
        gx_list.append(float(gx.mean()))
        gy_list.append(float(gy.mean()))
        # High-frequency Laplacian grain / follicle roughness
        lap = np.abs(4.0 * clum[1:-1, 1:-1] - clum[:-2, 1:-1] - clum[2:, 1:-1] - clum[1:-1, :-2] - clum[1:-1, 2:])
        lap_list.append(float(lap.mean()))
        # Local stain / blemish outlier fraction (> 2.2 sigma darker than patch median)
        med_l = float(np.median(clum))
        std_l = max(float(clum.std()), 1.0)
        stain_list.append(float(((med_l - clum) > 2.2 * std_l).mean()))

    all_rgb = np.concatenate(rgb_samples, axis=0) if rgb_samples else np.zeros((10, 3), dtype=np.float32)
    mr, mg, mb = [float(all_rgb[:, c].mean()) for c in range(3)]
    sr, sg, sb = [float(all_rgb[:, c].std()) for c in range(3)]
    all_lum = 0.299 * all_rgb[:, 0] + 0.587 * all_rgb[:, 1] + 0.114 * all_rgb[:, 2]
    lm, ls = float(all_lum.mean()), float(all_lum.std())
    yel = 0.5 * (mr + mg) - mb
    rg_op = mr - mg
    mgx = float(np.mean(gx_list)) if gx_list else 0.0
    mgy = float(np.mean(gy_list)) if gy_list else 0.0
    aniso = math.log((mgx + 1e-4) / (mgy + 1e-4))
    mlap = float(np.mean(lap_list)) if lap_list else 0.0
    mottle = float(np.std(patch_lums)) if len(patch_lums) > 1 else 0.0
    mstain = float(np.mean(stain_list)) if stain_list else 0.0
    mean_imp = float(np.mean([c[0] for c in chosen])) if chosen else 1.0

    phys_16d = [
        round(mr, 4), round(mg, 4), round(mb, 4),
        round(sr, 4), round(sg, 4), round(sb, 4),
        round(lm, 4), round(ls, 4),
        round(yel, 4), round(rg_op, 4),
        round(mgx, 4), round(mgy, 4), round(aniso, 5),
        round(mlap, 4), round(mottle, 4), round(mstain, 5),
    ]
    return patches, phys_16d, round(mean_imp, 5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--out-tar", default="/tmp/ms408_parchment_patches_v770.tar.gz")
    ap.add_argument("--out-meta", default="/tmp/ms408_parchment_phys_v770.json")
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
    assert len(streams) == 213, f"Expected 213 streams, got {len(streams)}"

    # Build full 162-page verified single-leaf table (no duplicates)
    seen = set()
    table = []
    # Add f1r (stream 3)
    table.append({"folio": "f1r", "scan_stream_1based": 3, "group": "Prose_Only"})
    seen.add("f1r")
    for row in build_verified_single_leaf_scan_table(fmeta):
        if row["folio"] not in seen:
            table.append(row)
            seen.add(row["folio"])
    for fol, sno in PROSE_ONLY_SINGLE_LEAF_SCANS:
        if fol not in seen:
            table.append({"folio": fol, "scan_stream_1based": sno, "group": "Prose_Only"})
            seen.add(fol)

    meta_records = {}
    with tarfile.open(args.out_tar, "w:gz") as tf:
        for row in table:
            fol = row["folio"]
            sno = row["scan_stream_1based"]
            im = Image.open(io.BytesIO(streams[sno - 1])).convert("RGB")
            rgb = np.asarray(im, dtype=np.uint8)
            patches, phys_16d, mean_imp = _extract_pure_parchment_patches_and_phys(rgb, patch_size=112, n_patches=4)
            m = fmeta.get(fol, {})
            meta_records[fol] = {
                "scan_stream_1based": sno,
                "group": row["group"],
                "section": m.get("I", "?"),
                "currier_lang": m.get("L", "?"),
                "scribe_hand": m.get("H", "?"),
                "quire": m.get("Q", "?"),
                "bifolio": m.get("B", "?"),
                "n_patches": len(patches),
                "mean_patch_impurity_frac": mean_imp,
                "phys_16d": phys_16d,
            }
            for pi, patch in enumerate(patches):
                buf = io.BytesIO()
                Image.fromarray(patch).save(buf, format="JPEG", quality=92)
                b = buf.getvalue()
                ti = tarfile.TarInfo(name=f"{fol}_p{pi}.jpg")
                ti.size = len(b)
                tf.addfile(ti, io.BytesIO(b))

    out = {
        "source_pdf_sha256": pdf_sha256,
        "n_folios": len(meta_records),
        "feature_names_16d": PARCHMENT_PHYS_NAMES_16D,
        "mean_impurity_across_folios": round(float(np.mean([r["mean_patch_impurity_frac"] for r in meta_records.values()])), 5),
        "folios": meta_records,
    }
    Path(args.out_meta).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Extracted {len(meta_records)} folios (mean impurity={out['mean_impurity_across_folios']:.4f}) -> {args.out_tar} ({Path(args.out_tar).stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
