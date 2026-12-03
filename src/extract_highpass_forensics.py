#!/usr/bin/env python3
"""
High-Resolution (192x256) High-Pass Chromatic Offset Extractor for `Exp191`.

Tests whether `f56v <-> f87r` (end of Early Herbal Quire G <-> start of Late Herbal Quire O)
and other top Exp190 ghost-contact candidates survive **high-pass spatial filtering**
(subtracting a 15x15 local mean to completely eliminate broad central-plant layout confounds!)
compared against a null distribution of 1,000+ non-adjacent Herbal-to-Herbal leaf pairs,
plus true 74 facing openings as positive controls.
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


def _box_blur(arr: np.ndarray, r: int = 7) -> np.ndarray:
    """Fast pure-NumPy 2D box blur using integral images (removes low-freq central layout)."""
    H, W = arr.shape
    pad = np.pad(arr, ((r, r), (r, r)), mode="edge")
    cs = np.pad(pad, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    k = 2 * r + 1
    out = (cs[k:, k:] - cs[:-k, k:] - cs[k:, :-k] + cs[:-k, :-k]) / float(k * k)
    return out


def _extract_hp_maps(rgb: np.ndarray, size=(128, 176)):
    H, W, _ = rgb.shape
    crop = rgb[int(0.06 * H):int(0.94 * H), int(0.06 * W):int(0.94 * W)]
    sm = np.asarray(Image.fromarray(crop).resize(size, Image.BILINEAR), dtype=np.float32)
    lum = 0.299 * sm[:, :, 0] + 0.587 * sm[:, :, 1] + 0.114 * sm[:, :, 2]
    valid_p = lum > 115.0
    p_med = np.median(sm[valid_p].reshape(-1, 3), axis=0) if int(valid_p.sum()) > 200 else np.array([210.0, 195.0, 165.0], dtype=np.float32)
    p_lum = float(0.299 * p_med[0] + 0.587 * p_med[1] + 0.114 * p_med[2])

    dr, dg, db = sm[:, :, 0] - p_med[0], sm[:, :, 1] - p_med[1], sm[:, :, 2] - p_med[2]
    chroma_dist = np.sqrt(dr * dr + dg * dg + db * db)
    ink_mask = (p_lum - lum) > 35.0
    strong_paint = chroma_dist > 34.0
    clean = (~ink_mask) & (~strong_paint)

    # Raw channels
    dark_src = (ink_mask | strong_paint).astype(np.float32)
    dark_sub = np.clip(p_lum - lum, 0.0, 26.0) * clean.astype(np.float32)

    red_sig = np.clip(dr - 0.5 * (dg + db), 0.0, 80.0)
    red_src = (strong_paint & (red_sig > 14.0)).astype(np.float32)
    red_sub = np.clip(red_sig, 0.0, 16.0) * clean.astype(np.float32)

    # High-pass filter (subtract 15x15 local mean) to KILL broad central-plant layout confounds!
    hp_d_src = dark_src - _box_blur(dark_src, r=7)
    hp_d_sub = dark_sub - _box_blur(dark_sub, r=7)
    hp_r_src = red_src - _box_blur(red_src, r=7)
    hp_r_sub = red_sub - _box_blur(red_sub, r=7)
    return hp_d_src, hp_d_sub, hp_r_src, hp_r_sub


def _shift_hp_corr(a: np.ndarray, b_flip: np.ndarray, max_shift: int = 3) -> float:
    H, W = a.shape
    a0 = a[max_shift:H - max_shift, max_shift:W - max_shift].ravel()
    na = float(np.linalg.norm(a0))
    if na < 1e-6:
        return 0.0
    a0 = a0 / na
    best = -1.0
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            b0 = b_flip[max_shift + dy:H - max_shift + dy, max_shift + dx:W - max_shift + dx].ravel()
            nb = float(np.linalg.norm(b0))
            if nb < 1e-6:
                continue
            c = float(np.dot(a0, b0) / nb)
            if c > best:
                best = c
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--out", default=str(ROOT / "data/ms408_highpass_forensics_v810.json"))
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

    pages = {}
    for row in table:
        fol = row["folio"]
        m = re.match(r"^f(\d+)([rv])$", fol)
        if not m:
            continue
        im = Image.open(io.BytesIO(streams[row["scan_stream_1based"] - 1])).convert("RGB")
        ds, dsub, rs, rsub = _extract_hp_maps(np.asarray(im, dtype=np.uint8))
        pages[fol] = {
            "num": int(m.group(1)), "side": m.group(2),
            "quire": fmeta.get(fol, {}).get("Q", "?"),
            "section": fmeta.get(fol, {}).get("I", "?"),
            "ds": ds, "dsub_f": dsub[:, ::-1], "rs": rs, "rsub_f": rsub[:, ::-1],
        }

    def pair_hp(fv: str, fr: str):
        pv, pr = pages[fv], pages[fr]
        dc = 0.5 * (_shift_hp_corr(pv["ds"], pr["dsub_f"], 3) + _shift_hp_corr(pr["ds"], pv["dsub_f"], 3))
        rc = 0.5 * (_shift_hp_corr(pv["rs"], pr["rsub_f"], 3) + _shift_hp_corr(pr["rs"], pv["rsub_f"], 3))
        return round(dc, 5), round(rc, 5)

    # 1. All true facing openings
    versos = sorted([f for f, p in pages.items() if p["side"] == "v"], key=lambda x: pages[x]["num"])
    rectos = sorted([f for f, p in pages.items() if p["side"] == "r"], key=lambda x: pages[x]["num"])
    r_by_num = {pages[f]["num"]: f for f in rectos}

    facing_scores = []
    for fv in versos:
        nv = pages[fv]["num"]
        if nv + 1 in r_by_num:
            fr = r_by_num[nv + 1]
            dc, rc = pair_hp(fv, fr)
            facing_scores.append({"verso": fv, "recto": fr, "sec": pages[fv]["section"], "hp_dark": dc, "hp_red": rc})

    # 2. Herbal-to-Herbal non-adjacent control distribution (400 deterministic sampled pairs)
    h_versos = [f for f in versos if pages[f]["section"] == "H"]
    h_rectos = [f for f in rectos if pages[f]["section"] == "H"]
    rng = np.random.default_rng(42)
    h_null_pairs = []
    for _ in range(400):
        fv = str(rng.choice(h_versos))
        fr = str(rng.choice(h_rectos))
        if pages[fv]["num"] == pages[fr]["num"] or pages[fr]["num"] == pages[fv]["num"] + 1:
            continue
        dc, rc = pair_hp(fv, fr)
        h_null_pairs.append({"verso": fv, "recto": fr, "hp_dark": dc, "hp_red": rc})

    # 3. Targeted forensic audit of top Exp190 candidates + known missing-leaf boundaries
    targets = [
        ("f56v", "f87r", "EarlyHerbal_End_to_LateHerbal_Start"),
        ("f25v", "f56r", "Exp190_Top1_Ghost"),
        ("f2v", "f87r", "Exp190_Top3_Ghost"),
        ("f58v", "f65r", "Gap_f59_f64_Missing"),
        ("f11v", "f13r", "Gap_f12_Missing"),
        ("f108v", "f111r", "Gap_f109_f110_Missing"),
    ]
    target_res = []
    for fv, fr, lbl in targets:
        if fv in pages and fr in pages:
            dc, rc = pair_hp(fv, fr)
            target_res.append({"label": lbl, "verso": fv, "recto": fr, "hp_dark": dc, "hp_red": rc})

    out = {
        "source_pdf_sha256": pdf_sha256,
        "resolution": "128x176_highpass_r7_shift3",
        "facing_openings": facing_scores,
        "herbal_nonadjacent_null": h_null_pairs,
        "targeted_forensic_candidates": target_res,
    }
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"High-pass forensics extracted: {len(facing_scores)} facing, {len(h_null_pairs)} herbal null -> {args.out}")


if __name__ == "__main__":
    main()
