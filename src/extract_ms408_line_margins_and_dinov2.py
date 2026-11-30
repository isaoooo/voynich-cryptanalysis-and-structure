#!/usr/bin/env python3
"""
Deterministic Extractor for Line-by-Line Physical Margin Geometry & Self-Supervised
DINOv2 (`dinov2_vits14`) Whole-Page + Botanical-Part Embeddings
(`data/ms408_line_margins_and_dinov2.json`).

Extracts two second-generation multimodal datasets from the 213-stream Yale Beinecke MS 408 PDF
while keeping runtime `reproduce_all.py` and CI `100%` pure NumPy/SciPy (zero PyTorch/network
required to reproduce `exp65` and `exp68` from the SHA-256-pinned JSON artifact):

  1. **Zero-Width-Leakage Line-by-Line Physical Margin & Crowding Geometry (`exp65`)**:
     - Covers `25` unobstructed single-leaf full-page prose scans (`f58r, f58v, f76r`, and
       `Quire 20` Starred Recipes `f103r..f108v, f111r..f115v`).
     - Detects horizontal ink text lines from the left-column vertical ink profile (`x: 12%..44%`,
       catching both full lines and 2-word paragraph-end lines) and selects exact `K = N_ivtff`
       line centers via 1D vertical-spacing dynamic programming (**zero horizontal width or
       right-margin information is ever used during line matching**).
     - Validates line sync out-of-loop via `Spearman r(IVTFF char length, Scan pixel line width)`.

  2. **`DINOv2-ViT-S/14` (`384-D` -> Rank-64 Exact SVD) Whole-Page & Part-Crop Embeddings (`exp68`)**:
     - Covers all `137` verified single-leaf illustrated pages (`112` Herbal + `20` Balneo + `5` Pharma).
     - Extracts L2-normalized `DINOv2-ViT-S/14` (`facebookresearch/dinov2`) embeddings for:
         * `whole_illustration` (`137` pages)
         * `canopy_blossom_crop` (`top 38%` of botanical bbox, `112` Herbal pages)
         * `foliage_leaf_crop` (`middle 30%..70%` of botanical bbox, `112` Herbal pages)
         * `root_rhizome_crop` (`bottom 64%..100%` of botanical bbox, `112` Herbal pages)
         * `pharma_tier_plant_crops` (`15` horizontal plant-row tiers across `f88r, f99r, f99v, f100r, f100v`)

Usage (only needed when regenerating `data/ms408_line_margins_and_dinov2.json` from raw PDF):
    python3 src/extract_ms408_line_margins_and_dinov2.py --pdf path/to/voynich-manuscript.pdf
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
from extract_ms408_visual_descriptors import (
    PHARMA_SINGLE_LEAF_TIER_BANDS,
    _box_erode_dilate_open_5x5,
    build_verified_single_leaf_scan_table,
)

PROSE_ONLY_SINGLE_LEAF_SCANS = (
    [("f58r", 115), ("f58v", 116), ("f76r", 137)]
    + [
        (fol, 183 + idx)
        for idx, fol in enumerate([
            "f103r", "f103v", "f104r", "f104v", "f105r", "f105v",
            "f106r", "f106v", "f107r", "f107v", "f108r", "f108v",
            "f111r", "f111v", "f112r", "f112v", "f113r", "f113v",
            "f114r", "f114v", "f115r", "f115v", "f116r",
        ])
    ]
)


def _select_k_vertical_line_peaks(sprof: np.ndarray, k_lines: int, para_starts: list[bool]) -> list[int]:
    """
    Selects `k_lines` vertical row centers `0 < y_0 < ... < y_{k-1} < H` maximizing row ink
    strength + uniform inter-line spacing regularity estimated from vertical autocorrelation
    (with a slightly larger expected vertical step before `is_para_start_line` paragraphs).
    Uses ZERO horizontal width information.
    """
    H = len(sprof)
    cands = [
        y for y in range(4, H - 4)
        if sprof[y] >= 0.024 and sprof[y] >= sprof[y - 1] and sprof[y] >= sprof[y + 1]
    ]
    if len(cands) < k_lines:
        cands = list(range(5, H - 5, 3))

    sp0 = sprof - float(sprof.mean())
    ac = [float(np.sum(sp0[:-lag] * sp0[lag:])) for lag in range(11, 29)]
    pitch = float(11 + int(np.argmax(ac)))

    M = len(cands)
    dp = np.full((k_lines, M), -1e12, dtype=np.float64)
    bt = np.zeros((k_lines, M), dtype=np.int32)

    y_arr = np.array(cands, dtype=np.float64)
    s_arr = np.array([sprof[y] for y in cands], dtype=np.float64)

    strong_idx = np.where(s_arr > np.percentile(s_arr, 35))[0]
    first_ink = float(y_arr[strong_idx[0]]) if len(strong_idx) > 0 else 0.75 * pitch
    dp[0] = 8.0 * s_arr - 0.03 * ((y_arr - first_ink) ** 2)
    min_step = max(7.0, 0.58 * pitch)
    max_step = 2.80 * pitch

    for i in range(1, k_lines):
        tgt = (1.35 if para_starts[i] else 1.00) * pitch
        for j in range(i, M):
            yj = y_arr[j]
            dy = yj - y_arr[:j]
            valid = (dy >= min_step) & (dy <= max_step)
            if not np.any(valid):
                continue
            scores = dp[i - 1, :j][valid] - 0.08 * ((dy[valid] - tgt) ** 2)
            best_rel = int(np.argmax(scores))
            best_prev = int(np.where(valid)[0][best_rel])
            dp[i, j] = float(scores[best_rel]) + 8.0 * s_arr[j]
            bt[i, j] = best_prev

    tail_ink = np.array([float(sprof[min(H, int(y) + 8):].sum()) for y in y_arr]) * 0.04
    cur = int(np.argmax(dp[k_lines - 1] - tail_ink))
    chosen = [cands[cur]]
    for i in range(k_lines - 1, 0, -1):
        cur = int(bt[i, cur])
        chosen.append(cands[cur])
    chosen.reverse()
    return chosen


def _extract_prose_page_line_geometry(rgb: np.ndarray, p_lns: list, raw_comma_map: dict, fol: str) -> dict:
    from PIL import Image
    from scipy.stats import spearmanr

    pil_im = Image.fromarray(rgb).resize((640, 960), resample=Image.Resampling.BILINEAR)
    arr = np.asarray(pil_im, dtype=np.float64)
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    parch = gray > 95.0
    xs = np.where(parch.mean(axis=0) > 0.50)[0]
    ys = np.where(parch.mean(axis=1) > 0.50)[0]
    x0, x1 = (int(xs[0]) + 10, int(xs[-1]) - 10) if len(xs) >= 80 else (20, 620)
    y0, y1 = (int(ys[0]) + 6, int(ys[-1]) - 8) if len(ys) >= 80 else (16, 944)
    g = gray[y0:y1, x0:x1]
    H, W = g.shape

    v85 = np.percentile(g[:, int(0.12 * W):int(0.88 * W)], 85, axis=1, keepdims=True)
    ink = (v85 - g) > 24.0

    # Left-interior prose column (`18%..52%`) captures every line start while excluding left-margin stars
    prof = ink[:, int(0.18 * W):int(0.52 * W)].mean(axis=1)
    sprof = np.convolve(prof, np.ones(5) / 5.0, mode="same")
    para_starts = [bool(ln.is_para_start_line) for ln in p_lns]
    y_centers = _select_k_vertical_line_peaks(sprof, len(p_lns), para_starts)

    line_rows = []
    c_lens, px_wids = [], []
    x_max_stop = int((0.915 if fol.endswith("v") else 0.945) * W)
    for py, ln_obj in zip(y_centers, p_lns):
        band = ink[max(0, py - 4):min(H, py + 5), :]
        col_d = np.convolve(band.mean(axis=0), np.ones(14) / 14.0, mode="same")
        # Scan left-to-right from prose start (`x >= 10%`), bridging word spaces up to `42px` (`6.5%` page width)
        active = np.where((np.arange(W) >= int(0.10 * W)) & (np.arange(W) <= x_max_stop) & (col_d > 0.105))[0]
        if len(active) >= 8:
            xa = int(active[0])
            xb = xa
            for x in active:
                if x - xb <= 42:
                    xb = int(x)
                else:
                    break
        else:
            xa, xb = int(0.12 * W), int(0.50 * W)

        sp = max(xb - xa, 12)
        c_mid0, c_mid1 = xa + int(0.20 * sp), xa + int(0.80 * sp)
        b_mid = band[:, c_mid0:max(c_mid1, c_mid0 + 4)]
        b_end = band[:, max(c_mid1, xa + 2):xb + 1]
        tr_mid = 100.0 * float(np.sum((~b_mid[:, :-1]) & b_mid[:, 1:])) / float(max(b_mid.shape[1] - 1, 1) * max(band.shape[0], 1))
        tr_end = 100.0 * float(np.sum((~b_end[:, :-1]) & b_end[:, 1:])) / float(max(b_end.shape[1] - 1, 1) * max(band.shape[0], 1))

        ws = [t.word for t in ln_obj.tokens]
        clen = sum(len(w) for w in ws) + max(len(ws) - 1, 0)
        wid_pct = 100.0 * float(xb - xa) / float(W)
        slack_pct = 100.0 * float(W - xb) / float(W)
        loc_key = f"{fol}.{ln_obj.line_id}"

        c_lens.append(clen)
        px_wids.append(wid_pct)
        line_rows.append({
            "line_id": ln_obj.line_id,
            "y_frac": round(py / max(H - 1, 1), 4),
            "n_tokens": len(ws),
            "ivtff_char_len": clen,
            "last_word_len": len(ws[-1]),
            "ends_with_m": bool(ws[-1].endswith("m")),
            "is_para_start": bool(ln_obj.is_para_start_line),
            "is_para_end": bool(ln_obj.is_para_end_line),
            "has_late_narrow_comma": bool(raw_comma_map.get(loc_key, False)),
            "has_any_doubt": bool(any(t.uncertain or ("?" in t.word) for t in ln_obj.tokens)),
            "has_late_doubt": bool(any(t.uncertain or ("?" in t.word) for t in ln_obj.tokens[len(ln_obj.tokens) // 2:])),
            "last_word_doubt": bool(ln_obj.tokens[-1].uncertain or ("?" in ln_obj.tokens[-1].word)),
            "scan_line_width_pct": round(wid_pct, 3),
            "right_margin_slack_pct": round(slack_pct, 3),
            "mid_transitions_per_100px": round(tr_mid, 3),
            "end_transitions_per_100px": round(tr_end, 3),
        })

    r_val, p_val = spearmanr(c_lens, px_wids) if len(c_lens) >= 10 else (0.0, 1.0)
    return {
        "n_lines": len(line_rows),
        "validation_spearman_r_charlen_vs_pxwidth": round(float(r_val), 4),
        "validation_spearman_p": float(p_val),
        "lines": line_rows,
    }


def _crop_illustration_zones_for_dinov2(rgb: np.ndarray) -> dict[str, "Image.Image"]:
    """Crops parchment-trimmed whole leaf + 3 botanical vertical zones (`canopy, foliage, root`) + text-erased masks."""
    from PIL import Image, ImageFilter

    pil_im = Image.fromarray(rgb).resize((512, 680), resample=Image.Resampling.BILINEAR)
    arr = np.asarray(pil_im, dtype=np.float64)
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    parch = gray > 95.0
    xs = np.where(parch.mean(axis=0) > 0.50)[0]
    ys = np.where(parch.mean(axis=1) > 0.50)[0]
    x0, x1 = (int(xs[0]) + 12, int(xs[-1]) - 12) if len(xs) >= 80 else (24, 488)
    y0, y1 = (int(ys[0]) + 12, int(ys[-1]) - 12) if len(ys) >= 80 else (24, 656)

    leaf = pil_im.crop((x0, y0, x1, y1))
    W, H = leaf.size

    crop_np = arr[y0:y1, x0:x1]
    R, G, B = crop_np[:, :, 0], crop_np[:, :, 1], crop_np[:, :, 2]
    bg_R, bg_G, bg_B = float(np.median(R)), float(np.median(G)), float(np.median(B))
    dR, dG, dB = R - bg_R, G - bg_G, B - bg_B
    is_blue = ((dB - dR) > 15.0) & ((dB - dG) > 3.5) & (R < bg_R - 14.0)
    is_red = ((dR - dG) > 13.5) & ((dR - dB) > 11.5) & (G < bg_G - 16.0)
    is_green = ((dG - dR) > 9.5) & ((dG - dB) > 7.5) & (R < bg_R - 16.0)
    is_dark = (R < bg_R - 34.0) & (G < bg_G - 34.0) & (B < bg_B - 34.0) & (~is_blue) & (~is_red) & (~is_green)
    paint = is_blue | is_red | is_green | _box_erode_dilate_open_5x5(is_dark)

    # Text-erased botanical leaf: dilate botanical mask by 7px (15x15 window) to retain plant outlines while replacing flanking prose text with median parchment
    dil = np.asarray(Image.fromarray((paint * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(15))) > 0
    clean_np = crop_np.copy()
    clean_np[~dil, 0] = bg_R
    clean_np[~dil, 1] = bg_G
    clean_np[~dil, 2] = bg_B
    clean_gray_leaf = Image.fromarray(clean_np.astype(np.uint8)).convert("L").convert("RGB")

    py, px = np.where(paint)
    if len(py) >= 60:
        bx0 = max(0, int(np.percentile(px, 3)) - 18)
        bx1 = min(W, int(np.percentile(px, 97)) + 18)
        by0 = max(0, int(np.percentile(py, 2)) - 14)
        by1 = min(H, int(np.percentile(py, 98)) + 14)
        if (bx1 - bx0) < 90:
            bx0, bx1 = 0, W
        if (by1 - by0) < 150:
            by0, by1 = 0, H
    else:
        bx0, by0, bx1, by1 = 0, 0, W, H

    bh = by1 - by0
    return {
        "whole": leaf,
        "canopy": leaf.crop((bx0, by0, bx1, by0 + int(0.38 * bh))),
        "foliage": leaf.crop((bx0, by0 + int(0.30 * bh), bx1, by0 + int(0.70 * bh))),
        "root": leaf.crop((bx0, by0 + int(0.64 * bh), bx1, by1)),
        "foliage_texterased_gray": clean_gray_leaf.crop((bx0, by0 + int(0.30 * bh), bx1, by0 + int(0.70 * bh))),
        "root_texterased_gray": clean_gray_leaf.crop((bx0, by0 + int(0.64 * bh), bx1, by1)),
    }


def _svd_compress_l2(mat_384: np.ndarray, rank: int = 64) -> tuple[np.ndarray, float]:
    """Exact centered + L2-normalized SVD compression preserving pairwise cosine structure."""
    X = mat_384 / np.maximum(np.linalg.norm(mat_384, axis=1, keepdims=True), 1e-9)
    Xc = X - X.mean(axis=0, keepdims=True)
    Xc_u = Xc / np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-9)
    S_full = Xc_u @ Xc_u.T

    U, s, _ = np.linalg.svd(Xc, full_matrices=False)
    k = min(rank, U.shape[1])
    Z = U[:, :k] * s[:k][None, :]
    Z_u = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9)
    S_red = Z_u @ Z_u.T

    iu = np.triu_indices(len(X), k=1)
    r_pres = float(np.corrcoef(S_full[iu], S_red[iu])[0, 1])
    return Z_u, r_pres


def extract_all(pdf_path: Path, out_json: Path) -> dict:
    import torch
    from PIL import Image

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=False)
    by_fol = {}
    for ln in lines:
        if ln.locus_class == "P" and len(ln.tokens) >= 1:
            by_fol.setdefault(ln.folio, []).append(ln)

    raw_zl = (ROOT / "data/ZL3b-n.txt").read_text(encoding="utf-8", errors="replace")
    raw_comma_map = {}
    for m in re.finditer(r"^<(f\d+[rv]\d?\.\d+),[@+]*P[^>]*>\s*(.*)$", raw_zl, re.M):
        lid, body = m.groups()
        parts = [p for p in re.split(r"\s+", re.sub(r"<![^>]*>", "", body).strip()) if p]
        flat_s = ".".join(parts)
        raw_comma_map[lid] = ("," in flat_s[len(flat_s) // 2:])

    raw = pdf_path.read_bytes()
    pdf_sha256 = hashlib.sha256(raw).hexdigest()
    sois = [m.start() for m in re.finditer(b"\xff\xd8\xff", raw)]
    streams = []
    for idx, s in enumerate(sois):
        lim = sois[idx + 1] if idx + 1 < len(sois) else len(raw)
        e = raw.rfind(b"\xff\xd9", s, lim)
        if e > s and (e + 2 - s) > 20000:
            streams.append(raw[s:e + 2])
    if len(streams) != 213:
        raise RuntimeError(f"Expected 213 streams, got {len(streams)}")

    # 1. Line-by-Line Prose Margin Geometry
    prose_margin_pages = {}
    for fol, sno in PROSE_ONLY_SINGLE_LEAF_SCANS:
        p_lns = by_fol.get(fol, [])
        if len(p_lns) < 20:
            continue
        rgb = np.asarray(Image.open(io.BytesIO(streams[sno - 1])).convert("RGB"), dtype=np.uint8)
        prose_margin_pages[fol] = _extract_prose_page_line_geometry(rgb, p_lns, raw_comma_map, fol)

    # 2. DINOv2-ViT-S/14 Foundation Embeddings (`whole` + `canopy` + `foliage` + `root` + `pharma_tiers`)
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(device).eval()

    mean_t = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std_t = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def _embed_pil_batch(imgs: list["Image.Image"]) -> np.ndarray:
        out_vecs = []
        bs = 32
        with torch.no_grad():
            for i in range(0, len(imgs), bs):
                batch_np = np.stack([
                    np.asarray(im.convert("RGB").resize((224, 224), resample=Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
                    for im in imgs[i:i + bs]
                ], axis=0)
                x = torch.from_numpy(batch_np).permute(0, 3, 1, 2).to(device)
                x = (x - mean_t) / std_t
                y = model(x).detach().cpu().numpy().astype(np.float64)
                out_vecs.append(y)
        return np.vstack(out_vecs)

    table = build_verified_single_leaf_scan_table(fmeta)
    ill_fols = [r["folio"] for r in table]
    herbal_fols = [r["folio"] for r in table if r["group"] == "Herbal_SinglePlant"]

    whole_imgs = []
    herbal_crops = {"canopy": [], "foliage": [], "root": [], "foliage_te": [], "root_te": []}
    pharma_tier_meta = []
    pharma_tier_imgs = []

    for row in table:
        fol = row["folio"]
        sno = row["scan_stream_1based"]
        rgb = np.asarray(Image.open(io.BytesIO(streams[sno - 1])).convert("RGB"), dtype=np.uint8)
        zones = _crop_illustration_zones_for_dinov2(rgb)
        whole_imgs.append(zones["whole"])
        if row["group"] == "Herbal_SinglePlant":
            herbal_crops["canopy"].append(zones["canopy"])
            herbal_crops["foliage"].append(zones["foliage"])
            herbal_crops["root"].append(zones["root"])
            herbal_crops["foliage_te"].append(zones["foliage_texterased_gray"])
            herbal_crops["root_te"].append(zones["root_texterased_gray"])
        if fol in PHARMA_SINGLE_LEAF_TIER_BANDS:
            leaf = zones["whole"]
            lw, lh = leaf.size
            for tidx, (y0f, y1f) in enumerate(PHARMA_SINGLE_LEAF_TIER_BANDS[fol]):
                pharma_tier_meta.append((fol, tidx + 1))
                pharma_tier_imgs.append(leaf.crop((int(0.22 * lw), int(y0f * lh), lw, int(y1f * lh))))

    emb_whole_384 = _embed_pil_batch(whole_imgs)
    emb_can_384 = _embed_pil_batch(herbal_crops["canopy"])
    emb_fol_384 = _embed_pil_batch(herbal_crops["foliage"])
    emb_rot_384 = _embed_pil_batch(herbal_crops["root"])
    emb_fol_gray_384 = _embed_pil_batch([im.convert("L").convert("RGB") for im in herbal_crops["foliage"]])
    emb_rot_gray_384 = _embed_pil_batch([im.convert("L").convert("RGB") for im in herbal_crops["root"]])
    emb_fol_te_384 = _embed_pil_batch(herbal_crops["foliage_te"])
    emb_rot_te_384 = _embed_pil_batch(herbal_crops["root_te"])
    emb_ptier_384 = _embed_pil_batch(pharma_tier_imgs)

    whole_64, r_whole = _svd_compress_l2(emb_whole_384, rank=64)
    can_64, r_can = _svd_compress_l2(emb_can_384, rank=64)
    fol_64, r_fol = _svd_compress_l2(emb_fol_384, rank=64)
    rot_64, r_rot = _svd_compress_l2(emb_rot_384, rank=64)
    fol_gray_64, r_fol_g = _svd_compress_l2(emb_fol_gray_384, rank=64)
    rot_gray_64, r_rot_g = _svd_compress_l2(emb_rot_gray_384, rank=64)
    fol_te_64, _ = _svd_compress_l2(emb_fol_te_384, rank=64)
    rot_te_64, _ = _svd_compress_l2(emb_rot_te_384, rank=64)
    ptier_14, r_pt = _svd_compress_l2(emb_ptier_384, rank=14)

    dino_records = {}
    h_idx = 0
    for i, row in enumerate(table):
        fol = row["folio"]
        rec = {
            "group": row["group"],
            "whole_dinov2_64d": [round(float(v), 5) for v in whole_64[i]],
        }
        if row["group"] == "Herbal_SinglePlant":
            rec["canopy_dinov2_64d"] = [round(float(v), 5) for v in can_64[h_idx]]
            rec["foliage_dinov2_64d"] = [round(float(v), 5) for v in fol_64[h_idx]]
            rec["root_dinov2_64d"] = [round(float(v), 5) for v in rot_64[h_idx]]
            rec["foliage_gray_dinov2_64d"] = [round(float(v), 5) for v in fol_gray_64[h_idx]]
            rec["root_gray_dinov2_64d"] = [round(float(v), 5) for v in rot_gray_64[h_idx]]
            rec["foliage_texterased_gray_dinov2_64d"] = [round(float(v), 5) for v in fol_te_64[h_idx]]
            rec["root_texterased_gray_dinov2_64d"] = [round(float(v), 5) for v in rot_te_64[h_idx]]
            h_idx += 1
        dino_records[fol] = rec

    pharma_tiers_out = []
    for (fol, tno), vec in zip(pharma_tier_meta, ptier_14):
        pharma_tiers_out.append({
            "folio": fol,
            "tier_1based": tno,
            "plant_row_dinov2_14d": [round(float(v), 5) for v in vec],
        })

    out = {
        "source_pdf_sha256": pdf_sha256,
        "vision_backbone": "facebookresearch/dinov2:dinov2_vits14 (384D ViT-S/14, ImageNet/LVD-142M self-supervised)",
        "svd_cosine_fidelity_r_vs_exact_384d": {
            "whole_137": round(r_whole, 6),
            "herbal_canopy_112": round(r_can, 6),
            "herbal_foliage_112": round(r_fol, 6),
            "herbal_root_112": round(r_rot, 6),
            "herbal_foliage_gray_112": round(r_fol_g, 6),
            "herbal_root_gray_112": round(r_rot_g, 6),
            "pharma_tiers_15": round(r_pt, 6),
        },
        "prose_line_margin_pages": prose_margin_pages,
        "dinov2_folios": dino_records,
        "dinov2_pharma_tiers": pharma_tiers_out,
    }
    out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        f"Extracted {len(prose_margin_pages)} line-synced prose pages & {len(dino_records)} DINOv2 illustrated pages "
        f"(SVD cosine fidelity r={r_whole:.5f}..{r_rot:.5f}) -> {out_json.name} ({round(out_json.stat().st_size / 1024, 1)} KB)"
    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True, help="Path to Yale Beinecke MS 408 scan PDF")
    ap.add_argument("--out", default=str(ROOT / "data/ms408_line_margins_and_dinov2.json"))
    args = ap.parse_args()
    extract_all(Path(args.pdf), Path(args.out))


if __name__ == "__main__":
    main()
