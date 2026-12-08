#!/usr/bin/env python3
"""
Exp1079 (Layer-4 Direct Image-to-Text Audit — Stars Q20 Marginal Star Detection & Mode Alignment):
Uses local_data/pages_150dpi/ (p184.jpg..p206.jpg = f103r..f116r, 23 Q20 folios, verified by Beinecke
header OCR) to automatically detect the marginal star glyphs at the head of Q20 paragraphs, quantify
their visual properties relative to local parchment background (red pigment excess, yellow pigment
excess, interior fill darkness, star area/diameter, tail/elongation score, and 3-class fill type:
RED / YELLOW / UNFILLED), and strictly test whether marginal star type or continuous visual features
align with:
  1) Paragraph Right-18 Summer-Winter score (Zodiac-aligned suffix axis),
  2) Paragraph Left-18 independent prefix axis (PC1),
  3) Paragraph length (token count),
  4) Paragraph-to-paragraph All-86D transition jumps (within-page and recto->verso boundary),
  5) Sheet B5 (f107/f112) discordant sheet anomaly vs concordant sheets (B1..B4, B6),
  6) Within-page sequential alternation (lag-1 autocorrelation of star fill color: decorative rubrication vs content).
All text-image associations are tested both pooled and via within-leaf stratified permutation (5,000
shuffles strictly inside each leaf) with BH-FDR correction.
Graceful fallback: if local_data/pages_150dpi/ is absent, exits cleanly without failing tests.
Zero historical plaintext words are claimed.
"""
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import ndimage, stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings
from exp1068_herbalA_orthogonal_r18_scale_variance_decomp_and_confound_audit import leaf_num

# Verified 1-to-1 Beinecke PDF page mapping for Quire 20 (f103r..f116r, skipping missing f109-f110)
Q20_FOLIO_TO_PDF = {
    "f103r": 184, "f103v": 185,
    "f104r": 186, "f104v": 187,
    "f105r": 188, "f105v": 189,
    "f106r": 190, "f106v": 191,
    "f107r": 192, "f107v": 193,
    "f108r": 194, "f108v": 195,
    "f111r": 196, "f111v": 197,
    "f112r": 198, "f112v": 199,
    "f113r": 200, "f113v": 201,
    "f114r": 202, "f114v": 203,
    "f115r": 204, "f115v": 205,
    "f116r": 206,
}


def load_rgb_image(img_path: Path, w: int = 1275, h: int = 1650) -> np.ndarray:
    """Load RGB image as (H, W, 3) uint8 via PIL if available, else ffmpeg pipe."""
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


def detect_marginal_stars(rgb: np.ndarray, is_recto: bool) -> dict:
    """
    Detect marginal stars in the left margin of a Q20 page (1275x1650).
    Returns text block vertical bounds (y_top, y_bot) and list of star dicts sorted by y.
    """
    H, W, _ = rgb.shape
    R = rgb[:, :, 0].astype(np.float32)
    G = rgb[:, :, 1].astype(np.float32)
    B = rgb[:, :, 2].astype(np.float32)
    L = 0.299 * R + 0.587 * G + 0.114 * B

    # 1. Parchment mask inside central scan frame (exclude Beinecke header y < 185 and black scan border)
    parch = np.zeros((H, W), dtype=bool)
    parch[190:1550, 140:1140] = L[190:1550, 140:1140] > 95.0

    # Find left edge of parchment in middle vertical band
    mid_band = parch[350:1350, :]
    col_parch_frac = mid_band.mean(axis=0)
    valid_x = np.where(col_parch_frac > 0.65)[0]
    x_parch_left = int(valid_x[0]) if len(valid_x) else 180
    x_parch_right = int(valid_x[-1]) if len(valid_x) else 1080

    # 2. Estimate local ink mask across parchment using row/col median background
    # Sample parchment background from central region
    bg_region = L[260:1440, x_parch_left + 120:x_parch_right - 80]
    L_med_global = float(np.percentile(bg_region[bg_region > 95], 70)) if np.any(bg_region > 95) else 190.0

    # Text block vertical span: look at x in [x_parch_left + 170, x_parch_right - 120]
    tx0 = min(x_parch_left + 170, W - 200)
    tx1 = max(tx0 + 100, x_parch_right - 120)
    text_ink = (L_med_global - L[210:1510, tx0:tx1]) > 28.0
    row_ink = text_ink.mean(axis=1)
    active_rows = np.where(row_ink > 0.015)[0]
    if len(active_rows) >= 2:
        y_text_top = int(active_rows[0] + 210)
        y_text_bot = int(active_rows[-1] + 210)
    else:
        y_text_top, y_text_bot = 260, 1400

    # 3. Adaptive star-column location + 1D vertical peak finder with 2D local box refinement.
    # Recto pages (p184..p206 even): stars sit in x ~ 220..305; Verso pages (p185..p205 odd): x ~ 295..385.
    x_star_lo = 222 if is_recto else 296
    x_star_hi = 300 if is_recto else 378
    y_scan_lo = max(210, y_text_top - 45)
    y_scan_hi = min(1510, y_text_bot + 30)

    strip_R = R[y_scan_lo:y_scan_hi, x_star_lo:x_star_hi]
    strip_G = G[y_scan_lo:y_scan_hi, x_star_lo:x_star_hi]
    strip_B = B[y_scan_lo:y_scan_hi, x_star_lo:x_star_hi]
    strip_L = L[y_scan_lo:y_scan_hi, x_star_lo:x_star_hi]

    # Row-wise local parchment luminance & color reference (smoothed vertically over 61px)
    row_L_bg = ndimage.uniform_filter1d(np.percentile(strip_L, 84, axis=1), size=61, mode="nearest")[:, None]
    row_R_bg = ndimage.uniform_filter1d(np.percentile(strip_R, 84, axis=1), size=61, mode="nearest")[:, None]
    row_G_bg = ndimage.uniform_filter1d(np.percentile(strip_G, 84, axis=1), size=61, mode="nearest")[:, None]
    row_B_bg = ndimage.uniform_filter1d(np.percentile(strip_B, 84, axis=1), size=61, mode="nearest")[:, None]

    # Ink/pigment mask inside star strip
    l_drop = row_L_bg - strip_L
    rg_exc_map = (strip_R - strip_G) - (row_R_bg - row_G_bg)
    mask = (l_drop > 18.0) | (rg_exc_map > 14.0)

    # 1D vertical ink density profile -> Gaussian smooth (sigma=5) -> local peaks separated by >= 28px
    ink_row = mask.mean(axis=1)
    sm = ndimage.gaussian_filter1d(ink_row, sigma=5.0)
    peaks = []
    for y in range(18, len(sm) - 18):
        if sm[y] >= 0.145 and sm[y] == float(np.max(sm[y - 16:y + 17])):
            if not peaks or y - peaks[-1] >= 28:
                peaks.append(y)

    stars = []
    sh, sw = mask.shape
    for py in peaks:
        y0 = max(0, py - 20)
        y1 = min(sh, py + 21)
        box_m = mask[y0:y1, :]
        area = int(box_m.sum())
        if area < 240:
            continue
        ys_b, xs_b = np.where(box_m)
        bx0, bx1 = int(xs_b.min()), int(xs_b.max())
        by0, by1 = int(ys_b.min()), int(ys_b.max())
        bw_box = bx1 - bx0 + 1
        bh_box = by1 - by0 + 1
        if bw_box < 14 or bh_box < 14:
            continue
        yc = y_scan_lo + y0 + float(ys_b.mean())
        xc = x_star_lo + float(xs_b.mean())

        # Local parchment reference from bright (>75th pct) pixels in the same vertical band
        bR = strip_R[y0:y1, :]
        bG = strip_G[y0:y1, :]
        bB = strip_B[y0:y1, :]
        bL = strip_L[y0:y1, :]
        bright = bL >= np.percentile(bL, 75)
        bg_rg = float(np.median((bR - bG)[bright]))
        bg_rb = float(np.median((bR - bB)[bright]))
        bg_gb = float(np.median((bG - bB)[bright]))
        bg_l = float(np.median(bL[bright]))

        dark = (bg_l - bL) > 14.0
        if dark.sum() < 40:
            dark = box_m
        red_exc = float(np.percentile(((bR - bG) - bg_rg)[dark], 85))
        red_rb_exc = float(np.percentile(((bR - bB) - bg_rb)[dark], 85))
        yellow_exc = float(np.percentile(((bG - bB) - bg_gb)[dark], 85))

        # Interior core fill darkness (central 18x18 window around star centroid)
        cy = int(round(ys_b.mean()))
        cx = int(round(xs_b.mean()))
        c_y0, c_y1 = max(0, cy - 9), min(y1 - y0, cy + 10)
        c_x0, c_x1 = max(0, cx - 9), min(sw, cx + 10)
        fill_dark = float(np.mean(bg_l - bL[c_y0:c_y1, c_x0:c_x1]))
        fill_frac = float(dark[c_y0:c_y1, c_x0:c_x1].mean())

        # Tail detection: check ink extension in lower/diagonal band [py+18..py+42] below the star core
        ty0, ty1 = min(sh, py + 16), min(sh, py + 42)
        tail_ink = float(mask[ty0:ty1, max(0, bx0 - 6):min(sw, bx1 + 6)].mean()) if ty1 > ty0 else 0.0
        tail_score = round(float(tail_ink + 0.15 * (bh_box / max(bw_box, 1))), 3)
        has_tail = bool(tail_ink >= 0.085)

        # 3-class fill classification (calibrated against visually verified f104r/f103r stars):
        if red_exc >= 10.0 and red_rb_exc >= 12.0:
            star_class = "RED"
        elif yellow_exc >= 5.5 and fill_dark >= 12.0:
            star_class = "YELLOW"
        else:
            star_class = "UNFILLED"

        stars.append({
            "y_center": round(yc, 1),
            "x_center": round(xc, 1),
            "y_norm": round((yc - y_text_top) / max(y_text_bot - y_text_top, 1), 4),
            "bbox_w": bw_box,
            "bbox_h": bh_box,
            "area": area,
            "diameter": round(float(np.sqrt(bw_box * bh_box)), 2),
            "red_excess": round(red_exc, 2),
            "red_rb_excess": round(red_rb_exc, 2),
            "yellow_excess": round(yellow_exc, 2),
            "fill_darkness": round(fill_dark, 2),
            "fill_frac": round(fill_frac, 3),
            "aspect": round(float(bh_box / max(bw_box, 1)), 3),
            "tail_score": tail_score,
            "has_tail": has_tail,
            "star_class": star_class,
        })

    return {
        "x_parch_left": x_parch_left,
        "x_text_left": x_star_hi + 8,
        "x_star_strip": [x_star_lo, x_star_hi],
        "y_text_span": [y_text_top, y_text_bot],
        "n_stars_detected": len(stars),
        "stars": stars,
    }


def match_stars_to_paragraphs(stars: list[dict], para_ynorms: list[float], tol: float = 0.085) -> list[int | None]:
    """Monotonic nearest-neighbor matching from paragraphs to detected stars within tol."""
    n_p = len(para_ynorms)
    n_s = len(stars)
    if n_p == 0 or n_s == 0:
        return [None] * n_p
    # Dynamic programming for maximum-cardinality, minimum-distance monotonic matching
    INF = 1e9
    # dp[i][j] = best (neg_matched_count, total_dist) using first i paras and first j stars
    dp = [[(0, 0.0) for _ in range(n_s + 1)] for _ in range(n_p + 1)]
    back = [[None for _ in range(n_s + 1)] for _ in range(n_p + 1)]
    for i in range(1, n_p + 1):
        for j in range(1, n_s + 1):
            # Option 1: skip para i-1
            best = dp[i - 1][j]
            b_act = ("skip_p", i - 1, j)
            # Option 2: skip star j-1
            if dp[i][j - 1] < best:
                best = dp[i][j - 1]
                b_act = ("skip_s", i, j - 1)
            # Option 3: match (i-1, j-1) if within tol
            d = abs(para_ynorms[i - 1] - stars[j - 1]["y_norm"])
            if d <= tol:
                cand = (dp[i - 1][j - 1][0] - 1, dp[i - 1][j - 1][1] + d)
                if cand < best:
                    best = cand
                    b_act = ("match", i - 1, j - 1)
            dp[i][j] = best
            back[i][j] = b_act

    matched = [None] * n_p
    i, j = n_p, n_s
    while i > 0 and j > 0 and back[i][j] is not None:
        act, ni, nj = back[i][j]
        if act == "match":
            matched[ni] = nj
        i, j = ni, nj
    return matched


def within_leaf_perm_corr(x: np.ndarray, y: np.ndarray, leaves: list[int], n_perm: int = 5000, seed: int = 1079) -> tuple[float, float]:
    """Within-leaf stratified permutation test for Pearson r (two-sided)."""
    rng = np.random.default_rng(seed)
    # Center both x and y within each leaf to isolate purely within-leaf coupling
    leaf_groups = defaultdict(list)
    for idx, lf in enumerate(leaves):
        leaf_groups[lf].append(idx)
    xc = x.copy()
    yc = y.copy()
    for idxs in leaf_groups.values():
        if len(idxs) >= 2:
            xc[idxs] -= xc[idxs].mean()
            yc[idxs] -= yc[idxs].mean()
        else:
            xc[idxs] = 0.0
            yc[idxs] = 0.0
    denom = float(np.linalg.norm(xc) * np.linalg.norm(yc)) + 1e-12
    r_obs = float(np.dot(xc, yc) / denom)
    ge = 0
    yp = yc.copy()
    group_list = [np.array(idxs, dtype=int) for idxs in leaf_groups.values() if len(idxs) >= 2]
    for _ in range(n_perm):
        for g in group_list:
            yp[g] = yc[rng.permutation(g)]
        r_p = float(np.dot(xc, yp) / denom)
        if abs(r_p) >= abs(r_obs) - 1e-15:
            ge += 1
    return r_obs, (ge + 1) / (n_perm + 1)


def run_exp1079() -> dict:
    print("=== Exp1079 (Layer-4 Image-to-Text): Stars Q20 Marginal Star Detection & Text-Mode Audit ===")
    img_dir = ROOT / "local_data/pages_150dpi"
    if not (img_dir / "p184.jpg").exists():
        print("  [SKIP] local_data/pages_150dpi/ not found in this environment; returning graceful stub.")
        return {"experiment": "Exp1079", "status": "skipped_no_local_data"}

    # 1. Parse IVTFF Q20 paragraphs with exact line start indices
    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([pr for pr in r1_set if pr], key=len, reverse=True)
    r3_s = sorted([sf for sf in r3_set if sf], key=len, reverse=True)
    left_ring = sorted(list(r1_set), key=lambda x: (x == "", x))
    right_ring = sorted(list(r3_set), key=lambda x: (x == "", x))
    p_idx = {p: i for i, p in enumerate(left_ring)}
    s_idx = {s: i for i, s in enumerate(right_ring)}

    # Group lines per Q20 folio
    fol_line_recs = defaultdict(list)
    for rec in lines:
        if rec.locus_class == "P" and rec.folio in Q20_FOLIO_TO_PDF:
            fol_line_recs[rec.folio].append(rec)

    # Extract paragraphs with exact start_line_idx and words
    fol_paras = {}
    all_paras = []
    for f in sorted(Q20_FOLIO_TO_PDF.keys(), key=lambda x: (leaf_num(x), 0 if x.endswith("r") else 1)):
        recs = fol_line_recs[f]
        n_lines = len(recs)
        paras = []
        cur_ws, cur_start = [], 0
        for li, rec in enumerate(recs):
            if (rec.is_para_start_line or li == 0) and cur_ws:
                paras.append({
                    "folio": f, "leaf": leaf_num(f), "bifolium": fmeta[f].get("B", "?"),
                    "para_idx": len(paras), "start_line": cur_start, "n_lines_folio": n_lines,
                    "y_norm_para": round(cur_start / max(n_lines - 1, 1), 4),
                    "words": cur_ws, "n_tokens": len(cur_ws),
                })
                cur_ws = []
                cur_start = li
            elif li == 0:
                cur_start = 0
            cur_ws.extend([t.word for t in rec.tokens if re.match(r"^[a-z]+$", t.word)])
        if cur_ws:
            paras.append({
                "folio": f, "leaf": leaf_num(f), "bifolium": fmeta[f].get("B", "?"),
                "para_idx": len(paras), "start_line": cur_start, "n_lines_folio": n_lines,
                "y_norm_para": round(cur_start / max(n_lines - 1, 1), 4),
                "words": cur_ws, "n_tokens": len(cur_ws),
            })
        fol_paras[f] = paras
        all_paras.extend(paras)

    # 2. Compute paragraph Right-18 PC1 (Summer-Winter), Left-18 PC1, and All-86D vectors
    q20_stems = Counter()
    for p in all_paras:
        for w in p["words"]:
            _, st, _ = strip_with_rings(w, r1_s, r3_s)
            q20_stems[st] += 1
    top50 = [s for s, _ in q20_stems.most_common(50)]
    st_idx = {s: i for i, s in enumerate(top50)}

    M_r, M_l, M_86 = [], [], []
    for p in all_paras:
        nt = max(len(p["words"]), 1)
        vr = np.zeros(18); vl = np.zeros(18); vs = np.zeros(50)
        for w in p["words"]:
            pr, st, sf = strip_with_rings(w, r1_s, r3_s)
            vl[p_idx[pr] if pr in p_idx else p_idx[""]] += 1.0 / nt
            vr[s_idx[sf] if sf in s_idx else s_idx[""]] += 1.0 / nt
            if st in st_idx:
                vs[st_idx[st]] += 1.0 / nt
        M_r.append(vr); M_l.append(vl); M_86.append(np.concatenate([vr, vl, vs]))
    M_r = np.array(M_r) - np.mean(M_r, axis=0)
    M_l = np.array(M_l) - np.mean(M_l, axis=0)
    M_86 = np.array(M_86) - np.mean(M_86, axis=0)

    # SVD PC1 for Right-18 (orient so -edy > 0 = Summer-like) and Left-18
    u_r, s_r, vt_r = np.linalg.svd(M_r, full_matrices=False)
    sw_vec = vt_r[0].copy()
    if "edy" in s_idx and sw_vec[s_idx["edy"]] < 0:
        sw_vec = -sw_vec
    r18_scores = M_r @ sw_vec

    u_l, s_l, vt_l = np.linalg.svd(M_l, full_matrices=False)
    l18_scores = M_l @ vt_l[0]

    for i, p in enumerate(all_paras):
        p["r18_sw"] = float(r18_scores[i])
        p["l18_pc1"] = float(l18_scores[i])
        p["v86"] = M_86[i]

    # Compute L2 step from previous paragraph (within-page and R->V boundary)
    prev_by_fol = {}
    for f, ps in fol_paras.items():
        for k, p in enumerate(ps):
            if k > 0:
                p["step_l2_prev"] = float(np.linalg.norm(p["v86"] - ps[k - 1]["v86"]))
                p["is_rv_boundary"] = False
            else:
                # Check if verso first paragraph: compare to recto last paragraph
                if f.endswith("v") and (f[:-1] + "r") in fol_paras:
                    r_last = fol_paras[f[:-1] + "r"][-1]
                    p["step_l2_prev"] = float(np.linalg.norm(p["v86"] - r_last["v86"]))
                    p["is_rv_boundary"] = True
                else:
                    p["step_l2_prev"] = None
                    p["is_rv_boundary"] = False

    # 3. Detect stars on all 23 Q20 folio images and match to paragraphs
    folio_summaries = []
    matched_records = []
    total_detected = 0
    total_matched = 0
    alt_runs_same, alt_runs_diff = 0, 0

    for f in sorted(Q20_FOLIO_TO_PDF.keys(), key=lambda x: (leaf_num(x), 0 if x.endswith("r") else 1)):
        pdf_p = Q20_FOLIO_TO_PDF[f]
        img_path = img_dir / f"p{pdf_p:03d}.jpg"
        rgb = load_rgb_image(img_path)
        det = detect_marginal_stars(rgb, is_recto=f.endswith("r"))
        stars = det["stars"]
        ps = fol_paras[f]
        match_idxs = match_stars_to_paragraphs(stars, [p["y_norm_para"] for p in ps], tol=0.085)

        n_m = sum(1 for m in match_idxs if m is not None)
        total_detected += len(stars)
        total_matched += n_m

        cls_seq = [s["star_class"] for s in stars]
        red_seq = [1 if c == "RED" else 0 for c in cls_seq]
        for a, b in zip(red_seq[:-1], red_seq[1:]):
            if a == b:
                alt_runs_same += 1
            else:
                alt_runs_diff += 1

        folio_summaries.append({
            "folio": f, "pdf_page": pdf_p, "bifolium": fmeta[f].get("B", "?"),
            "n_ivtff_paras": len(ps), "n_stars_detected": len(stars), "n_matched": n_m,
            "class_counts": dict(Counter(cls_seq)),
            "x_text_left": det["x_text_left"], "x_star_strip": det["x_star_strip"],
            "spot_check_seq": [s["star_class"][0] for s in stars],
        })

        for p, si in zip(ps, match_idxs):
            if si is not None:
                st = stars[si]
                matched_records.append({
                    "folio": f, "leaf": p["leaf"], "bifolium": p["bifolium"],
                    "para_idx": p["para_idx"], "n_tokens": p["n_tokens"],
                    "r18_sw": p["r18_sw"], "l18_pc1": p["l18_pc1"],
                    "step_l2_prev": p["step_l2_prev"], "is_rv_boundary": p["is_rv_boundary"],
                    **st,
                })

    print(f"  Q20 23 folios: {len(all_paras)} IVTFF paras | {total_detected} stars detected | {total_matched}/{len(all_paras)} ({100*total_matched/len(all_paras):.1f}%) matched")
    cls_tot = Counter(r["star_class"] for r in matched_records)
    print(f"  Matched star classes: {dict(cls_tot)} | Tail flagged: {sum(r['has_tail'] for r in matched_records)}/{len(matched_records)}")
    print(f"  Adjacent star RED/non-RED transitions: diff={alt_runs_diff}, same={alt_runs_same} (alt_rate={alt_runs_diff/(alt_runs_diff+alt_runs_same):.3f})")

    # Print spot-check for visually verified pages
    for fs in folio_summaries:
        if fs["folio"] in ("f103r", "f103v", "f104r", "f105r", "f106r", "f111r", "f116r"):
            print(f"    Spot-check {fs['folio']} (p{fs['pdf_page']}): paras={fs['n_ivtff_paras']} det={fs['n_stars_detected']} match={fs['n_matched']} seq={''.join(fs['spot_check_seq'])}")

    # 4. Statistical tests: 6 star features x 4 text targets (within-leaf 5,000x perm + pooled + BH-FDR)
    leaves = [r["leaf"] for r in matched_records]
    feat_defs = {
        "is_red": np.array([1.0 if r["star_class"] == "RED" else 0.0 for r in matched_records]),
        "red_excess": np.array([r["red_excess"] for r in matched_records]),
        "yellow_excess": np.array([r["yellow_excess"] for r in matched_records]),
        "fill_darkness": np.array([r["fill_darkness"] for r in matched_records]),
        "star_area": np.array([float(r["area"]) for r in matched_records]),
        "tail_score": np.array([r["tail_score"] for r in matched_records]),
    }
    targ_defs = {
        "r18_sw": np.array([r["r18_sw"] for r in matched_records]),
        "l18_pc1": np.array([r["l18_pc1"] for r in matched_records]),
        "para_len": np.array([float(r["n_tokens"]) for r in matched_records]),
    }

    tests = []
    for fname, x in feat_defs.items():
        for tname, y in targ_defs.items():
            r_pool, p_pool = stats.pearsonr(x, y)
            r_wl, p_wl = within_leaf_perm_corr(x, y, leaves, n_perm=5000, seed=1079 + len(tests))
            tests.append({
                "star_feature": fname, "text_target": tname, "n": len(matched_records),
                "r_pooled": round(float(r_pool), 4), "p_pooled": float(f"{p_pool:.4e}"),
                "r_within_leaf": round(float(r_wl), 4), "p_within_leaf_perm": float(f"{p_wl:.4e}"),
            })

    # Also test step_l2_prev (on paragraphs with a previous paragraph)
    step_recs = [r for r in matched_records if r["step_l2_prev"] is not None]
    step_leaves = [r["leaf"] for r in step_recs]
    y_step = np.array([r["step_l2_prev"] for r in step_recs])
    for fname in ["is_red", "red_excess", "star_area", "tail_score"]:
        x_s = np.array([1.0 if r["star_class"] == "RED" else 0.0 for r in step_recs]) if fname == "is_red" else np.array([float(r[fname if fname != "star_area" else "area"]) for r in step_recs])
        r_pool, p_pool = stats.pearsonr(x_s, y_step)
        r_wl, p_wl = within_leaf_perm_corr(x_s, y_step, step_leaves, n_perm=5000, seed=2079 + len(tests))
        tests.append({
            "star_feature": fname, "text_target": "step_l2_prev", "n": len(step_recs),
            "r_pooled": round(float(r_pool), 4), "p_pooled": float(f"{p_pool:.4e}"),
            "r_within_leaf": round(float(r_wl), 4), "p_within_leaf_perm": float(f"{p_wl:.4e}"),
        })

    q_wl = bh_fdr([t["p_within_leaf_perm"] for t in tests])
    q_pool = bh_fdr([t["p_pooled"] for t in tests])
    for t, qw, qp in zip(tests, q_wl, q_pool):
        t["q_bh_within_leaf"] = round(qw, 4)
        t["q_bh_pooled"] = round(qp, 4)

    n_bh_wl = sum(1 for t in tests if t["q_bh_within_leaf"] < 0.05)
    n_bh_pool = sum(1 for t in tests if t["q_bh_pooled"] < 0.05)
    print(f"  Tests summary ({len(tests)} pairs): BH-FDR<0.05 within-leaf = {n_bh_wl}/{len(tests)}, pooled = {n_bh_pool}/{len(tests)}")
    for t in sorted(tests, key=lambda z: z["p_within_leaf_perm"])[:6]:
        print(f"    {t['star_feature']:14s} x {t['text_target']:12s}: r_wl={t['r_within_leaf']:+.4f} (p={t['p_within_leaf_perm']:.4f}, q={t['q_bh_within_leaf']:.4f}) | r_pool={t['r_pooled']:+.4f} (p={t['p_pooled']:.4f})")

    # 5. Categorical 3-class Kruskal-Wallis on r18_sw, l18_pc1, para_len
    kw_results = {}
    for tname in ["r18_sw", "l18_pc1", "para_len"]:
        groups = {}
        for cls in ["RED", "YELLOW", "UNFILLED"]:
            vals = [r[tname if tname != "para_len" else "n_tokens"] for r in matched_records if r["star_class"] == cls]
            if vals:
                groups[cls] = vals
        if len(groups) >= 2:
            H_stat, p_kw = stats.kruskal(*groups.values())
            kw_results[tname] = {
                "H": round(float(H_stat), 4), "p": float(f"{p_kw:.4e}"),
                "class_means": {c: round(float(np.mean(v)), 4) for c, v in groups.items()},
                "class_n": {c: len(v) for c, v in groups.items()},
            }
            print(f"  3-class Kruskal-Wallis {tname}: H={H_stat:.3f}, p={p_kw:.4e}, means={kw_results[tname]['class_means']}")

    # 6. Alternation test (exact binomial against 0.50) & B5 (f107/f112) sheet anomaly check
    n_trans = alt_runs_diff + alt_runs_same
    p_alt = float(stats.binomtest(alt_runs_diff, n_trans, 0.5, alternative="greater").pvalue) if n_trans > 0 else 1.0
    print(f"  Sequential RED alternation: {alt_runs_diff}/{n_trans} ({100*alt_runs_diff/max(n_trans,1):.1f}%), binom p={p_alt:.4e}")

    b5_recs = [r for r in matched_records if r["bifolium"] == "5"]
    oth_recs = [r for r in matched_records if r["bifolium"] != "5"]
    b5_red = sum(1 for r in b5_recs if r["star_class"] == "RED")
    oth_red = sum(1 for r in oth_recs if r["star_class"] == "RED")
    _, p_b5_red = stats.fisher_exact([[b5_red, len(b5_recs) - b5_red], [oth_red, len(oth_recs) - oth_red]])
    _, p_b5_area = stats.mannwhitneyu([r["area"] for r in b5_recs], [r["area"] for r in oth_recs])
    _, p_b5_tail = stats.mannwhitneyu([r["tail_score"] for r in b5_recs], [r["tail_score"] for r in oth_recs])
    b5_audit = {
        "b5_n": len(b5_recs), "other_n": len(oth_recs),
        "b5_red_rate": round(b5_red / max(len(b5_recs), 1), 4),
        "other_red_rate": round(oth_red / max(len(oth_recs), 1), 4),
        "p_fisher_red": float(f"{p_b5_red:.4e}"),
        "b5_mean_area": round(float(np.mean([r["area"] for r in b5_recs])), 1),
        "other_mean_area": round(float(np.mean([r["area"] for r in oth_recs])), 1),
        "p_mw_area": float(f"{p_b5_area:.4e}"),
        "b5_mean_tail": round(float(np.mean([r["tail_score"] for r in b5_recs])), 3),
        "other_mean_tail": round(float(np.mean([r["tail_score"] for r in oth_recs])), 3),
        "p_mw_tail": float(f"{p_b5_tail:.4e}"),
    }
    print(f"  B5 (f107/f112) vs Other 5 sheets: RED {b5_red}/{len(b5_recs)} ({b5_audit['b5_red_rate']*100:.1f}%) vs {oth_red}/{len(oth_recs)} ({b5_audit['other_red_rate']*100:.1f}%) p={p_b5_red:.3f} | area p={p_b5_area:.3f} | tail p={p_b5_tail:.3f}")

    # 7. R->V boundary jump vs star color change across the boundary
    rv_same_c, rv_diff_c = [], []
    by_fol_m = defaultdict(list)
    for r in matched_records:
        by_fol_m[r["folio"]].append(r)
    for l in [103, 104, 105, 106, 107, 108, 111, 112, 113, 114, 115]:
        fr, fv = f"f{l}r", f"f{l}v"
        if by_fol_m[fr] and by_fol_m[fv]:
            r_last = by_fol_m[fr][-1]
            v_first = by_fol_m[fv][0]
            if v_first["step_l2_prev"] is not None:
                if (r_last["star_class"] == "RED") == (v_first["star_class"] == "RED"):
                    rv_same_c.append(v_first["step_l2_prev"])
                else:
                    rv_diff_c.append(v_first["step_l2_prev"])
    rv_bound_audit = {
        "n_same_color": len(rv_same_c), "n_diff_color": len(rv_diff_c),
        "mean_l2_same_color": round(float(np.mean(rv_same_c)), 4) if rv_same_c else None,
        "mean_l2_diff_color": round(float(np.mean(rv_diff_c)), 4) if rv_diff_c else None,
        "p_mw": float(f"{stats.mannwhitneyu(rv_same_c, rv_diff_c).pvalue:.4e}") if (rv_same_c and rv_diff_c) else None,
    }
    print(f"  R->V boundary step L2: same_color(n={len(rv_same_c)})={rv_bound_audit['mean_l2_same_color']} vs diff_color(n={len(rv_diff_c)})={rv_bound_audit['mean_l2_diff_color']} (p={rv_bound_audit['p_mw']})")

    out = {
        "experiment": "Exp1079",
        "title": "Stars Q20 Marginal Star Image Detection (Red/Yellow/Unfilled, Size, Tail) & Text-Mode Alignment Audit",
        "detection_summary": {
            "n_folios": len(Q20_FOLIO_TO_PDF),
            "n_ivtff_paras_total": len(all_paras),
            "n_stars_detected_total": total_detected,
            "n_matched_paras": total_matched,
            "match_rate": round(total_matched / max(len(all_paras), 1), 4),
            "matched_class_counts": dict(cls_tot),
            "n_tail_flagged": int(sum(r["has_tail"] for r in matched_records)),
        },
        "alternation_test": {
            "n_transitions": n_trans,
            "n_alternating_red_nonred": alt_runs_diff,
            "n_same_red_nonred": alt_runs_same,
            "alternation_rate": round(alt_runs_diff / max(n_trans, 1), 4),
            "p_binom_gt_05": float(f"{p_alt:.4e}"),
        },
        "within_leaf_perm_tests": tests,
        "n_bh_fdr_within_leaf": n_bh_wl,
        "n_bh_fdr_pooled": n_bh_pool,
        "kruskal_3class": kw_results,
        "b5_sheet_audit": b5_audit,
        "rv_boundary_color_audit": rv_bound_audit,
        "per_folio_summaries": folio_summaries,
    }
    out_path = ROOT / "results/exp1079_stars_q20_marginal_star_image_detection_and_text_mode_audit.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")
    return out


if __name__ == "__main__":
    run_exp1079()
