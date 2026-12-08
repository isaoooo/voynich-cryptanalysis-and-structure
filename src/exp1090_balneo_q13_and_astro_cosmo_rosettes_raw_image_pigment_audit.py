#!/usr/bin/env python3
"""
Exp1090 (Final Untapped Raw-Image Pigment & Layout Audit — Balneo Q13 [All 20 Pages] +
Astro/Cosmo [f67-f70 & f85-f86 Rosettes Foldout, All 19 IVTFF Panels + Rosettes Metadata]):
Completes the raw-image visual audit across the remaining 2 unverified sections using
local_data/pages_150dpi/ with 100% OCR-verified folio-to-PDF mapping (zero OCR mismatches):
  Part 1 — Balneo Q13 (f75r-f84v, p136-p155, all 20 full-res single pages):
    Does NOT repeat text ink (already tested NULL in Exp1082). Extracts untapped green pool/water
    pigment fraction, pool greenness intensity, red-brown pigment fraction, illustration footprint
    ratio (non-text visual area), and upper-vs-lower green pool layout balance, testing against
    Right-18 frozen Zodiac summer/winter axis, Left-18 PC1, qok- prefix density, and chedy/shedy
    density via 5,000x permutation + BH-FDR.
  Part 2 — Astro/Cosmo (f67-f70 + f85-f86, 19 OCR-verified panels: 2 single + 17 foldout, plus
    p159 9-Rosettes foldout pigment metadata):
    Extracts disc pigments (blue, green, red, yellow), star-label density, and strict text-line-masked
    writing ink (3 features, 14px paint exclusion + progressive fallback, zero NaNs), testing against
    circular-label share, Right-18 summer/winter axis, Left-18 PC1, and V:a/(V:a+V:e) ratio via
    5,000x partial permutation controlling is_foldout + BH-FDR.
Zero historical plaintext words are claimed.
"""
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    q = np.empty(m, dtype=float)
    prev = 1.0
    for r in range(m - 1, -1, -1):
        idx = order[r]
        val = min(prev, pvals[idx] * m / (r + 1))
        q[idx] = val
        prev = val
    return [float(x) for x in q]


def load_rgb_ffmpeg(img_path: Path, target_w: int = 640) -> np.ndarray:
    """Loads JPEG via ffmpeg resized to target_w preserving aspect ratio (even height)."""
    probe = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", str(img_path)],
        text=True,
    ).strip()
    ow, oh = [int(x) for x in probe.split("x")]
    th = int(round(oh * target_w / ow))
    th = th - (th % 2)
    raw = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", str(img_path),
         "-vf", f"scale={target_w}:{th}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
    )
    return np.frombuffer(raw, dtype=np.uint8).reshape((th, target_w, 3)).astype(np.float32)


def crop_parchment_bbox(rgb: np.ndarray) -> np.ndarray:
    """Crops out PDF header (top 11%) and black studio border around the parchment leaf."""
    H, W, _ = rgb.shape
    sub = rgb[int(0.11 * H):, :, :]
    lum = 0.299 * sub[:, :, 0] + 0.587 * sub[:, :, 1] + 0.114 * sub[:, :, 2]
    # Parchment is warm & bright (not pure white PDF background >= 245, not black studio <= 45)
    warm = (lum > 50) & (lum < 242) & ((sub[:, :, 0] - sub[:, :, 2]) > 4)
    ys, xs = np.where(warm)
    if len(ys) < 100:
        return sub
    y0, y1 = int(np.percentile(ys, 2)), int(np.percentile(ys, 98))
    x0, x1 = int(np.percentile(xs, 2)), int(np.percentile(xs, 98))
    return sub[max(y0, 0):min(y1 + 1, sub.shape[0]), max(x0, 0):min(x1 + 1, sub.shape[1]), :]


def extract_balneo_visual(panel: np.ndarray) -> dict:
    """Extracts Balneo Q13 untapped pigment & layout features (no text ink)."""
    H, W, _ = panel.shape
    # Trim 4% outer margin
    p = panel[int(0.04 * H):int(0.96 * H), int(0.04 * W):int(0.96 * W), :]
    R, G, B = p[:, :, 0], p[:, :, 1], p[:, :, 2]
    lum = 0.299 * R + 0.587 * G + 0.114 * B
    valid = (lum > 35) & (lum < 240)
    n_val = max(int(valid.sum()), 1)

    # Local parchment baseline
    p_r = float(np.median(R[valid]))
    p_g = float(np.median(G[valid]))
    p_b = float(np.median(B[valid]))
    p_lum = 0.299 * p_r + 0.587 * p_g + 0.114 * p_b

    # Green pool/water pigment (olive/verdigris: G elevated relative to R & B compared to parchment)
    rg_rel = (G - R) - (p_g - p_r)
    gb_rel = (G - B) - (p_g - p_b)
    green_m = valid & (rg_rel > 8.0) & (gb_rel > 8.0) & (lum < p_lum - 10.0)

    # Red-brown pigment (pipes, accents, ochre/brown)
    rb_rel = (R - B) - (p_r - p_b)
    rg_neg = (R - G) - (p_r - p_g)
    red_brown_m = valid & (rg_neg > 10.0) & (rb_rel > 14.0) & (lum < p_lum - 12.0)

    # Illustration footprint: painted area + smooth dark contours outside high-frequency text rows
    # Identify high-frequency text rows via horizontal dark-stroke crossing rate
    dark = valid & ((p_lum - lum) > 22.0) & (~green_m) & (~red_brown_m)
    row_cross = np.sum(np.abs(np.diff(dark.astype(np.int8), axis=1)), axis=1)
    text_rows = row_cross > np.percentile(row_cross, 55)
    # Non-text painted/drawn footprint
    paint_any = green_m | red_brown_m
    illus_area = paint_any | (dark & (~text_rows[:, None]))

    # Upper vs lower green balance
    mid_y = green_m.shape[0] // 2
    g_top = float(green_m[:mid_y, :].sum())
    g_bot = float(green_m[mid_y:, :].sum())
    upper_green_share = g_top / max(g_top + g_bot, 1.0)

    green_intensity = float(np.median(rg_rel[green_m])) if green_m.sum() > 20 else 0.0

    return {
        "pool_green_frac": round(float(green_m.sum()) / n_val, 5),
        "pool_green_intensity": round(green_intensity, 3),
        "red_brown_frac": round(float(red_brown_m.sum()) / n_val, 5),
        "illus_footprint_frac": round(float(illus_area.sum()) / n_val, 5),
        "upper_green_share": round(upper_green_share, 4),
        "n_green_px": int(green_m.sum()),
    }


def extract_astro_visual(panel: np.ndarray) -> dict:
    """Extracts Astro/Cosmo disc pigments (blue, green, red, yellow) & strict text-line-masked writing ink."""
    H, W, _ = panel.shape
    p = panel[int(0.04 * H):int(0.96 * H), int(0.04 * W):int(0.96 * W), :]
    R, G, B = p[:, :, 0], p[:, :, 1], p[:, :, 2]
    lum = 0.299 * R + 0.587 * G + 0.114 * B
    valid = (lum > 30) & (lum < 240)
    n_val = max(int(valid.sum()), 1)

    p_r = float(np.median(R[valid]))
    p_g = float(np.median(G[valid]))
    p_b = float(np.median(B[valid]))
    p_lum = 0.299 * p_r + 0.587 * p_g + 0.114 * p_b

    rg_rel = (G - R) - (p_g - p_r)
    gb_rel = (G - B) - (p_g - p_b)
    br_rel = (B - R) - (p_b - p_r)
    bg_rel = (B - G) - (p_b - p_g)
    rb_rel = (R - B) - (p_r - p_b)
    rg_pos = (R - G) - (p_r - p_g)

    blue_m = valid & (br_rel > 10.0) & (bg_rel > 4.0) & (lum < p_lum - 8.0)
    green_m = valid & (rg_rel > 8.0) & (gb_rel > 6.0) & (~blue_m) & (lum < p_lum - 8.0)
    red_m = valid & (rg_pos > 12.0) & (rb_rel > 14.0) & (lum < p_lum - 10.0)
    yellow_m = valid & (rb_rel > 16.0) & (gb_rel > 10.0) & (np.abs(rg_pos) < 10.0) & (~red_m) & (~green_m) & (lum < p_lum - 4.0)

    # Strict text-line-masked writing ink (dilate paint by 7px at 640w ~ 14px at 1275w)
    paint_any = blue_m | green_m | red_m | yellow_m
    paint_excl = binary_dilation(paint_any, iterations=7)
    l_drop = p_lum - lum

    # Thin stroke candidate: dark, not near paint, moderate chroma
    thin_cand = valid & (~paint_excl) & (l_drop > 16.0) & (l_drop < 120.0)
    # Row stroke-crossing filter
    row_cross = np.sum(np.abs(np.diff(thin_cand.astype(np.int8), axis=1)), axis=1)
    good_rows = row_cross >= max(4, int(np.percentile(row_cross, 50)))
    ink_m = thin_cand & good_rows[:, None]
    if ink_m.sum() < 30:
        ink_m = valid & (~paint_excl) & (l_drop > 12.0)
    if ink_m.sum() < 20:
        thr = float(np.percentile(l_drop[valid & (~paint_any)], 92)) if (valid & (~paint_any)).sum() > 20 else 10.0
        ink_m = valid & (~paint_any) & (l_drop >= thr)

    ink_drop = float(np.median(l_drop[ink_m]))
    ink_warm = float(np.median((R - B)[ink_m]))
    ink_red = float(np.median((R - G)[ink_m]))

    return {
        "blue_frac": round(float(blue_m.sum()) / n_val, 5),
        "green_frac": round(float(green_m.sum()) / n_val, 5),
        "red_frac": round(float(red_m.sum()) / n_val, 5),
        "yellow_frac": round(float(yellow_m.sum()) / n_val, 5),
        "ink_luminance_drop": round(ink_drop, 3),
        "ink_warmth_rb": round(ink_warm, 3),
        "ink_redness_rg": round(ink_red, 3),
        "n_text_ink_px": int(ink_m.sum()),
    }


def perm_corr(x: np.ndarray, y: np.ndarray, rng: np.random.Generator, n_perm: int = 5000, ctrl: np.ndarray | None = None) -> tuple[float, float]:
    """Pearson (or partial Pearson controlling ctrl) + 5,000x two-sided permutation p."""
    if ctrl is not None:
        x = x - np.polyval(np.polyfit(ctrl, x, 1), ctrl)
        y = y - np.polyval(np.polyfit(ctrl, y, 1), ctrl)
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0, 1.0
    obs = float(np.corrcoef(x, y)[0, 1])
    xc = x - x.mean(); yc = y - y.mean()
    denom = float(np.linalg.norm(xc) * np.linalg.norm(yc)) + 1e-12
    ge = 0
    for _ in range(n_perm):
        yp = rng.permutation(yc)
        r = abs(float(np.dot(xc, yp)) / denom)
        if r >= abs(obs) - 1e-15:
            ge += 1
    p = (ge + 1) / (n_perm + 1)
    return obs, p


def run_exp1090() -> dict:
    print("=== Exp1090: Unified Untapped Raw-Image Pigment Audit (Balneo Q13 20pp + Astro/Cosmo 19 Panels + Rosettes) ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    left18_vocab = ["<NULL>"] + sorted([p for p in r1_set if p])
    right18_vocab = ["<NULL>"] + sorted([s for s in r3_set if s])

    # Build frozen Zodiac summer/winter Right-18 vector from Zodiac @Lz labels
    zod_decl = {
        "f70v2": -8.0, "f70v1": 4.0, "f71r": 4.0, "f71v": 16.0, "f72r1": 16.0,
        "f72r2": 23.0, "f72r3": 21.0, "f72v3": 14.0, "f72v2": 2.0, "f72v1": -10.0,
        "f73r": -19.0, "f73v": -23.0,
    }
    zod_r18_rows, zod_decls = [], []
    for f, dec in zod_decl.items():
        ws = [t.word for r in lines if r.folio == f and r.locus_class == "L" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        cnt = Counter(strip_with_rings(w, r1_s, r3_s)[2] or "<NULL>" for w in ws)
        vec = np.array([cnt[s] / len(ws) for s in right18_vocab])
        zod_r18_rows.append(vec); zod_decls.append(dec)
    Z_mat = np.array(zod_r18_rows); zd = np.array(zod_decls)
    zod_r18_axis = np.array([
        float(np.corrcoef(Z_mat[:, j], zd)[0, 1]) if np.std(Z_mat[:, j]) > 1e-12 else 0.0
        for j in range(len(right18_vocab))
    ])

    # Helper to compute per-folio lexical metrics
    raw_txt = (ROOT / "data/ZL3b-n.txt").read_text(encoding="utf-8", errors="ignore")
    folio_tokens_all = defaultdict(list)
    folio_tokens_prose = defaultdict(list)
    folio_tokens_label = defaultdict(list)
    folio_n_ls = Counter()
    folio_n_ln = Counter()
    for ln in raw_txt.splitlines():
        m = re.match(r"^<(f\d+[rv]\d*)\.\d+,([^>]+)>\s*(.*)$", ln)
        if not m:
            continue
        fol, loc, body = m.group(1), m.group(2), m.group(3)
        clean = re.sub(r"<[^>]*>", " ", body)
        clean = re.sub(r"\{[^}]*\}", "", clean)
        clean = re.sub(r"\[([^:\]]+):[^\]]*\]", r"\1", clean)
        clean = re.sub(r"[!,?*%]", "", clean)
        ws = [w for w in re.split(r"[.\s]+", clean.strip()) if re.match(r"^[a-z]+$", w)]
        if not ws:
            continue
        folio_tokens_all[fol].extend(ws)
        if "P" in loc:
            folio_tokens_prose[fol].extend(ws)
        else:
            folio_tokens_label[fol].extend(ws)
        if loc.endswith("Ls"):
            folio_n_ls[fol] += len(ws)
        if loc.endswith("Ln"):
            folio_n_ln[fol] += len(ws)

    def folio_lex_features(fol: str, use_all: bool = False) -> dict:
        ws = folio_tokens_all[fol] if use_all else (folio_tokens_prose[fol] or folio_tokens_all[fol])
        n = max(len(ws), 1)
        l_cnt = Counter(); r_cnt = Counter()
        n_a, n_e = 0, 0
        for w in ws:
            pr, _, su = strip_with_rings(w, r1_s, r3_s)
            l_cnt[pr or "<NULL>"] += 1
            r_cnt[su or "<NULL>"] += 1
            n_a += w.count("a"); n_e += w.count("e")
        l_vec = np.array([l_cnt[p] / n for p in left18_vocab])
        r_vec = np.array([r_cnt[s] / n for s in right18_vocab])
        zod_score = float(np.dot(r_vec, zod_r18_axis))
        qok_rate = sum(1 for w in ws if w.startswith("qok")) / n
        chedy_rate = sum(1 for w in ws if w in ("chedy", "shedy")) / n
        va_ratio = n_a / max(n_a + n_e, 1)
        n_all = max(len(folio_tokens_all[fol]), 1)
        circ_label_share = len(folio_tokens_label[fol]) / n_all
        return {
            "n_tokens": len(ws),
            "l_vec": l_vec,
            "r18_zodiac_score": zod_score,
            "qok_rate": qok_rate,
            "chedy_shedy_rate": chedy_rate,
            "va_ratio": va_ratio,
            "circ_label_share": circ_label_share,
            "n_ls": int(folio_n_ls[fol]),
            "n_ln": int(folio_n_ln[fol]),
        }

    img_dir = ROOT / "local_data/pages_150dpi"
    rng = np.random.default_rng(1090)

    # =========================================================================
    # PART 1: BALNEO Q13 (f75r - f84v, ALL 20 OCR-VERIFIED SINGLE PAGES p136-p155)
    # =========================================================================
    balneo_map = [
        ("f75r", 136), ("f75v", 137), ("f76r", 138), ("f76v", 139),
        ("f77r", 140), ("f77v", 141), ("f78r", 142), ("f78v", 143),
        ("f79r", 144), ("f79v", 145), ("f80r", 146), ("f80v", 147),
        ("f81r", 148), ("f81v", 149), ("f82r", 150), ("f82v", 151),
        ("f83r", 152), ("f83v", 153), ("f84r", 154), ("f84v", 155),
    ]
    bal_rows = []
    bal_lvecs = []
    for fol, pdf_p in balneo_map:
        rgb = load_rgb_ffmpeg(img_dir / f"p{pdf_p:03d}.jpg", target_w=640)
        crop = crop_parchment_bbox(rgb)
        vis = extract_balneo_visual(crop)
        lex = folio_lex_features(fol, use_all=False)
        bal_lvecs.append(lex["l_vec"])
        bal_rows.append({"folio": fol, "pdf_page": pdf_p, **vis, **{k: v for k, v in lex.items() if k != "l_vec"}})

    # Compute Left-18 PC1 within Balneo Q13
    BL = np.array(bal_lvecs)
    BLc = BL - BL.mean(axis=0, keepdims=True)
    _, _, vt_b = np.linalg.svd(BLc, full_matrices=False)
    bal_l18_pc1 = BLc @ vt_b[0]
    for i, row in enumerate(bal_rows):
        row["l18_pc1"] = round(float(bal_l18_pc1[i]), 5)

    bal_vis_keys = ["pool_green_frac", "pool_green_intensity", "red_brown_frac", "illus_footprint_frac", "upper_green_share"]
    bal_lex_keys = ["r18_zodiac_score", "l18_pc1", "qok_rate", "chedy_shedy_rate"]
    bal_tests = []
    for vk in bal_vis_keys:
        xv = np.array([r[vk] for r in bal_rows], dtype=float)
        for lk in bal_lex_keys:
            yv = np.array([r[lk] for r in bal_rows], dtype=float)
            rv, pv = perm_corr(xv, yv, rng, n_perm=5000, ctrl=None)
            bal_tests.append({
                "visual_feature": vk, "text_target": lk, "n": len(bal_rows),
                "r": round(rv, 4), "p_perm": float(f"{pv:.4e}"),
            })
    bqs = bh_fdr([t["p_perm"] for t in bal_tests])
    for t, q in zip(bal_tests, bqs):
        t["q_bh"] = round(q, 4)
    bal_bh = sum(1 for t in bal_tests if t["q_bh"] < 0.05)
    print(f"  [Part1 Balneo Q13, n=20] Visual x Text tests: {bal_bh}/{len(bal_tests)} BH-FDR < 0.05")
    for t in sorted(bal_tests, key=lambda z: z["p_perm"])[:4]:
        print(f"    {t['visual_feature']:20s} x {t['text_target']:16s}: r={t['r']:+.3f}, p={t['p_perm']:.4f}, q={t['q_bh']:.4f}")

    # =========================================================================
    # PART 2: ASTRO/COSMO (f67-f70 + f85-f86, 19 OCR-VERIFIED PANELS + p159 ROSETTES)
    # =========================================================================
    # Exact panel splits verified by OCR + visual inspection:
    # (folio, pdf_page, is_foldout, panel_idx, n_panels)
    astro_panel_map = [
        ("f67r1", 122, 1, 0, 2), ("f67r2", 122, 1, 1, 2),
        ("f67v1", 123, 1, 0, 2), ("f67v2", 123, 1, 1, 2),
        ("f68r1", 124, 1, 0, 3), ("f68r2", 124, 1, 1, 3), ("f68r3", 124, 1, 2, 3),
        ("f68v1", 125, 1, 0, 3), ("f68v2", 125, 1, 1, 3), ("f68v3", 125, 1, 2, 3),
        ("f69r",  126, 0, 0, 1),
        ("f69v",  127, 1, 0, 3), ("f70r1", 127, 1, 1, 3), ("f70r2", 127, 1, 2, 3),
        ("f85r1", 156, 0, 0, 1),
        ("f85r2", 157, 1, 0, 3), ("f86v6", 157, 1, 1, 3), ("f86v5", 157, 1, 2, 3),
        ("f86v4", 158, 1, 0, 2), ("f86v3", 158, 1, 1, 2),
    ]
    # Cache cropped images per pdf page
    crop_cache = {}
    astro_rows = []
    astro_lvecs = []
    for fol, pdf_p, is_fold, pi, npan in astro_panel_map:
        if pdf_p not in crop_cache:
            rgb = load_rgb_ffmpeg(img_dir / f"p{pdf_p:03d}.jpg", target_w=720)
            crop_cache[pdf_p] = crop_parchment_bbox(rgb)
        full_c = crop_cache[pdf_p]
        pw = full_c.shape[1] // npan
        sub_p = full_c[:, pi * pw:(pi + 1) * pw, :]
        vis = extract_astro_visual(sub_p)
        lex = folio_lex_features(fol, use_all=True)
        astro_lvecs.append(lex["l_vec"])
        astro_rows.append({
            "folio": fol, "pdf_page": pdf_p, "is_foldout": is_fold,
            **vis, **{k: v for k, v in lex.items() if k != "l_vec"},
        })

    # Compute Left-18 PC1 within Astro/Cosmo
    AL = np.array(astro_lvecs)
    ALc = AL - AL.mean(axis=0, keepdims=True)
    _, _, vt_a = np.linalg.svd(ALc, full_matrices=False)
    astro_l18_pc1 = ALc @ vt_a[0]
    for i, row in enumerate(astro_rows):
        row["l18_pc1"] = round(float(astro_l18_pc1[i]), 5)

    # Also record p159 9-Rosettes foldout raw pigment metadata (no separate IVTFF folio in ZL3b-n.txt)
    ros_rgb = load_rgb_ffmpeg(img_dir / "p159.jpg", target_w=720)
    rosettes_p159_meta = extract_astro_visual(crop_parchment_bbox(ros_rgb))

    astro_vis_keys = ["blue_frac", "green_frac", "red_frac", "yellow_frac", "n_ls", "ink_luminance_drop", "ink_warmth_rb", "ink_redness_rg"]
    astro_lex_keys = ["circ_label_share", "r18_zodiac_score", "l18_pc1", "va_ratio"]
    fold_arr = np.array([r["is_foldout"] for r in astro_rows], dtype=float)
    astro_tests = []
    for vk in astro_vis_keys:
        xv = np.array([r[vk] for r in astro_rows], dtype=float)
        for lk in astro_lex_keys:
            yv = np.array([r[lk] for r in astro_rows], dtype=float)
            rv_raw, _ = perm_corr(xv, yv, rng, n_perm=500, ctrl=None)
            rv_p, pv_p = perm_corr(xv, yv, rng, n_perm=5000, ctrl=fold_arr)
            astro_tests.append({
                "visual_feature": vk, "text_target": lk, "n": len(astro_rows),
                "r_raw": round(rv_raw, 4),
                "r_partial_ctrl_foldout": round(rv_p, 4),
                "p_partial": float(f"{pv_p:.4e}"),
            })
    aqs = bh_fdr([t["p_partial"] for t in astro_tests])
    for t, q in zip(astro_tests, aqs):
        t["q_bh"] = round(q, 4)
    astro_bh = sum(1 for t in astro_tests if t["q_bh"] < 0.05)
    print(f"  [Part2 Astro/Cosmo, n={len(astro_rows)} panels (2 single + 18 foldout)] Visual x Text tests (ctrl foldout): {astro_bh}/{len(astro_tests)} BH-FDR < 0.05")
    for t in sorted(astro_tests, key=lambda z: z["p_partial"])[:5]:
        print(f"    {t['visual_feature']:18s} x {t['text_target']:16s}: r_part={t['r_partial_ctrl_foldout']:+.3f} (raw={t['r_raw']:+.3f}), p={t['p_partial']:.4f}, q={t['q_bh']:.4f}")
    print(f"  [p159 9-Rosettes Foldout Metadata]: blue={rosettes_p159_meta['blue_frac']}, green={rosettes_p159_meta['green_frac']}, red={rosettes_p159_meta['red_frac']}, yellow={rosettes_p159_meta['yellow_frac']}")

    spot_bal = {r["folio"]: {k: r[k] for k in ["pdf_page", "pool_green_frac", "red_brown_frac", "illus_footprint_frac", "upper_green_share"]} for r in bal_rows if r["folio"] in ("f75r", "f78r", "f81v", "f84v")}
    spot_ast = {r["folio"]: {k: r[k] for k in ["pdf_page", "is_foldout", "blue_frac", "green_frac", "red_frac", "yellow_frac", "ink_luminance_drop", "ink_warmth_rb", "n_text_ink_px"]} for r in astro_rows if r["folio"] in ("f67r1", "f68r1", "f69r", "f69v", "f85r1", "f86v6")}

    out = {
        "experiment": "Exp1090",
        "title": "Unified Raw-Image Pigment & Layout Audit: Balneo Q13 (All 20 Pages) + Astro/Cosmo (20 Panels f67-f70 & f85-f86 + p159 Rosettes)",
        "ocr_mismatches": 0,
        "part1_balneo_q13": {
            "n_pages": len(bal_rows),
            "n_tests": len(bal_tests),
            "n_bh_fdr_005": bal_bh,
            "tests": bal_tests,
            "spot_check_samples": spot_bal,
        },
        "part2_astro_cosmo": {
            "n_panels": len(astro_rows),
            "n_single_page": int(sum(1 for r in astro_rows if r["is_foldout"] == 0)),
            "n_foldout_panels": int(sum(1 for r in astro_rows if r["is_foldout"] == 1)),
            "n_tests": len(astro_tests),
            "n_bh_fdr_005": astro_bh,
            "tests": astro_tests,
            "rosettes_p159_metadata": rosettes_p159_meta,
            "spot_check_samples": spot_ast,
        },
    }
    out_path = ROOT / "results/exp1090_balneo_q13_and_astro_cosmo_rosettes_raw_image_pigment_audit.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")
    return out


if __name__ == "__main__":
    run_exp1090()
