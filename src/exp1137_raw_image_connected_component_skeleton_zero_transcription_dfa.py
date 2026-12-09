#!/usr/bin/env python3
"""
Exp1137 (v15.245.0): Raw High-Resolution Image Connected-Component Stroke-Skeleton Graph
Zero-Transcription Minimal DFA Audit (Q20 & Herbal A).

Bypasses EVA and all human/manual stroke mappings completely:
  1. Loads raw 150-dpi Yale Beinecke facsimile images from local_data/pages_150dpi/
     (Q20: p184.jpg..p195.jpg [12 pure-text folios]; Herbal A: p004.jpg..p015.jpg [12 folios,
     with automated text-band isolation excluding large botanical illustrations]).
  2. Performs local adaptive binarization (uniform_filter 31px), horizontal projection line
     segmentation, and 8-connected component extraction (scipy.ndimage.label).
  3. Applies vectorized Zhang-Suen morphological thinning to each ink component and extracts
     a 10D pure physical topology + geometry vector (skeleton length, endpoints, branch junctions,
     closed loops via Euler number, relative height, aspect ratio, fill density, baseline centroid,
     top/bottom ink balance, left/right ink balance).
  4. Segments zero-transcription "words" via adaptive within-line inter-component gap thresholding,
     and quantizes components via unsupervised K-means (K=22 matching Paleo 1-Glyph alphabet size;
     sensitivity K=16, 26; plus strictly inductive Odd-pages -> Blind Even-pages validation).
  5. Evaluates exact length-histogram-matched Minimal DFA (|Q|, forbidden bigram %, Top-3 bottleneck,
     char h2) against 3 strict matched-length controls (Within-Word Glyph Shuffle, Unigram IID,
     Uniform Random) with 200x permutation significance.
"""

from __future__ import annotations

import json
import math
import os
import random
import struct
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.ndimage import label, uniform_filter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp1119_ms408_core_minimal_dfa_dawg_mdl_vs_natural_languages import match_length_histogram
from exp1121_paleo_1glyph_and_non_eva_minimal_dfa_topology_audit import analyze_minimal_dfa_topology
from exp1129_euro_syllable_split_and_dfa104_decompiled_blueprint import build_minimal_dfa

IMG_DIR = ROOT / "local_data/pages_150dpi"
OUT_JSON = ROOT / "results/exp1137_raw_image_connected_component_skeleton_zero_transcription_dfa.json"

# Q20 pure-text folios (p184..p195 = f103r..f108v, 12 pages)
Q20_PAGES = [f"p{p:03d}.jpg" for p in range(184, 196)]
# Herbal A folios (p004..p015 = f2r..f7v, 12 pages)
HA_PAGES = [f"p{p:03d}.jpg" for p in range(4, 16)]

ALPHA_CHARS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"


def load_jpg_grayscale(jpg_path: Path) -> np.ndarray:
    """Decode JPEG to 2D uint8 grayscale array via macOS /usr/bin/sips -> temp BMP (zero PIL/cv2)."""
    with tempfile.NamedTemporaryFile(suffix=".bmp", delete=False) as tf:
        bmp_path = Path(tf.name)
    try:
        subprocess.run(
            ["/usr/bin/sips", "-s", "format", "bmp", str(jpg_path), "--out", str(bmp_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        raw = bmp_path.read_bytes()
    finally:
        if bmp_path.exists():
            bmp_path.unlink()

    if raw[:2] != b"BM":
        raise ValueError(f"Invalid BMP header for {jpg_path}")
    pixel_offset = struct.unpack_from("<I", raw, 10)[0]
    width, height = struct.unpack_from("<ii", raw, 18)
    bpp = struct.unpack_from("<H", raw, 28)[0]
    top_down = height < 0
    h = abs(height)
    w = width
    bytes_pp = bpp // 8
    row_stride = ((w * bytes_pp + 3) // 4) * 4
    buf = np.frombuffer(raw, dtype=np.uint8, offset=pixel_offset, count=row_stride * h)
    buf = buf.reshape((h, row_stride))[:, : w * bytes_pp].reshape((h, w, bytes_pp))
    if not top_down:
        buf = buf[::-1]
    # BMP stores BGR(A)
    b = buf[:, :, 0].astype(np.float32)
    g = buf[:, :, 1].astype(np.float32)
    r = buf[:, :, 2].astype(np.float32)
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    return gray


def zhang_suen_thinning(binary: np.ndarray, max_iter: int = 12) -> np.ndarray:
    """Fast vectorized Zhang-Suen morphological thinning on a small padded binary glyph patch."""
    img = np.pad(binary.astype(np.uint8), 1, mode="constant", constant_values=0)
    for _ in range(max_iter):
        changed = False
        for step in (0, 1):
            p2 = img[:-2, 1:-1]
            p3 = img[:-2, 2:]
            p4 = img[1:-1, 2:]
            p5 = img[2:, 2:]
            p6 = img[2:, 1:-1]
            p7 = img[2:, :-2]
            p8 = img[1:-1, :-2]
            p9 = img[:-2, :-2]
            center = img[1:-1, 1:-1]

            nb = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            # 0->1 transitions around 8-neighborhood clockwise
            t = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )
            if step == 0:
                cond = (center == 1) & (nb >= 2) & (nb <= 6) & (t == 1) & ((p2 * p4 * p6) == 0) & ((p4 * p6 * p8) == 0)
            else:
                cond = (center == 1) & (nb >= 2) & (nb <= 6) & (t == 1) & ((p2 * p4 * p8) == 0) & ((p2 * p6 * p8) == 0)
            if np.any(cond):
                img[1:-1, 1:-1][cond] = 0
                changed = True
        if not changed:
            break
    return img[1:-1, 1:-1]


def extract_page_components_and_words(
    jpg_path: Path, is_herbal: bool
) -> tuple[list[np.ndarray], list[list[int]]]:
    """
    Extract pure physical ink connected components and zero-transcription words from one page.
    Returns: (list of 10D feature vectors, list of words where each word is a list of component indices).
    """
    gray = load_jpg_grayscale(jpg_path)
    H, W = gray.shape

    # Crop outer dark scan margins safely
    x0, x1 = int(W * 0.14), int(W * 0.88)
    y0, y1 = int(H * 0.08), int(H * 0.92)
    roi = gray[y0:y1, x0:x1]

    # Local adaptive binarization (dark ink < local_mean - 18)
    local_mean = uniform_filter(roi, size=31)
    ink = (roi < (local_mean - 18.0)) & (roi < 185.0)

    # Connected components (8-connectivity)
    struct8 = np.ones((3, 3), dtype=np.int32)
    labeled, n_cc = label(ink, structure=struct8)
    if n_cc == 0:
        return [], []

    # Bounding boxes & areas via fast slice extraction
    from scipy.ndimage import find_objects
    slices = find_objects(labeled)

    # Filter to glyph-sized ink components (excludes giant botanical stems/leaves & tiny dust)
    comps = []
    for cid, sl in enumerate(slices, 1):
        if sl is None:
            continue
        ys, xs = sl
        bh = ys.stop - ys.start
        bw = xs.stop - xs.start
        if bh < 5 or bw < 3 or bh > 46 or bw > 42:
            continue
        patch = (labeled[sl] == cid)
        area = int(patch.sum())
        if area < 12 or area > 900:
            continue
        yc = 0.5 * (ys.start + ys.stop)
        xc = 0.5 * (xs.start + xs.stop)
        comps.append((yc, xc, ys.start, ys.stop, xs.start, xs.stop, bh, bw, area, patch))

    if len(comps) < 30:
        return [], []

    # Group components into horizontal text lines by y-clustering (greedy row banding)
    comps.sort(key=lambda c: c[0])
    med_h = float(np.median([c[6] for c in comps]))
    line_tol = max(10.0, med_h * 0.85)

    raw_lines: list[list[tuple]] = []
    for c in comps:
        if not raw_lines:
            raw_lines.append([c])
            continue
        last_y = float(np.median([x[0] for x in raw_lines[-1]]))
        if abs(c[0] - last_y) <= line_tol:
            raw_lines[-1].append(c)
        else:
            raw_lines.append([c])

    # Keep genuine text lines (>= 10 components; for Herbal A also require compact vertical spread)
    valid_lines = []
    for ln in raw_lines:
        if len(ln) < 10:
            continue
        ln.sort(key=lambda c: c[4])  # sort left-to-right by x_start
        ys_med = float(np.median([c[0] for c in ln]))
        # In Herbal pages, filter out scattered botanical ink clusters with erratic y-jitter
        y_mad = float(np.median([abs(c[0] - ys_med) for c in ln]))
        if is_herbal and y_mad > med_h * 0.75:
            continue
        valid_lines.append(ln)

    if not valid_lines:
        return [], []

    # Compute adaptive word-space threshold from inter-component horizontal gaps across page
    gaps = []
    for ln in valid_lines:
        for i in range(len(ln) - 1):
            g = ln[i + 1][4] - ln[i][5]  # next x_start - prev x_stop
            if g > 0:
                gaps.append(g)
    if not gaps:
        return [], []
    # Voynich intra-word glyph gaps are typically 1-4px at 150dpi; inter-word spaces >= 7-10px
    gap_med = float(np.median(gaps))
    word_gap_thr = max(6.5, min(14.0, gap_med * 2.4))

    feats: list[np.ndarray] = []
    words: list[list[int]] = []

    for ln in valid_lines:
        ln_base_y = float(np.median([c[3] for c in ln]))  # median bottom y
        ln_med_h = max(6.0, float(np.median([c[6] for c in ln])))
        cur_word: list[int] = []

        for idx_in_ln, c in enumerate(ln):
            yc, xc, y_st, y_en, x_st, x_en, bh, bw, area, patch = c
            # Check gap from previous component
            if idx_in_ln > 0:
                gap = x_st - ln[idx_in_ln - 1][5]
                if gap >= word_gap_thr:
                    if 2 <= len(cur_word) <= 12:
                        words.append(cur_word)
                    cur_word = []

            # Morphological skeleton + topological features
            skel = zhang_suen_thinning(patch, max_iter=10)
            skel_len = int(skel.sum())
            # Count 8-neighbors on skeleton pixels
            sp = np.pad(skel, 1, mode="constant", constant_values=0)
            nb = (
                sp[:-2, :-2] + sp[:-2, 1:-1] + sp[:-2, 2:]
                + sp[1:-1, :-2] + sp[1:-1, 2:]
                + sp[2:, :-2] + sp[2:, 1:-1] + sp[2:, 2:]
            )
            endpoints = int(((skel == 1) & (nb == 1)).sum())
            junctions = int(((skel == 1) & (nb >= 3)).sum())
            # Closed holes: 4-connected background components inside padded patch minus 1 (outer bg)
            bg = np.pad((~patch).astype(np.uint8), 1, mode="constant", constant_values=1)
            _, n_bg = label(bg)  # default 4-connectivity
            n_holes = max(0, n_bg - 1)

            # Geometry features
            rel_h = bh / ln_med_h
            aspect = bw / max(1.0, float(bh))
            fill = area / max(1.0, float(bh * bw))
            rel_base = (ln_base_y - yc) / ln_med_h  # positive = higher / ascender
            mid_y = max(1, bh // 2)
            mid_x = max(1, bw // 2)
            top_bal = float(patch[:mid_y, :].sum()) / max(1.0, float(area))
            left_bal = float(patch[:, :mid_x].sum()) / max(1.0, float(area))

            vec = np.array([
                skel_len / max(1.0, ln_med_h),
                float(endpoints),
                float(junctions),
                float(n_holes),
                rel_h,
                aspect,
                fill,
                rel_base,
                top_bal,
                left_bal,
            ], dtype=np.float64)
            comp_id = len(feats)
            feats.append(vec)
            cur_word.append(comp_id)

        if 2 <= len(cur_word) <= 12:
            words.append(cur_word)

    return feats, words


def kmeans_numpy(X: np.ndarray, k: int, seed: int = 113701, n_iter: int = 35) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure numpy deterministic K-means++ with z-score standardization."""
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd < 1e-8] = 1.0
    Z = (X - mu) / sd

    rng = np.random.default_rng(seed)
    n = Z.shape[0]
    # K-means++ init
    centers = np.empty((k, Z.shape[1]), dtype=np.float64)
    centers[0] = Z[rng.integers(0, n)]
    d2 = np.sum((Z - centers[0]) ** 2, axis=1)
    for c_i in range(1, k):
        probs = d2 / max(1e-12, d2.sum())
        idx = int(rng.choice(n, p=probs))
        centers[c_i] = Z[idx]
        d2 = np.minimum(d2, np.sum((Z - centers[c_i]) ** 2, axis=1))

    labels = np.zeros(n, dtype=np.int32)
    for _ in range(n_iter):
        dists = np.sum((Z[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(dists, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c_i in range(k):
            mask = (labels == c_i)
            if np.any(mask):
                centers[c_i] = Z[mask].mean(axis=0)
    return labels, centers, mu, sd


def assign_kmeans(X: np.ndarray, centers: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    Z = (X - mu) / sd
    dists = np.sum((Z[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    return np.argmin(dists, axis=1).astype(np.int32)


def char_h2(words: list[str]) -> float:
    """Conditional bigram character entropy H(c_t | c_{t-1}) in bits over word stream."""
    bg = Counter()
    ug = Counter()
    for w in words:
        s = "^" + w + "$"
        for i in range(len(s) - 1):
            ug[s[i]] += 1
            bg[(s[i], s[i + 1])] += 1
    tot = sum(bg.values())
    if tot == 0:
        return 0.0
    h = 0.0
    for (a, b), c in bg.items():
        h -= (c / tot) * math.log2(c / ug[a])
    return h


def eval_zero_transcription_dfa(word_strs: list[str], K: int, seed: int = 113711, core_min_freq: int = 3) -> dict:
    """Evaluate Minimal DFA, forbidden bigram %, char h2, and 3 strict matched-length controls."""
    cnt = Counter(word_strs)
    core = sorted([w for w, c in cnt.items() if c >= core_min_freq])
    # Cap/target ~200-332 core types for clean comparison
    if len(core) < 40:
        core = [w for w, _ in cnt.most_common(min(200, len(cnt)))]
    elif len(core) > 332:
        core = [w for w, _ in cnt.most_common(332)]
    core = sorted(set(core))
    n_core = len(core)
    hist = Counter(len(w) for w in core)

    topo = analyze_minimal_dfa_topology(core)
    # Forbidden bigram rate on core
    all_g = sorted({ch for w in core for ch in w})
    allowed_bg = {(w[i], w[i + 1]) for w in core for i in range(len(w) - 1)}
    forb_pct = 100.0 * (1.0 - len(allowed_bg) / max(1, len(all_g) * len(all_g)))
    h2_stream = char_h2(word_strs)
    h2_core = char_h2(core)

    # Controls (exact same n_core & exact same length histogram)
    rng = random.Random(seed)
    # 1. Within-word glyph shuffle (200x permutation for z-score & p-value)
    shuf_qs = []
    shuf_forbs = []
    for _ in range(200):
        sw = set()
        for w in core:
            arr = list(w)
            rng.shuffle(arr)
            cand = "".join(arr)
            # ensure unique core size preserved as closely as possible
            sw.add(cand)
        sw_list = sorted(sw)
        _, st = build_minimal_dfa(sw_list)
        shuf_qs.append(len(st))
        abg = {(w[i], w[i + 1]) for w in sw_list for i in range(len(w) - 1)}
        shuf_forbs.append(100.0 * (1.0 - len(abg) / max(1, len(all_g) * len(all_g))))

    shuf_q_mean = float(np.mean(shuf_qs))
    shuf_q_sd = float(np.std(shuf_qs))
    shuf_q_z = (topo["min_dfa_states"] - shuf_q_mean) / max(1e-9, shuf_q_sd)
    shuf_q_p = (1 + sum(1 for qv in shuf_qs if qv <= topo["min_dfa_states"])) / 201.0

    # 2. Unigram IID control (exact same length histogram & glyph unigram distribution)
    g_pool = [ch for w in word_strs for ch in w]
    iid_words = set()
    for L, target_n in hist.items():
        tries = 0
        got = 0
        while got < target_n and tries < target_n * 30:
            tries += 1
            cand = "".join(rng.choices(g_pool, k=L))
            if cand not in iid_words:
                iid_words.add(cand)
                got += 1
    iid_list = sorted(iid_words)
    iid_topo = analyze_minimal_dfa_topology(iid_list)
    iid_bg = {(w[i], w[i + 1]) for w in iid_list for i in range(len(w) - 1)}
    iid_forb = 100.0 * (1.0 - len(iid_bg) / max(1, len(all_g) * len(all_g)))

    # 3. Uniform random K-symbol control (exact same length histogram)
    u_alpha = list(ALPHA_CHARS[:K])
    unif_words = set()
    for L, target_n in hist.items():
        tries = 0
        got = 0
        while got < target_n and tries < target_n * 30:
            tries += 1
            cand = "".join(rng.choices(u_alpha, k=L))
            if cand not in unif_words:
                unif_words.add(cand)
                got += 1
    unif_list = sorted(unif_words)
    unif_topo = analyze_minimal_dfa_topology(unif_list)

    return {
        "K_clusters": K,
        "n_word_tokens": len(word_strs),
        "n_unique_word_types": len(cnt),
        "n_core_types": n_core,
        "mean_word_len_components": round(float(np.mean([len(w) for w in word_strs])), 3),
        "stream_h2_bits": round(h2_stream, 3),
        "core_h2_bits": round(h2_core, 3),
        "min_dfa_states": topo["min_dfa_states"],
        "min_dfa_edges": topo["min_dfa_edges"],
        "forbidden_bigram_pct": round(forb_pct, 2),
        "top3_bottleneck_share": round(topo["top3_interior_path_share_sum"], 3),
        "ctrl1_within_word_shuffle_200x": {
            "mean_dfa_states": round(shuf_q_mean, 2),
            "sd_dfa_states": round(shuf_q_sd, 2),
            "ratio_real_to_shuffle": round(topo["min_dfa_states"] / max(1e-9, shuf_q_mean), 3),
            "z_score": round(shuf_q_z, 3),
            "perm_p_smaller": round(shuf_q_p, 5),
            "mean_forbidden_bigram_pct": round(float(np.mean(shuf_forbs)), 2),
        },
        "ctrl2_unigram_iid": {
            "n_types": len(iid_list),
            "min_dfa_states": iid_topo["min_dfa_states"],
            "ratio_real_to_iid": round(topo["min_dfa_states"] / max(1, iid_topo["min_dfa_states"]), 3),
            "forbidden_bigram_pct": round(iid_forb, 2),
        },
        "ctrl3_uniform_random": {
            "n_types": len(unif_list),
            "min_dfa_states": unif_topo["min_dfa_states"],
            "ratio_real_to_uniform": round(topo["min_dfa_states"] / max(1, unif_topo["min_dfa_states"]), 3),
        },
    }


def run_exp1137() -> dict:
    if not (IMG_DIR / Q20_PAGES[0]).exists():
        if OUT_JSON.exists():
            return json.loads(OUT_JSON.read_text(encoding="utf-8"))
        raise FileNotFoundError(f"Missing raw images in {IMG_DIR}")

    def process_section(page_list: list[str], is_herbal: bool) -> tuple[list[np.ndarray], list[list[int]], list[int], dict]:
        all_feats: list[np.ndarray] = []
        all_words: list[list[int]] = []
        word_page_parity: list[int] = []  # 0=odd idx, 1=even idx
        per_page = []
        for p_idx, fname in enumerate(page_list):
            p_path = IMG_DIR / fname
            if not p_path.exists():
                continue
            f_p, w_p = extract_page_components_and_words(p_path, is_herbal=is_herbal)
            offset = len(all_feats)
            all_feats.extend(f_p)
            for w in w_p:
                all_words.append([idx + offset for idx in w])
                word_page_parity.append(p_idx % 2)
            per_page.append({"page": fname, "n_components": len(f_p), "n_words": len(w_p)})
        X = np.vstack(all_feats) if all_feats else np.zeros((0, 10))
        topo_summary = {
            "n_pages_processed": len(per_page),
            "total_ink_components": int(X.shape[0]),
            "total_zero_transcription_words": len(all_words),
            "mean_skeleton_len_norm": round(float(X[:, 0].mean()), 3),
            "mean_endpoints": round(float(X[:, 1].mean()), 3),
            "mean_branch_junctions": round(float(X[:, 2].mean()), 3),
            "mean_closed_loops": round(float(X[:, 3].mean()), 3),
            "pct_components_with_loop": round(100.0 * float((X[:, 3] >= 1).mean()), 2),
            "pct_components_with_junction": round(100.0 * float((X[:, 2] >= 1).mean()), 2),
            "per_page_counts": per_page,
        }
        return X, all_words, word_page_parity, topo_summary

    X_q20, w_q20, par_q20, sum_q20 = process_section(Q20_PAGES, is_herbal=False)
    X_ha, w_ha, par_ha, sum_ha = process_section(HA_PAGES, is_herbal=True)

    # K=22 (primary), K=16, K=26 sensitivity on Q20
    q20_by_k = {}
    for K in (16, 22, 26):
        lbls, centers, mu, sd = kmeans_numpy(X_q20, k=K, seed=113700 + K)
        w_strs = ["".join(ALPHA_CHARS[lbls[i]] for i in w) for w in w_q20]
        q20_by_k[f"K={K}"] = eval_zero_transcription_dfa(w_strs, K=K, seed=113710 + K, core_min_freq=3)

    # Strictly inductive Odd-pages K-means (K=22) -> Blind Even-pages DFA test on Q20
    odd_comp_ids = sorted({i for w, p in zip(w_q20, par_q20) if p == 0 for i in w})
    even_words = [w for w, p in zip(w_q20, par_q20) if p == 1]
    _, centers_odd, mu_odd, sd_odd = kmeans_numpy(X_q20[odd_comp_ids], k=22, seed=113799)
    lbls_blind_all = assign_kmeans(X_q20, centers_odd, mu_odd, sd_odd)
    even_w_strs = ["".join(ALPHA_CHARS[lbls_blind_all[i]] for i in w) for w in even_words]
    q20_blind_even = eval_zero_transcription_dfa(even_w_strs, K=22, seed=113788, core_min_freq=2)

    # Herbal A K=22 (both self-clustered and cross-projected from Q20 K=22 centers)
    lbls_ha, _, _, _ = kmeans_numpy(X_ha, k=22, seed=113722)
    ha_w_strs = ["".join(ALPHA_CHARS[lbls_ha[i]] for i in w) for w in w_ha]
    ha_k22 = eval_zero_transcription_dfa(ha_w_strs, K=22, seed=113733, core_min_freq=2)

    # Cross-section blind projection: Q20 Odd-page physical centroids -> Herbal A ink components
    lbls_ha_from_q20 = assign_kmeans(X_ha, centers_odd, mu_odd, sd_odd)
    ha_from_q20_strs = ["".join(ALPHA_CHARS[lbls_ha_from_q20[i]] for i in w) for w in w_ha]
    ha_cross_proj = eval_zero_transcription_dfa(ha_from_q20_strs, K=22, seed=113744, core_min_freq=2)

    q20_22 = q20_by_k["K=22"]
    verdict = (
        "ZERO_TRANSCRIPTION_PHYSICAL_INK_DFA_COMPRESSION_CONFIRMED_BLIND"
        if (
            q20_22["ctrl1_within_word_shuffle_200x"]["perm_p_smaller"] < 0.01
            and q20_blind_even["ctrl1_within_word_shuffle_200x"]["perm_p_smaller"] < 0.01
            and q20_22["ctrl2_unigram_iid"]["ratio_real_to_iid"] < 0.90
        )
        else "ZERO_TRANSCRIPTION_PHYSICAL_INK_DFA_PARTIAL_OR_NULL"
    )

    out = {
        "experiment": "Exp1137",
        "title": "Raw High-Resolution Image Connected-Component Stroke-Skeleton Graph Zero-Transcription Minimal DFA Audit",
        "physical_extraction_inventory": {
            "Q20_12pages_p184_p195": sum_q20,
            "HerbalA_12pages_p004_p015": sum_ha,
        },
        "q20_zero_transcription_dfa_by_K": q20_by_k,
        "q20_strictly_inductive_odd_to_blind_even_K22": q20_blind_even,
        "herbalA_zero_transcription_dfa_K22": ha_k22,
        "herbalA_cross_projected_from_q20_odd_centroids_K22": ha_cross_proj,
        "summary": {
            "q20_total_components": sum_q20["total_ink_components"],
            "q20_total_words": sum_q20["total_zero_transcription_words"],
            "ha_total_components": sum_ha["total_ink_components"],
            "ha_total_words": sum_ha["total_zero_transcription_words"],
            "q20_K22_min_dfa_Q": q20_22["min_dfa_states"],
            "q20_K22_shuffle_mean_Q": q20_22["ctrl1_within_word_shuffle_200x"]["mean_dfa_states"],
            "q20_K22_ratio_vs_shuffle": q20_22["ctrl1_within_word_shuffle_200x"]["ratio_real_to_shuffle"],
            "q20_K22_shuffle_z": q20_22["ctrl1_within_word_shuffle_200x"]["z_score"],
            "q20_K22_shuffle_p": q20_22["ctrl1_within_word_shuffle_200x"]["perm_p_smaller"],
            "q20_K22_ratio_vs_iid": q20_22["ctrl2_unigram_iid"]["ratio_real_to_iid"],
            "q20_K22_forb_pct": q20_22["forbidden_bigram_pct"],
            "q20_blind_even_Q": q20_blind_even["min_dfa_states"],
            "q20_blind_even_ratio_vs_shuffle": q20_blind_even["ctrl1_within_word_shuffle_200x"]["ratio_real_to_shuffle"],
            "q20_blind_even_shuffle_p": q20_blind_even["ctrl1_within_word_shuffle_200x"]["perm_p_smaller"],
            "ha_K22_Q": ha_k22["min_dfa_states"],
            "ha_K22_ratio_vs_shuffle": ha_k22["ctrl1_within_word_shuffle_200x"]["ratio_real_to_shuffle"],
            "ha_K22_shuffle_p": ha_k22["ctrl1_within_word_shuffle_200x"]["perm_p_smaller"],
            "ha_cross_proj_Q": ha_cross_proj["min_dfa_states"],
            "ha_cross_proj_ratio_vs_shuffle": ha_cross_proj["ctrl1_within_word_shuffle_200x"]["ratio_real_to_shuffle"],
            "verdict": verdict,
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    res = run_exp1137()
    print("=== Exp1137 Summary ===")
    print(json.dumps(res["summary"], indent=2))
    print("\n[Q20 Zero-Transcription Minimal DFA by K]")
    for k, v in res["q20_zero_transcription_dfa_by_K"].items():
        sh = v["ctrl1_within_word_shuffle_200x"]
        ii = v["ctrl2_unigram_iid"]
        print(
            f"  {k:5s} nCore={v['n_core_types']:3d} |Q|={v['min_dfa_states']:3d} vs Shuf={sh['mean_dfa_states']:5.1f} "
            f"({sh['ratio_real_to_shuffle']:.3f}x, z={sh['z_score']:+.2f}, p={sh['perm_p_smaller']:.4f}) "
            f"vs IID={ii['min_dfa_states']:3d} ({ii['ratio_real_to_iid']:.3f}x) Forb={v['forbidden_bigram_pct']:.1f}% h2={v['stream_h2_bits']:.2f}"
        )
    for tag, v in [
        ("Q20_BlindEven_K22", res["q20_strictly_inductive_odd_to_blind_even_K22"]),
        ("HerbalA_Self_K22", res["herbalA_zero_transcription_dfa_K22"]),
        ("HerbalA_from_Q20_K22", res["herbalA_cross_projected_from_q20_odd_centroids_K22"]),
    ]:
        sh = v["ctrl1_within_word_shuffle_200x"]
        ii = v["ctrl2_unigram_iid"]
        print(
            f"  {tag:21s} nCore={v['n_core_types']:3d} |Q|={v['min_dfa_states']:3d} vs Shuf={sh['mean_dfa_states']:5.1f} "
            f"({sh['ratio_real_to_shuffle']:.3f}x, z={sh['z_score']:+.2f}, p={sh['perm_p_smaller']:.4f}) "
            f"vs IID={ii['min_dfa_states']:3d} ({ii['ratio_real_to_iid']:.3f}x) Forb={v['forbidden_bigram_pct']:.1f}%"
        )
