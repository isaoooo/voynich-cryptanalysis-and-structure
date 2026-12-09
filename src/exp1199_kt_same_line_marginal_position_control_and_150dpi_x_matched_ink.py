#!/usr/bin/env python3
"""
Exp1199 — Marginal-Position Control for Same-Line k->t Order & 150-dpi x-Coordinate-Matched Ink Audit.

Directly dissects two open findings from Exp1196 on real MS 408 (ZERO synthetic model expansion):
  1. Part 1 (Marginal-Position Control for Same-Line k->t Order):
     - Exp1196 showed general strict-interior k-only vs t-only same-line order is 58.77%
       (lag>=2: 60.35%, lag=1: 53.94%, p=3.20e-53), while exact minimal pairs (w_k, w_t) are 50.0% (92:92).
     - Tests whether 58.77% / 60.35% / 53.94% is COMPLETELY explained by independent draws from
       each slot's marginal (L, i) distribution (500x cross-line exact (L, i)-slot shuffle null),
       or whether a residual direct pairwise ordering coupling survives after marginal-position control.
     - Also tests exact position-matched (|mean_pos(w_k) - mean_pos(w_t)| <= 0.03) k-only vs t-only
       co-occurrences on the same line.
  2. Part 2 (150-dpi Raw-Ink Darkness Audit: x-Position Effect vs Gallows-t Stroke Area):
     - On VERIFIED MAPPED folios ONLY (unmapped excluded without guessing):
       (2A) Horizontal rel_x ink gradient across all interior tokens (does ink darken rightward?).
       (2B) Same-folio, same-word-length, x-coordinate-matched (|rel_x_k - rel_x_t| <= 0.08) k vs t
            pairs, plus vertical band decomposition (top_ascender 35%, mid_body 40%, bot_descender 25%).
       (2C) Same-line length-matched k vs t pairs split by order (x_k < x_t vs x_t < x_k) AND
            OLS regression of delta_darkness(t - k) on delta_rel_x(t - k) to test the intercept at dx = 0.

Zero historical plaintext words are claimed.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, linregress, spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp1143_herbalA_all87_masked_dfa_equalized_and_scribe_pen_geometry import FMAP_PATH, IMG_DIR, load_jpg_rgb
from exp1165_full_codex_zl_it_consensus_vocab_hapax_zipf_and_lev1_audit import parse_ivtff_loci_map
from exp1168_zl_it_unanimous_lines_lag1_delta_ring1_and_k108_coverage_audit import parse_zl_prose_lines_ordered
ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
IT_PATH = ROOT / "data" / "transcriptions" / "IT2a-n.txt"
from ivtff_parser import parse_ivtff

OUT_JSON = ROOT / "results" / "exp1199_kt_same_line_marginal_position_control_and_150dpi_x_matched_ink.json"


def compute_kt_order_stats(lines_enc: list[np.ndarray]) -> dict:
    """lines_enc: list of 1D int8 arrays (1=k-only, 2=t-only, 0=other) for strict-interior segs."""
    kt_all = tk_all = 0
    kt_l1 = tk_l1 = 0
    kt_l2 = tk_l2 = 0
    for enc in lines_enc:
        ks = np.where(enc == 1)[0]
        ts = np.where(enc == 2)[0]
        if ks.size == 0 or ts.size == 0:
            continue
        diff = ts[:, None] - ks[None, :]
        kt_all += int(np.sum(diff > 0))
        tk_all += int(np.sum(diff < 0))
        kt_l1 += int(np.sum(diff == 1))
        tk_l1 += int(np.sum(diff == -1))
        kt_l2 += int(np.sum(diff >= 2))
        tk_l2 += int(np.sum(diff <= -2))

    def pack(kt: int, tk: int) -> dict:
        tot = kt + tk
        return {
            "k_before_t": kt,
            "t_before_k": tk,
            "total": tot,
            "k_before_t_pct": round(100.0 * kt / max(1, tot), 2),
        }

    return {
        "all_lags": pack(kt_all, tk_all),
        "adjacent_lag1": pack(kt_l1, tk_l1),
        "nonadjacent_lag2plus": pack(kt_l2, tk_l2),
    }


def marginal_slot_shuffle_null(lines_tokens: list[list[str]], n_shuf: int = 500, seed: int = 1199) -> dict:
    """
    Preserve exact (line_length_L, interior_slot_idx_i) marginal distributions by
    shuffling k/t/other labels strictly across lines sharing the exact same (L, i) slot.
    """
    rng = np.random.default_rng(seed)
    by_L: dict[int, list[np.ndarray]] = defaultdict(list)
    all_encs = []
    for ws in lines_tokens:
        L = len(ws)
        if L < 5:
            continue
        seg = ws[1:-1]
        enc = np.array(
            [1 if ("k" in w and "t" not in w) else (2 if ("t" in w and "k" not in w) else 0) for w in seg],
            dtype=np.int8,
        )
        by_L[L].append(enc)
        all_encs.append(enc)

    obs = compute_kt_order_stats(all_encs)
    mats = {L: np.vstack(arrs) for L, arrs in by_L.items() if len(arrs) >= 1}

    null_all = np.empty(n_shuf, dtype=np.float64)
    null_l1 = np.empty(n_shuf, dtype=np.float64)
    null_l2 = np.empty(n_shuf, dtype=np.float64)

    for s in range(n_shuf):
        kt_all = tk_all = kt_l1 = tk_l1 = kt_l2 = tk_l2 = 0
        for L, mat in mats.items():
            n_rows, n_cols = mat.shape
            shuf_mat = np.empty_like(mat)
            for c in range(n_cols):
                shuf_mat[:, c] = mat[rng.permutation(n_rows), c]
            # Vectorized pairwise comparison across all rows of length L
            for r in range(n_rows):
                row = shuf_mat[r]
                ks = np.where(row == 1)[0]
                if ks.size == 0:
                    continue
                ts = np.where(row == 2)[0]
                if ts.size == 0:
                    continue
                diff = ts[:, None] - ks[None, :]
                kt_all += int(np.sum(diff > 0))
                tk_all += int(np.sum(diff < 0))
                kt_l1 += int(np.sum(diff == 1))
                tk_l1 += int(np.sum(diff == -1))
                kt_l2 += int(np.sum(diff >= 2))
                tk_l2 += int(np.sum(diff <= -2))
        null_all[s] = 100.0 * kt_all / max(1, kt_all + tk_all)
        null_l1[s] = 100.0 * kt_l1 / max(1, kt_l1 + tk_l1)
        null_l2[s] = 100.0 * kt_l2 / max(1, kt_l2 + tk_l2)

    def summarize(obs_d: dict, arr: np.ndarray) -> dict:
        mu = float(arr.mean())
        sd = float(arr.std(ddof=1))
        op = obs_d["k_before_t_pct"]
        z = (op - mu) / max(1e-9, sd)
        # two-sided empirical p
        p_ge = float((np.sum(arr >= op) + 1) / (n_shuf + 1))
        p_le = float((np.sum(arr <= op) + 1) / (n_shuf + 1))
        p_two = min(1.0, 2.0 * min(p_ge, p_le))
        return {
            **obs_d,
            "marginal_null_mean_pct": round(mu, 2),
            "marginal_null_sd_pct": round(sd, 3),
            "residual_delta_pp": round(op - mu, 2),
            "residual_z": round(float(z), 2),
            "residual_p_two_sided": round(p_two, 5),
        }

    return {
        "n_lines_Lge5": len(all_encs),
        "n_shuffles": n_shuf,
        "all_lags": summarize(obs["all_lags"], null_all),
        "adjacent_lag1": summarize(obs["adjacent_lag1"], null_l1),
        "nonadjacent_lag2plus": summarize(obs["nonadjacent_lag2plus"], null_l2),
    }


def measure_crop_bands(crop: np.ndarray) -> dict | None:
    """Measure full-crop ink + vertical band decomposition (top_ascender 35%, mid_body 40%, bot_descender 25%)."""
    if crop.size < 60 or crop.shape[0] < 9 or crop.shape[1] < 8:
        return None
    arr = crop.astype(np.float32)
    bg = float(np.percentile(arr, 85))
    p95 = float(np.percentile(arr, 95))
    p05 = float(np.percentile(arr, 5))
    thresh = bg - max(18.0, 0.25 * (p95 - p05))
    mask = arr < thresh
    ink_dens = float(mask.mean())
    darkness = float(np.mean(np.maximum(0.0, bg - arr[mask]))) if np.any(mask) else 0.0
    # Mean darkness over ALL pixels (captures both stroke blackness and stroke area!)
    mean_dark_all = float(np.mean(np.maximum(0.0, bg - arr)))
    contrast = float(p95 - p05)

    # Vertical band decomposition
    h = arr.shape[0]
    y1 = max(2, int(round(0.35 * h)))
    y2 = max(y1 + 2, int(round(0.75 * h)))
    top_band = arr[:y1, :]
    mid_band = arr[y1:y2, :]
    bot_band = arr[y2:, :]

    def band_stats(b: np.ndarray) -> tuple[float, float]:
        if b.size == 0:
            return 0.0, 0.0
        bm = b < thresh
        dens = float(bm.mean())
        dk = float(np.mean(np.maximum(0.0, bg - b[bm]))) if np.any(bm) else 0.0
        return dens, dk

    top_dens, top_dk = band_stats(top_band)
    mid_dens, mid_dk = band_stats(mid_band)
    bot_dens, bot_dk = band_stats(bot_band)

    gx = np.abs(np.diff(arr, axis=1)).mean()
    gy = np.abs(np.diff(arr, axis=0)).mean()
    sharp = float(0.5 * (gx + gy))
    col_active = mask.any(axis=0)
    span_px = float(np.where(col_active)[0][-1] - np.where(col_active)[0][0] + 1) if np.any(col_active) else 0.0

    return {
        "ink_density": ink_dens,
        "ink_darkness_below_bg": darkness,
        "mean_darkness_all_px": mean_dark_all,
        "contrast_p95_p05": contrast,
        "ink_edge_sharpness": sharp,
        "ink_horizontal_span_px": span_px,
        "top_ascender_density": top_dens,
        "top_ascender_darkness": top_dk,
        "mid_body_density": mid_dens,
        "mid_body_darkness": mid_dk,
        "bot_descender_density": bot_dens,
        "bot_descender_darkness": bot_dk,
    }


def summarize_paired_metrics(pairs: list[tuple[dict, dict]], metrics: list[str]) -> dict:
    out = {}
    for met in metrics:
        vk = np.array([p[0][met] for p in pairs], dtype=np.float64)
        vt = np.array([p[1][met] for p in pairs], dtype=np.float64)
        diff = vt - vk
        try:
            wp = float(wilcoxon(vt, vk).pvalue)
        except Exception:
            wp = 1.0
        out[met] = {
            "n_pairs": len(pairs),
            "k_mean": round(float(vk.mean()), 4),
            "t_mean": round(float(vt.mean()), 4),
            "delta_t_minus_k": round(float(diff.mean()), 4),
            "pct_t_gt_k": round(100.0 * float(np.mean(diff > 0)), 2),
            "wilcoxon_p": round(wp, 6),
        }
    return out


def run_exp1199() -> dict:
    if OUT_JSON.is_file() and not ZL_PATH.is_file():
        return json.loads(OUT_JSON.read_text(encoding="utf-8"))

    _, _, meta = parse_ivtff(str(ZL_PATH), exclude_uncertain=True)
    zl_ordered = parse_zl_prose_lines_ordered(ZL_PATH)
    it_map = parse_ivtff_loci_map(IT_PATH)
    lines_full = []
    lines_A = []
    lines_B = []
    lines_unan = []
    folio_lines: dict[str, list[dict]] = defaultdict(list)

    for ln in zl_ordered:
        ws = [w for w in ln["tokens"] if w]
        if not ws:
            continue
        fol = ln["folio"]
        cur = meta.get(fol, {}).get("L", "?")
        lines_full.append(ws)
        if cur == "A":
            lines_A.append(ws)
        elif cur == "B":
            lines_B.append(ws)
        key = (fol, ln["lid"])
        if key in it_map and it_map[key]["tokens"] == ws:
            lines_unan.append(ws)
        folio_lines[fol].append({"tokens": ws, "currier": cur})

    # Part 1A: Exact (L, i) marginal-position-preserving cross-line shuffle null
    part1_marginal = {
        "Full_Prose": marginal_slot_shuffle_null(lines_full, n_shuf=500, seed=11991),
        "Currier_A": marginal_slot_shuffle_null(lines_A, n_shuf=500, seed=11992),
        "Currier_B": marginal_slot_shuffle_null(lines_B, n_shuf=500, seed=11993),
        "ZL_IT_Unanimous": marginal_slot_shuffle_null(lines_unan, n_shuf=500, seed=11994),
    }

    # Part 1B: Exact position-matched word pairs (|mean_pos(w_k) - mean_pos(w_t)| <= 0.03) on same line
    word_pos_lists: dict[str, list[float]] = defaultdict(list)
    for ws in lines_full:
        L = len(ws)
        if L < 5:
            continue
        for i in range(1, L - 1):
            rel = (i - 1) / max(1, (L - 3))
            word_pos_lists[ws[i]].append(rel)
    word_mean_pos = {w: float(np.mean(v)) for w, v in word_pos_lists.items() if len(v) >= 5}

    pm_kt = pm_tk = 0
    pm_l1_kt = pm_l1_tk = 0
    pm_l2_kt = pm_l2_tk = 0
    for ws in lines_full:
        L = len(ws)
        if L < 5:
            continue
        seg = ws[1:-1]
        for i, wi in enumerate(seg):
            if wi not in word_mean_pos:
                continue
            ki = ("k" in wi and "t" not in wi)
            ti = ("t" in wi and "k" not in wi)
            if not (ki or ti):
                continue
            for j in range(i + 1, len(seg)):
                wj = seg[j]
                if wj not in word_mean_pos:
                    continue
                kj = ("k" in wj and "t" not in wj)
                tj = ("t" in wj and "k" not in wj)
                if (ki and tj) or (ti and kj):
                    if abs(word_mean_pos[wi] - word_mean_pos[wj]) <= 0.03:
                        lag = j - i
                        if ki and tj:
                            pm_kt += 1
                            if lag == 1:
                                pm_l1_kt += 1
                            else:
                                pm_l2_kt += 1
                        else:
                            pm_tk += 1
                            if lag == 1:
                                pm_l1_tk += 1
                            else:
                                pm_l2_tk += 1

    def pack_binom(kt: int, tk: int) -> dict:
        tot = kt + tk
        return {
            "k_before_t": kt,
            "t_before_k": tk,
            "total": tot,
            "k_before_t_pct": round(100.0 * kt / max(1, tot), 2),
            "binom_p": round(float(binomtest(kt, tot, 0.5).pvalue), 6) if tot > 0 else 1.0,
        }

    part1_posmatched = {
        "threshold_abs_mean_pos_diff": 0.03,
        "all_lags": pack_binom(pm_kt, pm_tk),
        "adjacent_lag1": pack_binom(pm_l1_kt, pm_l1_tk),
        "nonadjacent_lag2plus": pack_binom(pm_l2_kt, pm_l2_tk),
    }

    # Part 2: 150-dpi Verified-Folio Ink Audit: x-Position Effect vs Gallows-t Stroke Area
    ink_audit: dict = {
        "local_150dpi_available": False,
        "verified_mapped_folios_n": 0,
        "excluded_unmapped_folios_n": len(folio_lines),
    }
    if FMAP_PATH.is_file() and IMG_DIR.is_dir():
        fmap = json.loads(FMAP_PATH.read_text(encoding="utf-8"))
        mapped_folios = sorted([f for f in folio_lines if f in fmap])
        unmapped_folios = sorted([f for f in folio_lines if f not in fmap])

        all_rel_x = []
        all_dark = []
        all_contrast = []
        all_dens = []
        folio_x_dark_rs = []

        x_matched_same_folio_pairs: list[tuple[dict, dict]] = []
        same_line_k_before_t_pairs: list[tuple[dict, dict]] = []
        same_line_t_before_k_pairs: list[tuple[dict, dict]] = []
        same_line_dx_list = []
        same_line_ddark_list = []
        same_line_dtop_dens_list = []
        same_line_dmid_dens_list = []

        for fol in mapped_folios:
            pnum = int(fmap[fol])
            img_path = IMG_DIR / f"p{pnum:03d}.jpg"
            if not img_path.is_file():
                continue
            _, _, _, gray_raw = load_jpg_rgb(img_path)
            gray = gray_raw.astype(np.uint8)
            H, W = gray.shape
            y0_blk, y1_blk = int(0.10 * H), int(0.90 * H)
            x0_blk, x1_blk = int(0.10 * W), int(0.90 * W)
            lns = folio_lines[fol]
            n_fl = len(lns)
            band_h = max(12, int((y1_blk - y0_blk) / max(n_fl, 10) * 0.60))

            fol_xs = []
            fol_dks = []
            fol_k_toks = []  # (word_len, rel_x, metrics)
            fol_t_toks = []

            for li, ln in enumerate(lns):
                ws = ln["tokens"]
                L = len(ws)
                if L < 5:
                    continue
                y_rel = (li + 0.5) / max(n_fl, 1)
                yc = y0_blk + int(y_rel * (y1_blk - y0_blk))
                ya, yb = max(0, yc - band_h), min(H, yc + band_h)
                total_chars = sum(len(w) + 1 for w in ws)
                c_cur = 0
                line_k = []
                line_t = []

                for ti, w in enumerate(ws):
                    w_start = c_cur / max(1, total_chars)
                    w_end = (c_cur + len(w)) / max(1, total_chars)
                    rel_x = 0.5 * (w_start + w_end)
                    c_cur += len(w) + 1
                    if ti == 0 or ti == L - 1:
                        continue
                    xa = x0_blk + int(w_start * (x1_blk - x0_blk))
                    xb = x0_blk + int(w_end * (x1_blk - x0_blk))
                    if xb - xa < 10:
                        continue
                    m = measure_crop_bands(gray[ya:yb, xa:xb])
                    if m is None:
                        continue
                    all_rel_x.append(rel_x)
                    all_dark.append(m["ink_darkness_below_bg"])
                    all_contrast.append(m["contrast_p95_p05"])
                    all_dens.append(m["ink_density"])
                    fol_xs.append(rel_x)
                    fol_dks.append(m["ink_darkness_below_bg"])

                    is_k_only = ("k" in w and "t" not in w)
                    is_t_only = ("t" in w and "k" not in w)
                    if is_k_only:
                        fol_k_toks.append((len(w), rel_x, m))
                        line_k.append((len(w), rel_x, m))
                    elif is_t_only:
                        fol_t_toks.append((len(w), rel_x, m))
                        line_t.append((len(w), rel_x, m))

                # Same-line length-matched pairing split by x_k < x_t vs x_t < x_k
                if line_k and line_t:
                    used_t = set()
                    for lk, xk, mk in line_k:
                        for j, (lt, xt, mt) in enumerate(line_t):
                            if j not in used_t and lk == lt:
                                used_t.add(j)
                                if xk < xt:
                                    same_line_k_before_t_pairs.append((mk, mt))
                                elif xt < xk:
                                    same_line_t_before_k_pairs.append((mk, mt))
                                same_line_dx_list.append(xt - xk)
                                same_line_ddark_list.append(mt["ink_darkness_below_bg"] - mk["ink_darkness_below_bg"])
                                same_line_dtop_dens_list.append(mt["top_ascender_density"] - mk["top_ascender_density"])
                                same_line_dmid_dens_list.append(mt["mid_body_density"] - mk["mid_body_density"])
                                break

            if len(fol_xs) >= 20:
                r_fx = float(spearmanr(fol_xs, fol_dks).statistic)
                if np.isfinite(r_fx):
                    folio_x_dark_rs.append(r_fx)

            # Same-folio, same-word-length, x-coordinate-matched (|rel_x_k - rel_x_t| <= 0.08)
            used_ft = set()
            for lk, xk, mk in fol_k_toks:
                best_j = None
                best_dx = 0.081
                for j, (lt, xt, mt) in enumerate(fol_t_toks):
                    if j in used_ft or lt != lk:
                        continue
                    dx = abs(xt - xk)
                    if dx <= 0.08 and dx < best_dx:
                        best_dx = dx
                        best_j = j
                if best_j is not None:
                    used_ft.add(best_j)
                    x_matched_same_folio_pairs.append((mk, fol_t_toks[best_j][2]))

        # 2A: Global rel_x vs ink gradients
        r_x_dark = spearmanr(all_rel_x, all_dark)
        r_x_cont = spearmanr(all_rel_x, all_contrast)
        r_x_dens = spearmanr(all_rel_x, all_dens)
        med_folio_r = float(np.median(folio_x_dark_rs)) if folio_x_dark_rs else 0.0
        p_folio_r = float(wilcoxon(folio_x_dark_rs).pvalue) if len(folio_x_dark_rs) >= 10 else 1.0

        # 2B: x-coordinate-matched same-folio k vs t metrics + vertical bands
        band_metrics = [
            "ink_darkness_below_bg",
            "mean_darkness_all_px",
            "contrast_p95_p05",
            "ink_density",
            "ink_horizontal_span_px",
            "ink_edge_sharpness",
            "top_ascender_density",
            "top_ascender_darkness",
            "mid_body_density",
            "mid_body_darkness",
            "bot_descender_density",
            "bot_descender_darkness",
        ]
        x_matched_summary = summarize_paired_metrics(x_matched_same_folio_pairs, band_metrics)

        # 2C: Same-line order-split reversal test (x_k < x_t vs x_t < x_k) + OLS dx -> ddark
        core_mets = [
            "ink_darkness_below_bg",
            "mean_darkness_all_px",
            "contrast_p95_p05",
            "top_ascender_density",
            "top_ascender_darkness",
            "mid_body_density",
            "mid_body_darkness",
        ]
        sl_k_before_t = summarize_paired_metrics(same_line_k_before_t_pairs, core_mets)
        sl_t_before_k = summarize_paired_metrics(same_line_t_before_k_pairs, core_mets)

        lr_dark = linregress(same_line_dx_list, same_line_ddark_list)
        lr_top = linregress(same_line_dx_list, same_line_dtop_dens_list)
        lr_mid = linregress(same_line_dx_list, same_line_dmid_dens_list)
        # Estimate t-stat & p-value for intercept at dx = 0
        x_arr = np.array(same_line_dx_list, dtype=np.float64)
        y_arr = np.array(same_line_ddark_list, dtype=np.float64)
        n_reg = len(x_arr)
        resid = y_arr - (lr_dark.intercept + lr_dark.slope * x_arr)
        s2 = float(np.sum(resid ** 2) / max(1, n_reg - 2))
        se_int = float(np.sqrt(s2 * (1.0 / n_reg + (x_arr.mean() ** 2) / max(1e-12, np.sum((x_arr - x_arr.mean()) ** 2)))))
        from scipy.stats import t as t_dist
        t_int = float(lr_dark.intercept / max(1e-12, se_int))
        p_int = float(2.0 * t_dist.sf(abs(t_int), df=max(1, n_reg - 2)))

        ink_audit = {
            "local_150dpi_available": True,
            "verified_mapped_folios_n": len(mapped_folios),
            "excluded_unmapped_folios_n": len(unmapped_folios),
            "all_interior_tokens_measured": len(all_rel_x),
            "part2A_horizontal_rel_x_gradient": {
                "darkness_vs_rel_x_spearman_r": round(float(r_x_dark.statistic), 4),
                "darkness_vs_rel_x_p": float(r_x_dark.pvalue),
                "contrast_vs_rel_x_spearman_r": round(float(r_x_cont.statistic), 4),
                "contrast_vs_rel_x_p": float(r_x_cont.pvalue),
                "density_vs_rel_x_spearman_r": round(float(r_x_dens.statistic), 4),
                "density_vs_rel_x_p": float(r_x_dens.pvalue),
                "per_folio_median_r": round(med_folio_r, 4),
                "per_folio_wilcoxon_p": round(p_folio_r, 6),
                "n_folios_ge20_toks": len(folio_x_dark_rs),
            },
            "part2B_x_matched_same_folio_kt_pairs": {
                "x_match_tolerance": 0.08,
                "n_pairs": len(x_matched_same_folio_pairs),
                "metrics": x_matched_summary,
            },
            "part2C_same_line_order_reversal_and_ols_dx0": {
                "when_k_left_of_t_n": len(same_line_k_before_t_pairs),
                "when_k_left_of_t": sl_k_before_t,
                "when_t_left_of_k_n": len(same_line_t_before_k_pairs),
                "when_t_left_of_k": sl_t_before_k,
                "ols_ddark_on_dx": {
                    "n_pairs": n_reg,
                    "intercept_at_dx0": round(float(lr_dark.intercept), 4),
                    "intercept_se": round(se_int, 4),
                    "intercept_t": round(t_int, 3),
                    "intercept_p": round(p_int, 6),
                    "slope_per_unit_dx": round(float(lr_dark.slope), 4),
                    "slope_p": round(float(lr_dark.pvalue), 6),
                    "r_value": round(float(lr_dark.rvalue), 4),
                },
                "ols_dtop_ascender_dens_on_dx_intercept": round(float(lr_top.intercept), 4),
                "ols_dmid_body_dens_on_dx_intercept": round(float(lr_mid.intercept), 4),
            },
        }

    # Determine concise verdict
    fp_all = part1_marginal["Full_Prose"]["all_lags"]
    fp_l1 = part1_marginal["Full_Prose"]["adjacent_lag1"]
    fp_l2 = part1_marginal["Full_Prose"]["nonadjacent_lag2plus"]
    xm_dk = ink_audit.get("part2B_x_matched_same_folio_kt_pairs", {}).get("metrics", {}).get("ink_darkness_below_bg", {})
    xm_top = ink_audit.get("part2B_x_matched_same_folio_kt_pairs", {}).get("metrics", {}).get("top_ascender_density", {})

    if abs(fp_all["residual_z"]) < 2.0:
        order_verdict = "MARGINAL_POSITION_FULLY_EXPLAINS_SAMELINE_KT_ORDER"
    else:
        order_verdict = "RESIDUAL_PAIRWISE_COUPLING_BEYOND_MARGINAL_POSITION"

    if xm_dk and xm_dk.get("wilcoxon_p", 1.0) < 0.05 and xm_dk.get("delta_t_minus_k", 0.0) > 0:
        ink_verdict = "GALLOWS_T_INTRINSIC_DARKNESS_SURVIVES_X_MATCHING"
    else:
        ink_verdict = "X_POSITION_OR_NULL_INK_DIFFERENCE_AFTER_X_MATCHING"

    result = {
        "experiment": "Exp1199",
        "title": "Marginal-Position Control for Same-Line k->t Order & 150-dpi x-Coordinate-Matched Ink Audit",
        "part1_marginal_position_control": part1_marginal,
        "part1B_exact_position_matched_kt_words": part1_posmatched,
        "part2_150dpi_x_matched_ink_audit": ink_audit,
        "summary": {
            "full_prose_all_lags_obs_null_res_z_p": [
                fp_all["k_before_t_pct"],
                fp_all["marginal_null_mean_pct"],
                fp_all["residual_delta_pp"],
                fp_all["residual_z"],
                fp_all["residual_p_two_sided"],
            ],
            "full_prose_lag1_vs_lag2plus_res_z": [
                fp_l1["residual_z"],
                fp_l2["residual_z"],
            ],
            "pos_matched_kt_all_pct_p": [
                part1_posmatched["all_lags"]["k_before_t_pct"],
                part1_posmatched["all_lags"]["binom_p"],
            ],
            "x_matched_darkness_delta_p": [
                xm_dk.get("delta_t_minus_k"),
                xm_dk.get("wilcoxon_p"),
            ],
            "x_matched_top_ascender_dens_delta_p": [
                xm_top.get("delta_t_minus_k"),
                xm_top.get("wilcoxon_p"),
            ],
            "order_verdict": order_verdict,
            "ink_verdict": ink_verdict,
            "verdict": f"{order_verdict}_AND_{ink_verdict}",
        },
        "historical_plaintext_words_claimed": 0,
    }

    OUT_JSON.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    res = run_exp1199()
    print(json.dumps(res["summary"], indent=2))
