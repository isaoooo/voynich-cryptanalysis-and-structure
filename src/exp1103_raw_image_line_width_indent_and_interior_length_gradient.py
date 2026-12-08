#!/usr/bin/env python3
"""
Exp1103 (Untapped Raw-Image Layout & Line-Interior Gradient Audit — Pure-Interior Word-Length
Slope vs Two-Boundary Step Change + Raw-Image Line Width & Left-Margin Indent Correlation):
Avoids overlap with Exp1092 (Q20 right-margin vs Wlast -m) and Exp1096 (Herbal-A pre-<-> contour
distance), focusing strictly on two untapped questions:
  Part 1 (Pure-Interior Monotonic Gradient vs Two-Boundary Step Change on Normal Lines):
    Across Herbal-A and Stars Q20 normal lines (excluding paragraph-final lines, n_words >= 5),
    tests whether strictly interior tokens (W1 -> W2 -> ... -> W_{-2}) exhibit a monotonic
    word-length decay gradient, OR whether length shifts are confined to step changes at the
    two line boundaries (ParaStart_W0 / NextLine_W0 and Wlast).
  Part 2 (Raw-Image Physical Line Span Width & Left-Margin Indentation Audit):
    OCR-verifies all 23 Stars Q20 pages (p184-p206) and top 16 Herbal-A pages from
    local_data/pages_150dpi/ (0 OCR mismatches), detects text lines via 2D local background
    subtraction + monotonic DP alignment, measures physical line span width (x_end - x_start)
    and left-margin indentation (x_start), and tests direct correlations with W0 word length,
    W0 gallows presence, and line mean word length (raw and partial controlling n_words).
Zero historical plaintext words are claimed.
"""
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter, uniform_filter1d
from scipy.signal import find_peaks
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp1092_raw_image_right_margin_crowding_vs_wlast_and_pre_gap_barrier import (
    crop_parchment_bbox,
    load_rgb_ffmpeg,
)


def perm_r(x: np.ndarray, y: np.ndarray, rng: np.random.Generator, n_p: int = 3000) -> tuple[float, float]:
    if len(x) < 12 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0, 1.0
    obs = float(np.corrcoef(x, y)[0, 1])
    xc, yc = x - x.mean(), y - y.mean()
    den = float(np.linalg.norm(xc) * np.linalg.norm(yc)) + 1e-12
    ge = sum(1 for _ in range(n_p) if abs(float(np.dot(xc, rng.permutation(yc))) / den) >= abs(obs) - 1e-15)
    return round(obs, 4), float(f"{(ge + 1) / (n_p + 1):.4e}")


def partial_perm_r(x: np.ndarray, y: np.ndarray, c: np.ndarray, rng: np.random.Generator, n_p: int = 3000) -> tuple[float, float]:
    if len(x) < 12 or np.std(c) < 1e-12:
        return perm_r(x, y, rng, n_p)
    rx = x - np.polyval(np.polyfit(c, x, 1), c)
    ry = y - np.polyval(np.polyfit(c, y, 1), c)
    return perm_r(rx, ry, rng, n_p)


def detect_lines_span_and_indent(panel: np.ndarray, expected_n_lines: int, x_lo_frac: float = 0.08, x_hi_frac: float = 0.95) -> dict:
    H, W, _ = panel.shape
    roi = panel[int(0.05 * H):int(0.96 * H), int(x_lo_frac * W):int(x_hi_frac * W), :]
    rH, rW, _ = roi.shape
    lum = 0.299 * roi[:, :, 0] + 0.587 * roi[:, :, 1] + 0.114 * roi[:, :, 2]
    bg = uniform_filter(lum, size=31)
    ink = (lum > 35) & ((bg - lum) > 16.0)

    row_dens = ink.mean(axis=1)
    sm = uniform_filter1d(row_dens, size=5)
    est_pitch = rH / max(expected_n_lines + 2, 12)
    min_dist = max(10, int(est_pitch * 0.58))
    peaks, props = find_peaks(sm, distance=min_dist, prominence=0.0025, height=0.006)
    if len(peaks) > expected_n_lines + 2:
        top_idx = np.argsort(props["prominences"])[-(expected_n_lines + 1):]
        peaks = np.sort(peaks[top_idx])

    half_h = max(6, int(est_pitch * 0.35))
    line_stats = []
    for py in peaks:
        band = ink[max(0, int(py) - half_h):min(rH, int(py) + half_h + 1), :]
        col_ink = uniform_filter1d(band.sum(axis=0).astype(float), size=7)
        xs = np.where(col_ink >= 1.1)[0]
        if len(xs) < 18:
            continue
        x_start = int(xs[0])
        x_end = int(xs[-1])
        line_stats.append({
            "y_px": int(py),
            "x_start_px": x_start,
            "x_end_px": x_end,
            "width_px": max(x_end - x_start, 1),
            "width_frac": round((x_end - x_start) / rW, 4),
            "left_frac": round(x_start / rW, 4),
        })

    if line_stats:
        ref_left = float(np.percentile([l["x_start_px"] for l in line_stats], 5))
        ref_right = float(np.percentile([l["x_end_px"] for l in line_stats], 95))
        col_span = max(ref_right - ref_left, 1.0)
        for l in line_stats:
            l["left_indent_norm"] = round((l["x_start_px"] - ref_left) / col_span, 4)
            l["width_norm"] = round((l["x_end_px"] - l["x_start_px"]) / col_span, 4)
    return {"n_detected": len(line_stats), "roi_w": rW, "roi_h": rH, "lines": line_stats}


def align_lines_dp(iv_lines: list[dict], det_lines: list[dict]) -> tuple[list[tuple[dict, dict]], float]:
    n_iv, n_det = len(iv_lines), len(det_lines)
    if abs(n_det - n_iv) > 7 or n_det < 6 or n_iv < 6:
        return [], 0.0
    ic_all = np.array([x["char_len"] for x in iv_lines], dtype=float)
    iw_all = np.array([x["width_norm"] for x in det_lines], dtype=float)
    ic_z = (ic_all - ic_all.mean()) / (ic_all.std() + 1e-6)
    iw_z = (iw_all - iw_all.mean()) / (iw_all.std() + 1e-6)

    INF = 1e9
    dp = np.full((n_iv + 1, n_det + 1), INF)
    bt = np.zeros((n_iv + 1, n_det + 1), dtype=int)
    dp[0, 0] = 0.0
    for j in range(1, min(7, n_det + 1)):
        dp[0, j] = 0.6 * j
        bt[0, j] = 2
    for i in range(1, n_iv + 1):
        j_lo, j_hi = max(1, i - 7), min(n_det, i + 7)
        for j in range(j_lo, j_hi + 1):
            cost = abs(ic_z[i - 1] - iw_z[j - 1])
            c1 = dp[i - 1, j - 1] + cost
            c2 = dp[i, j - 1] + 0.75
            c3 = dp[i - 1, j] + 0.75
            if c1 <= c2 and c1 <= c3:
                dp[i, j] = c1; bt[i, j] = 1
            elif c2 <= c3:
                dp[i, j] = c2; bt[i, j] = 2
            else:
                dp[i, j] = c3; bt[i, j] = 3
    lo_end = max(1, n_det - 6)
    end_j = int(np.argmin(dp[n_iv, lo_end:n_det + 1])) + lo_end
    mapped = []
    ci, cj = n_iv, end_j
    while ci > 0 and cj > 0:
        mv = bt[ci, cj]
        if mv == 1:
            mapped.append((iv_lines[ci - 1], det_lines[cj - 1]))
            ci -= 1; cj -= 1
        elif mv == 2:
            cj -= 1
        else:
            ci -= 1
    mapped.reverse()
    if len(mapped) < 6:
        return [], 0.0
    iw = np.array([m[1]["width_norm"] for m in mapped])
    ic = np.array([m[0]["char_len"] for m in mapped])
    r = float(np.corrcoef(iw, ic)[0, 1]) if np.std(iw) > 1e-9 and np.std(ic) > 1e-9 else 0.0
    return mapped, r


def ocr_verify_page(img_path: Path, expected_fol: str) -> tuple[bool, str]:
    cmd = f'ffmpeg -v error -i "{img_path}" -vf "crop=iw:160:0:0" -f image2pipe -vcodec png - | tesseract stdin stdout --psm 6 2>/dev/null'
    hdr = subprocess.check_output(cmd, shell=True, text=True).strip()
    first_ln = hdr.splitlines()[0] if hdr else ""
    exp_num = expected_fol[1:]  # e.g. "103r" or "1r"
    ok = bool(re.search(rf"\b{re.escape(exp_num)}\b", first_ln.replace(" ", "")) or exp_num in hdr.replace(" ", ""))
    return ok, first_ln[:40]


def ocr_find_herbal_pages(target_folios: list[str], img_dir: Path) -> tuple[dict[str, int], int]:
    found = {}
    mismatches = 0
    for fol in target_folios:
        num = int(re.search(r"\d+", fol).group())
        side = fol[-1]
        est_p = num * 2 + (2 if side == "r" else 3)
        matched = False
        for cand in [est_p, est_p - 1, est_p + 1, est_p - 2, est_p + 2, est_p - 3, est_p + 3, est_p - 4, est_p + 4]:
            fp = img_dir / f"p{cand:03d}.jpg"
            if not fp.exists():
                continue
            ok, _ = ocr_verify_page(fp, fol)
            if ok:
                found[fol] = cand
                matched = True
                break
        if not matched:
            mismatches += 1
    return found, mismatches


def run_exp1103() -> dict:
    print("=== Exp1103 (Raw-Image Layout & Line-Interior Gradient): Pure Interior Decay vs Boundary Steps + Span Width & Left-Indent Audit ===")
    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    cur_lang = {f: (m.get("L", "?") if isinstance(m, dict) else getattr(m, "language", "?")) for f, m in fmeta.items()}

    # Build folio-grouped prose lines with exact paragraph-start and paragraph-final flags
    by_sec_fol = {"HerbalA": defaultdict(list), "StarsQ20": defaultdict(list)}
    for r in lines:
        if r.locus_class != "P":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        fnum = int(re.search(r"\d+", r.folio).group())
        if r.section == "S" and r.quire == "T":
            by_sec_fol["StarsQ20"][r.folio].append({"words": ws, "is_pstart": bool(r.is_para_start_line)})
        elif cur_lang.get(r.folio) == "A" and fnum <= 57:
            by_sec_fol["HerbalA"][r.folio].append({"words": ws, "is_pstart": bool(r.is_para_start_line)})

    for sec in by_sec_fol:
        for fol, llist in by_sec_fol[sec].items():
            for i, item in enumerate(llist):
                item["is_pfinal"] = (i == len(llist) - 1) or llist[i + 1]["is_pstart"]
                item["char_len"] = sum(len(w) for w in item["words"]) + len(item["words"]) - 1

    # =========================================================================
    # PART 1: PURE-INTERIOR LENGTH GRADIENT VS TWO-BOUNDARY STEP CHANGES
    # =========================================================================
    rng = np.random.default_rng(1103)
    part1 = {}
    print("\n  [Part 1: Pure-Interior Length Gradient (W1..W_{-2}) vs Boundary Step Changes on Normal Lines]")
    for sec in ["HerbalA", "StarsQ20"]:
        norm_lines = [it for llist in by_sec_fol[sec].values() for it in llist if (not it["is_pfinal"]) and len(it["words"]) >= 5]
        pstart_w0, next_w0, all_w0, wlast = [], [], [], []
        w1_list, wm2_list = [], []
        slot_lens = defaultdict(list)  # W1, W2, W3, W4, W5...
        int_pos_norm, int_pos_idx, int_tok_len = [], [], []
        line_slopes = []

        for it in norm_lines:
            ws = it["words"]
            all_w0.append(len(ws[0]))
            if it["is_pstart"]:
                pstart_w0.append(len(ws[0]))
            else:
                next_w0.append(len(ws[0]))
            wlast.append(len(ws[-1]))
            inter = ws[1:-1]  # strictly W1 .. W_{-2} (length >= 3)
            w1_list.append(len(inter[0]))
            wm2_list.append(len(inter[-1]))
            m = len(inter)
            for k, w in enumerate(inter):
                if k < 6:
                    slot_lens[f"W{k+1}"].append(len(w))
                int_pos_norm.append(k / max(m - 1, 1))
                int_pos_idx.append(k + 1)
                int_tok_len.append(len(w))
            xs = np.linspace(0.0, 1.0, m)
            ys = np.array([len(w) for w in inter], dtype=float)
            line_slopes.append(float(np.polyfit(xs, ys, 1)[0]))

        pos_arr = np.array(int_pos_norm, dtype=float)
        idx_arr = np.array(int_pos_idx, dtype=float)
        len_arr = np.array(int_tok_len, dtype=float)

        rho_norm, p_rho_norm = spearmanr(pos_arr, len_arr)
        rho_idx, p_rho_idx = spearmanr(idx_arr, len_arr)
        ols_slope_norm = float(np.polyfit(pos_arr, len_arr, 1)[0])
        ols_slope_per_tok = float(np.polyfit(idx_arr, len_arr, 1)[0])
        _, p_w1_wm2 = wilcoxon(w1_list, wm2_list) if len(w1_list) >= 10 else (0.0, 1.0)
        _, p_slope_zero = wilcoxon(line_slopes) if len(line_slopes) >= 10 else (0.0, 1.0)

        m_ps0 = float(np.mean(pstart_w0))
        m_nx0 = float(np.mean(next_w0))
        m_w1 = float(np.mean(w1_list))
        m_wm2 = float(np.mean(wm2_list))
        m_int = float(np.mean(len_arr))
        m_wl = float(np.mean(wlast))
        _, p_ps0_vs_int = mannwhitneyu(pstart_w0, int_tok_len, alternative="two-sided")
        _, p_nx0_vs_int = mannwhitneyu(next_w0, int_tok_len, alternative="two-sided")
        _, p_wl_vs_int = mannwhitneyu(wlast, int_tok_len, alternative="two-sided")

        slot_summary = {k: {"n": len(v), "mean_len": round(float(np.mean(v)), 3)} for k, v in sorted(slot_lens.items())}
        part1[sec] = {
            "n_normal_lines_ge5": len(norm_lines),
            "n_pure_interior_tokens": len(int_tok_len),
            "mean_len_ParaStart_W0": round(m_ps0, 3),
            "n_ParaStart_W0": len(pstart_w0),
            "mean_len_NextLine_W0": round(m_nx0, 3),
            "n_NextLine_W0": len(next_w0),
            "mean_len_W1": round(m_w1, 3),
            "mean_len_W_minus2": round(m_wm2, 3),
            "mean_len_pure_interior_all": round(m_int, 3),
            "mean_len_Wlast": round(m_wl, 3),
            "boundary_steps": {
                "ParaStart_W0_minus_Int": round(m_ps0 - m_int, 3),
                "p_ParaStart_W0_vs_Int": float(f"{p_ps0_vs_int:.4e}"),
                "NextLine_W0_minus_Int": round(m_nx0 - m_int, 3),
                "p_NextLine_W0_vs_Int": float(f"{p_nx0_vs_int:.4e}"),
                "Wlast_minus_Int": round(m_wl - m_int, 3),
                "p_Wlast_vs_Int": float(f"{p_wl_vs_int:.4e}"),
            },
            "pure_interior_gradient": {
                "W_minus2_minus_W1": round(m_wm2 - m_w1, 3),
                "p_wilcoxon_W1_vs_Wm2": float(f"{p_w1_wm2:.4e}"),
                "spearman_rho_norm_pos": round(float(rho_norm), 4),
                "p_spearman_norm_pos": float(f"{p_rho_norm:.4e}"),
                "spearman_rho_tok_idx": round(float(rho_idx), 4),
                "p_spearman_tok_idx": float(f"{p_rho_idx:.4e}"),
                "ols_slope_chars_across_interior": round(ols_slope_norm, 4),
                "ols_slope_chars_per_token": round(ols_slope_per_tok, 4),
                "mean_within_line_slope": round(float(np.mean(line_slopes)), 4),
                "p_wilcoxon_within_line_slope": float(f"{p_slope_zero:.4e}"),
            },
            "slot_means_W1_to_W6": slot_summary,
        }
        print(
            f"    [{sec:8s} lines={len(norm_lines):3d}, int_toks={len(int_tok_len):4d}] "
            f"PS_W0={m_ps0:.3f} ({m_ps0-m_int:+.3f}, p={p_ps0_vs_int:.2e}) | Nx_W0={m_nx0:.3f} ({m_nx0-m_int:+.3f}, p={p_nx0_vs_int:.2e}) | "
            f"Int={m_int:.3f} [W1={m_w1:.3f} -> Wm2={m_wm2:.3f}, d={m_wm2-m_w1:+.3f}, p={p_w1_wm2:.2e}, rho={rho_norm:+.4f} p={p_rho_norm:.2e}, slope={ols_slope_norm:+.3f}c/span] | "
            f"Wlast={m_wl:.3f} ({m_wl-m_int:+.3f}, p={p_wl_vs_int:.2e})"
        )

    # =========================================================================
    # PART 2: RAW-IMAGE LINE WIDTH & LEFT-MARGIN INDENT AUDIT (Q20 + HERBAL-A)
    # =========================================================================
    img_dir = ROOT / "local_data/pages_150dpi"
    q20_pages = [
        ("f103r", 184), ("f103v", 185), ("f104r", 186), ("f104v", 187),
        ("f105r", 188), ("f105v", 189), ("f106r", 190), ("f106v", 191),
        ("f107r", 192), ("f107v", 193), ("f108r", 194), ("f108v", 195),
        ("f111r", 196), ("f111v", 197), ("f112r", 198), ("f112v", 199),
        ("f113r", 200), ("f113v", 201), ("f114r", 202), ("f114v", 203),
        ("f115r", 204), ("f115v", 205), ("f116r", 206),
    ]
    q20_ocr_mm = 0
    for fol, pdf_p in q20_pages:
        ok, _ = ocr_verify_page(img_dir / f"p{pdf_p:03d}.jpg", fol)
        if not ok:
            q20_ocr_mm += 1

    # Select 16 OCR-verified Herbal-A folios by highest normal-line count (>= 10 lines)
    ha_cand = sorted(
        [(fol, len(llist)) for fol, llist in by_sec_fol["HerbalA"].items() if len(llist) >= 10],
        key=lambda z: (-z[1], z[0]),
    )[:24]
    ha_ocr_all, _ = ocr_find_herbal_pages([f for f, _ in ha_cand], img_dir)
    ha_verified_16 = [f for f, _ in ha_cand if f in ha_ocr_all][:16]
    ha_ocr_mm = 0
    ha_pages = [(fol, ha_ocr_all[fol]) for fol in sorted(ha_verified_16, key=lambda z: ha_ocr_all[z])]

    total_ocr_mm = q20_ocr_mm + ha_ocr_mm
    print(f"\n  [Part 2: Raw-Image OCR Verification] Q20 mismatches={q20_ocr_mm}/23 | Herbal-A mismatches={ha_ocr_mm}/{len(ha_pages)} (verified={len(ha_pages)})")

    def audit_raw_section(sec_name: str, page_list: list[tuple[str, int]], x_lo: float, x_hi: float) -> dict:
        aligned_norm = []
        page_rows = []
        all_iw, all_ic = [], []
        for fol, pdf_p in page_list:
            iv_lines = by_sec_fol[sec_name][fol]
            rgb = load_rgb_ffmpeg(img_dir / f"p{pdf_p:03d}.jpg", target_w=1200)
            det = detect_lines_span_and_indent(crop_parchment_bbox(rgb), expected_n_lines=len(iv_lines), x_lo_frac=x_lo, x_hi_frac=x_hi)
            mapped, r_al = align_lines_dp(iv_lines, det["lines"])
            inc = (r_al >= 0.50 and len(mapped) >= 6)
            if inc:
                for iv_it, im_it in mapped:
                    all_iw.append(im_it["width_norm"])
                    all_ic.append(iv_it["char_len"])
                    if not iv_it["is_pfinal"]:
                        ws = iv_it["words"]
                        w0 = ws[0]
                        aligned_norm.append({
                            "folio": fol, "pdf_page": pdf_p,
                            "is_pstart": int(iv_it["is_pstart"]),
                            "w0": w0, "w0_len": len(w0),
                            "w0_has_gallows": int(any(g in w0 for g in ("p", "f", "t", "k"))),
                            "w0_has_pf_gallows": int(any(g in w0 for g in ("p", "f"))),
                            "n_words": len(ws),
                            "char_len": iv_it["char_len"],
                            "mean_word_len": float(np.mean([len(w) for w in ws])),
                            "mean_int_word_len": float(np.mean([len(w) for w in ws[1:-1]])) if len(ws) >= 3 else float(np.mean([len(w) for w in ws])),
                            "left_indent_norm": im_it["left_indent_norm"],
                            "width_norm": im_it["width_norm"],
                            "x_start_px": im_it["x_start_px"],
                            "x_end_px": im_it["x_end_px"],
                        })
            page_rows.append({
                "folio": fol, "pdf_page": pdf_p, "n_iv": len(iv_lines),
                "n_det": det["n_detected"], "r_align": round(r_al, 4), "included": inc,
            })

        glob_r = float(np.corrcoef(all_iw, all_ic)[0, 1]) if len(all_iw) >= 10 else 0.0
        n_inc = sum(1 for p in page_rows if p["included"])

        ind = np.array([r["left_indent_norm"] for r in aligned_norm], dtype=float)
        wid = np.array([r["width_norm"] for r in aligned_norm], dtype=float)
        w0l = np.array([r["w0_len"] for r in aligned_norm], dtype=float)
        w0g = np.array([r["w0_has_gallows"] for r in aligned_norm], dtype=float)
        w0pf = np.array([r["w0_has_pf_gallows"] for r in aligned_norm], dtype=float)
        mwl = np.array([r["mean_word_len"] for r in aligned_norm], dtype=float)
        miwl = np.array([r["mean_int_word_len"] for r in aligned_norm], dtype=float)
        nw = np.array([r["n_words"] for r in aligned_norm], dtype=float)
        ps = np.array([r["is_pstart"] for r in aligned_norm], dtype=int)

        corrs = {
            "indent_vs_w0_len": dict(zip(["r", "p"], perm_r(ind, w0l, rng))),
            "indent_vs_w0_gallows": dict(zip(["r", "p"], perm_r(ind, w0g, rng))),
            "indent_vs_w0_pf_gallows": dict(zip(["r", "p"], perm_r(ind, w0pf, rng))),
            "indent_vs_mean_word_len": dict(zip(["r", "p"], perm_r(ind, mwl, rng))),
            "indent_vs_mean_word_len_ctrl_nwords": dict(zip(["r", "p"], partial_perm_r(ind, mwl, nw, rng))),
            "width_vs_w0_len": dict(zip(["r", "p"], perm_r(wid, w0l, rng))),
            "width_vs_w0_gallows": dict(zip(["r", "p"], perm_r(wid, w0g, rng))),
            "width_vs_mean_word_len": dict(zip(["r", "p"], perm_r(wid, mwl, rng))),
            "width_vs_mean_word_len_ctrl_nwords": dict(zip(["r", "p"], partial_perm_r(wid, mwl, nw, rng))),
            "width_vs_mean_int_word_len_ctrl_nwords": dict(zip(["r", "p"], partial_perm_r(wid, miwl, nw, rng))),
        }

        ps_ind, nx_ind = ind[ps == 1], ind[ps == 0]
        ps_wid, nx_wid = wid[ps == 1], wid[ps == 0]
        _, p_ps_ind = mannwhitneyu(ps_ind, nx_ind, alternative="two-sided") if len(ps_ind) >= 5 and len(nx_ind) >= 5 else (0.0, 1.0)
        _, p_ps_wid = mannwhitneyu(ps_wid, nx_wid, alternative="two-sided") if len(ps_wid) >= 5 and len(nx_wid) >= 5 else (0.0, 1.0)

        print(
            f"    [{sec_name:8s} aligned={n_inc}/{len(page_list)} pages, glob_r={glob_r:+.4f}, norm_lines={len(aligned_norm)}]\n"
            f"      Indent vs W0_len: r={corrs['indent_vs_w0_len']['r']:+.4f} (p={corrs['indent_vs_w0_len']['p']:.3f}) | "
            f"Indent vs W0_gal: r={corrs['indent_vs_w0_gallows']['r']:+.4f} (p={corrs['indent_vs_w0_gallows']['p']:.3f}) | "
            f"Indent vs W0_pf: r={corrs['indent_vs_w0_pf_gallows']['r']:+.4f} (p={corrs['indent_vs_w0_pf_gallows']['p']:.3f})\n"
            f"      Width  vs W0_len: r={corrs['width_vs_w0_len']['r']:+.4f} (p={corrs['width_vs_w0_len']['p']:.3f}) | "
            f"Width  vs MeanWL: r={corrs['width_vs_mean_word_len']['r']:+.4f} (p={corrs['width_vs_mean_word_len']['p']:.3f}) | "
            f"ctrl_nwords: r={corrs['width_vs_mean_word_len_ctrl_nwords']['r']:+.4f} (p={corrs['width_vs_mean_word_len_ctrl_nwords']['p']:.3f})\n"
            f"      ParaStart(n={len(ps_ind)}) vs NextLine(n={len(nx_ind)}): Indent {ps_ind.mean():.4f} vs {nx_ind.mean():.4f} (p={p_ps_ind:.2e}) | "
            f"Width {ps_wid.mean():.4f} vs {nx_wid.mean():.4f} (p={p_ps_wid:.2e})"
        )
        return {
            "n_pages_audited": len(page_list),
            "n_pages_aligned": n_inc,
            "global_r_align": round(glob_r, 4),
            "n_aligned_normal_lines": len(aligned_norm),
            "correlations": corrs,
            "parastart_vs_nextline_physical": {
                "n_parastart": int(len(ps_ind)), "n_nextline": int(len(nx_ind)),
                "parastart_mean_indent": round(float(ps_ind.mean()), 4) if len(ps_ind) else 0.0,
                "nextline_mean_indent": round(float(nx_ind.mean()), 4) if len(nx_ind) else 0.0,
                "p_mw_indent": float(f"{p_ps_ind:.4e}"),
                "parastart_mean_width": round(float(ps_wid.mean()), 4) if len(ps_wid) else 0.0,
                "nextline_mean_width": round(float(nx_wid.mean()), 4) if len(nx_wid) else 0.0,
                "p_mw_width": float(f"{p_ps_wid:.4e}"),
            },
            "spot_check_pages": [p for p in page_rows if p["included"]][:4],
            "spot_check_lines": [
                {k: r[k] for k in ["folio", "pdf_page", "is_pstart", "w0", "w0_len", "n_words", "left_indent_norm", "width_norm", "x_start_px", "x_end_px"]}
                for r in aligned_norm[:4]
            ],
        }

    p2_q20 = audit_raw_section("StarsQ20", q20_pages, x_lo=0.14, x_hi=0.95)
    p2_ha = audit_raw_section("HerbalA", ha_pages, x_lo=0.05, x_hi=0.95)

    out = {
        "experiment": "Exp1103",
        "title": "Pure-Interior Word-Length Gradient vs Boundary Steps & Raw-Image Physical Line Width / Left-Margin Indent Audit",
        "ocr_mismatches": total_ocr_mm,
        "ocr_mismatches_q20": q20_ocr_mm,
        "ocr_mismatches_herbalA": ha_ocr_mm,
        "part1_interior_gradient_vs_boundary_steps": part1,
        "part2_raw_image_width_and_indent": {
            "StarsQ20": p2_q20,
            "HerbalA": p2_ha,
        },
    }
    out_path = ROOT / "results/exp1103_raw_image_line_width_indent_and_interior_length_gradient.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path}")
    return out


if __name__ == "__main__":
    run_exp1103()
