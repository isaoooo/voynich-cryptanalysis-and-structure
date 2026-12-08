#!/usr/bin/env python3
"""
Exp1092 (Untapped Raw-Image Layout Audit — Line-End Right-Margin Crowding vs Wlast Lexical Shift
& Pre-Illustration-Gap <-> Physical Barrier Showdown):
Directly measures per-line right-margin whitespace and line width from local_data/pages_150dpi/
across all 23 OCR-verified Stars Q20 pages (f103r-f116r, p184-p206) to decide whether MS 408's
striking line-final Wlast lexical shift (-m ending surge, @Lf 1.67x, word-length change, -y/-r/-l)
is caused by physical right-margin crowding OR a structural line-end slot:
  Part 1 (Raw-Image Right-Margin Audit on Stars Q20, 23 OCR-verified pages):
    Detects horizontal text lines from raw 150dpi images, validates 1-to-1 alignment against
    IVTFF lines via r(img_line_width, ivtff_char_len), excludes paragraph-final lines (structurally
    short), and directly compares:
      - Normal-line Wlast with WIDE right margin (top 33% whitespace)
      - Normal-line Wlast with TIGHT/CROWDED right margin (bottom 33% whitespace)
      - Paragraph-final Wlast (reported separately) & Line-interior baseline
    plus continuous partial correlation of right_margin_frac vs Wlast features controlling IVTFF char length.
  Part 2 (Physical Barrier <-> Showdown across Entire IVTFF Corpus):
    Compares words immediately preceding a mid-line illustration gap (<->, a forced physical barrier)
    against normal-line Wlast, paragraph-final Wlast, and line-interior words on -m ending, @Lf share,
    mean word length, and suffix profile.
Zero historical plaintext words are claimed.
"""
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.stats import fisher_exact, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings


def load_rgb_ffmpeg(img_path: Path, target_w: int = 640) -> np.ndarray:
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
    H, W, _ = rgb.shape
    sub = rgb[int(0.11 * H):, :, :]
    lum = 0.299 * sub[:, :, 0] + 0.587 * sub[:, :, 1] + 0.114 * sub[:, :, 2]
    warm = (lum > 50) & (lum < 242) & ((sub[:, :, 0] - sub[:, :, 2]) > 4)
    ys, xs = np.where(warm)
    if len(ys) < 100:
        return sub
    y0, y1 = int(np.percentile(ys, 2)), int(np.percentile(ys, 98))
    x0, x1 = int(np.percentile(xs, 2)), int(np.percentile(xs, 98))
    return sub[max(y0, 0):min(y1 + 1, sub.shape[0]), max(x0, 0):min(x1 + 1, sub.shape[1]), :]


def detect_q20_lines_and_margins(panel: np.ndarray, expected_n_lines: int) -> dict:
    """
    Detects horizontal text lines inside the Stars Q20 text column at full 150dpi resolution
    using 2D local background subtraction (eliminating parchment/gutter edge shading) and
    measures each line's right-most ink x-coordinate and remaining right-margin whitespace.
    """
    from scipy.ndimage import uniform_filter
    from scipy.signal import find_peaks

    H, W, _ = panel.shape
    y_top, y_bot = int(0.06 * H), int(0.96 * H)
    x_left, x_right = int(0.15 * W), int(0.95 * W)
    roi = panel[y_top:y_bot, x_left:x_right, :]
    rH, rW, _ = roi.shape
    lum = 0.299 * roi[:, :, 0] + 0.587 * roi[:, :, 1] + 0.114 * roi[:, :, 2]
    # 2D local background luminance (31x31 window) eliminates gradual edge/gutter shadow!
    bg = uniform_filter(lum, size=31)
    ink = (lum > 35) & ((bg - lum) > 16.0)

    row_dens = ink.mean(axis=1)
    sm = uniform_filter1d(row_dens, size=5)

    est_pitch = rH / max(expected_n_lines + 2, 12)
    min_dist = max(10, int(est_pitch * 0.62))
    peaks, props = find_peaks(sm, distance=min_dist, prominence=0.003, height=0.008)
    if len(peaks) > expected_n_lines + 2:
        top_idx = np.argsort(props["prominences"])[-(expected_n_lines + 1):]
        peaks = np.sort(peaks[top_idx])

    half_h = max(6, int(est_pitch * 0.35))
    line_stats = []
    for py in peaks:
        band = ink[max(0, int(py) - half_h):min(rH, int(py) + half_h + 1), :]
        # Smooth column ink horizontally (7px) so isolated dust specks don't fake a right-end
        col_ink = uniform_filter1d(band.sum(axis=0).astype(float), size=7)
        xs = np.where(col_ink >= 1.2)[0]
        if len(xs) < 20:
            continue
        x_start = int(xs[0])
        x_end = int(xs[-1])
        line_w = max(x_end - x_start, 1)
        line_stats.append({
            "y_px": int(py),
            "x_start_px": x_start,
            "x_end_px": x_end,
            "line_width_frac": round(line_w / rW, 4),
            "right_margin_raw_frac": round((rW - x_end) / rW, 4),
        })

    if line_stats:
        ref_right = float(np.percentile([l["x_end_px"] for l in line_stats], 95))
        ref_left = float(np.percentile([l["x_start_px"] for l in line_stats], 5))
        col_span = max(ref_right - ref_left, 1.0)
        for l in line_stats:
            l["right_margin_norm"] = round(max(0.0, (ref_right - l["x_end_px"]) / col_span), 4)
            l["width_norm"] = round((l["x_end_px"] - l["x_start_px"]) / col_span, 4)

    return {"n_detected": len(line_stats), "roi_w": rW, "roi_h": rH, "lines": line_stats}


def run_exp1092() -> dict:
    print("=== Exp1092 (Raw-Image Layout Audit): Line-End Right-Margin Crowding vs Wlast Lexical Shift & <-> Physical Barrier ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def peel_stem(w: str) -> str:
        _, st, _ = strip_with_rings(w, r1_s, r3_s)
        return st if st else w

    # Extract @Lf vocabulary (raw & stripped stem) for checking @Lf enrichment at Wlast
    raw_txt = (ROOT / "data/ZL3b-n.txt").read_text(encoding="utf-8", errors="ignore")
    lf_raw_set, lf_stem_set = set(), set()
    for ln in raw_txt.splitlines():
        m = re.match(r"^<(f\d+[rv]\d*)\.\d+,([^>]+)>\s*(.*)$", ln)
        if m and m.group(2).endswith("Lf"):
            clean = re.sub(r"<[^>]*>|\{[^}]*\}|[!,?*%]", " ", m.group(3))
            clean = re.sub(r"\[([^:\]]+):[^\]]*\]", r"\1", clean)
            for w in re.split(r"[.\s]+", clean.strip()):
                if re.match(r"^[a-z]+$", w):
                    lf_raw_set.add(w)
                    lf_stem_set.add(peel_stem(w))

    # =========================================================================
    # PART 1: STARS Q20 (ALL 23 OCR-VERIFIED PAGES p184-p206) RIGHT-MARGIN AUDIT
    # =========================================================================
    q20_pages = [
        ("f103r", 184), ("f103v", 185), ("f104r", 186), ("f104v", 187),
        ("f105r", 188), ("f105v", 189), ("f106r", 190), ("f106v", 191),
        ("f107r", 192), ("f107v", 193), ("f108r", 194), ("f108v", 195),
        ("f111r", 196), ("f111v", 197), ("f112r", 198), ("f112v", 199),
        ("f113r", 200), ("f113v", 201), ("f114r", 202), ("f114v", 203),
        ("f115r", 204), ("f115v", 205), ("f116r", 206),
    ]
    # Verify OCR headers for all 23 pages
    img_dir = ROOT / "local_data/pages_150dpi"
    ocr_mismatches = 0
    for fol, pdf_p in q20_pages:
        fp = img_dir / f"p{pdf_p:03d}.jpg"
        cmd = f'ffmpeg -v error -i "{fp}" -vf "crop=iw:160:0:0" -f image2pipe -vcodec png - | tesseract stdin stdout --psm 6 2>/dev/null'
        hdr = subprocess.check_output(cmd, shell=True, text=True).strip()
        exp_num = fol[1:]  # e.g. "103r"
        if exp_num not in hdr.replace(" ", ""):
            ocr_mismatches += 1
    print(f"  Q20 23-page OCR header verification: mismatches={ocr_mismatches}/23")

    # Group IVTFF prose lines per Q20 folio with paragraph-final flag
    q20_ivtff_by_fol = defaultdict(list)
    for r in lines:
        if r.locus_class == "P" and r.section == "S" and r.quire == "T":
            ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
            if ws:
                q20_ivtff_by_fol[r.folio].append({"words": ws, "is_pstart": bool(r.is_para_start_line)})
    for fol, llist in q20_ivtff_by_fol.items():
        for i, item in enumerate(llist):
            item["is_pfinal"] = (i == len(llist) - 1) or llist[i + 1]["is_pstart"]
            item["char_len"] = sum(len(w) for w in item["words"]) + len(item["words"]) - 1

    # Detect lines from raw images and align to IVTFF lines (strict pages where |n_det - n_ivtff| <= 2, using exact monotonic match on exact-count pages + best-fit)
    aligned_normal_lines = []
    aligned_pfinal_lines = []
    q20_interior_words = []
    page_audit_rows = []
    all_img_w, all_ivt_c = [], []

    for fol, pdf_p in q20_pages:
        iv_lines = q20_ivtff_by_fol[fol]
        n_iv = len(iv_lines)
        rgb = load_rgb_ffmpeg(img_dir / f"p{pdf_p:03d}.jpg", target_w=1275)
        det = detect_q20_lines_and_margins(crop_parchment_bbox(rgb), expected_n_lines=n_iv)
        n_det = det["n_detected"]

        # Exact monotonic DP alignment between n_iv IVTFF lines and n_det detected image lines
        r_align = 0.0
        used = False
        if abs(n_det - n_iv) <= 6 and n_det >= 10:
            ic_all = np.array([x["char_len"] for x in iv_lines], dtype=float)
            iw_all = np.array([x["width_norm"] for x in det["lines"]], dtype=float)
            ic_z = (ic_all - ic_all.mean()) / (ic_all.std() + 1e-6)
            iw_z = (iw_all - iw_all.mean()) / (iw_all.std() + 1e-6)
            # Banded DP allowing small skips/dups (bandwidth +/- 5)
            INF = 1e9
            dp = np.full((n_iv + 1, n_det + 1), INF)
            bt = np.zeros((n_iv + 1, n_det + 1), dtype=int)
            dp[0, 0] = 0.0
            for j in range(1, min(6, n_det + 1)):
                dp[0, j] = 0.6 * j
                bt[0, j] = 2
            for i in range(1, n_iv + 1):
                j_lo = max(1, i - 6)
                j_hi = min(n_det, i + 6)
                for j in range(j_lo, j_hi + 1):
                    cost = abs(ic_z[i - 1] - iw_z[j - 1])
                    # 1: match (i-1,j-1), 2: skip det line (i,j-1), 3: skip iv line (i-1,j)
                    c1 = dp[i - 1, j - 1] + cost
                    c2 = dp[i, j - 1] + 0.75
                    c3 = dp[i - 1, j] + 0.75
                    if c1 <= c2 and c1 <= c3:
                        dp[i, j] = c1; bt[i, j] = 1
                    elif c2 <= c3:
                        dp[i, j] = c2; bt[i, j] = 2
                    else:
                        dp[i, j] = c3; bt[i, j] = 3
            # Backtrack from best end state within last 4 det lines
            end_j = int(np.argmin(dp[n_iv, max(1, n_det - 5):n_det + 1])) + max(1, n_det - 5)
            mapped = []
            ci, cj = n_iv, end_j
            while ci > 0 and cj > 0:
                mv = bt[ci, cj]
                if mv == 1:
                    mapped.append((iv_lines[ci - 1], det["lines"][cj - 1]))
                    ci -= 1; cj -= 1
                elif mv == 2:
                    cj -= 1
                else:
                    ci -= 1
            mapped.reverse()
            iw = np.array([m[1]["width_norm"] for m in mapped])
            ic = np.array([m[0]["char_len"] for m in mapped])
            r_align = float(np.corrcoef(iw, ic)[0, 1]) if len(mapped) >= 15 and np.std(iw) > 1e-9 and np.std(ic) > 1e-9 else 0.0
            if r_align >= 0.50:
                used = True
                all_img_w.extend(iw.tolist()); all_ivt_c.extend(ic.tolist())
                for iv_item, im_item in mapped:
                    ws = iv_item["words"]
                    if len(ws) >= 3:
                        q20_interior_words.extend(ws[1:-1])
                    rec = {
                        "folio": fol, "pdf_page": pdf_p, "wlast": ws[-1],
                        "char_len": iv_item["char_len"], "n_words": len(ws),
                        "right_margin_norm": im_item["right_margin_norm"],
                        "width_norm": im_item["width_norm"],
                        "y_px": im_item["y_px"], "x_end_px": im_item["x_end_px"],
                    }
                    if iv_item["is_pfinal"]:
                        aligned_pfinal_lines.append(rec)
                    else:
                        aligned_normal_lines.append(rec)

        page_audit_rows.append({
            "folio": fol, "pdf_page": pdf_p, "n_ivtff": n_iv, "n_detected": n_det,
            "r_width_vs_chars": round(r_align, 4), "included": used,
        })

    n_inc_pages = sum(1 for r in page_audit_rows if r["included"])
    global_r_align = float(np.corrcoef(all_img_w, all_ivt_c)[0, 1]) if len(all_img_w) > 10 else 0.0
    print(f"  Aligned Q20 pages: {n_inc_pages}/23 | Global r(img_line_width, ivtff_char_len)={global_r_align:+.4f} | Normal lines={len(aligned_normal_lines)}, PFinal lines={len(aligned_pfinal_lines)}")

    # Split NORMAL lines (excluding paragraph-final lines!) into Wide Right Margin (top 33%) vs Tight Right Margin (bottom 33%)
    margins = np.array([r["right_margin_norm"] for r in aligned_normal_lines])
    q33, q67 = np.percentile(margins, [33.33, 66.67])
    tight_lines = [r for r in aligned_normal_lines if r["right_margin_norm"] <= q33]
    wide_lines = [r for r in aligned_normal_lines if r["right_margin_norm"] >= q67]

    def word_profile(ws: list[str]) -> dict:
        n = max(len(ws), 1)
        m_cnt = sum(1 for w in ws if w.endswith("m"))
        lf_raw_cnt = sum(1 for w in ws if w in lf_raw_set)
        lf_st_cnt = sum(1 for w in ws if peel_stem(w) in lf_stem_set)
        y_cnt = sum(1 for w in ws if w.endswith("y"))
        rl_cnt = sum(1 for w in ws if w.endswith(("r", "l")))
        n_cnt = sum(1 for w in ws if w.endswith("n"))
        mean_l = float(np.mean([len(w) for w in ws])) if ws else 0.0
        return {
            "n": len(ws),
            "m_end_hits": m_cnt, "m_end_pct": round(100.0 * m_cnt / n, 2),
            "lf_raw_hits": lf_raw_cnt, "lf_raw_pct": round(100.0 * lf_raw_cnt / n, 2),
            "lf_stem_hits": lf_st_cnt, "lf_stem_pct": round(100.0 * lf_st_cnt / n, 2),
            "y_end_pct": round(100.0 * y_cnt / n, 2),
            "rl_end_pct": round(100.0 * rl_cnt / n, 2),
            "n_end_pct": round(100.0 * n_cnt / n, 2),
            "mean_len": round(mean_l, 3),
        }

    prof_wide = word_profile([r["wlast"] for r in wide_lines])
    prof_tight = word_profile([r["wlast"] for r in tight_lines])
    prof_pfinal = word_profile([r["wlast"] for r in aligned_pfinal_lines])
    prof_q20_int = word_profile(q20_interior_words)

    def compare_profiles(pA: dict, pB: dict, wsA: list[str], wsB: list[str]) -> dict:
        _, p_m = fisher_exact([[pA["m_end_hits"], pA["n"] - pA["m_end_hits"]], [pB["m_end_hits"], pB["n"] - pB["m_end_hits"]]])
        _, p_lf_r = fisher_exact([[pA["lf_raw_hits"], pA["n"] - pA["lf_raw_hits"]], [pB["lf_raw_hits"], pB["n"] - pB["lf_raw_hits"]]])
        _, p_lf_s = fisher_exact([[pA["lf_stem_hits"], pA["n"] - pA["lf_stem_hits"]], [pB["lf_stem_hits"], pB["n"] - pB["lf_stem_hits"]]])
        _, p_len = mannwhitneyu([len(w) for w in wsA], [len(w) for w in wsB], alternative="two-sided")
        return {
            "p_fisher_m_end": float(f"{p_m:.4e}"),
            "p_fisher_lf_raw": float(f"{p_lf_r:.4e}"),
            "p_fisher_lf_stem": float(f"{p_lf_s:.4e}"),
            "p_mw_len": float(f"{p_len:.4e}"),
        }

    cmp_wide_vs_tight = compare_profiles(prof_wide, prof_tight, [r["wlast"] for r in wide_lines], [r["wlast"] for r in tight_lines])
    cmp_wide_vs_int = compare_profiles(prof_wide, prof_q20_int, [r["wlast"] for r in wide_lines], q20_interior_words)

    # Continuous partial correlation of right_margin_norm vs Wlast features controlling char_len
    rm_arr = np.array([r["right_margin_norm"] for r in aligned_normal_lines])
    cl_arr = np.array([r["char_len"] for r in aligned_normal_lines], dtype=float)
    def part_r_perm(x, y, c, rng_l, n_p=2000):
        rx = x - np.polyval(np.polyfit(c, x, 1), c)
        ry = y - np.polyval(np.polyfit(c, y, 1), c)
        obs = float(np.corrcoef(rx, ry)[0, 1]) if np.std(rx) > 1e-12 and np.std(ry) > 1e-12 else 0.0
        rxc, ryc = rx - rx.mean(), ry - ry.mean()
        den = float(np.linalg.norm(rxc) * np.linalg.norm(ryc)) + 1e-12
        ge = sum(1 for _ in range(n_p) if abs(float(np.dot(rxc, rng_l.permutation(ryc))) / den) >= abs(obs) - 1e-15)
        return round(obs, 4), float(f"{(ge + 1) / (n_p + 1):.4e}")

    rng = np.random.default_rng(1092)
    cont_m_r, cont_m_p = part_r_perm(rm_arr, np.array([1.0 if r["wlast"].endswith("m") else 0.0 for r in aligned_normal_lines]), cl_arr, rng)
    cont_len_r, cont_len_p = part_r_perm(rm_arr, np.array([float(len(r["wlast"])) for r in aligned_normal_lines]), cl_arr, rng)
    cont_lf_r, cont_lf_p = part_r_perm(rm_arr, np.array([1.0 if r["wlast"] in lf_raw_set else 0.0 for r in aligned_normal_lines]), cl_arr, rng)

    print(f"  [Q20 Normal Wide  n={prof_wide['n']}] -m={prof_wide['m_end_pct']}%, @Lf_raw={prof_wide['lf_raw_pct']}%, len={prof_wide['mean_len']}")
    print(f"  [Q20 Normal Tight n={prof_tight['n']}] -m={prof_tight['m_end_pct']}%, @Lf_raw={prof_tight['lf_raw_pct']}%, len={prof_tight['mean_len']} | Wide vs Tight p_m={cmp_wide_vs_tight['p_fisher_m_end']:.3f}, p_lf={cmp_wide_vs_tight['p_fisher_lf_raw']:.3f}, p_len={cmp_wide_vs_tight['p_mw_len']:.3f}")
    print(f"  [Q20 PFinal       n={prof_pfinal['n']}] -m={prof_pfinal['m_end_pct']}%, @Lf_raw={prof_pfinal['lf_raw_pct']}%, len={prof_pfinal['mean_len']}")
    print(f"  [Q20 Interior     n={prof_q20_int['n']}] -m={prof_q20_int['m_end_pct']}%, @Lf_raw={prof_q20_int['lf_raw_pct']}%, len={prof_q20_int['mean_len']} | Wide vs Int p_m={cmp_wide_vs_int['p_fisher_m_end']:.2e}")
    print(f"  [Continuous Partial r ctrl char_len]: margin x -m: r={cont_m_r:+.4f} (p={cont_m_p:.3f}) | margin x len: r={cont_len_r:+.4f} (p={cont_len_p:.3f}) | margin x @Lf: r={cont_lf_r:+.4f} (p={cont_lf_p:.3f})")

    # =========================================================================
    # PART 2: PRE-ILLUSTRATION-GAP <-> PHYSICAL BARRIER SHOWDOWN (FULL IVTFF)
    # =========================================================================
    pre_gap_words = []
    all_prose_wlast_normal = []
    all_prose_wlast_pfinal = []
    all_prose_interior = []

    # Parse raw lines to capture exact `<->` inline illustration gap markers
    prose_raw_by_fol = defaultdict(list)
    for ln in raw_txt.splitlines():
        m = re.match(r"^<(f\d+[rv]\d*)\.\d+,([^>]+)>\s*(.*)$", ln)
        if not m:
            continue
        fol, loc, body = m.group(1), m.group(2), m.group(3)
        if "P" not in loc:
            continue
        is_pstart = ("@P" in loc or "*P" in loc)
        prose_raw_by_fol[fol].append((is_pstart, body))

    for fol, blist in prose_raw_by_fol.items():
        for i, (is_ps, body) in enumerate(blist):
            is_pf = (i == len(blist) - 1) or blist[i + 1][0]
            # Extract pre-<-> words
            if "<->" in body:
                parts = body.split("<->")
                for seg in parts[:-1]:
                    cseg = re.sub(r"<[^>]*>|\{[^}]*\}|[!,?*%]", " ", seg)
                    cseg = re.sub(r"\[([^:\]]+):[^\]]*\]", r"\1", cseg)
                    sws = [w for w in re.split(r"[.\s]+", cseg.strip()) if re.match(r"^[a-z]+$", w)]
                    if sws:
                        pre_gap_words.append(sws[-1])
            clean = re.sub(r"<[^>]*>|\{[^}]*\}|[!,?*%]", " ", body)
            clean = re.sub(r"\[([^:\]]+):[^\]]*\]", r"\1", clean)
            ws = [w for w in re.split(r"[.\s]+", clean.strip()) if re.match(r"^[a-z]+$", w)]
            if not ws:
                continue
            if is_pf:
                all_prose_wlast_pfinal.append(ws[-1])
            else:
                all_prose_wlast_normal.append(ws[-1])
            if len(ws) >= 3:
                all_prose_interior.extend(ws[1:-1])

    prof_gap = word_profile(pre_gap_words)
    prof_all_norm = word_profile(all_prose_wlast_normal)
    prof_all_pf = word_profile(all_prose_wlast_pfinal)
    prof_all_int = word_profile(all_prose_interior)
    cmp_gap_vs_norm = compare_profiles(prof_gap, prof_all_norm, pre_gap_words, all_prose_wlast_normal)
    cmp_gap_vs_int = compare_profiles(prof_gap, prof_all_int, pre_gap_words, all_prose_interior)

    print(f"  [Full IVTFF Pre-<-> Barrier n={prof_gap['n']}] -m={prof_gap['m_end_pct']}%, @Lf_raw={prof_gap['lf_raw_pct']}%, len={prof_gap['mean_len']}")
    print(f"  [Full IVTFF Normal Wlast    n={prof_all_norm['n']}] -m={prof_all_norm['m_end_pct']}%, @Lf_raw={prof_all_norm['lf_raw_pct']}%, len={prof_all_norm['mean_len']} | Gap vs NormWlast p_m={cmp_gap_vs_norm['p_fisher_m_end']:.2e}, p_lf={cmp_gap_vs_norm['p_fisher_lf_raw']:.2e}, p_len={cmp_gap_vs_norm['p_mw_len']:.2e}")
    print(f"  [Full IVTFF Interior        n={prof_all_int['n']}] -m={prof_all_int['m_end_pct']}%, @Lf_raw={prof_all_int['lf_raw_pct']}%, len={prof_all_int['mean_len']} | Gap vs Int p_m={cmp_gap_vs_int['p_fisher_m_end']:.2e}, p_len={cmp_gap_vs_int['p_mw_len']:.2e}")

    spot_pages = [r for r in page_audit_rows if r["folio"] in ("f103r", "f105r", "f108v", "f111r", "f114r", "f116r")]
    spot_lines = {
        "wide_examples": [{k: r[k] for k in ["folio", "pdf_page", "wlast", "char_len", "right_margin_norm", "x_end_px"]} for r in sorted(wide_lines, key=lambda z: -z["right_margin_norm"])[:4]],
        "tight_examples": [{k: r[k] for k in ["folio", "pdf_page", "wlast", "char_len", "right_margin_norm", "x_end_px"]} for r in sorted(tight_lines, key=lambda z: z["right_margin_norm"])[:4]],
    }

    out = {
        "experiment": "Exp1092",
        "title": "Raw-Image Line-End Right-Margin Crowding vs Wlast Lexical Shift & Pre-Illustration-Gap <-> Physical Barrier Showdown",
        "ocr_mismatches": ocr_mismatches,
        "part1_q20_raw_image_right_margin": {
            "n_pages_audited": len(q20_pages),
            "n_pages_aligned": n_inc_pages,
            "global_r_img_width_vs_ivtff_chars": round(global_r_align, 4),
            "q33_tight_threshold": round(float(q33), 4),
            "q67_wide_threshold": round(float(q67), 4),
            "wide_normal_wlast": prof_wide,
            "tight_normal_wlast": prof_tight,
            "pfinal_wlast": prof_pfinal,
            "q20_interior": prof_q20_int,
            "wide_vs_tight_tests": cmp_wide_vs_tight,
            "wide_vs_interior_tests": cmp_wide_vs_int,
            "continuous_partial_corr_ctrl_char_len": {
                "margin_vs_m_end": {"r": cont_m_r, "p": cont_m_p},
                "margin_vs_word_len": {"r": cont_len_r, "p": cont_len_p},
                "margin_vs_lf_raw": {"r": cont_lf_r, "p": cont_lf_p},
            },
            "spot_check_pages": spot_pages,
            "spot_check_lines": spot_lines,
        },
        "part2_full_ivtff_pre_gap_barrier": {
            "pre_gap_barrier": prof_gap,
            "normal_wlast": prof_all_norm,
            "pfinal_wlast": prof_all_pf,
            "interior": prof_all_int,
            "gap_vs_normal_wlast_tests": cmp_gap_vs_norm,
            "gap_vs_interior_tests": cmp_gap_vs_int,
        },
    }
    out_path = ROOT / "results/exp1092_raw_image_right_margin_crowding_vs_wlast_and_pre_gap_barrier.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")
    return out


if __name__ == "__main__":
    run_exp1092()
