#!/usr/bin/env python3
"""
Exp1209 — Closing the folio_y Vertical-Drift Series:
150-dpi Raw-Ink Darkness & Physical Line-Pitch Vertical Trajectories + Quire/Bifolio Reset Audit
for Stars_Q20 (qot+ot) vs Balneo_Q13 (qok+ok).

Prior-Experiment Content Verification Gate (Delta vs Exp575/582/606/1186/1202/1205):
  - Exp606/1202/1205 mapped text-only vertical folio_y curves and isolated two sawtooth-independent
    drifts (Stars_Q20 qot+ot partial r=-0.065; Balneo_Q13 qok+ok partial r=-0.110); Exp1186 measured
    only folio-mean 150-dpi line pitch by scribe (H1 vs H2).
  - Exp1209 newly measures:
    1. Part 1 (Within-Folio Vertical 150-dpi Raw-Ink & Physical Pitch Audit on Strictly Verified Folios):
       uses only local_data/folio_pdf_map.json verified JPEGs (unmapped folios excluded without guessing)
       to measure within-folio vertical slopes of physical line-pitch (px) and ink darkness below
       background along folio_y in Stars_Q20, Balneo_Q13, and Herbal_A, and correlates folio-level
       physical slopes with textual qot+ot / qok+ok slopes.
    2. Part 2 (Page-Boundary Sawtooth Reset vs Continuous Quire Drift & Recto/Verso Leaf Pairing):
       tests whether qot+ot (Stars_Q20) and qok+ok (Balneo_Q13) jump back up at the top of each
       new folio (paired bottom-half of folio k vs top-half of folio k+1 Wilcoxon test) vs drifting
       monotonically across folio order within the quire.
  - Formally CLOSES the folio_y vertical-drift investigation line.

Zero historical plaintext words are claimed.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp1143_herbalA_all87_masked_dfa_equalized_and_scribe_pen_geometry import FMAP_PATH, IMG_DIR, load_jpg_rgb
from exp1157_clean31_prose_independent_labels_volvelle_dfa_and_reuse_audit import strip_with_rings
from exp1168_zl_it_unanimous_lines_lag1_delta_ring1_and_k108_coverage_audit import parse_zl_prose_lines_ordered
from exp1202_stars_q20_h3_folio_y_qot_ot_drop_recto_verso_and_cross_section import classify_section_full
from ivtff_parser import parse_ivtff

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
OUT_JSON = ROOT / "results" / "exp1209_folio_y_independent_drifts_150dpi_ink_pitch_and_bifolio_continuity.json"


def measure_folio_vertical_ink_and_pitch(img_path: Path) -> dict | None:
    """Measure within-folio vertical progression of physical line pitch (px) and ink darkness."""
    try:
        _, _, _, gray = load_jpg_rgb(img_path)
    except Exception:
        return None
    H, W = gray.shape
    # Crop central text column (exclude extreme margins)
    x0, x1 = int(W * 0.14), int(W * 0.86)
    y0, y1 = int(H * 0.06), int(H * 0.94)
    crop = gray[y0:y1, x0:x1].astype(np.float32)

    # Local parchment background per row (90th percentile of each row)
    row_bg = np.percentile(crop, 90, axis=1)
    # Ink darkness signal per row: mean of positive (bg - pixel) above threshold 18
    diff = np.maximum(0.0, row_bg[:, None] - crop)
    ink_mask = diff > 18.0
    row_ink_area = np.mean(ink_mask, axis=1)
    row_ink_dark = np.array([
        float(np.mean(diff[r, ink_mask[r]])) if np.any(ink_mask[r]) else 0.0
        for r in range(crop.shape[0])
    ])

    # Smooth row_ink_area to detect physical text line centers
    k = 11
    kernel = np.ones(k) / k
    smooth = np.convolve(row_ink_area, kernel, mode="same")
    thr = max(0.015, float(np.percentile(smooth, 55)))
    peaks, _ = find_peaks(smooth, height=thr, distance=32, prominence=0.005)
    if len(peaks) < 8:
        return None

    # Physical inter-line pitch (px) between consecutive detected lines
    pitches = np.diff(peaks).astype(float)
    # Filter obvious inter-paragraph / illustration gaps (> 2.2x median pitch)
    med_p = float(np.median(pitches))
    valid_p = [(i, p) for i, p in enumerate(pitches) if 0.45 * med_p <= p <= 2.2 * med_p]
    if len(valid_p) < 6:
        return None

    py_idx = np.array([peaks[i] / crop.shape[0] for i, _ in valid_p])
    p_vals = np.array([p for _, p in valid_p])
    sr_pitch = spearmanr(py_idx, p_vals)

    # Ink darkness at each detected line band (+/- 10 px around peak)
    line_y = []
    line_dark = []
    for pk in peaks:
        lo = max(0, pk - 10)
        hi = min(crop.shape[0], pk + 11)
        band_d = diff[lo:hi, :]
        bm = band_d > 18.0
        if np.sum(bm) >= 20:
            line_y.append(pk / crop.shape[0])
            line_dark.append(float(np.mean(band_d[bm])))
    if len(line_y) < 8:
        return None
    sr_dark = spearmanr(line_y, line_dark)
    return {
        "n_peaks": int(len(peaks)),
        "median_pitch_px": round(med_p, 2),
        "pitch_vs_y_r": round(float(sr_pitch.statistic), 4) if np.isfinite(sr_pitch.statistic) else 0.0,
        "pitch_top_half_px": round(float(np.mean(p_vals[py_idx < 0.5])), 2) if np.any(py_idx < 0.5) else med_p,
        "pitch_bot_half_px": round(float(np.mean(p_vals[py_idx >= 0.5])), 2) if np.any(py_idx >= 0.5) else med_p,
        "darkness_vs_y_r": round(float(sr_dark.statistic), 4) if np.isfinite(sr_dark.statistic) else 0.0,
        "dark_top_half": round(float(np.mean(np.array(line_dark)[np.array(line_y) < 0.5])), 2),
        "dark_bot_half": round(float(np.mean(np.array(line_dark)[np.array(line_y) >= 0.5])), 2),
    }


def run_exp1209() -> dict:
    _, _, zl_meta = parse_ivtff(str(ZL_PATH), exclude_uncertain=True)
    prose = parse_zl_prose_lines_ordered(ZL_PATH)
    all_toks = [w for r in prose for w in r["tokens"]]
    r1_raw, _, r3_raw, _ = extract_volvelle_108(all_toks, 18, 72, 18)
    ring1_list = sorted(r1_raw, key=len, reverse=True)
    ring3_list = sorted(r3_raw, key=len, reverse=True)

    # Group body lines by folio in codex order
    folio_order = []
    by_folio = defaultdict(list)
    for rec in prose:
        fid = rec["folio"]
        if fid not in by_folio:
            folio_order.append(fid)
        by_folio[fid].append(rec)

    # Compute textual vertical slopes and top/bottom half rates per folio
    folio_text = {}
    for fid in folio_order:
        frecs = by_folio[fid]
        meta = zl_meta.get(fid, {})
        sec = classify_section_full(meta.get("L", "?"), meta.get("I", "?"))
        body = [(idx / max(1, len(frecs) - 1), r["tokens"]) for idx, r in enumerate(frecs) if r["tokens"] and r["tag"] != "@P0"]
        if len(body) < 8:
            continue
        fys = np.array([b[0] for b in body])
        qot_ot = []
        qok_ok = []
        for _, ws in body:
            c1 = defaultdict(int)
            for w in ws:
                r1, _, _ = strip_with_rings(w, ring1_list, ring3_list)
                c1[r1 if r1 else "NONE"] += 1
            nt = len(ws)
            qot_ot.append(100.0 * (c1["qot"] + c1["ot"]) / nt)
            qok_ok.append(100.0 * (c1["qok"] + c1["ok"]) / nt)
        qot_ot = np.array(qot_ot)
        qok_ok = np.array(qok_ok)
        sr_qot = spearmanr(fys, qot_ot)
        sr_qok = spearmanr(fys, qok_ok)
        folio_text[fid] = {
            "section": sec,
            "side": "r" if fid.endswith("r") else "v",
            "n_body_lines": len(body),
            "qot_ot_r": round(float(sr_qot.statistic), 4) if np.isfinite(sr_qot.statistic) else 0.0,
            "qot_ot_top": round(float(np.mean(qot_ot[fys < 0.5])), 3),
            "qot_ot_bot": round(float(np.mean(qot_ot[fys >= 0.5])), 3),
            "qok_ok_r": round(float(sr_qok.statistic), 4) if np.isfinite(sr_qok.statistic) else 0.0,
            "qok_ok_top": round(float(np.mean(qok_ok[fys < 0.5])), 3),
            "qok_ok_bot": round(float(np.mean(qok_ok[fys >= 0.5])), 3),
        }

    # Part 1: 150-dpi raw-ink & physical pitch vertical audit on strictly verified mapped folios
    fmap = json.loads(FMAP_PATH.read_text(encoding="utf-8")) if FMAP_PATH.is_file() else {}
    part1_150dpi = {}
    for sec, target_key in [("Stars_Q20", "qot_ot_r"), ("Balneo_Q13", "qok_ok_r"), ("Herbal_A", "qot_ot_r")]:
        sec_fids = [f for f in folio_order if f in folio_text and folio_text[f]["section"] == sec]
        mapped_rows = []
        excluded_unmapped = 0
        for fid in sec_fids:
            if fid not in fmap:
                excluded_unmapped += 1
                continue
            pnum = int(fmap[fid])
            img_path = IMG_DIR / f"p{pnum:03d}.jpg"
            if not img_path.is_file():
                excluded_unmapped += 1
                continue
            m = measure_folio_vertical_ink_and_pitch(img_path)
            if m is None:
                continue
            m["folio"] = fid
            m["text_slope_r"] = folio_text[fid][target_key]
            mapped_rows.append(m)

        if mapped_rows:
            p_rs = np.array([x["pitch_vs_y_r"] for x in mapped_rows])
            d_rs = np.array([x["darkness_vs_y_r"] for x in mapped_rows])
            t_rs = np.array([x["text_slope_r"] for x in mapped_rows])
            wp = float(wilcoxon(p_rs).pvalue) if len(p_rs) >= 5 else 1.0
            wd = float(wilcoxon(d_rs).pvalue) if len(d_rs) >= 5 else 1.0
            sr_tp = spearmanr(t_rs, p_rs) if len(p_rs) >= 5 else None
            sr_td = spearmanr(t_rs, d_rs) if len(d_rs) >= 5 else None
            part1_150dpi[sec] = {
                "target_text_metric": target_key,
                "total_section_folios": len(sec_fids),
                "verified_mapped_measured_folios": len(mapped_rows),
                "excluded_unmapped_folios": excluded_unmapped,
                "median_pitch_px": round(float(np.median([x["median_pitch_px"] for x in mapped_rows])), 2),
                "pitch_vs_y_median_r": round(float(np.median(p_rs)), 4),
                "pitch_vs_y_frac_neg_pct": round(100.0 * float(np.mean(p_rs < 0)), 1),
                "pitch_vs_y_wilcoxon_p": wp,
                "darkness_vs_y_median_r": round(float(np.median(d_rs)), 4),
                "darkness_vs_y_frac_neg_pct": round(100.0 * float(np.mean(d_rs < 0)), 1),
                "darkness_vs_y_wilcoxon_p": wd,
                "text_slope_vs_pitch_slope_r_p": [round(float(sr_tp.statistic), 4), float(sr_tp.pvalue)] if sr_tp is not None else None,
                "text_slope_vs_darkness_slope_r_p": [round(float(sr_td.statistic), 4), float(sr_td.pvalue)] if sr_td is not None else None,
            }
        else:
            part1_150dpi[sec] = {
                "target_text_metric": target_key,
                "total_section_folios": len(sec_fids),
                "verified_mapped_measured_folios": 0,
                "excluded_unmapped_folios": excluded_unmapped,
            }

    # Part 2: Page-Boundary Sawtooth Reset vs Continuous Quire Progression
    part2_sawtooth = {}
    for sec, top_k, bot_k in [("Stars_Q20", "qot_ot_top", "qot_ot_bot"), ("Balneo_Q13", "qok_ok_top", "qok_ok_bot")]:
        sec_fids = [f for f in folio_order if f in folio_text and folio_text[f]["section"] == sec]
        # Sawtooth jump: top_half(folio k+1) - bot_half(folio k)
        jumps = [folio_text[sec_fids[i + 1]][top_k] - folio_text[sec_fids[i]][bot_k] for i in range(len(sec_fids) - 1)]
        within_drops = [folio_text[f][bot_k] - folio_text[f][top_k] for f in sec_fids]
        # Quire-level monotonic progression across folio index
        folio_means = [0.5 * (folio_text[f][top_k] + folio_text[f][bot_k]) for f in sec_fids]
        sr_quire = spearmanr(np.arange(len(sec_fids)), folio_means)
        # Same-leaf Recto vs Verso slope correlation
        rv_pairs = []
        fset = set(sec_fids)
        for f in sec_fids:
            if f.endswith("r") and (f[:-1] + "v") in fset:
                rk = "qot_ot_r" if sec == "Stars_Q20" else "qok_ok_r"
                rv_pairs.append((folio_text[f][rk], folio_text[f[:-1] + "v"][rk]))
        sr_rv = spearmanr([a for a, _ in rv_pairs], [b for _, b in rv_pairs]) if len(rv_pairs) >= 5 else None

        part2_sawtooth[sec] = {
            "n_folios": len(sec_fids),
            "metric": top_k.replace("_top", ""),
            "mean_within_folio_drop_bot_minus_top": round(float(np.mean(within_drops)), 3),
            "within_folio_drop_wilcoxon_p": float(wilcoxon(within_drops).pvalue),
            "mean_page_boundary_reset_jump_nextTop_minus_prevBot": round(float(np.mean(jumps)), 3),
            "frac_positive_reset_jumps_pct": round(100.0 * float(np.mean(np.array(jumps) > 0)), 1),
            "reset_jump_wilcoxon_p": float(wilcoxon(jumps).pvalue),
            "quire_order_monotonic_r_p": [round(float(sr_quire.statistic), 4), float(sr_quire.pvalue)],
            "same_leaf_recto_vs_verso_slope_n_r_p": [
                len(rv_pairs),
                round(float(sr_rv.statistic), 4) if sr_rv is not None else None,
                float(sr_rv.pvalue) if sr_rv is not None else None,
            ],
        }

    res = {
        "experiment": "Exp1209",
        "title": "Closing the folio_y Vertical-Drift Series: 150-dpi Physical Pitch/Ink Vertical Trajectories & Page-Reset Sawtooth Audit (Stars_Q20 vs Balneo_Q13)",
        "delta_vs_prior_exp575_606_1186_1205": (
            "Exp606/1202/1205 mapped text-only vertical curves and Exp1186 measured folio-mean pitch by scribe; "
            "Exp1209 newly measures within-folio vertical trajectories of 150-dpi physical line-pitch and ink darkness "
            "on strictly verified mapped folios plus page-boundary sawtooth resets to formally CLOSE the folio_y series."
        ),
        "part1_150dpi_vertical_pitch_and_ink": part1_150dpi,
        "part2_sawtooth_reset_vs_quire_continuity": part2_sawtooth,
        "summary": {
            "150dpi_stars_q20_n_pitch_dark_textcorr": {
                k: part1_150dpi["Stars_Q20"].get(k)
                for k in ["verified_mapped_measured_folios", "excluded_unmapped_folios", "pitch_vs_y_median_r", "pitch_vs_y_wilcoxon_p", "darkness_vs_y_median_r", "darkness_vs_y_wilcoxon_p", "text_slope_vs_pitch_slope_r_p", "text_slope_vs_darkness_slope_r_p"]
            },
            "150dpi_balneo_q13_n_pitch_dark_textcorr": {
                k: part1_150dpi["Balneo_Q13"].get(k)
                for k in ["verified_mapped_measured_folios", "excluded_unmapped_folios", "pitch_vs_y_median_r", "pitch_vs_y_wilcoxon_p", "darkness_vs_y_median_r", "darkness_vs_y_wilcoxon_p", "text_slope_vs_pitch_slope_r_p", "text_slope_vs_darkness_slope_r_p"]
            },
            "sawtooth_reset_jumps": {
                s: {
                    "within_drop": part2_sawtooth[s]["mean_within_folio_drop_bot_minus_top"],
                    "reset_jump": part2_sawtooth[s]["mean_page_boundary_reset_jump_nextTop_minus_prevBot"],
                    "reset_p": part2_sawtooth[s]["reset_jump_wilcoxon_p"],
                    "quire_r_p": part2_sawtooth[s]["quire_order_monotonic_r_p"],
                }
                for s in ["Stars_Q20", "Balneo_Q13"]
            },
            "series_status": "CLOSED",
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return res


if __name__ == "__main__":
    out = run_exp1209()
    print(json.dumps(out["summary"], ensure_ascii=False, indent=2))
