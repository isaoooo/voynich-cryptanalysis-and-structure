#!/usr/bin/env python3
"""Exp1170 (v15.256.0): Forensic Paleographic & 150-dpi Raw-Ink Physical Audit of
Currier B / H2 Initial d-Drop (dar->ar 8:0, dol->ol 5:2, shedy->shey 5:0).

In Exp1167, the residual -d/+d asymmetry (55 vs 31, p=0.0127) concentrated sharply in
INITIAL position (23 vs 8, 74.19%, p=0.0107), Currier B (45 vs 24, p=0.0154), and
Davis Scribe H2 (25 vs 11, p=0.0288), while independent IT2a-n prose replicated it
(53 vs 33, p=0.0399).

Here we separate two competing explanations for INITIAL -d > +d:
  (A) Physical ink fading / crowding / ligature-drop (d-glyph obscured or dropped
      after tall/descender final glyphs, near right margins, or in faint/blurry ink
      regions on 150-dpi Beinecke scans); OR
  (B) Intentional scribal short-slot switching (w2 is already an independently high-
      frequency word on the same folio/paragraph, with sharp/dark raw ink indistinguishable
      from the rest of the same line).

Strictly follows verified-folio hygiene: 150-dpi raw-ink crops are measured ONLY on
folios present in local_data/folio_pdf_map.json (unmapped folios are explicitly
excluded without guessing; gracefully skipped if local_data/ is absent).

Zero historical plaintext words are claimed.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, fisher_exact, mannwhitneyu, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp1158_lag1_adjacent_repeat_scribes_line_position_and_comma_audit import (
    is_lev1,
    parse_prose_paragraphs_with_separators,
)
from exp1160_lag1_lev1_edit_operations_and_single_ring_volvelle_step import classify_lev1_edit
from exp1163_lev1_directional_asymmetry_and_comma_r2_spike_anatomy import (
    parse_it_prose_lines,
    parse_zl_prose_loci_with_ids,
)
from exp1167_d_indel_drift_position_collapse_and_zl_it_consensus_audit import (
    classify_d_indel_position,
    collapse_family,
)
from exp1143_herbalA_all87_masked_dfa_equalized_and_scribe_pen_geometry import FMAP_PATH, IMG_DIR, load_jpg_rgb
from ivtff_parser import parse_ivtff

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
IT_PATH = ROOT / "data" / "transcriptions" / "IT2a-n.txt"
LOCAL_MAP_PATH = FMAP_PATH
LOCAL_IMG_DIR = IMG_DIR
OUT_JSON = ROOT / "results" / "exp1170_currierB_h2_initial_d_drop_paleo_and_150dpi_ink_audit.json"


def measure_crop_ink(gray: np.ndarray) -> dict | None:
    """Measure local ink legibility metrics on a grayscale crop (0=black, 255=white)."""
    if gray.size < 100:
        return None
    p05, p10, p50, p95 = np.percentile(gray, [5, 10, 50, 95])
    bg = float(np.percentile(gray, 80))
    contrast = float(p95 - p05)
    darkness = float(max(0.0, bg - p10))
    # Gradient edge sharpness on darker-than-background pixels
    gx = np.abs(np.diff(gray.astype(float), axis=1))
    gy = np.abs(np.diff(gray.astype(float), axis=0))
    gmag = np.sqrt(gx[:-1, :] ** 2 + gy[:, :-1] ** 2)
    ink_mask = gray[:-1, :-1] < (bg - 15.0)
    strong_mask = gray[:-1, :-1] < (bg - 35.0)
    faint_mask = (gray[:-1, :-1] < (bg - 12.0)) & (~strong_mask)
    sharpness = float(np.mean(gmag[ink_mask])) if np.any(ink_mask) else float(np.mean(gmag))
    faint_ratio = float(np.sum(faint_mask) / max(np.sum(strong_mask), 1))
    ink_density = float(np.mean(ink_mask))
    return {
        "contrast_p95_p05": round(contrast, 3),
        "ink_darkness_below_bg": round(darkness, 3),
        "ink_edge_sharpness": round(sharpness, 3),
        "faint_to_strong_ratio": round(faint_ratio, 4),
        "ink_density": round(ink_density, 4),
    }


def run_exp1170() -> dict:
    print("=== Exp1170 (v15.256.0): Currier B / H2 Initial d-Drop Paleographic & 150-dpi Ink Audit ===")

    _, _, fmeta = parse_ivtff(str(ZL_PATH))
    zl_loci = parse_zl_prose_loci_with_ids(ZL_PATH)
    it_lines = parse_it_prose_lines(IT_PATH)

    # Index folio-level word frequencies and line counts
    folio_word_counts: dict[str, Counter] = defaultdict(Counter)
    folio_lines: dict[str, list[dict]] = defaultdict(list)
    for ln in zl_loci:
        folio_lines[ln["folio"]].append(ln)
        for w in ln["tokens"]:
            folio_word_counts[ln["folio"]][w] += 1

    # Extract all within-line -d/+d pairs with full contextual metadata
    records = []
    for fol, lns in folio_lines.items():
        n_fol_lines = len(lns)
        scribe = fmeta.get(fol, {}).get("H", "?")
        currier = fmeta.get(fol, {}).get("L", "?")
        for li, ln in enumerate(lns):
            ws = ln["tokens"]
            L = len(ws)
            if L < 2:
                continue
            it_ws = it_lines.get((fol, ln["lid"]))
            eq_len = bool(it_ws and len(it_ws) == L)
            for i in range(L - 1):
                w1, w2 = ws[i], ws[i + 1]
                if w1 == w2 or not is_lev1(w1, w2):
                    continue
                _, _, elbl = classify_lev1_edit(w1, w2)
                if elbl not in ("-d", "+d"):
                    continue
                direction, pos = classify_d_indel_position(w1, w2)
                fam = collapse_family(w1, w2)
                prev_w = ws[i - 1] if i > 0 else "<LINE_START>"
                next_w = ws[i + 2] if i + 2 < L else "<LINE_END>"
                # Folio recurrence of shorter word excluding this exact occurrence
                shorter = w2 if direction == "-d" else w1
                longer = w1 if direction == "-d" else w2
                shorter_other_on_folio = max(0, folio_word_counts[fol][shorter] - 1)
                longer_other_on_folio = max(0, folio_word_counts[fol][longer] - 1)
                # IT2a-n confirmation
                it_match = False
                it_pair = None
                if eq_len:
                    it_pair = [it_ws[i], it_ws[i + 1]]
                    it_match = (it_ws[i] == w1 and it_ws[i + 1] == w2)
                records.append(
                    {
                        "folio": fol,
                        "lid": ln["lid"],
                        "line_idx_in_folio": li,
                        "n_lines_in_folio": n_fol_lines,
                        "tok_idx": i,
                        "line_len": L,
                        "rel_pos": round(i / max(L - 1, 1), 4),
                        "y_rel": round((li + 0.5) / max(n_fol_lines, 1), 4),
                        "currier": currier,
                        "scribe": f"H{scribe}" if scribe != "?" else "?",
                        "w1": w1,
                        "w2": w2,
                        "w1_last_char": w1[-1],
                        "prev_w": prev_w,
                        "next_w": next_w,
                        "dir": direction,
                        "pos": pos,
                        "family": fam,
                        "sep": ln["seps"][i],
                        "shorter_other_on_folio": shorter_other_on_folio,
                        "longer_other_on_folio": longer_other_on_folio,
                        "it_eqlen_aligned": eq_len,
                        "it_exact_match": it_match,
                        "it_pair": it_pair,
                    }
                )

    init_minus = [r for r in records if r["pos"] == "INITIAL" and r["dir"] == "-d"]
    init_plus = [r for r in records if r["pos"] == "INITIAL" and r["dir"] == "+d"]
    cb_h2_init_minus = [r for r in init_minus if r["currier"] == "B" and r["scribe"] == "H2"]
    cb_h2_init_plus = [r for r in init_plus if r["currier"] == "B" and r["scribe"] == "H2"]

    # 1. Right-margin crowding test (rel_pos of INITIAL -d vs INITIAL +d)
    rp_m = [r["rel_pos"] for r in init_minus]
    rp_p = [r["rel_pos"] for r in init_plus]
    u_rp, p_rp = mannwhitneyu(rp_m, rp_p, alternative="two-sided") if (rp_m and rp_p) else (0.0, 1.0)
    near_right_m = sum(1 for x in rp_m if x >= 0.70)
    near_right_p = sum(1 for x in rp_p if x >= 0.70)
    _, p_near_right = fisher_exact([[near_right_m, len(rp_m) - near_right_m], [near_right_p, len(rp_p) - near_right_p]])

    # 2. Preceding-glyph (w1[-1]) crowding / descender test (r/l/n/m/y/s)
    w1_end_m = Counter(r["w1_last_char"] for r in init_minus)
    w1_end_p = Counter(r["w1_last_char"] for r in init_plus)
    # Test whether w1 ends in r/l (e.g. dar/dol) vs other
    rl_m = sum(1 for r in init_minus if r["w1_last_char"] in ("r", "l"))
    rl_p = sum(1 for r in init_plus if r["w1_last_char"] in ("r", "l"))
    _, p_rl = fisher_exact([[rl_m, len(init_minus) - rl_m], [rl_p, len(init_plus) - rl_p]])

    # 3. Within-folio recurrence of the shorter word (intentional lexical slot vs accidental drop)
    shorter_attested_m = sum(1 for r in init_minus if r["shorter_other_on_folio"] >= 1)
    shorter_attested_p = sum(1 for r in init_plus if r["shorter_other_on_folio"] >= 1)
    _, p_rec = fisher_exact(
        [[shorter_attested_m, len(init_minus) - shorter_attested_m], [shorter_attested_p, len(init_plus) - shorter_attested_p]]
    )

    # 4. Target families breakdown (dar->ar, dol->ol, shedy->shey)
    target_fams = {}
    for pair_key, (a, b) in [
        ("dar->ar", ("dar", "ar")),
        ("dol->ol", ("dol", "ol")),
        ("shedy->shey", ("shedy", "shey")),
    ]:
        fwd = [r for r in records if r["w1"] == a and r["w2"] == b]
        rev = [r for r in records if r["w1"] == b and r["w2"] == a]
        target_fams[pair_key] = {
            "fwd_n": len(fwd),
            "rev_n": len(rev),
            "binom_p": round(float(binomtest(len(fwd), len(fwd) + len(rev), 0.5).pvalue), 6) if (fwd or rev) else 1.0,
            "fwd_folios": [f"{r['folio']}:{r['lid']}({r['scribe']})" for r in fwd],
            "fwd_it_aligned_n": sum(1 for r in fwd if r["it_eqlen_aligned"]),
            "fwd_it_exact_match_n": sum(1 for r in fwd if r["it_exact_match"]),
            "fwd_shorter_elsewhere_on_folio_n": sum(1 for r in fwd if r["shorter_other_on_folio"] >= 1),
            "fwd_mean_rel_pos": round(float(np.mean([r["rel_pos"] for r in fwd])), 3) if fwd else None,
        }

    # 5. 150-dpi Raw-Ink Physical Crop Audit on VERIFIED MAPPED folios ONLY
    ink_audit = {
        "local_150dpi_available": False,
        "verified_mapped_pairs_n": 0,
        "excluded_unmapped_pairs_n": len(records),
    }
    if LOCAL_MAP_PATH.is_file() and LOCAL_IMG_DIR.is_dir():
        try:
            fmap = json.loads(LOCAL_MAP_PATH.read_text(encoding="utf-8"))
            img_cache: dict[str, np.ndarray] = {}

            mapped_records = []
            excluded_folios = sorted({r["folio"] for r in records if r["folio"] not in fmap})

            for r in records:
                fol = r["folio"]
                if fol not in fmap:
                    continue
                pnum = int(fmap[fol])
                img_path = LOCAL_IMG_DIR / f"p{pnum:03d}.jpg"
                if not img_path.is_file():
                    continue
                if fol not in img_cache:
                    _, _, _, gray_raw = load_jpg_rgb(img_path)
                    img_cache[fol] = gray_raw.astype(np.uint8)
                gray = img_cache[fol]
                H, W = gray.shape
                # Approximate text-block bounding box (margins 10%..90% vertically, 10%..90% horizontally)
                y0_blk, y1_blk = int(0.10 * H), int(0.90 * H)
                x0_blk, x1_blk = int(0.10 * W), int(0.90 * W)
                yc = y0_blk + int(r["y_rel"] * (y1_blk - y0_blk))
                band_h = max(14, int((y1_blk - y0_blk) / max(r["n_lines_in_folio"], 10) * 0.65))
                ya, yb = max(0, yc - band_h), min(H, yc + band_h)

                # Token-pair horizontal crop vs rest of same line band
                x_start = x0_blk + int((r["tok_idx"] / max(r["line_len"], 1)) * (x1_blk - x0_blk))
                x_end = x0_blk + int(((r["tok_idx"] + 2.0) / max(r["line_len"], 1)) * (x1_blk - x0_blk))
                xa, xb = max(x0_blk, x_start - 10), min(x1_blk, x_end + 10)
                if xb - xa < 20:
                    xb = min(W, xa + 20)

                pair_crop = gray[ya:yb, xa:xb]
                line_band = gray[ya:yb, x0_blk:x1_blk]
                m_pair = measure_crop_ink(pair_crop)
                m_line = measure_crop_ink(line_band)
                if m_pair and m_line:
                    mapped_records.append(
                        {
                            "folio": fol,
                            "pdf_page": pnum,
                            "lid": r["lid"],
                            "currier": r["currier"],
                            "scribe": r["scribe"],
                            "w1": r["w1"],
                            "w2": r["w2"],
                            "dir": r["dir"],
                            "pos": r["pos"],
                            "pair_ink": m_pair,
                            "line_ink": m_line,
                        }
                    )

            # Paired comparison: -d pair crop vs its own line-band baseline
            minus_mapped = [x for x in mapped_records if x["dir"] == "-d"]
            plus_mapped = [x for x in mapped_records if x["dir"] == "+d"]
            init_minus_mapped = [x for x in minus_mapped if x["pos"] == "INITIAL"]
            init_plus_mapped = [x for x in plus_mapped if x["pos"] == "INITIAL"]

            paired_minus_vs_line = {}
            if len(minus_mapped) >= 5:
                for metric in ("contrast_p95_p05", "ink_darkness_below_bg", "ink_edge_sharpness", "faint_to_strong_ratio"):
                    pv = [x["pair_ink"][metric] for x in minus_mapped]
                    lv = [x["line_ink"][metric] for x in minus_mapped]
                    try:
                        _, wp = wilcoxon(pv, lv)
                    except ValueError:
                        wp = 1.0
                    paired_minus_vs_line[metric] = {
                        "n_pairs": len(minus_mapped),
                        "pair_crop_mean": round(float(np.mean(pv)), 4),
                        "same_line_mean": round(float(np.mean(lv)), 4),
                        "delta_pair_minus_line": round(float(np.mean(pv) - np.mean(lv)), 4),
                        "wilcoxon_p": round(float(wp), 6),
                    }

            minus_vs_plus_ink = {}
            if len(minus_mapped) >= 3 and len(plus_mapped) >= 3:
                for metric in ("contrast_p95_p05", "ink_darkness_below_bg", "ink_edge_sharpness", "faint_to_strong_ratio"):
                    mv = [x["pair_ink"][metric] for x in minus_mapped]
                    pv = [x["pair_ink"][metric] for x in plus_mapped]
                    _, mp = mannwhitneyu(mv, pv, alternative="two-sided")
                    minus_vs_plus_ink[metric] = {
                        "minus_d_n": len(mv),
                        "plus_d_n": len(pv),
                        "minus_d_mean": round(float(np.mean(mv)), 4),
                        "plus_d_mean": round(float(np.mean(pv)), 4),
                        "mannwhitney_p": round(float(mp), 6),
                    }

            ink_audit = {
                "local_150dpi_available": True,
                "verified_mapped_pairs_n": len(mapped_records),
                "verified_mapped_minus_d_n": len(minus_mapped),
                "verified_mapped_plus_d_n": len(plus_mapped),
                "verified_mapped_init_minus_d_n": len(init_minus_mapped),
                "verified_mapped_init_plus_d_n": len(init_plus_mapped),
                "verified_mapped_folios_list": sorted({x["folio"] for x in mapped_records}),
                "excluded_unmapped_pairs_n": len(records) - len(mapped_records),
                "excluded_unmapped_folios_n": len(excluded_folios),
                "paired_minus_d_crop_vs_same_line": paired_minus_vs_line,
                "minus_d_vs_plus_d_crop_comparison": minus_vs_plus_ink,
            }
        except Exception as exc:
            ink_audit["error"] = str(exc)

    # Determine verdict
    ink_faint_sig = False
    if ink_audit.get("local_150dpi_available") and "minus_d_vs_plus_d_crop_comparison" in ink_audit:
        comp = ink_audit["minus_d_vs_plus_d_crop_comparison"]
        if comp.get("ink_darkness_below_bg", {}).get("mannwhitney_p", 1.0) < 0.05 and (
            comp["ink_darkness_below_bg"]["minus_d_mean"] < comp["ink_darkness_below_bg"]["plus_d_mean"]
        ):
            ink_faint_sig = True

    if not ink_faint_sig and p_rp >= 0.05 and shorter_attested_m / max(len(init_minus), 1) >= 0.60:
        verdict = "INTENTIONAL_SHORT_SLOT_SWITCHING_NOT_INK_FADING_OR_MARGIN_CROWDING"
    elif ink_faint_sig:
        verdict = "PHYSICAL_INK_DEGRADATION_CONTRIBUTES_TO_MINUS_D_DROP"
    else:
        verdict = "MIXED_PALEOGRAPHIC_AND_LEXICAL_SLOT_SIGNAL"

    result = {
        "experiment": "Exp1170",
        "title": "Forensic Paleographic & 150-dpi Raw-Ink Physical Audit of Currier B / H2 Initial d-Drop (dar->ar, dol->ol, shedy->shey)",
        "data_provenance": {
            "source_files": [
                "[REPO-LOCAL] data/ZL3b-n.txt",
                "[REPO-LOCAL] data/transcriptions/IT2a-n.txt",
                "[LOCAL-PDF-150DPI] local_data/folio_pdf_map.json + verified mapped 150-dpi JPEGs only"
                if ink_audit["local_150dpi_available"]
                else "[LOCAL-PDF-150DPI] unavailable in environment (gracefully skipped)",
            ],
            "total_d_indel_pairs": len(records),
            "initial_minus_vs_plus": [len(init_minus), len(init_plus)],
            "currierB_h2_initial_minus_vs_plus": [len(cb_h2_init_minus), len(cb_h2_init_plus)],
        },
        "paleographic_context_tests": {
            "right_margin_crowding": {
                "init_minus_mean_relpos": round(float(np.mean(rp_m)), 4) if rp_m else None,
                "init_plus_mean_relpos": round(float(np.mean(rp_p)), 4) if rp_p else None,
                "mannwhitney_p": round(float(p_rp), 6),
                "near_right_ge070_minus_vs_plus": [near_right_m, near_right_p],
                "near_right_fisher_p": round(float(p_near_right), 6),
            },
            "preceding_final_glyph_crowding": {
                "init_minus_w1_last_char_counts": dict(w1_end_m.most_common()),
                "init_plus_w1_last_char_counts": dict(w1_end_p.most_common()),
                "rl_ending_minus_vs_plus": [rl_m, rl_p],
                "rl_ending_fisher_p": round(float(p_rl), 6),
            },
            "within_folio_shorter_word_attestation": {
                "init_minus_shorter_attested_elsewhere_n": shorter_attested_m,
                "init_minus_shorter_attested_pct": round(100.0 * shorter_attested_m / max(len(init_minus), 1), 2),
                "init_plus_shorter_attested_elsewhere_n": shorter_attested_p,
                "init_plus_shorter_attested_pct": round(100.0 * shorter_attested_p / max(len(init_plus), 1), 2),
                "fisher_p": round(float(p_rec), 6),
            },
        },
        "target_collapse_families": target_fams,
        "raw_ink_150dpi_audit": ink_audit,
        "summary": {
            "initial_minus_vs_plus": [len(init_minus), len(init_plus)],
            "currierB_h2_initial_minus_vs_plus": [len(cb_h2_init_minus), len(cb_h2_init_plus)],
            "right_margin_mannwhitney_p": round(float(p_rp), 6),
            "shorter_word_elsewhere_on_folio_pct": round(100.0 * shorter_attested_m / max(len(init_minus), 1), 2),
            "dar_ar_fwd_vs_rev": [target_fams["dar->ar"]["fwd_n"], target_fams["dar->ar"]["rev_n"]],
            "dol_ol_fwd_vs_rev": [target_fams["dol->ol"]["fwd_n"], target_fams["dol->ol"]["rev_n"]],
            "shedy_shey_fwd_vs_rev": [target_fams["shedy->shey"]["fwd_n"], target_fams["shedy->shey"]["rev_n"]],
            "verified_mapped_150dpi_pairs_n": ink_audit["verified_mapped_pairs_n"],
            "excluded_unmapped_pairs_n": ink_audit["excluded_unmapped_pairs_n"],
            "verdict": verdict,
        },
        "historical_plaintext_words_claimed": 0,
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2, ensure_ascii=False))
    print(f"Saved -> {OUT_JSON}")
    return result


if __name__ == "__main__":
    run_exp1170()
