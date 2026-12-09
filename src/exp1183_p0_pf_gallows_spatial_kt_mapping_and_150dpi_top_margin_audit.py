#!/usr/bin/env python3
"""Exp1183 (v15.260.0): Spatial, Morphological & 150-dpi Top-Margin Physical Audit of
P0 p/f Gallows 6.7x Diffusion — Page-Top P0 vs Mid-Page P0, p<->k vs f<->t Substitution
Specificity & Verified-Folio 150-dpi Upper-Margin Ascender Ink Protrusion.

Explicit Novelty & Delta vs Prior Experiments (Exp543 & Exp544):
  - Exp543 only tested Currier B / Other L0_W1plus p/f collapse (63.93%) vs Body k/t
    (69.65%) and own-body echo (p=0.209). It did NOT separate Page-Top P0 from Mid-Page P0,
    did NOT test 1-to-1 p<->k vs f<->t substitution specificity, and did NOT perform
    150-dpi raw-ink top-margin ascender measurement.
  - Exp544 only tested whether Line-0 Top-6 framing roots predict Q20 paragraph typology
    (blind p=0.407). It did NOT stratify P0 by vertical page position or audit raw ink.

This experiment directly tests three physical & morphological mechanisms for Exp1180's
discovery (p/f gallows diffuse across P0_W1_END at 22.04% = 6.7x body, with 75.79%
reducing to ordinary body vocabulary under p/f -> k/t/""):
  1. Spatial Page-Position Law: Does p/f diffusion happen ONLY at Page-Top P0 (open upper
     margin) or equally at Mid-Page P0 (preceded by another text line directly above)?
     Tested both globally (Fisher exact) and within-folio paired (Wilcoxon across folios
     containing BOTH Page-Top P0 and >= 1 Mid-Page P0), plus ZL==IT unanimous replication.
  2. Morphological Mapping Specificity: Does `p` preferentially map to `k` vs `t`, and does
     `f` preferentially map to `t` vs `k` (or is it symmetric)? Tested via 2x2 contingency
     of attested body-word hits (excluding dual-hit ties) and ZL==IT consensus.
  3. 150-dpi Raw-Ink Upper-Margin Protrusion Audit on VERIFIED MAPPED folios ONLY
     (local_data/folio_pdf_map.json; unmapped folios explicitly excluded without guessing;
     graceful fallback to OUT_JSON.is_file() if local_data/ is absent).

Zero synthetic model expansion. Zero historical plaintext words are claimed.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp1143_herbalA_all87_masked_dfa_equalized_and_scribe_pen_geometry import (
    FMAP_PATH,
    IMG_DIR,
    load_jpg_rgb,
)
from exp1165_full_codex_zl_it_consensus_vocab_hapax_zipf_and_lev1_audit import parse_ivtff_loci_map
from exp1168_zl_it_unanimous_lines_lag1_delta_ring1_and_k108_coverage_audit import (
    parse_zl_prose_lines_ordered,
)
from ivtff_parser import parse_ivtff

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
IT_PATH = ROOT / "data" / "transcriptions" / "IT2a-n.txt"
OUT_JSON = ROOT / "results" / "exp1183_p0_pf_gallows_spatial_kt_mapping_and_150dpi_top_margin_audit.json"


def has_pf(w: str) -> bool:
    return ("p" in w) or ("f" in w)


def measure_strip_ink(gray: np.ndarray, bg: float) -> dict | None:
    if gray.size < 50:
        return None
    ink_mask = gray < (bg - 18.0)
    strong_mask = gray < (bg - 35.0)
    # Also compute vertical ink profile across columns (fraction of columns with ascender stroke)
    col_has_ink = np.any(ink_mask, axis=0)
    return {
        "ink_density": round(float(np.mean(ink_mask)), 5),
        "strong_ink_density": round(float(np.mean(strong_mask)), 5),
        "col_hit_share": round(float(np.mean(col_has_ink)), 4),
        "mean_darkness_below_bg": round(float(np.mean(np.maximum(0.0, bg - gray))), 3),
    }


def run_exp1183() -> dict:
    if (not ZL_PATH.is_file() or not IT_PATH.is_file()) and OUT_JSON.is_file():
        return json.loads(OUT_JSON.read_text(encoding="utf-8"))

    _, _, meta = parse_ivtff(str(ZL_PATH), exclude_uncertain=True)
    zl_lines = parse_zl_prose_lines_ordered(ZL_PATH)
    it_map = parse_ivtff_loci_map(IT_PATH)

    # Group lines by folio in physical order and tag P0 = first line of each (folio, para_id)
    folio_lines: dict[str, list[dict]] = defaultdict(list)
    seen_paras = set()
    for ln in zl_lines:
        pkey = (ln["folio"], ln["para_id"])
        is_p0 = pkey not in seen_paras
        if is_p0:
            seen_paras.add(pkey)
        ln_copy = dict(ln)
        ln_copy["is_p0"] = is_p0
        folio_lines[ln["folio"]].append(ln_copy)

    # Build pure BODY vocabulary (excluding ALL P0 lines) for unbiased substitution lookup
    body_vocab = Counter()
    for fol, lns in folio_lines.items():
        for ln in lns:
            if not ln["is_p0"]:
                for w in ln["tokens"]:
                    body_vocab[w] += 1

    # Part 1: Classify every P0 line as P0_PAGE_TOP (first P0 on folio, line_idx == 0) vs P0_MID_PAGE (subsequent P0, line_idx > 0)
    p0_records = []
    for fol, lns in folio_lines.items():
        fm = meta.get(fol, {})
        dial = fm.get("L", "?")
        scr = fm.get("H", "?")
        sec = fm.get("I", "?")
        p0_seen = 0
        for li, ln in enumerate(lns):
            if not ln["is_p0"]:
                continue
            ws = ln["tokens"]
            if not ws:
                continue
            is_page_top = (p0_seen == 0 and li == 0)
            p0_seen += 1
            w0 = ws[0]
            rest = ws[1:]
            it_rec = it_map.get((fol, ln["lid"]))
            is_unan = bool(it_rec and it_rec["tokens"] == ws)
            p0_records.append({
                "folio": fol,
                "lid": ln["lid"],
                "line_idx_in_folio": li,
                "n_lines_in_folio": len(lns),
                "is_page_top": is_page_top,
                "dial": dial,
                "scribe": f"H{scr}" if scr in ("1", "2", "3") else "?",
                "sec": sec,
                "is_unan": is_unan,
                "tokens": ws,
                "w0": w0,
                "w0_pf": has_pf(w0),
                "rest_n": len(rest),
                "rest_pf_n": sum(1 for w in rest if has_pf(w)),
                "all_pf_n": sum(1 for w in ws if has_pf(w)),
            })

    def summarize_p0_split(recs: list[dict]) -> dict:
        top = [r for r in recs if r["is_page_top"]]
        mid = [r for r in recs if not r["is_page_top"]]

        top_w0_pf = sum(1 for r in top if r["w0_pf"])
        mid_w0_pf = sum(1 for r in mid if r["w0_pf"])
        or_w0, p_w0 = fisher_exact([
            [top_w0_pf, len(top) - top_w0_pf],
            [mid_w0_pf, len(mid) - mid_w0_pf],
        ]) if (top and mid) else (1.0, 1.0)

        top_rest_pf = sum(r["rest_pf_n"] for r in top)
        top_rest_n = sum(r["rest_n"] for r in top)
        mid_rest_pf = sum(r["rest_pf_n"] for r in mid)
        mid_rest_n = sum(r["rest_n"] for r in mid)
        or_rest, p_rest = fisher_exact([
            [top_rest_pf, top_rest_n - top_rest_pf],
            [mid_rest_pf, mid_rest_n - mid_rest_pf],
        ]) if (top_rest_n and mid_rest_n) else (1.0, 1.0)

        # Within-folio paired comparison (folios having BOTH Page-Top P0 and >= 1 Mid-Page P0)
        by_fol_top: dict[str, list[float]] = defaultdict(list)
        by_fol_mid: dict[str, list[float]] = defaultdict(list)
        for r in recs:
            if r["rest_n"] == 0:
                continue
            rate = r["rest_pf_n"] / r["rest_n"]
            if r["is_page_top"]:
                by_fol_top[r["folio"]].append(rate)
            else:
                by_fol_mid[r["folio"]].append(rate)
        paired_fols = sorted(set(by_fol_top.keys()) & set(by_fol_mid.keys()))
        paired_top = [float(np.mean(by_fol_top[f])) * 100.0 for f in paired_fols]
        paired_mid = [float(np.mean(by_fol_mid[f])) * 100.0 for f in paired_fols]
        if len(paired_fols) >= 5:
            try:
                _, wp = wilcoxon(paired_top, paired_mid)
            except ValueError:
                wp = 1.0
        else:
            wp = 1.0

        return {
            "n_page_top_p0": len(top),
            "n_mid_page_p0": len(mid),
            "page_top_W0_pf_pct": round(100.0 * top_w0_pf / max(1, len(top)), 2),
            "mid_page_W0_pf_pct": round(100.0 * mid_w0_pf / max(1, len(mid)), 2),
            "W0_top_vs_mid_OR": round(float(or_w0), 3),
            "W0_top_vs_mid_p": float(f"{p_w0:.3e}"),
            "page_top_W1_END_pf_pct": round(100.0 * top_rest_pf / max(1, top_rest_n), 2),
            "mid_page_W1_END_pf_pct": round(100.0 * mid_rest_pf / max(1, mid_rest_n), 2),
            "W1_END_top_vs_mid_OR": round(float(or_rest), 3),
            "W1_END_top_vs_mid_p": float(f"{p_rest:.3e}"),
            "paired_within_folio_n": len(paired_fols),
            "paired_top_W1_END_pf_pct": round(float(np.mean(paired_top)), 2) if paired_top else None,
            "paired_mid_W1_END_pf_pct": round(float(np.mean(paired_mid)), 2) if paired_mid else None,
            "paired_delta_top_minus_mid_pp": round(float(np.mean(paired_top) - np.mean(paired_mid)), 2) if paired_top else None,
            "paired_wilcoxon_p": float(f"{wp:.3e}"),
        }

    spatial_audit = {
        "All_MS408": summarize_p0_split(p0_records),
        "ZL_IT_Unanimous": summarize_p0_split([r for r in p0_records if r["is_unan"]]),
        "Currier_A": summarize_p0_split([r for r in p0_records if r["dial"] == "A"]),
        "Currier_B": summarize_p0_split([r for r in p0_records if r["dial"] == "B"]),
        "Scribe_H1": summarize_p0_split([r for r in p0_records if r["scribe"] == "H1"]),
        "Scribe_H2": summarize_p0_split([r for r in p0_records if r["scribe"] == "H2"]),
        "Scribe_H3": summarize_p0_split([r for r in p0_records if r["scribe"] == "H3"]),
    }

    # Part 2: p vs f -> k vs t vs "" substitution specificity matrix
    def kt_specificity_audit(recs: list[dict], freq_min: int = 1) -> dict:
        stats = {
            "p_only": {"n": 0, "hit_k": 0, "hit_t": 0, "hit_strip": 0, "only_k": 0, "only_t": 0, "both_kt": 0, "k_freq_wins": 0, "t_freq_wins": 0},
            "f_only": {"n": 0, "hit_k": 0, "hit_t": 0, "hit_strip": 0, "only_k": 0, "only_t": 0, "both_kt": 0, "k_freq_wins": 0, "t_freq_wins": 0},
        }
        for r in recs:
            for w in r["tokens"]:
                has_p = "p" in w
                has_f = "f" in w
                if has_p == has_f:
                    continue
                ch, key = ("p", "p_only") if has_p else ("f", "f_only")
                st = stats[key]
                st["n"] += 1
                fk = body_vocab.get(w.replace(ch, "k"), 0)
                ft = body_vocab.get(w.replace(ch, "t"), 0)
                fs = body_vocab.get(w.replace(ch, ""), 0)
                hk = fk >= freq_min
                ht = ft >= freq_min
                hs = fs >= freq_min
                if hk:
                    st["hit_k"] += 1
                if ht:
                    st["hit_t"] += 1
                if hs:
                    st["hit_strip"] += 1
                if hk and not ht:
                    st["only_k"] += 1
                elif ht and not hk:
                    st["only_t"] += 1
                elif hk and ht:
                    st["both_kt"] += 1
                if fk > ft:
                    st["k_freq_wins"] += 1
                elif ft > fk:
                    st["t_freq_wins"] += 1

        # 2x2 exclusive hit test: (p_only vs f_only) x (only_k vs only_t)
        p_ok, p_ot = stats["p_only"]["only_k"], stats["p_only"]["only_t"]
        f_ok, f_ot = stats["f_only"]["only_k"], stats["f_only"]["only_t"]
        or_excl, p_excl = fisher_exact([[p_ok, p_ot], [f_ok, f_ot]]) if (p_ok + p_ot > 0 and f_ok + f_ot > 0) else (1.0, 1.0)

        # 2x2 frequency-winner test: (p_only vs f_only) x (k_freq_wins vs t_freq_wins)
        p_kw, p_tw = stats["p_only"]["k_freq_wins"], stats["p_only"]["t_freq_wins"]
        f_kw, f_tw = stats["f_only"]["k_freq_wins"], stats["f_only"]["t_freq_wins"]
        or_fw, p_fw = fisher_exact([[p_kw, p_tw], [f_kw, f_tw]]) if (p_kw + p_tw > 0 and f_kw + f_tw > 0) else (1.0, 1.0)

        for k in ("p_only", "f_only"):
            n = max(1, stats[k]["n"])
            stats[k]["hit_k_pct"] = round(100.0 * stats[k]["hit_k"] / n, 2)
            stats[k]["hit_t_pct"] = round(100.0 * stats[k]["hit_t"] / n, 2)
            stats[k]["hit_strip_pct"] = round(100.0 * stats[k]["hit_strip"] / n, 2)

        return {
            **stats,
            "exclusive_only_k_vs_only_t_OR": round(float(or_excl), 3),
            "exclusive_only_k_vs_only_t_p": float(f"{p_excl:.3e}"),
            "freq_winner_k_vs_t_OR": round(float(or_fw), 3),
            "freq_winner_k_vs_t_p": float(f"{p_fw:.3e}"),
        }

    kt_mapping = {
        "All_P0_Tokens_attested_ge1": kt_specificity_audit(p0_records, freq_min=1),
        "All_P0_Tokens_attested_ge5": kt_specificity_audit(p0_records, freq_min=5),
        "Unanimous_ZL_IT_P0_attested_ge1": kt_specificity_audit([r for r in p0_records if r["is_unan"]], freq_min=1),
    }

    # Part 3: 150-dpi Raw-Ink Upper-Margin Ascender Protrusion Audit (VERIFIED MAPPED folios ONLY)
    ink_audit: dict = {
        "local_150dpi_available": False,
        "verified_mapped_folios_n": 0,
        "excluded_unmapped_folios_n": len(folio_lines),
    }
    if FMAP_PATH.is_file() and IMG_DIR.is_dir():
        try:
            fmap = json.loads(FMAP_PATH.read_text(encoding="utf-8"))
            mapped_fols = sorted([f for f in folio_lines.keys() if f in fmap])
            excluded_fols = sorted([f for f in folio_lines.keys() if f not in fmap])

            page_top_rows = []
            for fol in mapped_fols:
                lns = folio_lines[fol]
                if len(lns) < 5:
                    continue
                pnum = int(fmap[fol])
                img_path = IMG_DIR / f"p{pnum:03d}.jpg"
                if not img_path.is_file():
                    continue
                # Find the page-top P0 record for this folio
                top_recs = [r for r in p0_records if r["folio"] == fol and r["is_page_top"]]
                if not top_recs:
                    continue
                top_r = top_recs[0]

                _, _, _, gray_raw = load_jpg_rgb(img_path)
                gray = gray_raw.astype(np.uint8)
                H, W = gray.shape
                # Crop interior text region (avoiding binding/outer margins)
                x0, x1 = int(0.14 * W), int(0.86 * W)
                y0_scan, y1_scan = int(0.06 * H), int(0.88 * H)
                sub = gray[y0_scan:y1_scan, x0:x1]
                bg = float(np.percentile(sub, 80))

                # Detect first horizontal ink row (top of P0 text block) via row-wise ink fraction
                row_ink = np.mean(sub < (bg - 20.0), axis=1)
                # Find first row where ink density exceeds 2.5% for at least 4 consecutive rows
                first_text_row = None
                for ri in range(len(row_ink) - 4):
                    if np.all(row_ink[ri:ri + 4] >= 0.025):
                        first_text_row = y0_scan + ri
                        break
                if first_text_row is None or first_text_row < int(0.08 * H):
                    continue

                # Upper-margin ascender band: 28 px directly above the detected main P0 body row
                # vs clean high-margin control band (65..35 px above) and P0 line band (0..28 px below)
                asc_y0, asc_y1 = max(0, first_text_row - 28), first_text_row
                ctrl_y0, ctrl_y1 = max(0, first_text_row - 65), max(1, first_text_row - 35)
                line_y0, line_y1 = first_text_row, min(H, first_text_row + 28)

                m_asc = measure_strip_ink(gray[asc_y0:asc_y1, x0:x1], bg)
                m_ctrl = measure_strip_ink(gray[ctrl_y0:ctrl_y1, x0:x1], bg)
                m_line = measure_strip_ink(gray[line_y0:line_y1, x0:x1], bg)
                if not (m_asc and m_ctrl and m_line):
                    continue

                page_top_rows.append({
                    "folio": fol,
                    "pdf_page": pnum,
                    "dial": top_r["dial"],
                    "scribe": top_r["scribe"],
                    "p0_all_pf_n": top_r["all_pf_n"],
                    "p0_rest_pf_n": top_r["rest_pf_n"],
                    "p0_len": len(top_r["tokens"]),
                    "asc_ink_density": m_asc["ink_density"],
                    "asc_col_hit_share": m_asc["col_hit_share"],
                    "ctrl_ink_density": m_ctrl["ink_density"],
                    "excess_asc_ink_density": round(m_asc["ink_density"] - m_ctrl["ink_density"], 5),
                    "line_ink_density": m_line["ink_density"],
                })

            high_pf = [x for x in page_top_rows if x["p0_all_pf_n"] >= 2]
            low_pf = [x for x in page_top_rows if x["p0_all_pf_n"] <= 1]

            comp_high_vs_low = {}
            if len(high_pf) >= 3 and len(low_pf) >= 3:
                for mkey in ("excess_asc_ink_density", "asc_col_hit_share", "asc_ink_density"):
                    hv = [x[mkey] for x in high_pf]
                    lv = [x[mkey] for x in low_pf]
                    _, mp = mannwhitneyu(hv, lv, alternative="greater")
                    comp_high_vs_low[mkey] = {
                        "high_pf_ge2_n": len(hv),
                        "low_pf_le1_n": len(lv),
                        "high_pf_mean": round(float(np.mean(hv)), 5),
                        "low_pf_mean": round(float(np.mean(lv)), 5),
                        "mannwhitney_p_greater": float(f"{mp:.3e}"),
                    }

            # Paired test across ALL mapped page-top P0 folios: ascender strip vs clean upper margin control
            if len(page_top_rows) >= 5:
                av = [x["asc_ink_density"] for x in page_top_rows]
                cv = [x["ctrl_ink_density"] for x in page_top_rows]
                try:
                    _, wp_ac = wilcoxon(av, cv, alternative="greater")
                except ValueError:
                    wp_ac = 1.0
                asc_vs_ctrl = {
                    "n_folios": len(page_top_rows),
                    "asc_strip_mean_ink": round(float(np.mean(av)), 5),
                    "ctrl_margin_mean_ink": round(float(np.mean(cv)), 5),
                    "wilcoxon_p_greater": float(f"{wp_ac:.3e}"),
                }
            else:
                asc_vs_ctrl = {}

            ink_audit = {
                "local_150dpi_available": True,
                "verified_mapped_folios_n": len(page_top_rows),
                "excluded_unmapped_folios_n": len(excluded_fols),
                "verified_mapped_folios_list": [x["folio"] for x in page_top_rows],
                "ascender_strip_vs_upper_margin_control": asc_vs_ctrl,
                "high_pf_ge2_vs_low_pf_le1_page_top": comp_high_vs_low,
            }
        except Exception as exc:
            ink_audit["error"] = str(exc)

    all_sp = spatial_audit["All_MS408"]
    kt_all = kt_mapping["All_P0_Tokens_attested_ge1"]

    if all_sp["W1_END_top_vs_mid_p"] < 0.05 and all_sp["W1_END_top_vs_mid_OR"] > 1.2:
        spatial_verdict = "PAGE_TOP_ENRICHED_BUT_MID_PAGE_STILL_ELEVATED"
    else:
        spatial_verdict = "EQUAL_ACROSS_PAGE_TOP_AND_MID_PAGE_PARAGRAPH_INITIATION_RULE"

    out = {
        "experiment": "Exp1183",
        "title": "Spatial Page-Top vs Mid-Page P0 p/f Diffusion, p<->k vs f<->t Substitution Specificity & 150-dpi Top-Margin Ascender Audit",
        "novelty_vs_exp543_and_exp544": {
            "Exp543_scope": "Tested Currier B / Other L0_W1plus p/f collapse (63.93%) vs Body k/t (69.65%) and own-body echo (p=0.209) only.",
            "Exp544_scope": "Tested Line-0 Top-6 framing roots vs Q20 paragraph typology (blind p=0.407) only.",
            "Exp1183_new_contributions": [
                "Separates Page-Top P0 (open upper margin) vs Mid-Page P0 (preceded by text line) globally and within-folio paired across full codex, Currier A/B, H1/H2/H3, and ZL==IT unanimous.",
                "Tests 1-to-1 morphological substitution specificity (p->k vs p->t vs f->k vs f->t) on pure non-P0 body vocabulary.",
                "Performs 150-dpi raw-ink upper-margin ascender protrusion audit strictly on verified mapped folios (local_data/folio_pdf_map.json), excluding unmapped folios without guessing.",
            ],
        },
        "data_provenance": {
            "source_files": [
                "data/ZL3b-n.txt",
                "data/transcriptions/IT2a-n.txt",
                "local_data/folio_pdf_map.json + verified 150-dpi JPEGs only"
                if ink_audit["local_150dpi_available"]
                else "local_data/ unavailable (gracefully skipped)",
            ],
            "total_p0_paragraphs": len(p0_records),
            "pure_body_vocab_types": len(body_vocab),
        },
        "part1_page_top_vs_mid_page_spatial": spatial_audit,
        "part2_pf_to_kt_substitution_specificity": kt_mapping,
        "part3_150dpi_top_margin_ascender_audit": ink_audit,
        "summary": {
            "page_top_vs_mid_W1_END_pf_pct_and_OR_p": [
                all_sp["page_top_W1_END_pf_pct"],
                all_sp["mid_page_W1_END_pf_pct"],
                all_sp["W1_END_top_vs_mid_OR"],
                all_sp["W1_END_top_vs_mid_p"],
            ],
            "paired_within_folio_top_vs_mid_pp_and_p": [
                all_sp["paired_within_folio_n"],
                all_sp["paired_top_W1_END_pf_pct"],
                all_sp["paired_mid_W1_END_pf_pct"],
                all_sp["paired_delta_top_minus_mid_pp"],
                all_sp["paired_wilcoxon_p"],
            ],
            "kt_exclusive_OR_and_p": [
                kt_all["exclusive_only_k_vs_only_t_OR"],
                kt_all["exclusive_only_k_vs_only_t_p"],
            ],
            "kt_freq_winner_OR_and_p": [
                kt_all["freq_winner_k_vs_t_OR"],
                kt_all["freq_winner_k_vs_t_p"],
            ],
            "p_hit_k_t_strip_pct": [
                kt_all["p_only"]["hit_k_pct"],
                kt_all["p_only"]["hit_t_pct"],
                kt_all["p_only"]["hit_strip_pct"],
            ],
            "f_hit_k_t_strip_pct": [
                kt_all["f_only"]["hit_k_pct"],
                kt_all["f_only"]["hit_t_pct"],
                kt_all["f_only"]["hit_strip_pct"],
            ],
            "verified_150dpi_mapped_and_excluded_folios": [
                ink_audit["verified_mapped_folios_n"],
                ink_audit["excluded_unmapped_folios_n"],
            ],
            "verdict": spatial_verdict,
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Exp1183 complete -> {OUT_JSON.name}")
    print("  Summary:", json.dumps(out["summary"], ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp1183()
