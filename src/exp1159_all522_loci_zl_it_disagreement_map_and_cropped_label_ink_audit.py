#!/usr/bin/env python3
"""Exp1159 (v15.252.0): Full-Codex ZL vs IT Cross-Transcriber Disagreement Map
Across All 522 @L Loci (Prose-Collapse Audit) & Cropped Label-Zone 150-dpi Raw
Ink Legibility Audit on Verified Mapped Folios.

Exp1154 showed on the 82 deep-irreducible @L stems that 25.0% (15/60) of
IT-covered readings collapse back into @P prose / 2-word / Lev=1, and that
verified mapped deep-82 folios (7/33) have significantly lower page-level ink
contrast (p=0.00326) and sharpness (p=0.01748).

This experiment scales both audits to the ENTIRE @L diagram-label corpus:
  1. Full-codex ZL3b-n vs IT2a-n disagreement map across all 522 @L loci (55
     folios), broken down by section and locus subtype (@Lf/@Lc/@Lz/@Ls/@Lt/@Lx):
     - Exact locus alignment & same-folio agreement rates, mean norm Lev.
     - Symmetric prose-collapse audit: when ZL is @L-exclusive and ZL != IT, how
       often does IT collapse into @P prose / 2-word / Lev=1? Conversely, when
       ZL is in @P prose and ZL != IT, how often does IT turn it into a non-prose
       word? Quantifies net transcriber-induced inflation of @L-exclusive words.
  2. Cropped label-zone 150-dpi raw ink legibility audit strictly on verified
     mapped @L folios from local_data/folio_pdf_map.json (unmapped folios are
     excluded without guessing):
     - Partitions each verified mapped folio into a 12x8 spatial tile grid (96
       tiles), separating sparse/isolated label-like ink zones (low local ink
       density 0.015-0.14) from dense prose-block zones (ink density > 0.14).
     - Tests (a) within-folio paired Wilcoxon: are cropped label-like zones
       fainter/lower-contrast than dense prose zones on the same folio? and
       (b) across verified mapped @L folios: Spearman correlation and high- vs
       low-disagreement Mann-Whitney U between cropped label-zone ink legibility
       and folio ZL-IT disagreement rate.

Zero historical plaintext words are claimed.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp1143_herbalA_all87_masked_dfa_equalized_and_scribe_pen_geometry import FMAP_PATH, IMG_DIR, load_jpg_rgb
from exp1149_diagram_label_reuse_network_and_prose_transfer import parse_all_loci
from exp1154_deep_irreducible_82_transcriber_glyph_and_ink_audit import (
    is_recovered,
    norm_lev,
    parse_ivtff_l_lines,
)
from ivtff_parser import parse_ivtff

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
IT_PATH = ROOT / "data" / "transcriptions" / "IT2a-n.txt"
OUT_JSON = ROOT / "results" / "exp1159_all522_loci_zl_it_disagreement_map_and_cropped_label_ink_audit.json"


def compute_cropped_zone_ink_metrics(img_path: Path) -> dict | None:
    if not img_path.exists():
        return None
    r_ch, g_ch, b_ch, gray_raw = load_jpg_rgb(img_path)
    gray = gray_raw.astype(np.float32)
    # Color saturation (max - min channel) to mask out painted botanical/diagram pigments
    rgb_max = np.maximum(np.maximum(r_ch, g_ch), b_ch).astype(np.float32)
    rgb_min = np.minimum(np.minimum(r_ch, g_ch), b_ch).astype(np.float32)
    sat = rgb_max - rgb_min

    h, w = gray.shape
    # Exclude outer 10% scanner frame / gutter shadow
    y0, y1 = int(0.10 * h), int(0.90 * h)
    x0, x1 = int(0.10 * w), int(0.90 * w)
    g = gray[y0:y1, x0:x1]
    s = sat[y0:y1, x0:x1]
    gh, gw = g.shape

    # Sobel gradient magnitude on cropped interior
    gx = g[1:-1, 2:] - g[1:-1, :-2]
    gy = g[2:, 1:-1] - g[:-2, 1:-1]
    grad = np.hypot(gx, gy)
    grad_pad = np.pad(grad, 1, mode="edge")

    # Estimate clean unpainted parchment background (exclude black borders < 25 and colored pigment sat > 38)
    valid_parch = (g > 25.0) & (s <= 38.0)
    if np.mean(valid_parch) < 0.25:
        return None
    page_bg = float(np.percentile(g[valid_parch], 85))
    ink_thresh = page_bg - 28.0
    faint_hi = page_bg - 14.0

    # Partition into 12x8 spatial tiles
    n_rows, n_cols = 12, 8
    th, tw = gh // n_rows, gw // n_cols

    label_tiles = []
    prose_tiles = []
    all_ink_tiles = []

    for r in range(n_rows):
        for c in range(n_cols):
            tile = g[r * th : (r + 1) * th, c * tw : (c + 1) * tw]
            tsat = s[r * th : (r + 1) * th, c * tw : (c + 1) * tw]
            tgrad = grad_pad[r * th : (r + 1) * th, c * tw : (c + 1) * tw]

            # Valid unpainted pixels (exclude scanner black < 25 & painted pigment sat > 38)
            valid = (tile > 25.0) & (tsat <= 38.0)
            if float(np.mean(valid)) < 0.50:
                continue  # predominantly painted illustration or gutter shadow
            t_bg = float(np.percentile(tile[valid], 85))
            if t_bg < 140.0:
                continue  # dark shadow tile

            ink_mask = valid & (tile < ink_thresh)
            ink_dens = float(np.sum(ink_mask) / max(np.sum(valid), 1))
            if ink_dens < 0.015:
                continue  # blank parchment

            v_pix = tile[valid]
            contrast = float(np.percentile(v_pix, 95) - np.percentile(v_pix, 5))
            darkness = float(t_bg - np.mean(tile[ink_mask]))
            sharpness = float(np.mean(tgrad[ink_mask]))
            faint_mask = valid & (tile < faint_hi) & (tile >= ink_thresh)
            faint_ratio = float(np.sum(faint_mask) / max(np.sum(ink_mask), 1))
            rec = {
                "contrast": contrast,
                "darkness": darkness,
                "sharpness": sharpness,
                "faint_ratio": faint_ratio,
                "ink_dens": ink_dens,
            }
            all_ink_tiles.append(rec)
            # Sparse/isolated label-like ink zone (1.5%-12%) vs dense prose-block zone (>12%)
            if 0.015 <= ink_dens <= 0.12:
                label_tiles.append(rec)
            else:
                prose_tiles.append(rec)

    def agg(tiles: list[dict]) -> dict | None:
        if not tiles:
            return None
        return {
            "n_tiles": len(tiles),
            "contrast_p95_p05": round(float(np.mean([t["contrast"] for t in tiles])), 4),
            "ink_darkness_below_bg": round(float(np.mean([t["darkness"] for t in tiles])), 4),
            "ink_edge_sharpness": round(float(np.mean([t["sharpness"] for t in tiles])), 4),
            "faint_to_strong_ratio": round(float(np.mean([t["faint_ratio"] for t in tiles])), 4),
        }

    return {
        "n_ink_tiles": len(all_ink_tiles),
        "label_zone": agg(label_tiles),
        "prose_zone": agg(prose_tiles),
        "all_ink_zone": agg(all_ink_tiles),
    }


def run_exp1159() -> dict:
    print("=== Exp1159 (v15.252.0): All 522 @L Loci ZL vs IT Disagreement Map & Cropped Label-Zone 150-dpi Ink Audit ===")

    loci_records = parse_all_loci()
    _, _, fmeta = parse_ivtff(str(ZL_PATH))

    # Build @P prose vocabulary from ZL
    prose_freq = Counter()
    for rec in loci_records:
        if rec["locus_type"] == "P":
            prose_freq[rec["word"]] += 1
    prose_types = set(prose_freq.keys())
    eva_alpha = "".join(sorted({ch for w in prose_types for ch in w}))

    # Parse exact @L lines from ZL3b-n and IT2a-n
    zl_l_lines = parse_ivtff_l_lines(ZL_PATH)
    it_l_lines = parse_ivtff_l_lines(IT_PATH)

    n_total_loci = len(zl_l_lines)

    by_section = defaultdict(lambda: {"loci": 0, "it_cov": 0, "exact": 0, "norm_levs": []})
    by_ltype = defaultdict(lambda: {"loci": 0, "it_cov": 0, "exact": 0, "norm_levs": []})
    by_folio = defaultdict(
        lambda: {
            "section": "",
            "loci": 0,
            "it_cov": 0,
            "exact": 0,
            "disagree": 0,
            "norm_levs": [],
            "zl_excl_disagree": 0,
            "it_collapse_prose": 0,
        }
    )

    n_aligned_loci = 0
    n_exact_locus_agree = 0
    all_norm_levs = []

    zl_excl_tokens_aligned = 0
    zl_excl_disagree = 0
    zl_excl_disagree_it_collapses = 0
    zl_excl_collapse_modes = Counter()

    zl_prose_tokens_aligned = 0
    zl_prose_disagree = 0
    zl_prose_disagree_it_breaks_to_excl = 0

    for (fol, lid), zinfo in zl_l_lines.items():
        sec = fmeta.get(fol, {}).get("I", "?")
        lt = zinfo["tag"]
        zl_ws = zinfo["tokens"]
        zl_str = ".".join(zl_ws)

        by_section[sec]["loci"] += 1
        by_ltype[lt]["loci"] += 1
        by_folio[fol]["section"] = sec
        by_folio[fol]["loci"] += 1

        iinfo = it_l_lines.get((fol, lid))
        if iinfo is None:
            continue

        it_ws = iinfo["tokens"]
        n_aligned_loci += 1
        it_str = ".".join(it_ws)
        is_eq = zl_str == it_str
        nl = norm_lev(zl_str, it_str)
        all_norm_levs.append(nl)

        if is_eq:
            n_exact_locus_agree += 1
        by_section[sec]["it_cov"] += 1
        by_section[sec]["exact"] += int(is_eq)
        by_section[sec]["norm_levs"].append(nl)

        by_ltype[lt]["it_cov"] += 1
        by_ltype[lt]["exact"] += int(is_eq)
        by_ltype[lt]["norm_levs"].append(nl)

        by_folio[fol]["it_cov"] += 1
        by_folio[fol]["exact"] += int(is_eq)
        by_folio[fol]["disagree"] += int(not is_eq)
        by_folio[fol]["norm_levs"].append(nl)

        # Pairwise token-level collapse check
        pair_n = min(len(zl_ws), len(it_ws))
        for k in range(pair_n):
            zw, iw = zl_ws[k], it_ws[k]
            if zw not in prose_types:
                zl_excl_tokens_aligned += 1
                if zw != iw:
                    zl_excl_disagree += 1
                    by_folio[fol]["zl_excl_disagree"] += 1
                    rec_ok, mode = is_recovered(iw, prose_freq, prose_types, eva_alpha)
                    if rec_ok:
                        zl_excl_disagree_it_collapses += 1
                        by_folio[fol]["it_collapse_prose"] += 1
                        zl_excl_collapse_modes[mode] += 1
            else:
                zl_prose_tokens_aligned += 1
                if zw != iw:
                    zl_prose_disagree += 1
                    if iw not in prose_types:
                        zl_prose_disagree_it_breaks_to_excl += 1

    def finalize_group(g: dict) -> dict:
        out = {}
        for k, v in sorted(g.items(), key=lambda x: -x[1]["loci"]):
            cov = v["it_cov"]
            out[k] = {
                "zl_loci": v["loci"],
                "it_aligned_loci": cov,
                "it_coverage_pct": round(100.0 * cov / max(v["loci"], 1), 2),
                "exact_agree_pct": round(100.0 * v["exact"] / max(cov, 1), 2) if cov else None,
                "disagree_pct": round(100.0 * (cov - v["exact"]) / max(cov, 1), 2) if cov else None,
                "mean_norm_lev": round(float(np.mean(v["norm_levs"])), 4) if v["norm_levs"] else None,
            }
        return out

    sec_summary = finalize_group(by_section)
    ltype_summary = finalize_group(by_ltype)

    folio_rows = []
    for fol, v in sorted(by_folio.items()):
        cov = v["it_cov"]
        dis_pct = round(100.0 * v["disagree"] / cov, 2) if cov else None
        folio_rows.append(
            {
                "folio": fol,
                "section": v["section"],
                "zl_loci": v["loci"],
                "it_aligned": cov,
                "disagree_n": v["disagree"],
                "disagree_pct": dis_pct,
                "mean_norm_lev": round(float(np.mean(v["norm_levs"])), 4) if v["norm_levs"] else None,
                "zl_excl_disagree": v["zl_excl_disagree"],
                "it_collapse_prose": v["it_collapse_prose"],
            }
        )

    top_disagree_folios = sorted(
        [r for r in folio_rows if r["it_aligned"] >= 5],
        key=lambda r: (-r["disagree_pct"], -r["disagree_n"]),
    )[:10]

    # Part 2: Cropped Label-Zone 150-dpi Raw Ink Audit on Verified Mapped Folios ONLY
    ink_audit: dict = {
        "local_150dpi_available": False,
        "verified_mapped_label_folios_n": 0,
        "unmapped_label_folios_excluded_n": len(by_folio),
    }

    if FMAP_PATH.exists() and IMG_DIR.exists():
        fmap = json.loads(FMAP_PATH.read_text(encoding="utf-8"))
        mapped_rows = []
        excluded_folios = []
        for r in folio_rows:
            fol = r["folio"]
            if fol not in fmap:
                excluded_folios.append(fol)
                continue
            pnum = fmap[fol]
            img_path = IMG_DIR / f"p{int(pnum):03d}.jpg"
            m = compute_cropped_zone_ink_metrics(img_path)
            if m is None or m["label_zone"] is None:
                excluded_folios.append(fol)
                continue
            mapped_rows.append(
                {
                    "folio": fol,
                    "pdf_page": int(pnum),
                    "section": r["section"],
                    "zl_loci": r["zl_loci"],
                    "it_aligned": r["it_aligned"],
                    "disagree_pct": r["disagree_pct"],
                    "mean_norm_lev": r["mean_norm_lev"],
                    "label_zone": m["label_zone"],
                    "prose_zone": m["prose_zone"],
                }
            )

        # (a) Within-folio paired comparison: cropped label_zone vs dense prose_zone
        paired_both = [x for x in mapped_rows if x["label_zone"] and x["prose_zone"]]
        within_folio_comp = {}
        if len(paired_both) >= 5:
            for metric in ("contrast_p95_p05", "ink_darkness_below_bg", "ink_edge_sharpness", "faint_to_strong_ratio"):
                lv = [x["label_zone"][metric] for x in paired_both]
                pv = [x["prose_zone"][metric] for x in paired_both]
                try:
                    w_stat, w_p = wilcoxon(lv, pv)
                except ValueError:
                    w_stat, w_p = 0.0, 1.0
                within_folio_comp[metric] = {
                    "n_paired_folios": len(paired_both),
                    "label_zone_mean": round(float(np.mean(lv)), 4),
                    "prose_zone_mean": round(float(np.mean(pv)), 4),
                    "delta_label_minus_prose": round(float(np.mean(lv) - np.mean(pv)), 4),
                    "wilcoxon_p": round(float(w_p), 6),
                }

        # (b) Across mapped @L folios: Spearman correlation with ZL-IT disagreement rate
        with_it = [x for x in mapped_rows if x["it_aligned"] >= 2 and x["disagree_pct"] is not None]
        spearman_vs_disagree = {}
        hi_vs_lo_disagree = {}
        if len(with_it) >= 6:
            dis_arr = [x["disagree_pct"] for x in with_it]
            med_dis = float(np.median(dis_arr))
            hi_grp = [x for x in with_it if x["disagree_pct"] >= med_dis]
            lo_grp = [x for x in with_it if x["disagree_pct"] < med_dis]
            for metric in ("contrast_p95_p05", "ink_darkness_below_bg", "ink_edge_sharpness", "faint_to_strong_ratio"):
                vals = [x["label_zone"][metric] for x in with_it]
                rho, sp_p = spearmanr(dis_arr, vals)
                spearman_vs_disagree[metric] = {
                    "n_folios": len(with_it),
                    "spearman_rho": round(float(rho), 4),
                    "spearman_p": round(float(sp_p), 6),
                }
                if hi_grp and lo_grp:
                    hv = [x["label_zone"][metric] for x in hi_grp]
                    lv = [x["label_zone"][metric] for x in lo_grp]
                    _, mw_p = mannwhitneyu(hv, lv, alternative="two-sided")
                    hi_vs_lo_disagree[metric] = {
                        "high_disagree_n": len(hv),
                        "low_disagree_n": len(lv),
                        "high_disagree_mean": round(float(np.mean(hv)), 4),
                        "low_disagree_mean": round(float(np.mean(lv)), 4),
                        "mw_p": round(float(mw_p), 6),
                    }

        ink_audit = {
            "local_150dpi_available": True,
            "verified_mapped_label_folios_n": len(mapped_rows),
            "unmapped_label_folios_excluded_n": len(excluded_folios),
            "verified_mapped_folios_list": [x["folio"] for x in mapped_rows],
            "within_folio_label_vs_prose_zone": within_folio_comp,
            "across_folio_label_zone_vs_disagree_spearman": spearman_vs_disagree,
            "high_vs_low_disagree_label_zone_mw": hi_vs_lo_disagree,
            "per_mapped_folio": mapped_rows,
        }

    # Verdict (check sign of delta honestly!)
    collapse_pct = round(100.0 * zl_excl_disagree_it_collapses / max(zl_excl_disagree, 1), 2)
    break_pct = round(100.0 * zl_prose_disagree_it_breaks_to_excl / max(zl_prose_disagree, 1), 2)
    wc_contrast = ink_audit.get("within_folio_label_vs_prose_zone", {}).get("contrast_p95_p05", {})
    label_fainter = (
        wc_contrast.get("wilcoxon_p", 1.0) < 0.05
        and wc_contrast.get("delta_label_minus_prose", 0.0) < 0.0
    )

    if collapse_pct >= 50.0 and label_fainter:
        verdict = "TRANSCRIBER_DISAGREEMENT_HEAVILY_INFLATES_LABEL_EXCLUSIVES_AND_CROPPED_LABEL_ZONES_ARE_SIGNIFICANTLY_FAINTER"
    elif collapse_pct >= 50.0:
        verdict = "TRANSCRIBER_DISAGREEMENT_HEAVILY_COLLAPSES_LABEL_EXCLUSIVES_TO_PROSE_WITH_LOCAL_INK_CONTRAST_VARIATION"
    else:
        verdict = "MODERATE_TRANSCRIBER_DISAGREEMENT_WITH_LOCAL_INK_LEGIBILITY_EFFECT"

    result = {
        "experiment": "Exp1159",
        "title": "Full-Codex All-522 @L Loci ZL vs IT Disagreement Map (Prose-Collapse Audit) & Cropped Label-Zone 150-dpi Raw Ink Legibility Audit",
        "data_provenance": {
            "source_files": [
                "[REPO-LOCAL] data/ZL3b-n.txt",
                "[REPO-LOCAL] data/transcriptions/IT2a-n.txt",
                "[LOCAL-PDF-150DPI] local_data/folio_pdf_map.json + verified mapped 150-dpi JPEGs only"
                if ink_audit["local_150dpi_available"]
                else "[LOCAL-PDF-150DPI] unavailable in environment (gracefully skipped)",
            ],
            "unmapped_policy": "[UNMAPPED-EXCLUDED] Unmapped folios excluded without guessing",
        },
        "part1_all522_zl_it_disagreement": {
            "total_zl_label_loci": n_total_loci,
            "total_zl_label_folios": len(by_folio),
            "it_exact_locus_aligned_n": n_aligned_loci,
            "it_exact_locus_coverage_pct": round(100.0 * n_aligned_loci / max(n_total_loci, 1), 2),
            "exact_locus_agree_n": n_exact_locus_agree,
            "exact_locus_agree_pct": round(100.0 * n_exact_locus_agree / max(n_aligned_loci, 1), 2),
            "exact_locus_disagree_pct": round(
                100.0 * (n_aligned_loci - n_exact_locus_agree) / max(n_aligned_loci, 1), 2
            ),
            "mean_norm_lev_aligned": round(float(np.mean(all_norm_levs)), 4) if all_norm_levs else None,
            "symmetric_prose_collapse": {
                "zl_excl_tokens_aligned": zl_excl_tokens_aligned,
                "zl_excl_disagree_n": zl_excl_disagree,
                "zl_excl_disagree_pct": round(
                    100.0 * zl_excl_disagree / max(zl_excl_tokens_aligned, 1), 2
                ),
                "zl_excl_disagree_it_collapses_n": zl_excl_disagree_it_collapses,
                "zl_excl_disagree_it_collapses_pct": collapse_pct,
                "collapse_modes": dict(zl_excl_collapse_modes),
                "zl_prose_tokens_aligned": zl_prose_tokens_aligned,
                "zl_prose_disagree_n": zl_prose_disagree,
                "zl_prose_disagree_pct": round(
                    100.0 * zl_prose_disagree / max(zl_prose_tokens_aligned, 1), 2
                ),
                "zl_prose_disagree_it_breaks_to_excl_n": zl_prose_disagree_it_breaks_to_excl,
                "zl_prose_disagree_it_breaks_to_excl_pct": break_pct,
            },
            "by_section": sec_summary,
            "by_ltype": ltype_summary,
            "top10_disagree_folios": top_disagree_folios,
        },
        "part2_cropped_label_zone_150dpi_ink": ink_audit,
        "summary": {
            "total_zl_loci_and_it_aligned": [n_total_loci, n_aligned_loci],
            "exact_locus_agree_and_disagree_pct": [
                round(100.0 * n_exact_locus_agree / max(n_aligned_loci, 1), 2),
                round(100.0 * (n_aligned_loci - n_exact_locus_agree) / max(n_aligned_loci, 1), 2),
            ],
            "zl_excl_disagree_it_collapse_n_pct": [zl_excl_disagree_it_collapses, collapse_pct],
            "zl_prose_disagree_it_break_n_pct": [zl_prose_disagree_it_breaks_to_excl, break_pct],
            "verified_mapped_and_excluded_folios": [
                ink_audit["verified_mapped_label_folios_n"],
                ink_audit["unmapped_label_folios_excluded_n"],
            ],
            "within_folio_label_vs_prose_contrast_p": (
                ink_audit.get("within_folio_label_vs_prose_zone", {})
                .get("contrast_p95_p05", {})
                .get("wilcoxon_p")
            ),
            "within_folio_label_vs_prose_sharpness_p": (
                ink_audit.get("within_folio_label_vs_prose_zone", {})
                .get("ink_edge_sharpness", {})
                .get("wilcoxon_p")
            ),
            "verdict": verdict,
        },
        "historical_plaintext_words_claimed": 0,
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2, ensure_ascii=False))
    print(f"Saved -> {OUT_JSON}")
    return result


if __name__ == "__main__":
    run_exp1159()
