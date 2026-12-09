#!/usr/bin/env python3
"""Exp1186 (v15.261.0): Section-by-Section & Inter-Paragraph Physical-Gap Decomposition of
Currier B / H2 Page-Top P0 p/f 3.3-3.9x Concentration vs Currier A / H1 Flatness.

In Exp1183, P0_W1_END p/f gallows showed a dramatic dialect/scribe divergence:
  - Currier B: Page-Top 26.47% vs Mid-Page 9.74% (OR = 3.335, p = 2.13e-7);
  - Scribe H2: Page-Top 28.37% vs Mid-Page 9.20% (OR = 3.912, p = 2.20e-7);
  - Currier A / Scribe H1: Flat (22.96% vs 19.91%, p = 0.356; H1 22.18% vs 20.10%, p = 0.569).

This experiment separates two competing causes of the Currier B / H2 Mid-Page drop:
  (A) Physical vertical-clearance constraint (tight consecutive prose lines suppress tall
      p/f ascenders on Mid-Page P0, whereas an intervening illustration/label gap or short
      preceding final line restores p/f); vs
  (B) Scribal / section-specific layout convention (e.g. Balneo Q13 dense continuous blocks
      vs Herbal A illustration-separated blocks vs Stars Q20 recipe paragraphs).

Tested across:
  1. Exact Section x Currier x Scribe stratification (Herbal A, Herbal B, Balneo Q13,
     Pharma, Stars Q20).
  2. Preceding-boundary physical regime of every Mid-Page P0 directly from ZL3b-n locus tags:
       - MID_AFTER_ILLUST_OR_LABEL (non-prose @L* locus immediately preceding P0);
       - MID_AFTER_SHORT_LINE (preceding prose paragraph ended with L <= 4 tokens);
       - MID_TIGHT_CONSECUTIVE (preceding prose paragraph ended with L >= 5 tokens).
  3. 150-dpi raw-ink folio line-pitch (vertical inter-line spacing in px) across verified
     mapped folios ONLY (local_data/folio_pdf_map.json; unmapped excluded without guessing).

Zero synthetic model expansion. Zero historical plaintext words are claimed.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp1143_herbalA_all87_masked_dfa_equalized_and_scribe_pen_geometry import (
    FMAP_PATH,
    IMG_DIR,
    load_jpg_rgb,
)
from exp1168_zl_it_unanimous_lines_lag1_delta_ring1_and_k108_coverage_audit import (
    parse_zl_prose_lines_ordered,
)
from ivtff_parser import parse_ivtff

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
OUT_JSON = ROOT / "results" / "exp1186_currierB_h2_p0_page_top_pf_section_and_blank_gap_audit.json"


def has_pf(w: str) -> bool:
    return ("p" in w) or ("f" in w)


def parse_intervening_nonprose_before_lids(zl_path: Path) -> set[tuple[str, str]]:
    """Return set of (folio, lid) prose loci that are immediately preceded on the same folio
    by a non-prose locus (e.g., @Lf, @Lc, @Lz, @Ls, @Cc, @Ri, @Ro)."""
    after_nonprose = set()
    prev_fol = None
    prev_was_nonprose = False
    for line in zl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = re.match(r"^<(f\d+[rv]\d?)\.(\d+),([^>]+)>", line)
        if not m:
            continue
        fol, lid, loc = m.group(1), m.group(2), m.group(3)
        if fol != prev_fol:
            prev_fol = fol
            prev_was_nonprose = False
        is_prose = ("P" in loc)
        if is_prose:
            if prev_was_nonprose:
                after_nonprose.add((fol, lid))
            prev_was_nonprose = False
        else:
            prev_was_nonprose = True
    return after_nonprose


def _rate_block(recs: list[dict]) -> dict:
    n_p0 = len(recs)
    w0_pf = sum(1 for r in recs if r["w0_pf"])
    rest_pf = sum(r["rest_pf_n"] for r in recs)
    rest_n = sum(r["rest_n"] for r in recs)
    return {
        "n_p0": n_p0,
        "W0_pf_pct": round(100.0 * w0_pf / max(1, n_p0), 2),
        "W1_END_pf_pct": round(100.0 * rest_pf / max(1, rest_n), 2),
        "W1_END_pf_n_and_tot": [rest_pf, rest_n],
    }


def run_exp1186() -> dict:
    if not ZL_PATH.is_file() and OUT_JSON.is_file():
        return json.loads(OUT_JSON.read_text(encoding="utf-8"))

    _, _, meta = parse_ivtff(str(ZL_PATH), exclude_uncertain=True)
    zl_lines = parse_zl_prose_lines_ordered(ZL_PATH)
    after_nonprose = parse_intervening_nonprose_before_lids(ZL_PATH)

    folio_lines: dict[str, list[dict]] = defaultdict(list)
    seen_paras = set()
    for ln in zl_lines:
        pkey = (ln["folio"], ln["para_id"])
        is_p0 = pkey not in seen_paras
        if is_p0:
            seen_paras.add(pkey)
        ln_c = dict(ln)
        ln_c["is_p0"] = is_p0
        folio_lines[ln["folio"]].append(ln_c)

    p0_records = []
    for fol, lns in folio_lines.items():
        fm = meta.get(fol, {})
        dial = fm.get("L", "?")
        scr = fm.get("H", "?")
        sec_raw = fm.get("I", "?")
        if sec_raw == "H" and dial == "A":
            sec_lbl = "Herbal_A"
        elif sec_raw == "H" and dial == "B":
            sec_lbl = "Herbal_B"
        elif sec_raw == "B":
            sec_lbl = "Balneo_Q13"
        elif sec_raw == "S":
            sec_lbl = "Stars_Q20"
        elif sec_raw == "P":
            sec_lbl = "Pharma"
        else:
            sec_lbl = f"Other_{sec_raw}"

        p0_seen = 0
        for li, ln in enumerate(lns):
            if not ln["is_p0"]:
                continue
            ws = ln["tokens"]
            if not ws:
                continue
            is_page_top = (p0_seen == 0 and li == 0)
            p0_seen += 1

            # Determine physical boundary regime for Mid-Page P0
            if is_page_top:
                regime = "PAGE_TOP"
                prev_len = None
            else:
                prev_len = len(lns[li - 1]["tokens"]) if li > 0 else 0
                if (fol, ln["lid"]) in after_nonprose:
                    regime = "MID_AFTER_ILLUST_OR_LABEL"
                elif prev_len <= 4:
                    regime = "MID_AFTER_SHORT_LINE"
                else:
                    regime = "MID_TIGHT_CONSECUTIVE"

            p0_records.append({
                "folio": fol,
                "lid": ln["lid"],
                "dial": dial,
                "scribe": f"H{scr}" if scr in ("1", "2", "3") else "?",
                "section": sec_lbl,
                "is_page_top": is_page_top,
                "regime": regime,
                "prev_line_len": prev_len,
                "n_lines_in_folio": len(lns),
                "w0_pf": has_pf(ws[0]),
                "rest_n": len(ws) - 1,
                "rest_pf_n": sum(1 for w in ws[1:] if has_pf(w)),
            })

    # Part 1: Section-by-section Page-Top vs Mid-Page breakdown
    sec_breakdown = {}
    for sec in ("Herbal_A", "Herbal_B", "Balneo_Q13", "Pharma", "Stars_Q20"):
        sub = [r for r in p0_records if r["section"] == sec]
        top = [r for r in sub if r["is_page_top"]]
        mid = [r for r in sub if not r["is_page_top"]]
        tb = _rate_block(top)
        mb = _rate_block(mid)
        a, b = tb["W1_END_pf_n_and_tot"][0], tb["W1_END_pf_n_and_tot"][1] - tb["W1_END_pf_n_and_tot"][0]
        c, d = mb["W1_END_pf_n_and_tot"][0], mb["W1_END_pf_n_and_tot"][1] - mb["W1_END_pf_n_and_tot"][0]
        or_v, pv = fisher_exact([[a, b], [c, d]]) if (a + b > 0 and c + d > 0) else (1.0, 1.0)
        sec_breakdown[sec] = {
            "page_top": tb,
            "mid_page": mb,
            "W1_END_top_vs_mid_OR": round(float(or_v), 3),
            "W1_END_top_vs_mid_p": float(f"{pv:.3e}"),
        }

    # Part 2: Mid-Page physical boundary regime audit (All, Currier A, Currier B, H2)
    regime_audit = {}
    for cohort_name, filt in [
        ("All_MS408", lambda r: True),
        ("Currier_A", lambda r: r["dial"] == "A"),
        ("Currier_B", lambda r: r["dial"] == "B"),
        ("Scribe_H2", lambda r: r["scribe"] == "H2"),
    ]:
        sub = [r for r in p0_records if filt(r)]
        by_reg = {
            reg: _rate_block([r for r in sub if r["regime"] == reg])
            for reg in ("PAGE_TOP", "MID_AFTER_ILLUST_OR_LABEL", "MID_AFTER_SHORT_LINE", "MID_TIGHT_CONSECUTIVE")
        }
        # Compare MID_AFTER_SHORT_LINE vs MID_TIGHT_CONSECUTIVE
        s_blk = by_reg["MID_AFTER_SHORT_LINE"]["W1_END_pf_n_and_tot"]
        t_blk = by_reg["MID_TIGHT_CONSECUTIVE"]["W1_END_pf_n_and_tot"]
        if s_blk[1] > 0 and t_blk[1] > 0:
            or_st, p_st = fisher_exact([[s_blk[0], s_blk[1] - s_blk[0]], [t_blk[0], t_blk[1] - t_blk[0]]])
        else:
            or_st, p_st = 1.0, 1.0
        # Compare MID_OPEN (ILLUST + SHORT) vs MID_TIGHT_CONSECUTIVE
        o_pf = by_reg["MID_AFTER_ILLUST_OR_LABEL"]["W1_END_pf_n_and_tot"][0] + s_blk[0]
        o_n = by_reg["MID_AFTER_ILLUST_OR_LABEL"]["W1_END_pf_n_and_tot"][1] + s_blk[1]
        if o_n > 0 and t_blk[1] > 0:
            or_ot, p_ot = fisher_exact([[o_pf, o_n - o_pf], [t_blk[0], t_blk[1] - t_blk[0]]])
        else:
            or_ot, p_ot = 1.0, 1.0
        regime_audit[cohort_name] = {
            "regimes": by_reg,
            "mid_short_vs_tight_OR_p": [round(float(or_st), 3), float(f"{p_st:.3e}")],
            "mid_open_vs_tight_OR_p": [round(float(or_ot), 3), float(f"{p_ot:.3e}")],
        }

    # Part 3: 150-dpi Vertical Line-Pitch Audit on VERIFIED MAPPED folios ONLY
    pitch_audit: dict = {
        "local_150dpi_available": False,
        "verified_mapped_folios_n": 0,
        "excluded_unmapped_folios_n": len(folio_lines),
    }
    if FMAP_PATH.is_file() and IMG_DIR.is_dir():
        try:
            fmap = json.loads(FMAP_PATH.read_text(encoding="utf-8"))
            fol_rows = []
            excluded_n = sum(1 for f in folio_lines if f not in fmap)
            for fol, lns in sorted(folio_lines.items()):
                if fol not in fmap or len(lns) < 6:
                    continue
                pnum = int(fmap[fol])
                img_path = IMG_DIR / f"p{pnum:03d}.jpg"
                if not img_path.is_file():
                    continue
                _, _, _, gray_raw = load_jpg_rgb(img_path)
                gray = gray_raw.astype(np.uint8)
                H, W = gray.shape
                sub = gray[int(0.06 * H):int(0.92 * H), int(0.14 * W):int(0.86 * W)]
                bg = float(np.percentile(sub, 80))
                row_ink = np.mean(sub < (bg - 20.0), axis=1)
                active_rows = np.where(row_ink >= 0.025)[0]
                if len(active_rows) < 20:
                    continue
                text_span_px = int(active_rows[-1] - active_rows[0])
                line_pitch_px = text_span_px / max(1, len(lns))

                mid_recs = [r for r in p0_records if r["folio"] == fol and not r["is_page_top"]]
                mid_pf_rate = (
                    100.0 * sum(r["rest_pf_n"] for r in mid_recs) / max(1, sum(r["rest_n"] for r in mid_recs))
                    if mid_recs and sum(r["rest_n"] for r in mid_recs) > 0
                    else None
                )
                fm = meta.get(fol, {})
                fol_rows.append({
                    "folio": fol,
                    "dial": fm.get("L", "?"),
                    "scribe": f"H{fm.get('H', '?')}",
                    "n_lines": len(lns),
                    "line_pitch_px": round(float(line_pitch_px), 2),
                    "mid_p0_pf_pct": round(mid_pf_rate, 2) if mid_pf_rate is not None else None,
                })

            h1_p = [x["line_pitch_px"] for x in fol_rows if x["scribe"] == "H1"]
            h2_p = [x["line_pitch_px"] for x in fol_rows if x["scribe"] == "H2"]
            h3_p = [x["line_pitch_px"] for x in fol_rows if x["scribe"] == "H3"]
            _, p_h1_h2 = mannwhitneyu(h1_p, h2_p, alternative="two-sided") if (h1_p and h2_p) else (0.0, 1.0)
            with_mid = [x for x in fol_rows if x["mid_p0_pf_pct"] is not None]
            if len(with_mid) >= 10:
                sp_r, sp_p = spearmanr([x["line_pitch_px"] for x in with_mid], [x["mid_p0_pf_pct"] for x in with_mid])
            else:
                sp_r, sp_p = 0.0, 1.0

            pitch_audit = {
                "local_150dpi_available": True,
                "verified_mapped_folios_n": len(fol_rows),
                "excluded_unmapped_folios_n": excluded_n,
                "mean_line_pitch_px_H1_H2_H3": [
                    round(float(np.mean(h1_p)), 2) if h1_p else None,
                    round(float(np.mean(h2_p)), 2) if h2_p else None,
                    round(float(np.mean(h3_p)), 2) if h3_p else None,
                ],
                "H1_vs_H2_pitch_mannwhitney_p": float(f"{p_h1_h2:.3e}"),
                "pitch_vs_mid_p0_pf_spearman": {
                    "n_folios_with_mid_p0": len(with_mid),
                    "spearman_r": round(float(sp_r), 4),
                    "p_val": float(f"{sp_p:.3e}"),
                },
            }
        except Exception as exc:
            pitch_audit["error"] = str(exc)

    b_open_p = regime_audit["Currier_B"]["mid_open_vs_tight_OR_p"][1]
    b_open_or = regime_audit["Currier_B"]["mid_open_vs_tight_OR_p"][0]
    if b_open_p < 0.05 and b_open_or > 1.3:
        verdict = "PHYSICAL_CLEARANCE_AND_SECTION_DENSITY_DRIVE_CURRIER_B_MID_PAGE_PF_DROP"
    else:
        verdict = "SCRIBAL_AND_SECTION_LAYOUT_CONVENTION_DRIVES_CURRIER_B_H2_PAGE_TOP_PF_SPIKE"

    out = {
        "experiment": "Exp1186",
        "title": "Section-by-Section, Inter-Paragraph Boundary & 150-dpi Line-Pitch Audit of Currier B / H2 Page-Top P0 p/f Concentration",
        "data_provenance": {
            "source_files": [
                "data/ZL3b-n.txt",
                "local_data/folio_pdf_map.json + verified 150-dpi JPEGs only"
                if pitch_audit["local_150dpi_available"]
                else "local_data/ unavailable",
            ],
            "total_p0_paragraphs": len(p0_records),
        },
        "part1_section_breakdown": sec_breakdown,
        "part2_mid_page_physical_regimes": regime_audit,
        "part3_150dpi_line_pitch_audit": pitch_audit,
        "summary": {
            "section_top_vs_mid_W1_pf_pct_HA_HB_Balneo_Stars": [
                [sec_breakdown["Herbal_A"]["page_top"]["W1_END_pf_pct"], sec_breakdown["Herbal_A"]["mid_page"]["W1_END_pf_pct"], sec_breakdown["Herbal_A"]["W1_END_top_vs_mid_OR"]],
                [sec_breakdown["Herbal_B"]["page_top"]["W1_END_pf_pct"], sec_breakdown["Herbal_B"]["mid_page"]["W1_END_pf_pct"], sec_breakdown["Herbal_B"]["W1_END_top_vs_mid_OR"]],
                [sec_breakdown["Balneo_Q13"]["page_top"]["W1_END_pf_pct"], sec_breakdown["Balneo_Q13"]["mid_page"]["W1_END_pf_pct"], sec_breakdown["Balneo_Q13"]["W1_END_top_vs_mid_OR"]],
                [sec_breakdown["Stars_Q20"]["page_top"]["W1_END_pf_pct"], sec_breakdown["Stars_Q20"]["mid_page"]["W1_END_pf_pct"], sec_breakdown["Stars_Q20"]["W1_END_top_vs_mid_OR"]],
            ],
            "currierB_mid_open_vs_tight_OR_p": regime_audit["Currier_B"]["mid_open_vs_tight_OR_p"],
            "all_mid_open_vs_tight_OR_p": regime_audit["All_MS408"]["mid_open_vs_tight_OR_p"],
            "h1_h2_h3_line_pitch_px": pitch_audit.get("mean_line_pitch_px_H1_H2_H3"),
            "h1_vs_h2_pitch_p": pitch_audit.get("H1_vs_H2_pitch_mannwhitney_p"),
            "pitch_vs_mid_pf_r_p": [
                pitch_audit.get("pitch_vs_mid_p0_pf_spearman", {}).get("spearman_r"),
                pitch_audit.get("pitch_vs_mid_p0_pf_spearman", {}).get("p_val"),
            ],
            "verdict": verdict,
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Exp1186 complete -> {OUT_JSON.name}")
    print("  Summary:", json.dumps(out["summary"], ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp1186()
