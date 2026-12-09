#!/usr/bin/env python3
"""Exp1189 (v15.262.0): Balneo Q13 Mid-Page P0 Substitute Paragraph-Initiation Marker Audit
& Final Closure of the P0 Decorative-Layout Line of Inquiry.

Prior-Art Delta vs Exp540 & Exp543:
  - Exp540 audited global P0 internal slot anatomy and W0-removal confounds across the codex.
  - Exp543 audited global P0_W1_END p/f gallows stripping vs own-body echo.
  - Neither Exp540 nor Exp543 isolated what replaces p/f on Balneo Q13 Mid-Page P0 (n = 19),
    where Exp1186 discovered W0 p/f plunges from 47.37% -> 10.53% and W1_END p/f plunges
    from 26.95% -> 4.03% (OR = 8.781, p = 1.957e-7).

This closing experiment tests 5 candidate substitute paragraph-initiation markers on Balneo Q13
Mid-Page P0 (n = 19) against Balneo Q13 Page-Top P0 (n = 19), Balneo Q13 Body lines (P1+), and
Other Currier B Mid-Page P0 (Stars Q20, Herbal B, etc.):
  1. k/t gallows substitution on W0 and W1..end;
  2. W0 onset / prefix substitution (qok-/qo-, s-/sh-, ch-, o-, d-, t-/k-, p-/f-) & top W0 forms;
  3. Preceding-line shortening (L_prev) and P0 line-length / token-count shift;
  4. Intervening illustration/label break rate (@L* locus immediately before P0);
  5. 150-dpi raw-ink horizontal left-margin indentation & vertical gap on verified mapped
     Balneo Q13 folios ONLY (local_data/folio_pdf_map.json; unmapped excluded without guessing).

Zero synthetic model expansion. Zero historical plaintext words are claimed.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu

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
from exp1186_currierB_h2_p0_page_top_pf_section_and_blank_gap_audit import (
    parse_intervening_nonprose_before_lids,
)
from ivtff_parser import parse_ivtff

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
OUT_JSON = ROOT / "results" / "exp1189_balneo_q13_mid_p0_substitute_markers_and_p0_layout_closure.json"


def has_pf(w: str) -> bool:
    return ("p" in w) or ("f" in w)


def has_kt(w: str) -> bool:
    return ("k" in w) or ("t" in w)


def onset_class(w: str) -> str:
    if w.startswith(("p", "f")):
        return "p/f"
    if w.startswith(("k", "t")):
        return "k/t"
    if w.startswith("qo"):
        return "qo-"
    if w.startswith(("sh", "s")):
        return "s/sh-"
    if w.startswith("ch"):
        return "ch-"
    if w.startswith("o"):
        return "o-"
    if w.startswith("d"):
        return "d-"
    return "other"


def summarize_lines(recs: list[dict]) -> dict:
    n = len(recs)
    if n == 0:
        return {"n_lines": 0}
    w0s = [r["tokens"][0] for r in recs]
    rest = [w for r in recs for w in r["tokens"][1:]]
    onsets = Counter(onset_class(w) for w in w0s)
    prev_lens = [r["prev_len"] for r in recs if r["prev_len"] is not None]
    return {
        "n_lines": n,
        "W0_pf_pct": round(100.0 * sum(has_pf(w) for w in w0s) / n, 2),
        "W0_kt_pct": round(100.0 * sum(has_kt(w) for w in w0s) / n, 2),
        "W0_any_gallows_pct": round(100.0 * sum(has_pf(w) or has_kt(w) for w in w0s) / n, 2),
        "W0_initial_kt_pct": round(100.0 * sum(w.startswith(("k", "t")) for w in w0s) / n, 2),
        "W0_initial_pf_pct": round(100.0 * sum(w.startswith(("p", "f")) for w in w0s) / n, 2),
        "W1_END_pf_pct": round(100.0 * sum(has_pf(w) for w in rest) / max(1, len(rest)), 2),
        "W1_END_kt_pct": round(100.0 * sum(has_kt(w) for w in rest) / max(1, len(rest)), 2),
        "W0_onset_pct": {k: round(100.0 * onsets[k] / n, 2) for k in ("p/f", "k/t", "qo-", "s/sh-", "ch-", "o-", "d-", "other")},
        "mean_line_len": round(float(np.mean([len(r["tokens"]) for r in recs])), 2),
        "mean_prev_line_len": round(float(np.mean(prev_lens)), 2) if prev_lens else None,
        "prev_short_le4_pct": round(100.0 * sum(1 for x in prev_lens if x <= 4) / len(prev_lens), 2) if prev_lens else None,
        "after_nonprose_illust_pct": round(100.0 * sum(r["after_nonprose"] for r in recs) / n, 2),
        "top8_W0_words": Counter(w0s).most_common(8),
    }


def run_exp1189() -> dict:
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

    balneo_top = []
    balneo_mid = []
    balneo_body = []
    otherB_mid = []
    balneo_mid_lids_by_folio: dict[str, list[int]] = defaultdict(list)

    for fol, lns in folio_lines.items():
        fm = meta.get(fol, {})
        dial = fm.get("L", "?")
        sec_raw = fm.get("I", "?")
        is_balneo = (sec_raw == "B")
        p0_seen = 0
        for li, ln in enumerate(lns):
            ws = ln["tokens"]
            if not ws:
                continue
            rec = {
                "folio": fol,
                "lid": ln["lid"],
                "line_idx": li,
                "n_lines_folio": len(lns),
                "tokens": ws,
                "prev_len": len(lns[li - 1]["tokens"]) if li > 0 else None,
                "after_nonprose": (fol, ln["lid"]) in after_nonprose,
            }
            if ln["is_p0"]:
                is_page_top = (p0_seen == 0 and li == 0)
                p0_seen += 1
                if is_balneo:
                    if is_page_top:
                        balneo_top.append(rec)
                    else:
                        balneo_mid.append(rec)
                        balneo_mid_lids_by_folio[fol].append(li)
                elif dial == "B" and not is_page_top:
                    otherB_mid.append(rec)
            else:
                if is_balneo:
                    balneo_body.append(rec)

    s_top = summarize_lines(balneo_top)
    s_mid = summarize_lines(balneo_mid)
    s_body = summarize_lines(balneo_body)
    s_otherB = summarize_lines(otherB_mid)

    # Key statistical tests: Balneo Mid-Page P0 vs Balneo Body (what distinguishes Mid-Page P0?)
    def fisher_prop(recs1, recs2, fn):
        a = sum(1 for r in recs1 if fn(r))
        b = len(recs1) - a
        c = sum(1 for r in recs2 if fn(r))
        d = len(recs2) - c
        or_v, p_v = fisher_exact([[a, b], [c, d]])
        return {"n1": [a, len(recs1)], "n2": [c, len(recs2)], "OR": round(float(or_v), 3), "p": float(f"{p_v:.3e}")}

    tests_mid_vs_body = {
        "W0_has_kt": fisher_prop(balneo_mid, balneo_body, lambda r: has_kt(r["tokens"][0])),
        "W0_initial_kt": fisher_prop(balneo_mid, balneo_body, lambda r: r["tokens"][0].startswith(("k", "t"))),
        "W0_initial_pf": fisher_prop(balneo_mid, balneo_body, lambda r: r["tokens"][0].startswith(("p", "f"))),
        "W0_any_gallows": fisher_prop(balneo_mid, balneo_body, lambda r: has_pf(r["tokens"][0]) or has_kt(r["tokens"][0])),
        "W0_qo_onset": fisher_prop(balneo_mid, balneo_body, lambda r: r["tokens"][0].startswith("qo")),
        "W0_s_sh_onset": fisher_prop(balneo_mid, balneo_body, lambda r: r["tokens"][0].startswith(("sh", "s"))),
        "prev_line_short_le4": fisher_prop(
            [r for r in balneo_mid if r["prev_len"] is not None],
            [r for r in balneo_body if r["prev_len"] is not None],
            lambda r: r["prev_len"] <= 4,
        ),
        "after_nonprose_illust_label": fisher_prop(balneo_mid, balneo_body, lambda r: r["after_nonprose"]),
    }

    # Preceding line length Mann-Whitney: Balneo Mid P0 vs Balneo Body
    mid_prev = [r["prev_len"] for r in balneo_mid if r["prev_len"] is not None]
    body_prev = [r["prev_len"] for r in balneo_body if r["prev_len"] is not None]
    _, p_prev_len = mannwhitneyu(mid_prev, body_prev, alternative="less") if (mid_prev and body_prev) else (0.0, 1.0)

    # W0 k/t Balneo Mid P0 vs Balneo Page-Top P0
    t_kt_mid_vs_top = fisher_prop(balneo_mid, balneo_top, lambda r: has_kt(r["tokens"][0]))
    t_init_kt_mid_vs_top = fisher_prop(balneo_mid, balneo_top, lambda r: r["tokens"][0].startswith(("k", "t")))

    # Part 5: 150-dpi raw-ink horizontal left-margin & vertical gap audit on verified mapped Balneo Q13 folios
    ink_audit: dict = {"local_150dpi_available": False, "verified_balneo_folios_n": 0}
    if FMAP_PATH.is_file() and IMG_DIR.is_dir():
        try:
            fmap = json.loads(FMAP_PATH.read_text(encoding="utf-8"))
            verified_balneo = [f for f in sorted(balneo_mid_lids_by_folio.keys()) if f in fmap]
            excluded_balneo = [f for f in sorted(balneo_mid_lids_by_folio.keys()) if f not in fmap]
            mid_gaps = []
            body_gaps = []
            mid_lefts = []
            body_lefts = []
            for fol in verified_balneo:
                pnum = int(fmap[fol])
                img_path = IMG_DIR / f"p{pnum:03d}.jpg"
                if not img_path.is_file():
                    continue
                _, _, _, gray_raw = load_jpg_rgb(img_path)
                gray = gray_raw.astype(np.uint8)
                H, W = gray.shape
                sub = gray[int(0.05 * H):int(0.95 * H), int(0.10 * W):int(0.90 * W)]
                bg = float(np.percentile(sub, 80))
                ink = sub < (bg - 20.0)
                row_ink = np.mean(ink, axis=1)
                active = np.where(row_ink >= 0.02)[0]
                if len(active) < 20:
                    continue
                y0, y1 = int(active[0]), int(active[-1])
                n_lns = len(folio_lines[fol])
                pitch = (y1 - y0) / max(1, n_lns)
                mid_set = set(balneo_mid_lids_by_folio[fol])
                for li in range(1, n_lns):
                    yc = int(y0 + (li + 0.5) * pitch)
                    band = ink[max(0, yc - int(0.35 * pitch)):min(ink.shape[0], yc + int(0.35 * pitch)), :]
                    col_ink = np.mean(band, axis=0)
                    cols = np.where(col_ink >= 0.04)[0]
                    left_x = float(cols[0]) / ink.shape[1] if len(cols) > 0 else None
                    # Inter-line whitespace above line li
                    yg0 = max(0, int(y0 + (li - 0.15) * pitch))
                    yg1 = min(ink.shape[0], int(y0 + (li + 0.15) * pitch))
                    gap_white = float(1.0 - np.mean(ink[yg0:yg1, :])) if yg1 > yg0 else None
                    if li in mid_set:
                        if left_x is not None:
                            mid_lefts.append(left_x)
                        if gap_white is not None:
                            mid_gaps.append(gap_white)
                    else:
                        if left_x is not None:
                            body_lefts.append(left_x)
                        if gap_white is not None:
                            body_gaps.append(gap_white)
            _, p_gap = mannwhitneyu(mid_gaps, body_gaps, alternative="greater") if (mid_gaps and body_gaps) else (0.0, 1.0)
            _, p_left = mannwhitneyu(mid_lefts, body_lefts, alternative="two-sided") if (mid_lefts and body_lefts) else (0.0, 1.0)
            ink_audit = {
                "local_150dpi_available": True,
                "verified_balneo_folios_n": len(verified_balneo),
                "excluded_unmapped_balneo_folios_n": len(excluded_balneo),
                "n_mid_p0_measured": len(mid_gaps),
                "n_body_lines_measured": len(body_gaps),
                "gap_whitespace_mid_vs_body": [
                    round(float(np.mean(mid_gaps)), 4) if mid_gaps else None,
                    round(float(np.mean(body_gaps)), 4) if body_gaps else None,
                    float(f"{p_gap:.3e}"),
                ],
                "left_margin_norm_mid_vs_body": [
                    round(float(np.mean(mid_lefts)), 4) if mid_lefts else None,
                    round(float(np.mean(body_lefts)), 4) if body_lefts else None,
                    float(f"{p_left:.3e}"),
                ],
            }
        except Exception as exc:
            ink_audit["error"] = str(exc)

    # Determine dominant substitute mechanism
    drivers = []
    if tests_mid_vs_body["after_nonprose_illust_label"]["p"] < 0.05 and tests_mid_vs_body["after_nonprose_illust_label"]["OR"] > 2.0:
        drivers.append("ILLUST_OR_LABEL_BREAK")
    if tests_mid_vs_body["prev_line_short_le4"]["p"] < 0.05 and tests_mid_vs_body["prev_line_short_le4"]["OR"] > 2.0:
        drivers.append("SHORT_PRECEDING_LINE")
    if tests_mid_vs_body["W0_initial_kt"]["p"] < 0.05 and tests_mid_vs_body["W0_initial_kt"]["OR"] > 2.0:
        drivers.append("W0_INITIAL_KT_GALLOWS")
    if tests_mid_vs_body["W0_has_kt"]["p"] < 0.05 and tests_mid_vs_body["W0_has_kt"]["OR"] > 1.5:
        drivers.append("W0_KT_GALLOWS")
    verdict = (
        "BALNEO_MID_P0_REPLACES_PF_WITH_" + "_AND_".join(drivers) + "_CLOSING_P0_LAYOUT_AUDIT"
        if drivers
        else "BALNEO_MID_P0_LACKS_STRONG_LEXICAL_OR_GALLOWS_SUBSTITUTE_CLOSING_P0_LAYOUT_AUDIT"
    )

    out = {
        "experiment": "Exp1189",
        "title": "Balneo Q13 Mid-Page P0 Substitute Paragraph-Initiation Marker Audit & Final Closure of P0 Decorative-Layout Investigation",
        "prior_art_delta_vs_Exp540_Exp543": (
            "Exp540 audited global P0 internal slot anatomy/W0-removal and Exp543 audited global P0_W1_END p/f stripping vs own-body echo; "
            "Exp1189 specifically audits what replaces p/f on Balneo Q13 Mid-Page P0 (n=19, where p/f plunges to 4.03%) across k/t gallows, "
            "W0 onsets, preceding line length, @L* illustration/label breaks, and verified 150-dpi margins/gaps, closing the P0 layout line of inquiry."
        ),
        "cohorts": {
            "Balneo_Q13_PageTop_P0": s_top,
            "Balneo_Q13_MidPage_P0": s_mid,
            "Balneo_Q13_Body_P1plus": s_body,
            "Other_CurrierB_MidPage_P0": s_otherB,
        },
        "balneo_mid_p0_vs_body_tests": tests_mid_vs_body,
        "balneo_mid_vs_top_kt_tests": {
            "W0_has_kt_mid_vs_top": t_kt_mid_vs_top,
            "W0_initial_kt_mid_vs_top": t_init_kt_mid_vs_top,
        },
        "prev_line_len_mid_vs_body_mw_p": float(f"{p_prev_len:.3e}"),
        "part5_150dpi_balneo_ink_audit": ink_audit,
        "summary": {
            "balneo_mid_vs_top_vs_body_W0_kt_pct": [s_mid["W0_kt_pct"], s_top["W0_kt_pct"], s_body["W0_kt_pct"]],
            "balneo_mid_vs_top_vs_body_W0_init_kt_pct": [s_mid["W0_initial_kt_pct"], s_top["W0_initial_kt_pct"], s_body["W0_initial_kt_pct"]],
            "balneo_mid_vs_body_prev_short_pct_and_p": [
                s_mid["prev_short_le4_pct"],
                s_body["prev_short_le4_pct"],
                tests_mid_vs_body["prev_line_short_le4"]["p"],
            ],
            "balneo_mid_vs_body_after_illust_pct_and_p": [
                s_mid["after_nonprose_illust_pct"],
                s_body["after_nonprose_illust_pct"],
                tests_mid_vs_body["after_nonprose_illust_label"]["p"],
            ],
            "balneo_mid_vs_body_prev_len_mean_and_p": [
                s_mid["mean_prev_line_len"],
                s_body["mean_prev_line_len"],
                float(f"{p_prev_len:.3e}"),
            ],
            "detected_substitute_drivers": drivers,
            "p0_decorative_layout_investigation_status": "CLOSED",
            "verdict": verdict,
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Exp1189 complete -> {OUT_JSON.name}")
    print("  Summary:", json.dumps(out["summary"], ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp1189()
