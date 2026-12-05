#!/usr/bin/env python3
"""
Exp551: Scope, Ending Specificity & Cross-Section Audit of [-m] -> [newline] -> [qo-] Avoidance.

Prior-check context (src/check_prior_experiments.py):
  - Exp13: Char-level Ending->Onset domino resets to ~0% across line wraps (p=0.489).
  - Exp431: Within a line, [-edy] strongly attracts [qo-] while qo- avoids line-final position.
  - Exp542: Exact word-count matched continuing lines use -m at 1.78x the odds of para-final lines.
  - Exp548: After length-matched (8..12w) -m continuing lines, next-line w0 qo- drops 2.5x
            (8.46% vs 18.84%, OR=0.398, p=2.33e-5).

Tests on Currier-B/Other continuing body lines (8..12 words):
  1. Spatial scope: compare qo- rate after -m vs non-m on:
       (a) Next line Word 0 (w0)
       (b) Next line Interior (w1..end)
       (c) Same line Interior (w1..L-2, confound check)
  2. All 5 major line-final endings (-m, -y, -n, -l, -r) -> next-line w0 qo- rate + blind Odd->Even.
  3. Cross-section consistency across Q20, Balneo, Herbal_B, Other_Prose + blind Odd vs Even.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import _fnum

OUT_JSON = ROOT / "results" / "exp551_m_to_next_qo_scope_endings_and_cross_section_audit.json"
STRATA = {8, 9, 10, 11, 12}
ENDINGS = ["m", "y", "n", "l", "r"]


def _sec(ln) -> str:
    fn = _fnum(ln.folio)
    if 75 <= fn <= 84:
        return "Balneo"
    if 103 <= fn <= 116:
        return "Q20"
    if ln.section == "H" and str(ln.language) == "B":
        return "Herbal_B"
    if ln.section == "H" and str(ln.language) == "A":
        return "Herbal_A"
    return "Other_Prose"


def run_exp551() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    paras = []
    cur, cur_fol, cur_sec = [], None, None
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 2:
            continue
        sec = _sec(ln)
        is_start = bool(getattr(ln, "is_para_start_line", False))
        if is_start or ln.folio != cur_fol:
            if len(cur) >= 3 and cur_sec != "Herbal_A":
                paras.append((cur_fol, cur_sec, cur))
            cur, cur_fol, cur_sec = [], ln.folio, sec
        cur.append([t.word for t in ln.tokens])
    if len(cur) >= 3 and cur_sec != "Herbal_A":
        paras.append((cur_fol, cur_sec, cur))

    items = []
    for fol, sec, pl in paras:
        odd = _fnum(fol) % 2 == 1
        for li in range(1, len(pl) - 1):
            ws = pl[li]
            if len(ws) not in STRATA:
                continue
            nxt = pl[li + 1]
            end_ch = ws[-1][-1] if ws[-1] else ""
            nxt_w0_qo = nxt[0].startswith("qo")
            nxt_int = nxt[1:]
            nxt_int_qo = sum(1 for w in nxt_int if w.startswith("qo")) / max(len(nxt_int), 1)
            own_int = ws[1:-1]
            own_int_qo = sum(1 for w in own_int if w.startswith("qo")) / max(len(own_int), 1)
            items.append({
                "sec": sec, "odd": odd, "end": end_ch, "is_m": end_ch == "m",
                "nxt_w0_qo": nxt_w0_qo, "nxt_int_qo": nxt_int_qo, "own_int_qo": own_int_qo,
            })

    m_it = [it for it in items if it["is_m"]]
    nm_it = [it for it in items if not it["is_m"]]

    # 1. Spatial scope
    a = sum(it["nxt_w0_qo"] for it in m_it)
    b = len(m_it) - a
    c = sum(it["nxt_w0_qo"] for it in nm_it)
    d = len(nm_it) - c
    or_w0, p_w0 = fisher_exact([[a, b], [c, d]])

    p_nxt_int = float(mannwhitneyu([it["nxt_int_qo"] for it in m_it],
                                   [it["nxt_int_qo"] for it in nm_it], alternative="two-sided")[1])
    p_own_int = float(mannwhitneyu([it["own_int_qo"] for it in m_it],
                                   [it["own_int_qo"] for it in nm_it], alternative="two-sided")[1])

    # 2. All 5 endings -> next_w0 qo- rate + blind Odd->Even
    end_rows = []
    odd_rates, even_rates = [], []
    for ec in ENDINGS:
        sub = [it for it in items if it["end"] == ec]
        other = [it for it in items if it["end"] != ec]
        aa = sum(it["nxt_w0_qo"] for it in sub)
        cc = sum(it["nxt_w0_qo"] for it in other)
        orr, pv = fisher_exact([[aa, len(sub) - aa], [cc, len(other) - cc]])
        s_odd = [it for it in sub if it["odd"]]
        s_ev = [it for it in sub if not it["odd"]]
        ro = 100.0 * sum(it["nxt_w0_qo"] for it in s_odd) / max(len(s_odd), 1)
        re_ = 100.0 * sum(it["nxt_w0_qo"] for it in s_ev) / max(len(s_ev), 1)
        odd_rates.append(ro)
        even_rates.append(re_)
        end_rows.append({
            "ending": f"-{ec}",
            "n_lines": len(sub),
            "next_w0_qo_pct": round(100.0 * aa / max(len(sub), 1), 2),
            "odd_pct": round(ro, 2),
            "even_pct": round(re_, 2),
            "fisher_or_vs_rest": round(float(orr), 3),
            "fisher_p": float(f"{pv:.3e}") if pv < 1e-4 else round(float(pv), 5),
        })
    r_oe_5, p_oe_5 = spearmanr(odd_rates, even_rates)

    # 3. Cross-section & blind Odd/Even breakdown for [-m] -> next w0 qo-
    by_sec = {}
    for sec in ("Q20", "Balneo", "Herbal_B", "Other_Prose"):
        sub = [it for it in items if it["sec"] == sec]
        sm = [it for it in sub if it["is_m"]]
        snm = [it for it in sub if not it["is_m"]]
        aa, cc = sum(it["nxt_w0_qo"] for it in sm), sum(it["nxt_w0_qo"] for it in snm)
        orr, pv = fisher_exact([[aa, len(sm) - aa], [cc, len(snm) - cc]]) if sm and snm else (1.0, 1.0)
        by_sec[sec] = {
            "n_m": len(sm), "n_nonm": len(snm),
            "after_m_qo_pct": round(100.0 * aa / max(len(sm), 1), 2),
            "after_nonm_qo_pct": round(100.0 * cc / max(len(snm), 1), 2),
            "fisher_or": round(float(orr), 3),
            "fisher_p": float(f"{pv:.3e}") if pv < 1e-4 else round(float(pv), 5),
        }

    oe_m = {}
    for par_lbl, flag in (("Odd", True), ("Even", False)):
        sub = [it for it in items if it["odd"] == flag]
        sm = [it for it in sub if it["is_m"]]
        snm = [it for it in sub if not it["is_m"]]
        aa, cc = sum(it["nxt_w0_qo"] for it in sm), sum(it["nxt_w0_qo"] for it in snm)
        orr, pv = fisher_exact([[aa, len(sm) - aa], [cc, len(snm) - cc]])
        oe_m[par_lbl] = {
            "after_m_qo_pct": round(100.0 * aa / max(len(sm), 1), 2),
            "after_nonm_qo_pct": round(100.0 * cc / max(len(snm), 1), 2),
            "fisher_or": round(float(orr), 3),
            "fisher_p": float(f"{pv:.3e}") if pv < 1e-4 else round(float(pv), 5),
        }

    res = {
        "experiment": "Exp551",
        "title": "Scope, 5-Ending Comparison & Cross-Section Audit of [-m] -> [newline] -> [qo-] Avoidance",
        "prior_check": ["Exp13", "Exp431", "Exp542", "Exp546", "Exp548"],
        "spatial_scope": {
            "next_line_w0_qo_after_m_pct": round(100.0 * a / max(len(m_it), 1), 2),
            "next_line_w0_qo_after_nonm_pct": round(100.0 * c / max(len(nm_it), 1), 2),
            "next_line_w0_or": round(float(or_w0), 3),
            "next_line_w0_p": float(f"{p_w0:.3e}"),
            "next_line_interior_qo_after_m_pct": round(100.0 * float(np.mean([it["nxt_int_qo"] for it in m_it])), 2),
            "next_line_interior_qo_after_nonm_pct": round(100.0 * float(np.mean([it["nxt_int_qo"] for it in nm_it])), 2),
            "next_line_interior_mw_p": round(p_nxt_int, 5),
            "own_line_interior_qo_m_pct": round(100.0 * float(np.mean([it["own_int_qo"] for it in m_it])), 2),
            "own_line_interior_qo_nonm_pct": round(100.0 * float(np.mean([it["own_int_qo"] for it in nm_it])), 2),
            "own_line_interior_mw_p": round(p_own_int, 5),
        },
        "five_endings_to_next_w0_qo": {
            "blind_odd_even_spearman_r": round(float(r_oe_5), 4),
            "blind_odd_even_p": round(float(p_oe_5), 5),
            "endings": end_rows,
        },
        "by_section": by_sec,
        "blind_odd_even_m_vs_nonm": oe_m,
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    run_exp551()
