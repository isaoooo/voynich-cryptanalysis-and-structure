#!/usr/bin/env python3
"""
Exp548: Dissecting -m Line-End -> Next-Line w0 Prefix Coupling & Left-Margin Flowchart Interaction.

Prior-check context (src/check_prior_experiments.py):
  - Exp13: Char-level Ending->Onset domino resets to ~0% across mid-paragraph line wraps (p=0.489).
  - Exp457: Left-margin w0 prefix does NOT predict interior line content (null).
  - Exp464: Left-margin w0 clockwise flowchart (o -> qo -> ch -> o) holds in 5/5 prose sections (66.96%).
  - Exp542: Length-matched continuing lines use -m at 1.78x the odds of para-final lines (p=0.0031).
  - Exp546: Length-matched (8..12w) -m continuing lines shift next-line w0 prefix (JSD=0.01925b, p=0.004).

Tests on Currier-B/Other continuing body lines (8..12 words, exact length-matched):
  1. Per-prefix (qo, o, ch, sh, ot, ok, da, ol, other) enrichment on next line's w0 after -m vs non-m
     (Fisher OR & p), plus blind Odd->Even Spearman replication of the 9-prefix log-OR profile.
  2. Interaction with Exp464 clockwise flowchart (o -> qo -> ch -> o): compare clockwise transition rate
     on (line i w0 -> line i+1 w0) when line i ends in -m vs non-m (Fisher OR, p).
  3. Confound check: does line i's OWN w0 prefix differ between -m and non-m lines?
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import _fnum

OUT_JSON = ROOT / "results" / "exp548_m_line_end_to_next_w0_prefix_and_flowchart_audit.json"
STRATA = {8, 9, 10, 11, 12}
PREFS = ["qo", "ch", "sh", "ot", "ok", "da", "ol", "o", "other"]
FLOW_FWD = {("o", "qo"), ("qo", "ch"), ("ch", "o")}
FLOW_BWD = {("qo", "o"), ("ch", "qo"), ("o", "ch")}


def _pref(w: str) -> str:
    for p in ("qo", "ch", "sh", "ot", "ok", "da", "ol", "o"):
        if w.startswith(p):
            return p
    return "other"


def _flow3(w: str) -> str:
    if w.startswith("qo"):
        return "qo"
    if w.startswith("ch"):
        return "ch"
    if w.startswith("o") and not w.startswith(("ot", "ok", "ol")):
        return "o"
    if w.startswith(("ot", "ok", "ol")):
        return "o"
    return ""


def run_exp548() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    paras = []
    cur, cur_fol, cur_ok = [], None, False
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 2:
            continue
        is_start = bool(getattr(ln, "is_para_start_line", False))
        if is_start or ln.folio != cur_fol:
            if len(cur) >= 3 and cur_ok:
                paras.append((cur_fol, cur))
            cur, cur_fol = [], ln.folio
            cur_ok = not (ln.section == "H" and str(ln.language) == "A")
        cur.append([t.word for t in ln.tokens])
    if len(cur) >= 3 and cur_ok:
        paras.append((cur_fol, cur))

    items = []
    for fol, pl in paras:
        odd = _fnum(fol) % 2 == 1
        for li in range(1, len(pl) - 1):
            ws = pl[li]
            if len(ws) not in STRATA:
                continue
            nxt = pl[li + 1]
            items.append({
                "odd": odd,
                "is_m": ws[-1].endswith("m"),
                "cur_p": _pref(ws[0]),
                "nxt_p": _pref(nxt[0]),
                "cur_f3": _flow3(ws[0]),
                "nxt_f3": _flow3(nxt[0]),
            })

    def _pref_table(sub, key):
        cm = Counter(it[key] for it in sub if it["is_m"])
        cnm = Counter(it[key] for it in sub if not it["is_m"])
        tm, tnm = sum(cm.values()), sum(cnm.values())
        rows = []
        lors = []
        for p in PREFS:
            a, b = cm[p], tm - cm[p]
            c, d = cnm[p], tnm - cnm[p]
            orr, pv = fisher_exact([[a, b], [c, d]])
            lor = float(np.log(((a + 0.5) / (tm + 4.5)) / ((c + 0.5) / (tnm + 4.5))))
            lors.append(lor)
            rows.append({
                "prefix": p,
                "after_m_pct": round(100.0 * a / max(tm, 1), 2),
                "after_nonm_pct": round(100.0 * c / max(tnm, 1), 2),
                "fisher_or": round(float(orr), 3),
                "fisher_p": float(f"{pv:.3e}") if pv < 1e-4 else round(float(pv), 5),
                "log_or": round(lor, 3),
            })
        rows.sort(key=lambda x: -x["log_or"])
        return rows, lors

    nxt_all, _ = _pref_table(items, "nxt_p")
    _, lors_odd = _pref_table([it for it in items if it["odd"]], "nxt_p")
    _, lors_even = _pref_table([it for it in items if not it["odd"]], "nxt_p")
    r_oe, p_oe = spearmanr(lors_odd, lors_even)

    cur_all, _ = _pref_table(items, "cur_p")
    _, clors_odd = _pref_table([it for it in items if it["odd"]], "cur_p")
    _, clors_even = _pref_table([it for it in items if not it["odd"]], "cur_p")
    r_cur_oe, p_cur_oe = spearmanr(clors_odd, clors_even)

    # Flowchart interaction (Exp464: o -> qo -> ch -> o)
    m_fwd = m_bwd = nm_fwd = nm_bwd = 0
    for it in items:
        pair = (it["cur_f3"], it["nxt_f3"])
        if pair in FLOW_FWD:
            if it["is_m"]:
                m_fwd += 1
            else:
                nm_fwd += 1
        elif pair in FLOW_BWD:
            if it["is_m"]:
                m_bwd += 1
            else:
                nm_bwd += 1
    or_fl, p_fl = fisher_exact([[m_fwd, m_bwd], [nm_fwd, nm_bwd]])

    res = {
        "experiment": "Exp548",
        "title": "Dissecting -m Line-End -> Next-Line w0 Prefix Coupling & Flowchart Interaction",
        "prior_check": ["Exp13", "Exp457", "Exp464", "Exp542", "Exp546"],
        "n_continuing_lines_8_to_12w": len(items),
        "next_line_w0_prefix_profile": {
            "blind_odd_even_9prefix_spearman_r": round(float(r_oe), 4),
            "blind_odd_even_9prefix_p": round(float(p_oe), 5),
            "ranked_prefixes": nxt_all,
        },
        "own_line_w0_prefix_confound_check": {
            "blind_odd_even_9prefix_spearman_r": round(float(r_cur_oe), 4),
            "blind_odd_even_9prefix_p": round(float(p_cur_oe), 5),
            "top3": cur_all[:3],
            "bottom3": cur_all[-3:],
        },
        "exp464_clockwise_flowchart_interaction": {
            "after_m_clockwise_pct": round(100.0 * m_fwd / max(m_fwd + m_bwd, 1), 2),
            "after_m_n": m_fwd + m_bwd,
            "after_nonm_clockwise_pct": round(100.0 * nm_fwd / max(nm_fwd + nm_bwd, 1), 2),
            "after_nonm_n": nm_fwd + nm_bwd,
            "fisher_or": round(float(or_fl), 3),
            "fisher_p": round(float(p_fl), 5),
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    run_exp548()
