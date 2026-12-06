#!/usr/bin/env python3
"""
Exp569: Inline vs Cross-Line-Break Persistence & Switch-Trigger Anatomy of -edy/-ey Self-Chains.

Prior-check context (src/check_prior_experiments.py):
  - Attacks W4 (mechanistic scope of -edy vs -ey self-chaining).
  - Exp567 established massive left-context self-chains across 23/24 same-stem minimal pairs:
    prev -edy (+9.68pp, p=0.00002) and prev -ey (-12.65pp, p<1e-5).
  - Exp13 established ~0% cross-line-break retention for character ending->onset MI.

Tests on Currier-B/Other multi-line prose paragraphs:
  1. Inline vs Mid-Paragraph Line-Wrap Self-Clustering:
     Compute the exact odds ratio & lift for `(-edy -> -edy)` and `(-ey -> -ey)` strictly
     WITHIN-LINE vs strictly ACROSS MID-PARAGRAPH LINE WRAPS (w_last -> next w_0), plus
     within-paragraph line-to-next-line `-edy` and `-ey` share autocorrelation (Odd & Even).
  2. Switch-Trigger Boundary Anatomy:
     Compare 1-word intervening bridges `[ -edy | X | -ey ]` (switch) vs `[ -edy | X | -edy ]`
     (stay), and `[ -ey | X | -edy ]` vs `[ -ey | X | -ey ]`, to identify which intervening
     prefixes/suffixes trigger a mode switch vs preserve the chain.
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
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import CLOSE_SUFS, _fnum

OUT_JSON = ROOT / "results" / "exp569_edy_ey_self_chain_inline_vs_linewrap_and_switch_triggers.json"
PREFS = ["qo", "ch", "sh", "ok", "ot", "da", "ol", "o", "d", "s", "l", "y"]


def _is_edy(w: str) -> bool:
    return w.endswith("edy") and len(w) > 4


def _is_ey(w: str) -> bool:
    return w.endswith("ey") and not w.endswith("edy") and len(w) > 3


def _tag(w: str) -> str:
    if _is_edy(w):
        return "EDY"
    if _is_ey(w):
        return "EY"
    return "OTH"


def _pref(w: str) -> str:
    for p in PREFS:
        if w.startswith(p) and len(w) > len(p) + 1:
            return p
    return "other"


def _suf(w: str) -> str:
    for s in CLOSE_SUFS:
        if w.endswith(s) and len(w) > len(s) + 1:
            return s
    return "other"


def _pair_or(pairs: list[tuple[str, str]]) -> dict:
    # Restrict to pairs where both elements are in {EDY, EY}
    ee = sum(1 for a, b in pairs if a == "EDY" and b == "EDY")
    ey = sum(1 for a, b in pairs if a == "EDY" and b == "EY")
    ye = sum(1 for a, b in pairs if a == "EY" and b == "EDY")
    yy = sum(1 for a, b in pairs if a == "EY" and b == "EY")
    n = ee + ey + ye + yy
    if n < 10:
        return {"n_edy_ey_pairs": n}
    or_val, p_val = fisher_exact([[ee, ey], [ye, yy]])
    same_pct = 100.0 * (ee + yy) / n
    p_e1 = (ee + ey) / n
    p_e2 = (ee + ye) / n
    exp_same_pct = 100.0 * (p_e1 * p_e2 + (1 - p_e1) * (1 - p_e2))
    return {
        "n_edy_ey_pairs": n,
        "counts_ee_ey_ye_yy": [ee, ey, ye, yy],
        "same_pct": round(same_pct, 2),
        "expected_same_pct": round(exp_same_pct, 2),
        "excess_same_pp": round(same_pct - exp_same_pct, 2),
        "fisher_or": round(float(or_val), 4),
        "fisher_p": float(f"{p_val:.3e}"),
    }


def run_exp569() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Group into Currier-B/Other prose paragraphs
    paras = []
    cur, cur_fol, cur_ok = [], None, False
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 2:
            continue
        is_start = bool(getattr(ln, "is_para_start_line", False))
        if is_start or ln.folio != cur_fol:
            if len(cur) >= 2 and cur_ok:
                paras.append((cur_fol, cur))
            cur, cur_fol = [], ln.folio
            cur_ok = not (ln.section == "H" and str(ln.language) == "A")
        cur.append([t.word for t in ln.tokens])
    if len(cur) >= 2 and cur_ok:
        paras.append((cur_fol, cur))

    inline_adj_all, inline_adj_odd, inline_adj_evn = [], [], []
    inline_skip_all, inline_skip_odd, inline_skip_evn = [], [], []
    wrap_adj_all, wrap_adj_odd, wrap_adj_evn = [], [], []
    wrap_last_edy_ey_all, wrap_last_edy_ey_odd, wrap_last_edy_ey_evn = [], [], []

    # Line-to-next-line paragraph-centered correlation
    line_prev_e, line_next_e = [], []
    line_prev_e_odd, line_next_e_odd = [], []
    line_prev_e_evn, line_next_e_evn = [], []

    # Switch-trigger bridges [A, X, B] where A, B in {EDY, EY} and X == OTH
    stay_x_pref, switch_x_pref = Counter(), Counter()
    stay_x_suf, switch_x_suf = Counter(), Counter()
    stay_x_odd_pref, switch_x_odd_pref = Counter(), Counter()
    stay_x_evn_pref, switch_x_evn_pref = Counter(), Counter()

    for fol, pl in paras:
        odd = _fnum(fol) % 2 == 1
        # Paragraph-level mean -edy/(edy+ey) for centering
        line_ratios = []
        for words in pl:
            tags = [_tag(w) for w in words]
            # 1. Strictly adjacent inline pairs
            for a, b in zip(tags, tags[1:]):
                inline_adj_all.append((a, b))
                (inline_adj_odd if odd else inline_adj_evn).append((a, b))
            # 2. Next-occurring {EDY, EY} token within the same line (ignoring OTH)
            ee_seq = [(i, t) for i, t in enumerate(tags) if t != "OTH"]
            for (i1, t1), (i2, t2) in zip(ee_seq, ee_seq[1:]):
                inline_skip_all.append((t1, t2))
                (inline_skip_odd if odd else inline_skip_evn).append((t1, t2))
                if i2 == i1 + 2:
                    mid_w = words[i1 + 1]
                    mp = _pref(mid_w)
                    ms = _suf(mid_w)
                    if t1 == t2:
                        stay_x_pref[mp] += 1
                        stay_x_suf[ms] += 1
                        (stay_x_odd_pref if odd else stay_x_evn_pref)[mp] += 1
                    else:
                        switch_x_pref[mp] += 1
                        switch_x_suf[ms] += 1
                        (switch_x_odd_pref if odd else switch_x_evn_pref)[mp] += 1
            n_e = sum(1 for t in tags if t == "EDY")
            n_y = sum(1 for t in tags if t == "EY")
            line_ratios.append(n_e / (n_e + n_y) if (n_e + n_y) >= 2 else None)

        # Mid-paragraph line wraps
        for w1, w2 in zip(pl, pl[1:]):
            t1, t2 = _tag(w1[-1]), _tag(w2[0])
            wrap_adj_all.append((t1, t2))
            (wrap_adj_odd if odd else wrap_adj_evn).append((t1, t2))
            # Last {EDY, EY} of line t -> First {EDY, EY} of line t+1
            seq1 = [_tag(w) for w in w1 if _tag(w) != "OTH"]
            seq2 = [_tag(w) for w in w2 if _tag(w) != "OTH"]
            if seq1 and seq2:
                pair = (seq1[-1], seq2[0])
                wrap_last_edy_ey_all.append(pair)
                (wrap_last_edy_ey_odd if odd else wrap_last_edy_ey_evn).append(pair)

        # Paragraph-centered line-to-next-line ratio autocorrelation
        valid_r = [r for r in line_ratios if r is not None]
        if len(valid_r) >= 3:
            pm = float(np.mean(valid_r))
            for r1, r2 in zip(line_ratios, line_ratios[1:]):
                if r1 is not None and r2 is not None:
                    line_prev_e.append(r1 - pm)
                    line_next_e.append(r2 - pm)
                    if odd:
                        line_prev_e_odd.append(r1 - pm)
                        line_next_e_odd.append(r2 - pm)
                    else:
                        line_prev_e_evn.append(r1 - pm)
                        line_next_e_evn.append(r2 - pm)

    r_l2l, p_l2l = spearmanr(line_prev_e, line_next_e)
    r_l2l_odd, p_l2l_odd = spearmanr(line_prev_e_odd, line_next_e_odd)
    r_l2l_evn, p_l2l_evn = spearmanr(line_prev_e_evn, line_next_e_evn)

    # Analyze switch-trigger prefixes
    tot_stay = sum(stay_x_pref.values())
    tot_sw = sum(switch_x_pref.values())
    trig_rows = []
    for p in PREFS:
        a, b = switch_x_pref[p], tot_sw - switch_x_pref[p]
        c, d = stay_x_pref[p], tot_stay - stay_x_pref[p]
        if a + c < 20:
            continue
        or_v, pv = fisher_exact([[a, b], [c, d]])
        sw_rate = 100.0 * a / max(a + c, 1)
        trig_rows.append({
            "prefix": p, "n_total": a + c, "switch_pct": round(sw_rate, 2),
            "switch_or": round(float(or_v), 3), "fisher_p": float(f"{pv:.3e}"),
        })
    trig_rows.sort(key=lambda x: x["fisher_p"])

    out = {
        "experiment": "Exp569: Inline vs Cross-Line-Break Persistence & Switch-Trigger Anatomy of -edy/-ey Self-Chains",
        "inline_adjacent_edy_ey": {
            "all": _pair_or(inline_adj_all),
            "odd": _pair_or(inline_adj_odd),
            "even": _pair_or(inline_adj_evn),
        },
        "inline_next_edy_ey_skip_other": {
            "all": _pair_or(inline_skip_all),
            "odd": _pair_or(inline_skip_odd),
            "even": _pair_or(inline_skip_evn),
        },
        "line_wrap_adjacent_wlast_to_w0": {
            "all": _pair_or(wrap_adj_all),
            "odd": _pair_or(wrap_adj_odd),
            "even": _pair_or(wrap_adj_evn),
        },
        "line_wrap_last_edy_ey_to_next_first_edy_ey": {
            "all": _pair_or(wrap_last_edy_ey_all),
            "odd": _pair_or(wrap_last_edy_ey_odd),
            "even": _pair_or(wrap_last_edy_ey_evn),
        },
        "within_paragraph_line_to_next_line_centered_autocorr": {
            "n_line_pairs": len(line_prev_e),
            "all_r": round(float(r_l2l), 4),
            "all_p": float(f"{p_l2l:.3e}"),
            "odd_r": round(float(r_l2l_odd), 4),
            "even_r": round(float(r_l2l_evn), 4),
        },
        "switch_trigger_bridges_1word": {
            "n_stay": tot_stay,
            "n_switch": tot_sw,
            "baseline_switch_pct": round(100.0 * tot_sw / max(tot_stay + tot_sw, 1), 2),
            "top_prefixes": trig_rows[:8],
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    ia = out["inline_adjacent_edy_ey"]["all"]
    isk = out["inline_next_edy_ey_skip_other"]["all"]
    wa = out["line_wrap_adjacent_wlast_to_w0"]["all"]
    wl = out["line_wrap_last_edy_ey_to_next_first_edy_ey"]["all"]
    print(f"Exp569 Inline Adjacent  : n={ia['n_edy_ey_pairs']}, same={ia['same_pct']}% (exp {ia['expected_same_pct']}%), OR={ia['fisher_or']} (p={ia['fisher_p']})")
    print(f"Exp569 Inline Skip-Oth  : n={isk['n_edy_ey_pairs']}, same={isk['same_pct']}% (exp {isk['expected_same_pct']}%), OR={isk['fisher_or']} (p={isk['fisher_p']})")
    print(f"Exp569 Wrap Adjacent    : n={wa['n_edy_ey_pairs']}, same={wa['same_pct']}% (exp {wa['expected_same_pct']}%), OR={wa['fisher_or']} (p={wa['fisher_p']})")
    print(f"Exp569 Wrap Last->First : n={wl['n_edy_ey_pairs']}, same={wl['same_pct']}% (exp {wl['expected_same_pct']}%), OR={wl['fisher_or']} (p={wl['fisher_p']})")
    print(f"Exp569 Para-Centered L2L: r={r_l2l:+.4f} (p={p_l2l:.2e}) | Odd {r_l2l_odd:+.4f} / Even {r_l2l_evn:+.4f}")
    print("Exp569 Top Switch Bridges:", [(x["prefix"], x["switch_pct"], x["switch_or"], x["fisher_p"]) for x in trig_rows[:5]])
    return out


if __name__ == "__main__":
    run_exp569()
