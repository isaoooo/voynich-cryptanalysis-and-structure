#!/usr/bin/env python3
"""
Exp605: Outer 4-Word Constituent Frame Anatomy Around Currier-B `R-Head -> L-Postpos` Bigrams
(`W_{-1} + [s/or/ol/chol] + [ain/aiin/al/chckhy/chdy/daiin/qokeey/lchedy] + W_{+2}`).

Prior-check context (src/check_prior_experiments.py):
  - Directly extends Exp602, which isolated 4 bias-free RIGHT_GOVERNING heads (`s, or, ol, chol`)
    and 8 LEFT_TRIGGERED postpositives (`ain, aiin, al, chckhy, chdy, daiin, qokeey, lchedy`)
    that lock into immediate `R -> L` constituent bigrams (OR=2.763, p=5.94e-21, shuf p=0.056).
  - Dissects:
    1. What precedes (`W_{-1}`) and follows (`W_{+2}`) the `[R + L]` phrase (prefixes, suffixes,
       and LINE_START/LINE_END) vs Currier-B background (Fisher exact OR & p).
    2. Blind Odd->Even folio replication of BOTH the `W_{-1}` and `W_{+2}` log2-OR profiles.
    3. Exact within-line positional profile of `[R + L]` phrases vs background bigrams.
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import _fnum

OUT_JSON = ROOT / "results" / "exp605_currier_b_rl_constituent_4word_frame_anatomy.json"
R_HEADS = {"s", "or", "ol", "chol"}
L_POST = {"ain", "aiin", "al", "chckhy", "chdy", "daiin", "qokeey", "lchedy"}


def _morph_cat(w: str) -> str:
    if w in ("LINE_START", "LINE_END"):
        return w
    if w.startswith("qo"):
        return "P:qo"
    if w.endswith("edy"):
        return "S:edy"
    if w.endswith("ey"):
        return "S:ey"
    if w.endswith(("aiin", "ain", "in")):
        return "S:in"
    if w.endswith(("ol", "al")):
        return "S:ol/al"
    if w.endswith(("or", "ar")):
        return "S:or/ar"
    if w.endswith("y"):
        return "S:y"
    return "OTHER"


def _frame_stats(lines: list[list[str]]) -> dict:
    w_prev, bg_prev = Counter(), Counter()
    w_next, bg_next = Counter(), Counter()
    pos_rl, pos_bg = [], []
    n_rl = 0
    for ws in lines:
        L = len(ws)
        if L < 3:
            continue
        for i in range(L - 1):
            pc = _morph_cat("LINE_START" if i == 0 else ws[i - 1])
            nc = _morph_cat("LINE_END" if i + 2 >= L else ws[i + 2])
            bg_prev[pc] += 1
            bg_next[nc] += 1
            rel_p = i / max(L - 2, 1)
            if ws[i] in R_HEADS and ws[i + 1] in L_POST:
                n_rl += 1
                w_prev[pc] += 1
                w_next[nc] += 1
                pos_rl.append(rel_p)
            else:
                pos_bg.append(rel_p)

    def _table(tc: Counter, bgc: Counter) -> list[dict]:
        tot_t = sum(tc.values())
        tot_b = sum(bgc.values()) - tot_t
        rows = []
        for k in sorted(bgc):
            a = tc[k]
            b = tot_t - a
            c = bgc[k] - a
            d = tot_b - c
            if tot_t == 0 or (a + c) < 20:
                continue
            orv, pv = fisher_exact([[a, b], [c, d]])
            lor = math.log2((a + 0.5) / (tot_t + 1.0) / ((c + 0.5) / (tot_b + 1.0)))
            rows.append({
                "cat": k,
                "n_rl": a,
                "pct_rl": round(100.0 * a / tot_t, 2),
                "pct_bg": round(100.0 * c / max(tot_b, 1), 2),
                "fisher_or": round(float(orv), 3),
                "log2_or": round(lor, 3),
                "fisher_p": float(f"{pv:.3e}"),
            })
        return sorted(rows, key=lambda x: x["log2_or"], reverse=True)

    mw_p = float(mannwhitneyu(pos_rl, pos_bg, alternative="two-sided").pvalue) if pos_rl and pos_bg else 1.0
    return {
        "n_rl": n_rl,
        "mean_pos_rl": round(float(np.mean(pos_rl)), 4) if pos_rl else 0.0,
        "mean_pos_bg": round(float(np.mean(pos_bg)), 4) if pos_bg else 0.0,
        "pos_mwu_p": float(f"{mw_p:.3e}"),
        "left_outer_W_minus_1": _table(w_prev, bg_prev),
        "right_outer_W_plus_2": _table(w_next, bg_next),
    }


def run_exp605() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    b_all, b_odd, b_even = [], [], []
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3 or str(ln.language) != "B":
            continue
        ws = [t.word for t in ln.tokens]
        b_all.append(ws)
        if _fnum(ln.folio) % 2 == 1:
            b_odd.append(ws)
        else:
            b_even.append(ws)

    full = _frame_stats(b_all)
    odd = _frame_stats(b_odd)
    even = _frame_stats(b_even)

    def _rep(key: str) -> dict:
        om = {x["cat"]: x["log2_or"] for x in odd[key]}
        em = {x["cat"]: x["log2_or"] for x in even[key]}
        ks = sorted(set(om) & set(em))
        r, p = spearmanr([om[k] for k in ks], [em[k] for k in ks]) if len(ks) >= 4 else (0.0, 1.0)
        return {"n_cats": len(ks), "spearman_r": round(float(r), 4), "spearman_p": float(f"{p:.3e}")}

    out = {
        "experiment": "Exp605: Outer 4-Word Constituent Frame Anatomy Around Currier-B R-Head -> L-Postpos Bigrams",
        "full_currier_b": full,
        "blind_odd_even_replication": {
            "left_outer_W_minus_1": _rep("left_outer_W_minus_1"),
            "right_outer_W_plus_2": _rep("right_outer_W_plus_2"),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp605()
