#!/usr/bin/env python3
"""
Exp563: Same-Stem Minimal-Pair Anatomy of -edy vs -ey (chedy/chey, shedy/shey, qokedy/qokey, ...).

Prior-check context (src/check_prior_experiments.py):
  - Attacks W4.
  - Exp431: Within a line, [-edy] strongly attracts following [qo-].
  - Exp560: Within the same folio, -edy and -ey trade off negatively in both Q20 (r=-0.198)
            and Balneo (r=-0.327, overall p=0.00064).

Tests across all Currier-B/Other same-stem minimal pairs (stem+'edy', stem+'ey') with both >= 15 occ:
  1. Paired mean line position (normalized 0..1): Wilcoxon across pairs + sign count + Odd/Even.
  2. Paired right-neighbor qo- attraction rate: does stem+edy attract following qo- more than stem+ey?
  3. Paired line-final (L-1) rate & left-neighbor prefix context JSD.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import _fnum

OUT_JSON = ROOT / "results" / "exp563_edy_vs_ey_same_stem_minimal_pair_anatomy.json"


def run_exp563() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Stats per surface word in Currier-B/Other prose
    pos_list = {par: defaultdict(list) for par in ("All", "Odd", "Even")}
    next_qo = {par: defaultdict(lambda: [0, 0]) for par in ("All", "Odd", "Even")}
    line_fin = defaultdict(lambda: [0, 0])
    word_cnt = Counter()

    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3:
            continue
        if ln.section == "H" and str(ln.language) == "A":
            continue
        par = "Odd" if _fnum(ln.folio) % 2 == 1 else "Even"
        ws = [t.word for t in ln.tokens]
        L = len(ws)
        for i, w in enumerate(ws):
            word_cnt[w] += 1
            rel = i / (L - 1)
            for k in ("All", par):
                pos_list[k][w].append(rel)
            if i < L - 1:
                is_qo = 1 if ws[i + 1].startswith("qo") else 0
                for k in ("All", par):
                    next_qo[k][w][0] += is_qo
                    next_qo[k][w][1] += 1
            line_fin[w][0] += int(i == L - 1)
            line_fin[w][1] += 1

    # Find all stems where BOTH stem+'edy' and stem+'ey' occur >= 15 times
    stems = sorted({w[:-3] for w, c in word_cnt.items() if w.endswith("edy") and len(w) >= 4 and c >= 15 and word_cnt[w[:-3] + "ey"] >= 15})

    pairs_rows = []
    d_pos, d_qo, d_fin = [], [], []
    d_pos_o, d_pos_e, d_qo_o, d_qo_e = [], [], [], []
    for st in stems:
        w1, w2 = st + "edy", st + "ey"
        p1, p2 = float(np.mean(pos_list["All"][w1])), float(np.mean(pos_list["All"][w2]))
        q1 = 100.0 * next_qo["All"][w1][0] / max(next_qo["All"][w1][1], 1)
        q2 = 100.0 * next_qo["All"][w2][0] / max(next_qo["All"][w2][1], 1)
        f1 = 100.0 * line_fin[w1][0] / max(line_fin[w1][1], 1)
        f2 = 100.0 * line_fin[w2][0] / max(line_fin[w2][1], 1)
        d_pos.append(p1 - p2)
        d_qo.append(q1 - q2)
        d_fin.append(f1 - f2)
        if pos_list["Odd"][w1] and pos_list["Odd"][w2]:
            d_pos_o.append(float(np.mean(pos_list["Odd"][w1])) - float(np.mean(pos_list["Odd"][w2])))
            d_qo_o.append(100.0 * next_qo["Odd"][w1][0] / max(next_qo["Odd"][w1][1], 1) - 100.0 * next_qo["Odd"][w2][0] / max(next_qo["Odd"][w2][1], 1))
        if pos_list["Even"][w1] and pos_list["Even"][w2]:
            d_pos_e.append(float(np.mean(pos_list["Even"][w1])) - float(np.mean(pos_list["Even"][w2])))
            d_qo_e.append(100.0 * next_qo["Even"][w1][0] / max(next_qo["Even"][w1][1], 1) - 100.0 * next_qo["Even"][w2][0] / max(next_qo["Even"][w2][1], 1))
        pairs_rows.append({
            "stem": st, "n_edy": word_cnt[w1], "n_ey": word_cnt[w2],
            "pos_edy": round(p1, 3), "pos_ey": round(p2, 3), "delta_pos": round(p1 - p2, 3),
            "next_qo_edy_pct": round(q1, 1), "next_qo_ey_pct": round(q2, 1), "delta_next_qo_pp": round(q1 - q2, 1),
            "line_final_edy_pct": round(f1, 1), "line_final_ey_pct": round(f2, 1),
        })
    pairs_rows.sort(key=lambda x: -(x["n_edy"] + x["n_ey"]))

    def _w(arr):
        if len(arr) < 5:
            return 1.0
        p = float(wilcoxon(arr)[1])
        return float(f"{p:.3e}") if p < 1e-4 else round(p, 5)

    res = {
        "experiment": "Exp563",
        "title": "Same-Stem Minimal-Pair Anatomy of -edy vs -ey (Line Position, Next qo- Attraction & Line-Final Rate)",
        "prior_check": ["Exp431", "Exp560"],
        "n_minimal_pairs_ge15": len(stems),
        "line_position_edy_minus_ey": {
            "mean_delta": round(float(np.mean(d_pos)), 4),
            "edy_earlier_count": f"{sum(1 for x in d_pos if x < 0)}/{len(d_pos)}",
            "wilcoxon_p": _w(d_pos),
            "odd_mean_delta": round(float(np.mean(d_pos_o)), 4),
            "even_mean_delta": round(float(np.mean(d_pos_e)), 4),
        },
        "next_qo_attraction_edy_minus_ey": {
            "mean_delta_pp": round(float(np.mean(d_qo)), 2),
            "edy_higher_count": f"{sum(1 for x in d_qo if x > 0)}/{len(d_qo)}",
            "wilcoxon_p": _w(d_qo),
            "odd_mean_delta_pp": round(float(np.mean(d_qo_o)), 2),
            "even_mean_delta_pp": round(float(np.mean(d_qo_e)), 2),
        },
        "line_final_rate_edy_minus_ey": {
            "mean_delta_pp": round(float(np.mean(d_fin)), 2),
            "ey_more_final_count": f"{sum(1 for x in d_fin if x < 0)}/{len(d_fin)}",
            "wilcoxon_p": _w(d_fin),
        },
        "top10_minimal_pairs": pairs_rows[:10],
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    run_exp563()
