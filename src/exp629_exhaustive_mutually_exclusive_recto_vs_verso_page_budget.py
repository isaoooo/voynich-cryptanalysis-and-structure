#!/usr/bin/env python3
"""
Exp629: Exhaustive 100%-Closed Zero-Sum Page-Budget Audit of Recto vs Verso Vertical Drift
in Currier-B — Pinpointing the Exact Compensating Receivers When `P:qo + S:edy` Drop!

Prior-check context (src/check_prior_experiments.py):
  - Directly resolves Exp626, which proved `P:qo` (-5.5/-5.8 pp) and `S:edy` (-4.9/-9.6 pp)
    drop universally on BOTH Recto and Verso, while `S:ey` surges ONLY on Verso (+7.87 pp,
    p=1.0e-10 vs Recto p=0.929).
  - Partitions 100% of Currier-B body tokens into 8 mutually exclusive, exhaustive classes
    (`P:qo`, `S:edy`, `S:ey`, `S:in`, `S:ol/al`, `S:or/ar`, `S:y_other`, `OTHER` — summing to
    exact 100.00% so sum(Q5 - Q1) == 0.00 pp!) to reveal where the missing ~10% goes on Recto
    vs Verso, with blind Odd->Even replication.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import _fnum

OUT_JSON = ROOT / "results" / "exp629_exhaustive_mutually_exclusive_recto_vs_verso_page_budget.json"
CATS = ["P:qo", "S:edy", "S:ey", "S:in", "S:ol/al", "S:or/ar", "S:y_other", "OTHER"]


def _excl_cat(w: str) -> str:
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
        return "S:y_other"
    return "OTHER"


def run_exp629() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    fol_lines = defaultdict(list)
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 2 or str(ln.language) != "B":
            continue
        fol_lines[ln.folio].append([t.word for t in ln.tokens])

    data = {"r": [], "v": []}
    for fol, lns in sorted(fol_lines.items()):
        if fol[-1:] not in ("r", "v") or len(lns) < 6:
            continue
        sd = fol[-1]
        fn = _fnum(fol)
        body = lns[1:]
        nb = len(body)
        for idx, ws in enumerate(body):
            rel = idx / max(nb - 1, 1)
            n = len(ws)
            counts = {c: 0 for c in CATS}
            for w in ws:
                counts[_excl_cat(w)] += 1
            data[sd].append((fn, rel, {c: counts[c] / n for c in CATS}))

    sides = {}
    for sd in ("r", "v"):
        xs = np.array([d[1] for d in data[sd]])
        fns = np.array([d[0] for d in data[sd]])
        m_q1 = xs < 0.2
        m_q5 = xs >= 0.8
        m_o = (fns % 2) == 1
        m_e = (fns % 2) == 0
        rows = []
        tot_delta = 0.0
        for c in CATS:
            ys = np.array([d[2][c] for d in data[sd]])
            r, p = spearmanr(xs, ys)
            ro = float(spearmanr(xs[m_o], ys[m_o])[0])
            re_ = float(spearmanr(xs[m_e], ys[m_e])[0])
            q1 = 100.0 * float(ys[m_q1].mean())
            q5 = 100.0 * float(ys[m_q5].mean())
            dq = q5 - q1
            tot_delta += dq
            rows.append({
                "cat": c,
                "Q1_pct": round(q1, 2),
                "Q5_pct": round(q5, 2),
                "Q5_minus_Q1_pp": round(dq, 2),
                "spearman_r": round(float(r), 4),
                "spearman_p": float(f"{p:.3e}"),
                "odd_r": round(ro, 4),
                "even_r": round(re_, 4),
            })
        sides[sd] = {
            "n_lines": len(xs),
            "zero_sum_check_pp": round(tot_delta, 4),
            "classes_sorted_by_delta": sorted(rows, key=lambda x: x["Q5_minus_Q1_pp"], reverse=True),
        }

    out = {
        "experiment": "Exp629: Exhaustive 100%-Closed Zero-Sum Page-Budget Audit of Recto vs Verso Drift in Currier-B",
        "recto": sides["r"],
        "verso": sides["v"],
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp629()
