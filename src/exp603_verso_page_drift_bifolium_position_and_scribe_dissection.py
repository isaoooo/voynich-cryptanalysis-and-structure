#!/usr/bin/env python3
"""
Exp603: Codicological & Scribal Dissection of the Pure Page-Scale Verso-Only Vertical Drift —
Gregory's Rule (Odd vs Even Leaf Hair/Flesh Proxy), Quire Bifolium Depth, and Davis Scribes 1/2/3.

Prior-check context (src/check_prior_experiments.py):
  - Directly follows Exp597, which proved via multivariate OLS & uniform-width controls that
    the manuscript-wide Verso-only Top->Bottom drift is pure page-scale vertical position
    (`Currier-B -ey rel_page_y p=1.75e-11`, `Currier-A qo- p=8.1e-4`), NOT illustration cutouts.
  - Decisive Physical Test (Gregory's Rule Hair-vs-Flesh Parchment Falsification):
      * In medieval parchment quires bound under Gregory's Rule (hair-faces-hair, flesh-faces-flesh),
        Hair vs Flesh sides ALTERNATE between Recto and Verso on consecutive leaves (Odd vs Even
        folio numbers)!
      * Therefore, if the Verso-only gradient were a physical Hair-vs-Flesh parchment surface effect,
        it MUST flip from Verso to Recto on alternating leaves (Odd vs Even folio numbers)!
      * If the Verso-only gradient holds identically on BOTH Odd-numbered leaves AND Even-numbered
        leaves (never flipping to Recto), Hair-vs-Flesh parchment physics is 100% FALSIFIED,
        proving a pure Left-Hand-Page (Verso) scribal/editorial pacing law!
  - Also stratifies separately by Davis Scribe (Scribe 1 Herbal-A, Scribe 2 Balneo, Scribe 3 Q20).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import _fnum

OUT_JSON = ROOT / "results" / "exp603_verso_page_drift_bifolium_position_and_scribe_dissection.json"


def _line_slope(lines: list[list[str]], pred) -> float:
    if len(lines) < 3:
        return 0.0
    xs = np.linspace(0.0, 1.0, len(lines))
    ys = np.array([sum(1 for w in ln if pred(w)) / max(len(ln), 1) for ln in lines])
    return float(np.polyfit(xs, ys, 1)[0])


def _pair_stats(rv: list[float], vv: list[float]) -> dict:
    diffs = [v - r for r, v in zip(rv, vv)]
    nz = [d for d in diffs if abs(d) > 1e-9]
    nz_r = [x for x in rv if abs(x) > 1e-9]
    nz_v = [x for x in vv if abs(x) > 1e-9]
    return {
        "n_leaves": len(rv),
        "recto_mean": round(float(np.mean(rv)), 4) if rv else 0.0,
        "verso_mean": round(float(np.mean(vv)), 4) if vv else 0.0,
        "diff_v_minus_r": round(float(np.mean(diffs)), 4) if diffs else 0.0,
        "paired_p": float(f"{wilcoxon(nz).pvalue:.3e}") if len(nz) >= 5 else 1.0,
        "recto_vs_zero_p": float(f"{wilcoxon(nz_r).pvalue:.3e}") if len(nz_r) >= 5 else 1.0,
        "verso_vs_zero_p": float(f"{wilcoxon(nz_v).pvalue:.3e}") if len(nz_v) >= 5 else 1.0,
    }


def run_exp603() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    fol_lines = defaultdict(list)
    fol_sec = {}
    fol_lang = {}
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 2:
            continue
        fol = ln.folio
        fol_lines[fol].append([t.word for t in ln.tokens])
        fol_sec[fol] = ln.section
        fol_lang[fol] = str(ln.language)

    page = {}
    for fol, lns in sorted(fol_lines.items()):
        if fol[-1:] not in ("r", "v") or len(lns) < 4:
            continue
        fn, sd = _fnum(fol), fol[-1]
        body = lns[1:]
        page[(fn, sd)] = {
            "sec": fol_sec[fol],
            "lang": fol_lang[fol],
            "slope_qo": _line_slope(body, lambda w: w.startswith("qo")),
            "slope_edy": _line_slope(body, lambda w: w.endswith("edy")),
            "slope_ey": _line_slope(body, lambda w: w.endswith("ey") and not w.endswith("edy")),
        }

    # Paired leaves
    cur_a_leaves = sorted({
        fn for (fn, _) in page
        if (fn, "r") in page and (fn, "v") in page
        and page[(fn, "r")]["lang"] == "A" and page[(fn, "v")]["lang"] == "A"
        and page[(fn, "r")]["sec"] == page[(fn, "v")]["sec"]
    })
    q20_leaves = sorted({
        fn for (fn, _) in page
        if (fn, "r") in page and (fn, "v") in page
        and page[(fn, "r")]["sec"] == "S" and page[(fn, "v")]["sec"] == "S"
    })
    bal_leaves = sorted({
        fn for (fn, _) in page
        if (fn, "r") in page and (fn, "v") in page
        and page[(fn, "r")]["sec"] == "B" and page[(fn, "v")]["sec"] == "B"
    })
    cur_b_leaves = sorted(q20_leaves + bal_leaves)

    # 1. Gregory's Rule Hair-vs-Flesh Test: Odd folio numbers vs Even folio numbers
    gregory = {
        "currier_a_qo_odd_leaves": _pair_stats(
            [page[(fn, "r")]["slope_qo"] for fn in cur_a_leaves if fn % 2 == 1],
            [page[(fn, "v")]["slope_qo"] for fn in cur_a_leaves if fn % 2 == 1],
        ),
        "currier_a_qo_even_leaves": _pair_stats(
            [page[(fn, "r")]["slope_qo"] for fn in cur_a_leaves if fn % 2 == 0],
            [page[(fn, "v")]["slope_qo"] for fn in cur_a_leaves if fn % 2 == 0],
        ),
        "currier_b_ey_odd_leaves": _pair_stats(
            [page[(fn, "r")]["slope_ey"] for fn in cur_b_leaves if fn % 2 == 1],
            [page[(fn, "v")]["slope_ey"] for fn in cur_b_leaves if fn % 2 == 1],
        ),
        "currier_b_ey_even_leaves": _pair_stats(
            [page[(fn, "r")]["slope_ey"] for fn in cur_b_leaves if fn % 2 == 0],
            [page[(fn, "v")]["slope_ey"] for fn in cur_b_leaves if fn % 2 == 0],
        ),
        "currier_b_edy_odd_leaves": _pair_stats(
            [page[(fn, "r")]["slope_edy"] for fn in cur_b_leaves if fn % 2 == 1],
            [page[(fn, "v")]["slope_edy"] for fn in cur_b_leaves if fn % 2 == 1],
        ),
        "currier_b_edy_even_leaves": _pair_stats(
            [page[(fn, "r")]["slope_edy"] for fn in cur_b_leaves if fn % 2 == 0],
            [page[(fn, "v")]["slope_edy"] for fn in cur_b_leaves if fn % 2 == 0],
        ),
    }

    # 2. Per-Scribe Breakdown (Scribe 1 = Herbal-A, Scribe 2 = Balneo, Scribe 3 = Q20)
    herbal_a_leaves = [fn for fn in cur_a_leaves if page[(fn, "r")]["sec"] == "H"]
    by_scribe = {
        "Scribe1_HerbalA_qo": _pair_stats(
            [page[(fn, "r")]["slope_qo"] for fn in herbal_a_leaves],
            [page[(fn, "v")]["slope_qo"] for fn in herbal_a_leaves],
        ),
        "Scribe2_Balneo_ey": _pair_stats(
            [page[(fn, "r")]["slope_ey"] for fn in bal_leaves],
            [page[(fn, "v")]["slope_ey"] for fn in bal_leaves],
        ),
        "Scribe2_Balneo_edy": _pair_stats(
            [page[(fn, "r")]["slope_edy"] for fn in bal_leaves],
            [page[(fn, "v")]["slope_edy"] for fn in bal_leaves],
        ),
        "Scribe3_Q20_ey": _pair_stats(
            [page[(fn, "r")]["slope_ey"] for fn in q20_leaves],
            [page[(fn, "v")]["slope_ey"] for fn in q20_leaves],
        ),
        "Scribe3_Q20_edy": _pair_stats(
            [page[(fn, "r")]["slope_edy"] for fn in q20_leaves],
            [page[(fn, "v")]["slope_edy"] for fn in q20_leaves],
        ),
    }

    out = {
        "experiment": "Exp603: Gregory's Rule Hair-vs-Flesh Falsification & Per-Scribe Dissection of Verso-Only Page Drift",
        "gregorys_rule_odd_vs_even_leaves": gregory,
        "per_scribe_paired_leaves": by_scribe,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp603()
