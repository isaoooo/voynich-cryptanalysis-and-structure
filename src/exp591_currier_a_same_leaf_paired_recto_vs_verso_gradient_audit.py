#!/usr/bin/env python3
"""
Exp591: Same-Leaf Paired Recto vs Verso Gradient & Physical Audit in Currier-A (Herbal-A & Pharma).

Prior-check context (src/check_prior_experiments.py):
  - Directly tests whether Exp588's Verso-specific Top->Bottom gradient (3.2x steeper on Verso
    in Q20/Balneo, 16/21 leaves, p=0.0127, with identical physical layout) is a manuscript-wide
    physical parchment/writing-order effect or is specific to Currier-B long prose (Q20/Balneo).
  - Tests ALL exact physical leaves (`fNr` vs `fNv`) in Currier-A (Herbal-A + Pharma) on:
    1. Within-page Top->Bottom line-level slopes for Currier-A's native suffix/register axes:
       `-y_pct`, `-in_pct`, `-ol_pct`, `-or_pct`, `qo_pct`, and `ch_sh_pct` (paired Wilcoxon).
    2. Direct paired Recto vs Verso page means for physical & lexical properties:
       `n_lines`, `n_paragraphs`, `total_tokens`, `mean_words_per_line`, `mean_word_len`,
       `line_final_m_pct`, `line0_pf_pct`, `y_pct`, `in_pct`, `ol_pct`, `or_pct`.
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

OUT_JSON = ROOT / "results" / "exp591_currier_a_same_leaf_paired_recto_vs_verso_gradient_audit.json"


def _line_slope(lines: list[list[str]], pred) -> float:
    if len(lines) < 3:
        return 0.0
    xs = np.linspace(0.0, 1.0, len(lines))
    ys = np.array([sum(1 for w in ln if pred(w)) / max(len(ln), 1) for ln in lines])
    return float(np.polyfit(xs, ys, 1)[0])


def run_exp591() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    lines_by_fol = defaultdict(list)
    paras_by_fol = defaultdict(int)
    l0_words_by_fol = defaultdict(list)
    fol_sec = {}

    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 2:
            continue
        if str(ln.language) != "A":
            continue
        fol = ln.folio
        ws = [t.word for t in ln.tokens]
        lines_by_fol[fol].append(ws)
        fol_sec[fol] = ln.section
        if bool(getattr(ln, "is_para_start_line", False)):
            paras_by_fol[fol] += 1
            l0_words_by_fol[fol].extend(ws)

    page_stats = {}
    for fol, lns in sorted(lines_by_fol.items()):
        if fol[-1:] not in ("r", "v") or len(lns) < 4:
            continue
        fn, sd = _fnum(fol), fol[-1]
        all_w = [w for ln_ in lns for w in ln_]
        n_tot = len(all_w)
        l0w = l0_words_by_fol[fol] or lns[0]
        # Body lines (excluding first line of page)
        body_lns = lns[1:]
        page_stats[(fn, sd)] = {
            "sec": fol_sec[fol],
            "slope_y": _line_slope(body_lns, lambda w: w.endswith("y") and len(w) > 2),
            "slope_in": _line_slope(body_lns, lambda w: w.endswith("in") and len(w) > 2),
            "slope_ol": _line_slope(body_lns, lambda w: w.endswith("ol") and len(w) > 2),
            "slope_or": _line_slope(body_lns, lambda w: w.endswith("or") and len(w) > 2),
            "slope_qo": _line_slope(body_lns, lambda w: w.startswith("qo")),
            "slope_ch_sh": _line_slope(body_lns, lambda w: w.startswith(("ch", "sh"))),
            "n_lines": float(len(lns)),
            "n_paragraphs": float(max(paras_by_fol[fol], 1)),
            "total_tokens": float(n_tot),
            "mean_words_per_line": float(np.mean([len(ln_) for ln_ in lns])),
            "mean_word_len": float(np.mean([len(w) for w in all_w])),
            "line_final_m_pct": 100.0 * sum(1 for ln_ in lns if ln_[-1].endswith("m")) / len(lns),
            "line0_pf_pct": 100.0 * sum(1 for w in l0w if "p" in w or "f" in w) / max(len(l0w), 1),
            "y_pct": 100.0 * sum(1 for w in all_w if w.endswith("y") and len(w) > 2) / n_tot,
            "in_pct": 100.0 * sum(1 for w in all_w if w.endswith("in") and len(w) > 2) / n_tot,
            "ol_pct": 100.0 * sum(1 for w in all_w if w.endswith("ol") and len(w) > 2) / n_tot,
            "or_pct": 100.0 * sum(1 for w in all_w if w.endswith("or") and len(w) > 2) / n_tot,
        }

    leaves = sorted({
        fn for (fn, _) in page_stats
        if (fn, "r") in page_stats and (fn, "v") in page_stats
        and page_stats[(fn, "r")]["sec"] == page_stats[(fn, "v")]["sec"]
    })

    metrics = [
        "slope_y", "slope_in", "slope_ol", "slope_or", "slope_qo", "slope_ch_sh",
        "n_lines", "n_paragraphs", "total_tokens", "mean_words_per_line", "mean_word_len",
        "line_final_m_pct", "line0_pf_pct", "y_pct", "in_pct", "ol_pct", "or_pct",
    ]
    paired = {}
    for m in metrics:
        rv = [page_stats[(fn, "r")][m] for fn in leaves]
        vv = [page_stats[(fn, "v")][m] for fn in leaves]
        diffs = [v - r for r, v in zip(rv, vv)]
        nz = [d for d in diffs if abs(d) > 1e-9]
        pv = float(wilcoxon(nz).pvalue) if len(nz) >= 5 else 1.0
        # Also test one-sample verso slope vs 0 and recto slope vs 0 for slope metrics
        extra = {}
        if m.startswith("slope_"):
            nz_r = [x for x in rv if abs(x) > 1e-9]
            nz_v = [x for x in vv if abs(x) > 1e-9]
            extra["recto_vs_zero_p"] = float(f"{wilcoxon(nz_r).pvalue:.3e}") if len(nz_r) >= 5 else 1.0
            extra["verso_vs_zero_p"] = float(f"{wilcoxon(nz_v).pvalue:.3e}") if len(nz_v) >= 5 else 1.0
        paired[m] = {
            "recto_mean": round(float(np.mean(rv)), 4),
            "verso_mean": round(float(np.mean(vv)), 4),
            "diff_verso_minus_recto": round(float(np.mean(diffs)), 4),
            "n_verso_gt_recto": sum(1 for d in diffs if d > 0),
            "wilcoxon_p": float(f"{pv:.3e}"),
            **extra,
        }

    out = {
        "experiment": "Exp591: Same-Leaf Paired Recto vs Verso Gradient & Physical Audit in Currier-A (Herbal-A & Pharma)",
        "n_paired_leaves": len(leaves),
        "n_herbal_a_leaves": sum(1 for fn in leaves if page_stats[(fn, "r")]["sec"] == "H"),
        "n_pharma_leaves": sum(1 for fn in leaves if page_stats[(fn, "r")]["sec"] == "P"),
        "paired_leaf_metrics": paired,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp591()
