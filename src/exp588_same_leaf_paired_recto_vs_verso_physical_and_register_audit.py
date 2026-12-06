#!/usr/bin/env python3
"""
Exp588: Same-Leaf Paired Recto vs Verso Physical & Structural Audit (Q20 & Balneo).

Prior-check context (src/check_prior_experiments.py):
  - Attacks W4 (explaining why Exp578/582/585's continuous Top->Bottom `-edy -> -ey` gradient
    appears strongly on Verso pages across 7/7 controls while being weak/null on Recto pages).
  - Exp585 proved the Verso gradient survives strictly interior paragraphs (r=-0.274, p=0.0054),
    outer/inner bifolia, and low/high density.

Tests on ALL physical leaves in Q20 & Balneo where BOTH Recto (`fNr`) and Verso (`fNv`) exist:
  1. Direct paired leaf comparison (`fNr` vs `fNv`) of the within-page Top->Bottom `-edy` slope
     (`Spearman r` per page and `Bottom - Top` difference, paired Wilcoxon!).
  2. Direct paired leaf comparison (`fNr` vs `fNv`) of 8 physical/structural page properties:
     `n_paragraphs`, `total_tokens`, `mean_words_per_line`, `mean_word_len`, `edy_pct`,
     `ey_pct`, `line_final_m_pct`, and `line0_pf_pct`.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import _fnum

OUT_JSON = ROOT / "results" / "exp588_same_leaf_paired_recto_vs_verso_physical_and_register_audit.json"


def _edy_ratio(words: list[str]) -> tuple[float | None, int]:
    ne = sum(1 for w in words if w.endswith("edy") and len(w) > 4)
    ny = sum(1 for w in words if w.endswith("ey") and not w.endswith("edy") and len(w) > 3)
    tot = ne + ny
    return (ne / tot if tot >= 1 else None), tot


def run_exp588() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    paras_by_fol = defaultdict(list)
    fol_sec = {}
    cur, cur_fol, cur_sec = [], None, ""
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 2:
            continue
        is_start = bool(getattr(ln, "is_para_start_line", False))
        if is_start or ln.folio != cur_fol:
            if len(cur) >= 2 and cur_sec in ("S", "B"):
                paras_by_fol[cur_fol].append(cur)
            cur, cur_fol, cur_sec = [], ln.folio, ln.section
            fol_sec[cur_fol] = "Q20" if ln.section == "S" else ("Balneo" if ln.section == "B" else "Other")
        cur.append([t.word for t in ln.tokens])
    if len(cur) >= 2 and cur_sec in ("S", "B"):
        paras_by_fol[cur_fol].append(cur)

    page_stats = {}  # (fnum, side) -> dict
    for fol, plist in sorted(paras_by_fol.items()):
        if fol[-1:] not in ("r", "v") or len(plist) < 2:
            continue
        fn, sd = _fnum(fol), fol[-1]
        all_lines = [ln_ for pl in plist for ln_ in pl]
        all_words = [w for ln_ in all_lines for w in ln_]
        l0_words = [w for pl in plist for w in pl[0]]
        valid_p = []
        for pidx, pl in enumerate(plist):
            bd = [w for ln_ in pl[1:] for w in ln_]
            rv, rn = _edy_ratio(bd)
            if rn >= 3 and rv is not None:
                valid_p.append((pidx, rv))
        if len(valid_p) < 2:
            continue
        # Per-page linear slope (change from top=0 to bottom=1)
        xs = np.array([p / max(len(plist) - 1, 1) for p, _ in valid_p])
        ys = np.array([r for _, r in valid_p])
        slope = float(np.polyfit(xs, ys, 1)[0]) if len(xs) >= 2 and np.std(xs) > 1e-6 else 0.0
        n_tot = len(all_words)
        page_stats[(fn, sd)] = {
            "sec": fol_sec[fol],
            "edy_slope": slope,
            "top_edy": float(ys[0]),
            "bot_edy": float(ys[-1]),
            "n_paragraphs": float(len(plist)),
            "total_tokens": float(n_tot),
            "mean_words_per_line": float(np.mean([len(ln_) for ln_ in all_lines])),
            "mean_word_len": float(np.mean([len(w) for w in all_words])),
            "edy_pct": 100.0 * sum(1 for w in all_words if w.endswith("edy") and len(w) > 4) / n_tot,
            "ey_pct": 100.0 * sum(1 for w in all_words if w.endswith("ey") and not w.endswith("edy") and len(w) > 3) / n_tot,
            "line_final_m_pct": 100.0 * sum(1 for ln_ in all_lines if ln_[-1].endswith("m")) / len(all_lines),
            "line0_pf_pct": 100.0 * sum(1 for w in l0_words if "p" in w or "f" in w) / max(len(l0_words), 1),
        }

    # Pair physical leaves (same folio number, same section)
    leaves = sorted({fn for (fn, _) in page_stats if (fn, "r") in page_stats and (fn, "v") in page_stats and page_stats[(fn, "r")]["sec"] == page_stats[(fn, "v")]["sec"]})

    metrics = [
        "edy_slope", "top_edy", "bot_edy", "n_paragraphs", "total_tokens",
        "mean_words_per_line", "mean_word_len", "edy_pct", "ey_pct",
        "line_final_m_pct", "line0_pf_pct",
    ]
    paired = {}
    for m in metrics:
        rv = [page_stats[(fn, "r")][m] for fn in leaves]
        vv = [page_stats[(fn, "v")][m] for fn in leaves]
        diffs = [v - r for r, v in zip(rv, vv)]
        nz = [d for d in diffs if abs(d) > 1e-9]
        pv = float(wilcoxon(nz).pvalue) if len(nz) >= 5 else 1.0
        paired[m] = {
            "recto_mean": round(float(np.mean(rv)), 3),
            "verso_mean": round(float(np.mean(vv)), 3),
            "diff_verso_minus_recto": round(float(np.mean(diffs)), 3),
            "n_verso_gt_recto": sum(1 for d in diffs if d > 0),
            "wilcoxon_p": float(f"{pv:.3e}"),
        }

    out = {
        "experiment": "Exp588: Same-Leaf Paired Recto vs Verso Physical & Register Audit (Q20 & Balneo)",
        "n_paired_leaves": len(leaves),
        "n_q20_leaves": sum(1 for fn in leaves if page_stats[(fn, "r")]["sec"] == "Q20"),
        "n_balneo_leaves": sum(1 for fn in leaves if page_stats[(fn, "r")]["sec"] == "Balneo"),
        "paired_recto_vs_verso": paired,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp588 (n={len(leaves)} paired leaves: {out['n_q20_leaves']} Q20 + {out['n_balneo_leaves']} Balneo):")
    for m in metrics:
        d = paired[m]
        print(f"  {m:20s}: Recto={d['recto_mean']:7.3f} vs Verso={d['verso_mean']:7.3f} (diff {d['diff_verso_minus_recto']:+7.3f}, {d['n_verso_gt_recto']:2d}/{len(leaves)} v>r, p={d['wilcoxon_p']:.3e})")
    return out


if __name__ == "__main__":
    run_exp588()
