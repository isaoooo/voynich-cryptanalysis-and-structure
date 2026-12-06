#!/usr/bin/env python3
"""
Exp609: Paired-Leaf Recto-vs-Verso Zero-Sum Seesaw Redistribution Test —
Direct `Q1` (Top 20%) Undershoot vs `Q5` (Bottom 20%) Overshoot Around an Identical Page Mean.

Prior-check context (src/check_prior_experiments.py):
  - Directly follows Exp606 (which proved the universal 3/3-scribe Verso-only drift is a
    continuous Linear Ramp across Q1..Q5, and noticed Verso `-ey` started LOWER than Recto
    at Q1 [8.95% vs 11.41%] and ended HIGHER at Q5 [18.20% vs 12.86%]).
  - Tests on exact physical leaf pairs `(fNr, fNv)` whether:
      1. Whole-page body mean is conserved (`mean(Verso) == mean(Recto)` — zero net excess),
      2. Verso simultaneously shifts OPPOSITE to Recto at Q1 (Top 20%) AND at Q5 (Bottom 20%),
      3. Paired seesaw amplitude `Delta_seesaw = (V_Q5 - V_Q1) - (R_Q5 - R_Q1)` is significant
         and replicates blindly on Odd vs Even leaf numbers.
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

OUT_JSON = ROOT / "results" / "exp609_verso_vs_recto_q1_top_and_q5_bottom_seesaw_redistribution_test.json"


def _leaf_stats(lines: list[list[str]], pred) -> dict:
    body = lines[1:]  # exclude line 0, matching Exp606
    nb = len(body)
    rates = np.array([sum(1 for w in ws if pred(w)) / len(ws) for ws in body], dtype=float)
    rels = np.array([idx / max(nb - 1, 1) for idx in range(nb)], dtype=float)
    m_q1 = rels < 0.2
    m_q5 = rels >= 0.8
    return {
        "mean": float(rates.mean()),
        "q1": float(rates[m_q1].mean()) if m_q1.any() else float(rates[0]),
        "q5": float(rates[m_q5].mean()) if m_q5.any() else float(rates[-1]),
    }


def _safe_wilcoxon(diffs: np.ndarray) -> float:
    nz = diffs[np.abs(diffs) > 1e-12]
    if len(nz) < 4:
        return 1.0
    return float(wilcoxon(nz, alternative="two-sided").pvalue)


def run_exp609() -> dict:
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

    # Group by leaf stem (e.g. 'f75')
    leaves = sorted({f[:-1] for f in fol_lines if f[-1:] in ("r", "v")})

    def _analyze_pairset(lang_f: str, sec_f: set[str] | None, pred, label: str, expected_sign: int) -> dict:
        rows = []
        for lf in leaves:
            fr, fv = lf + "r", lf + "v"
            if fr not in fol_lines or fv not in fol_lines:
                continue
            if len(fol_lines[fr]) < 6 or len(fol_lines[fv]) < 6:
                continue
            if fol_lang[fr] != lang_f or fol_lang[fv] != lang_f:
                continue
            if sec_f and (fol_sec[fr] not in sec_f or fol_sec[fv] not in sec_f):
                continue
            sr = _leaf_stats(fol_lines[fr], pred)
            sv = _leaf_stats(fol_lines[fv], pred)
            rows.append({
                "leaf": lf,
                "fnum": _fnum(fr),
                "r_mean": sr["mean"], "v_mean": sv["mean"],
                "r_q1": sr["q1"], "v_q1": sv["q1"],
                "r_q5": sr["q5"], "v_q5": sv["q5"],
            })

        def _pack(sub: list[dict]) -> dict:
            if not sub:
                return {"n_leaves": 0}
            rm = np.array([x["r_mean"] for x in sub]) * 100.0
            vm = np.array([x["v_mean"] for x in sub]) * 100.0
            rq1 = np.array([x["r_q1"] for x in sub]) * 100.0
            vq1 = np.array([x["v_q1"] for x in sub]) * 100.0
            rq5 = np.array([x["r_q5"] for x in sub]) * 100.0
            vq5 = np.array([x["v_q5"] for x in sub]) * 100.0

            d_mean = vm - rm
            d_q1 = vq1 - rq1
            d_q5 = vq5 - rq5
            seesaw = (vq5 - vq1) - (rq5 - rq1)

            n_match_dir = int(np.sum(seesaw * expected_sign > 0))
            return {
                "n_leaves": len(sub),
                "whole_page_mean_pct": {
                    "recto": round(float(rm.mean()), 2),
                    "verso": round(float(vm.mean()), 2),
                    "diff_V_minus_R": round(float(d_mean.mean()), 2),
                    "wilcoxon_p": float(f"{_safe_wilcoxon(d_mean):.3e}"),
                },
                "Q1_top20_pct": {
                    "recto": round(float(rq1.mean()), 2),
                    "verso": round(float(vq1.mean()), 2),
                    "diff_V_minus_R": round(float(d_q1.mean()), 2),
                    "wilcoxon_p": float(f"{_safe_wilcoxon(d_q1):.3e}"),
                },
                "Q5_bottom20_pct": {
                    "recto": round(float(rq5.mean()), 2),
                    "verso": round(float(vq5.mean()), 2),
                    "diff_V_minus_R": round(float(d_q5.mean()), 2),
                    "wilcoxon_p": float(f"{_safe_wilcoxon(d_q5):.3e}"),
                },
                "seesaw_amplitude_pct": {
                    "verso_Q5_minus_Q1": round(float((vq5 - vq1).mean()), 2),
                    "recto_Q5_minus_Q1": round(float((rq5 - rq1).mean()), 2),
                    "delta_seesaw": round(float(seesaw.mean()), 2),
                    "leaves_in_expected_dir": f"{n_match_dir}/{len(sub)}",
                    "wilcoxon_p": float(f"{_safe_wilcoxon(seesaw):.3e}"),
                },
            }

        odd_rows = [r for r in rows if r["fnum"] % 2 == 1]
        even_rows = [r for r in rows if r["fnum"] % 2 == 0]
        return {
            "target": label,
            "all_paired_leaves": _pack(rows),
            "odd_leaves": _pack(odd_rows),
            "even_leaves": _pack(even_rows),
        }

    out = {
        "experiment": "Exp609: Paired-Leaf Recto-vs-Verso Zero-Sum Seesaw Redistribution Test (`Q1` Top vs `Q5` Bottom Around Conserved Page Mean)",
        "analyses": [
            _analyze_pairset("B", None, lambda w: w.endswith("ey"), "Currier_B_all_paired_leaves_suffix_ey", expected_sign=+1),
            _analyze_pairset("B", {"B"}, lambda w: w.endswith("ey"), "Currier_B_Balneo_paired_leaves_suffix_ey", expected_sign=+1),
            _analyze_pairset("B", None, lambda w: w.endswith("edy"), "Currier_B_all_paired_leaves_suffix_edy", expected_sign=-1),
            _analyze_pairset("A", None, lambda w: w.startswith("qo"), "Currier_A_all_paired_leaves_prefix_qo", expected_sign=-1),
        ],
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp609()
