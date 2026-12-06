#!/usr/bin/env python3
"""
Exp624: Grand Unification Test — Does the Universal Verso-Only Top->Bottom Drift (`Exp603/606/609`)
Equal a Page-Scale `Comm A (-edy/qo-) -> Comm B (ol/ar/al/aiin/-ey)` 2-Register Transition?

Prior-check context (src/check_prior_experiments.py):
  - Directly tests whether our two major Currier-B arcs — (1) the universal 3/3-scribe Verso-only
    linear ramp (Exp603/606/609) and (2) the 2-register line-segregation structure (Exp617/620/621) —
    unify into a SINGLE page-scale `Comm A -> Comm B` register shift on Verso (flat on Recto)!
  - Evaluates `R_morph` across 5 vertical quintiles (`Q1 Top .. Q5 Bottom`), strictly interior
    `Q1..Q4` (excluding bottom 20%), AIC model comparison (`M1_Linear_Ramp` vs `M2_Bottom_Step_Q5`),
    AND exact paired-leaf (`fNr` vs `fNv`) seesaw conservation across Currier-B Full, Balneo S2,
    and Q20 Recipes S3!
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
from exp606_verso_page_drift_quintile_curve_linear_ramp_vs_bottom_step import _fit_r2_aic
from exp621_two_register_line_score_autocorrelation_and_continuing_m_flip import _reg_score_morph

OUT_JSON = ROOT / "results" / "exp624_verso_drift_and_2register_commA_to_commB_grand_unification.json"


def _safe_wilcoxon(arr: np.ndarray) -> float:
    nz = arr[np.abs(arr) > 1e-12]
    return float(wilcoxon(nz, alternative="two-sided").pvalue) if len(nz) >= 4 else 1.0


def run_exp624() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    fol_lines = defaultdict(list)
    fol_sec = {}
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 2 or str(ln.language) != "B":
            continue
        fol_lines[ln.folio].append([t.word for t in ln.tokens])
        fol_sec[ln.folio] = ln.section

    def _analyze_curve(sec_f: set[str] | None) -> dict:
        pts = {"r": [], "v": []}
        for fol, lns in sorted(fol_lines.items()):
            if fol[-1:] not in ("r", "v") or len(lns) < 6:
                continue
            if sec_f and fol_sec[fol] not in sec_f:
                continue
            body = lns[1:]
            nb = len(body)
            for idx, ws in enumerate(body):
                rel = idx / max(nb - 1, 1)
                pts[fol[-1]].append((rel, _reg_score_morph(ws)))

        out_s = {}
        edges = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0001]
        for sd in ("r", "v"):
            arr = np.array(pts[sd])
            xs, ys = arr[:, 0], arr[:, 1]
            q_means = [round(float(ys[(xs >= edges[k]) & (xs < edges[k + 1])].mean()), 4) for k in range(5)]
            r_all, p_all = spearmanr(xs, ys)
            m_int = xs < 0.8
            r_int, p_int = spearmanr(xs[m_int], ys[m_int])
            _, aic_lin = _fit_r2_aic(xs, ys)
            _, aic_bot = _fit_r2_aic((xs >= 0.8).astype(float), ys)
            _, aic_top = _fit_r2_aic((xs < 0.2).astype(float), ys)
            best = min([("M1_Linear_Ramp", aic_lin), ("M2_Bottom_Step_Q5", aic_bot), ("M3_Top_Step_Q1", aic_top)], key=lambda x: x[1])[0]
            out_s[sd] = {
                "n_lines": len(ys),
                "quintile_R_Q1_to_Q5": q_means,
                "full_page_spearman_r": round(float(r_all), 4),
                "full_page_spearman_p": float(f"{p_all:.3e}"),
                "interior_Q1_Q4_spearman_r": round(float(r_int), 4),
                "interior_Q1_Q4_spearman_p": float(f"{p_int:.3e}"),
                "best_aic_model": best,
                "delta_aic_bot_minus_lin": round(float(aic_bot - aic_lin), 2),
            }
        return out_s

    # Paired-leaf (fNr, fNv) test on R_morph
    leaves = sorted({f[:-1] for f in fol_lines if f[-1:] in ("r", "v")})
    paired_rows = []
    for lf in leaves:
        fr, fv = lf + "r", lf + "v"
        if fr not in fol_lines or fv not in fol_lines or len(fol_lines[fr]) < 6 or len(fol_lines[fv]) < 6:
            continue
        def _st(lns):
            body = lns[1:]
            nb = len(body)
            ys = np.array([_reg_score_morph(ws) for ws in body])
            xs = np.array([i / max(nb - 1, 1) for i in range(nb)])
            return float(ys.mean()), float(ys[xs < 0.2].mean()), float(ys[xs >= 0.8].mean())
        rm, rq1, rq5 = _st(fol_lines[fr])
        vm, vq1, vq5 = _st(fol_lines[fv])
        paired_rows.append((rm, vm, rq1, vq1, rq5, vq5))

    pr = np.array(paired_rows)
    dm = pr[:, 1] - pr[:, 0]
    dq1 = pr[:, 3] - pr[:, 2]
    dq5 = pr[:, 5] - pr[:, 4]
    seesaw = (pr[:, 5] - pr[:, 3]) - (pr[:, 4] - pr[:, 2])

    out = {
        "experiment": "Exp624: Grand Unification Test — Verso-Only Top->Bottom Drift as a Page-Scale `Comm A -> Comm B` 2-Register Transition",
        "currier_b_all_quintiles": _analyze_curve(None),
        "currier_b_balneo_S2_quintiles": _analyze_curve({"B"}),
        "currier_b_q20_S3_quintiles": _analyze_curve({"S"}),
        "paired_leaf_R_morph_test": {
            "n_leaves": len(pr),
            "page_mean_V_minus_R": round(float(dm.mean()), 4),
            "page_mean_wilcoxon_p": float(f"{_safe_wilcoxon(dm):.3e}"),
            "Q1_top20_V_minus_R": round(float(dq1.mean()), 4),
            "Q1_top20_wilcoxon_p": float(f"{_safe_wilcoxon(dq1):.3e}"),
            "Q5_bottom20_V_minus_R": round(float(dq5.mean()), 4),
            "Q5_bottom20_wilcoxon_p": float(f"{_safe_wilcoxon(dq5):.3e}"),
            "seesaw_V_minus_R": round(float(seesaw.mean()), 4),
            "seesaw_wilcoxon_p": float(f"{_safe_wilcoxon(seesaw):.3e}"),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp624()
