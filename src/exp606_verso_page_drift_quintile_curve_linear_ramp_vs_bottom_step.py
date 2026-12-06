#!/usr/bin/env python3
"""
Exp606: Exact Vertical Curve Shape of the Universal 3/3-Scribe Verso-Only Page Drift —
5-Quintile Profile (`Q1 Top .. Q5 Bottom`), Linear Ramp vs Bottom-Step (Pre-Page-Turn) Model Showdown,
and Strictly Interior `Q1..Q4` Control (Excluding Bottom 20%).

Prior-check context (src/check_prior_experiments.py):
  - Directly follows Exp603 (which falsified Hair-vs-Flesh via Gregory's Rule and proved
    the Verso-only drift holds across all 3/3 independent Davis scribes).
  - Tests whether the Verso-only vertical drift is:
      * M1 (`Linear_Ramp`): continuous full-page pacing drift from top (`Q1`) to bottom (`Q5`), OR
      * M2 (`Bottom_Step_Q5`): flat across `Q1..Q4` with a sudden jump ONLY at the bottom `Q5`
        (immediately before the page turn), OR
      * M3 (`Top_Step_Q1`): sudden shift right after `Q1` then flat `Q2..Q5`.
  - Also runs the decisive **Interior-Only (`Q1..Q4`, excluding bottom 20%)** linear slope test!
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

OUT_JSON = ROOT / "results" / "exp606_verso_page_drift_quintile_curve_linear_ramp_vs_bottom_step.json"


def _fit_r2_aic(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    n = len(y)
    Xd = np.column_stack([np.ones(n), x])
    coef, _, _, _ = np.linalg.lstsq(Xd, y, rcond=None)
    resid = y - Xd @ coef
    rss = max(float(np.sum(resid ** 2)), 1e-12)
    tss = max(float(np.sum((y - y.mean()) ** 2)), 1e-12)
    r2 = 1.0 - rss / tss
    aic = n * np.log(rss / n) + 4.0  # k=2 params (intercept + 1 predictor)
    return r2, aic


def run_exp606() -> dict:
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

    def _analyze(lang_f: str | None, sec_f: set[str] | None, pred, label: str) -> dict:
        pts = {"r": [], "v": []}
        for fol, lns in sorted(fol_lines.items()):
            if fol[-1:] not in ("r", "v") or len(lns) < 5:
                continue
            if lang_f and fol_lang[fol] != lang_f:
                continue
            if sec_f and fol_sec[fol] not in sec_f:
                continue
            sd = fol[-1]
            body = lns[1:]
            nb = len(body)
            for idx, ws in enumerate(body):
                rel = idx / max(nb - 1, 1)
                rate = sum(1 for w in ws if pred(w)) / len(ws)
                pts[sd].append((rel, rate))

        res_sides = {}
        for sd in ("r", "v"):
            arr = np.array(pts[sd])
            xs, ys = arr[:, 0], arr[:, 1]
            # 5 quintiles Q1..Q5
            edges = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0001]
            q_means = []
            q_ns = []
            for k in range(5):
                m = (xs >= edges[k]) & (xs < edges[k + 1])
                q_means.append(round(100.0 * float(ys[m].mean()), 2) if m.any() else 0.0)
                q_ns.append(int(m.sum()))

            r_all, p_all = spearmanr(xs, ys)
            # Strictly Interior Q1..Q4 (exclude bottom 20% Q5!)
            m_int = xs < 0.8
            r_int, p_int = spearmanr(xs[m_int], ys[m_int])

            # Model comparison on line-level data: M1 Linear, M2 Bottom Step (Q5), M3 Top Step (Q1)
            r2_lin, aic_lin = _fit_r2_aic(xs, ys)
            r2_bot, aic_bot = _fit_r2_aic((xs >= 0.8).astype(float), ys)
            r2_top, aic_top = _fit_r2_aic((xs < 0.2).astype(float), ys)

            winner = min(
                [("M1_Linear_Ramp", aic_lin), ("M2_Bottom_Step_Q5", aic_bot), ("M3_Top_Step_Q1", aic_top)],
                key=lambda t: t[1],
            )[0]

            res_sides[sd] = {
                "n_lines": len(ys),
                "quintile_means_pct_Q1_to_Q5": q_means,
                "quintile_counts": q_ns,
                "full_page_spearman_r": round(float(r_all), 4),
                "full_page_spearman_p": float(f"{p_all:.3e}"),
                "interior_Q1_to_Q4_excl_bottom20_r": round(float(r_int), 4),
                "interior_Q1_to_Q4_excl_bottom20_p": float(f"{p_int:.3e}"),
                "models_r2_and_delta_aic": {
                    "M1_Linear_Ramp": {"r2": round(r2_lin, 4), "delta_aic_vs_best": round(aic_lin - min(aic_lin, aic_bot, aic_top), 2)},
                    "M2_Bottom_Step_Q5": {"r2": round(r2_bot, 4), "delta_aic_vs_best": round(aic_bot - min(aic_lin, aic_bot, aic_top), 2)},
                    "M3_Top_Step_Q1": {"r2": round(r2_top, 4), "delta_aic_vs_best": round(aic_top - min(aic_lin, aic_bot, aic_top), 2)},
                    "best_model_by_aic": winner,
                },
            }
        return {"target": label, "recto": res_sides["r"], "verso": res_sides["v"]}

    out = {
        "experiment": "Exp606: 5-Quintile Vertical Curve Shape of Universal Verso-Only Page Drift (Linear Ramp vs Bottom Step)",
        "currier_a_qo": _analyze("A", None, lambda w: w.startswith("qo"), "Currier-A qo- prefix"),
        "currier_b_q20_balneo_ey": _analyze(None, {"S", "B"}, lambda w: w.endswith("ey") and not w.endswith("edy"), "Currier-B Q20/Balneo -ey suffix"),
        "currier_b_q20_balneo_edy": _analyze(None, {"S", "B"}, lambda w: w.endswith("edy"), "Currier-B Q20/Balneo -edy suffix"),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp606()
