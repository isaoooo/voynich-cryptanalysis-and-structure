#!/usr/bin/env python3
"""
Exp597: Multivariate Physical-Trigger Dissection of the Verso-Only Within-Paragraph Gradient
(Line Length / Illustration Cutout Width vs Absolute Page Position vs Relative Paragraph Position).

Prior-check context (src/check_prior_experiments.py):
  - Directly follows Exp593, which proved that the manuscript-wide Verso-only Top->Bottom
    gradient persists strictly within individual paragraphs (Currier-A `qo-` p=1.75e-5,
    paired p=0.036; Currier-B facing-spread `-ey` p=0.034; 200x line-shuffle p=0.000).
  - Tests WHAT physically drives the Verso-only vertical drift on body lines (`line_idx >= 1`):
      1. Partial correlation / OLS regression of `qo_rate` (Currier-A) and `edy_rate`/`ey_rate`
         (Currier-B Q20/Balneo) on:
           * `rel_page_y` (vertical position on the page, 0..1)
           * `rel_para_y` (vertical position within the paragraph, 0..1)
           * `line_len` (word count of the line — proxy for illustration cutout narrowing!)
         separately on Recto vs Verso pages.
      2. Uniform-Width-Only Control: Restrict strictly to normal full-width lines
         (`line_len >= folio_median_len - 1`, excluding narrowed illustration-cutout lines!)
         and re-run the same-leaf paired Recto vs Verso slope test.
      3. Physical Line-Length Slope Confound Check: Does `line_len` itself change differently
         Top->Bottom on Verso vs Recto?
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, t as student_t, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import _fnum

OUT_JSON = ROOT / "results" / "exp597_verso_within_paragraph_gradient_physical_trigger_dissection.json"


def _ols_summary(X: np.ndarray, y: np.ndarray, names: list[str]) -> dict:
    """Standardized OLS beta, t-stat, two-sided p-value."""
    n, k = X.shape
    if n <= k + 5:
        return {"n": n, "r2": 0.0, "predictors": {}}
    # Standardize X and y for comparable standardized betas
    Xs = (X - X.mean(axis=0)) / np.where(X.std(axis=0) > 1e-9, X.std(axis=0), 1.0)
    ys = (y - y.mean()) / (y.std() if y.std() > 1e-9 else 1.0)
    Xd = np.column_stack([np.ones(n), Xs])
    coef, _, _, _ = np.linalg.lstsq(Xd, ys, rcond=None)
    resid = ys - Xd @ coef
    s2 = float(np.sum(resid ** 2) / (n - k - 1))
    cov = s2 * np.linalg.pinv(Xd.T @ Xd)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    tvals = coef / se
    pvals = [float(2.0 * (1.0 - student_t.cdf(abs(tv), df=n - k - 1))) for tv in tvals]
    r2 = 1.0 - float(np.sum(resid ** 2) / max(np.sum((ys - ys.mean()) ** 2), 1e-12))
    preds = {}
    for i, nm in enumerate(names, start=1):
        preds[nm] = {
            "std_beta": round(float(coef[i]), 4),
            "t_stat": round(float(tvals[i]), 3),
            "p_value": float(f"{pvals[i]:.3e}"),
        }
    return {"n": n, "r2": round(r2, 4), "predictors": preds}


def _line_slope_xy(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 3 or np.std(xs) < 1e-9:
        return 0.0
    return float(np.polyfit(np.array(xs), np.array(ys), 1)[0])


def run_exp597() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Group lines by folio with paragraph metadata
    fol_lines = defaultdict(list)
    fol_sec = {}
    fol_lang = {}
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 2:
            continue
        fol = ln.folio
        ws = [t.word for t in ln.tokens]
        is_ps = bool(getattr(ln, "is_para_start_line", False))
        fol_lines[fol].append((ws, is_ps))
        fol_sec[fol] = ln.section
        fol_lang[fol] = str(ln.language)

    def _analyze_corpus(lang_filter: str | None, sec_filter: set[str] | None, target_name: str, pred_fn) -> dict:
        rows_r, rows_v = [], []
        page_slopes = {}
        for fol, items in sorted(fol_lines.items()):
            if fol[-1:] not in ("r", "v") or len(items) < 4:
                continue
            if lang_filter and fol_lang[fol] != lang_filter:
                continue
            if sec_filter and fol_sec[fol] not in sec_filter:
                continue
            fn, sd = _fnum(fol), fol[-1]
            # Assign paragraph IDs and within-paragraph positions
            paras = []
            for idx, (ws, is_ps) in enumerate(items):
                if is_ps or not paras:
                    paras.append([])
                paras[-1].append((idx, ws))
            lens = [len(ws) for ws, _ in items]
            med_len = float(np.median(lens))
            n_tot_l = len(items)

            all_x, all_y, unif_x, unif_y, len_y = [], [], [], [], []
            for p_blk in paras:
                plen = len(p_blk)
                for p_i, (abs_i, ws) in enumerate(p_blk):
                    if abs_i == 0:
                        continue  # body lines only (exclude page line 0)
                    rel_page = abs_i / max(n_tot_l - 1, 1)
                    rel_para = p_i / max(plen - 1, 1) if plen > 1 else 0.5
                    llen = len(ws)
                    rate = sum(1 for w in ws if pred_fn(w)) / llen
                    rec = (rel_page, rel_para, float(llen), float(abs_i), rate)
                    if sd == "r":
                        rows_r.append(rec)
                    else:
                        rows_v.append(rec)
                    all_x.append(rel_page)
                    all_y.append(rate)
                    len_y.append(float(llen))
                    if llen >= med_len - 1.0:
                        unif_x.append(rel_page)
                        unif_y.append(rate)

            page_slopes[(fn, sd)] = {
                "sec": fol_sec[fol],
                "all_slope": _line_slope_xy(all_x, all_y),
                "uniform_width_slope": _line_slope_xy(unif_x, unif_y) if len(unif_x) >= 3 else None,
                "line_len_slope": _line_slope_xy(all_x, len_y),
            }

        # Paired leaves
        leaves = sorted({
            fn for (fn, _) in page_slopes
            if (fn, "r") in page_slopes and (fn, "v") in page_slopes
            and page_slopes[(fn, "r")]["sec"] == page_slopes[(fn, "v")]["sec"]
        })

        def _paired_stat(key: str) -> dict:
            pairs = [
                (page_slopes[(fn, "r")][key], page_slopes[(fn, "v")][key])
                for fn in leaves
                if page_slopes[(fn, "r")][key] is not None and page_slopes[(fn, "v")][key] is not None
            ]
            rv = [p[0] for p in pairs]
            vv = [p[1] for p in pairs]
            diffs = [v - r for r, v in pairs]
            nz = [d for d in diffs if abs(d) > 1e-9]
            nz_r = [x for x in rv if abs(x) > 1e-9]
            nz_v = [x for x in vv if abs(x) > 1e-9]
            return {
                "n_leaves": len(pairs),
                "recto_mean": round(float(np.mean(rv)), 4) if rv else 0.0,
                "verso_mean": round(float(np.mean(vv)), 4) if vv else 0.0,
                "diff_v_minus_r": round(float(np.mean(diffs)), 4) if diffs else 0.0,
                "paired_wilcoxon_p": float(f"{wilcoxon(nz).pvalue:.3e}") if len(nz) >= 5 else 1.0,
                "recto_vs_zero_p": float(f"{wilcoxon(nz_r).pvalue:.3e}") if len(nz_r) >= 5 else 1.0,
                "verso_vs_zero_p": float(f"{wilcoxon(nz_v).pvalue:.3e}") if len(nz_v) >= 5 else 1.0,
            }

        ar = np.array(rows_r)
        av = np.array(rows_v)
        pred_names = ["rel_page_y", "rel_para_y", "line_len"]
        return {
            "target": target_name,
            "ols_recto": _ols_summary(ar[:, :3], ar[:, 4], pred_names),
            "ols_verso": _ols_summary(av[:, :3], av[:, 4], pred_names),
            "uniform_width_only_control": _paired_stat("uniform_width_slope"),
            "all_body_lines_ref": _paired_stat("all_slope"),
            "physical_line_len_slope_confound_check": _paired_stat("line_len_slope"),
        }

    out = {
        "experiment": "Exp597: Multivariate Physical-Trigger Dissection of Verso-Only Within-Paragraph Gradient",
        "currier_a_qo": _analyze_corpus("A", None, "Currier-A qo- prefix", lambda w: w.startswith("qo")),
        "currier_b_q20_balneo_edy": _analyze_corpus(None, {"S", "B"}, "Currier-B Q20/Balneo -edy suffix", lambda w: w.endswith("edy")),
        "currier_b_q20_balneo_ey": _analyze_corpus(None, {"S", "B"}, "Currier-B Q20/Balneo -ey suffix", lambda w: w.endswith("ey") and not w.endswith("edy")),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp597()
