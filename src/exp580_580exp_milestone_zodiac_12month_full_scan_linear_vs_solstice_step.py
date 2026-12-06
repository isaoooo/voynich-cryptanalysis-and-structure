#!/usr/bin/env python3
"""
Exp580 (580-Experiment Milestone / 勝負手 — Zodiac 12-Month Full Suffix & Root Scan + Linear vs Solstice-Step vs Solar-Cycle Showdown):

Prior-check context (src/check_prior_experiments.py):
  - Attacks W3 (determining what replaces `-edy` across the 12 Zodiac months AND whether the
    Exp577 Single-Scribe-4 curve `r=+0.871` is a monotonic writing-order trend, a binary
    solstice step, or a circular 12-month solar sinusoid).
  - Exp577 proved all 12 Zodiac folios are Davis Hand 4, `-edy` climbs monotonically across the
    12 months (Labels r=+0.871, p=2.23e-4; Pooled r=+0.768, p=0.0035; within f72 foldout p=0.047),
    while `qo-` (p=0.542) and `-in` (p=0.354) stay completely flat.

Two Decisive Tests:
  1. Part A — Full 12-Month Scan of ALL 6 Suffixes (`-edy, -ey, -in, -or, -ol, -y`) + Top 15
     Dual-Peeled Stems across the 12 Zodiac months (Labels, Rings, Pooled):
     Identify the exact trade-off partner(s) that DROP as `-edy` climbs!
  2. Part B — Leave-One-Month-Out (LOO) Model-Selection Showdown on the 12-Month `-edy%` Curve:
     - M0: Constant Mean (null baseline)
     - M1: Monotonic Linear (`m = 1..12` — sequential writing-order / progression)
     - M2: Sharp Binary Solstice Step (`Pre m <= 6` vs `Post m >= 7` — astronomical solstice half!)
     - M3: Circular 12-Month Solar Sinusoid (`sin(2*pi*m/12), cos(2*pi*m/12)` — true closed loop!)
     Evaluated by strict Leave-One-Month-Out (LOO) RMSE and R^2 on BOTH Labels and Pooled!
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import ROT_PREFS, CLOSE_SUFS, _peel

OUT_JSON = ROOT / "results" / "exp580_580exp_milestone_zodiac_12month_full_scan_linear_vs_solstice_step.json"
SUFS6 = ["edy", "ey", "in", "or", "ol", "y"]
ZODIAC_12 = [
    (1, "f70v2", "Pisces", "Pre"), (2, "f70v1", "Aries1", "Pre"),
    (3, "f71r", "Aries2", "Pre"), (4, "f71v", "Taurus1", "Pre"),
    (5, "f72r1", "Taurus2", "Pre"), (6, "f72r2", "Gemini", "Pre"),
    (7, "f72r3", "Cancer", "Post"), (8, "f72v3", "Leo", "Post"),
    (9, "f72v2", "Virgo", "Post"), (10, "f72v1", "Libra", "Post"),
    (11, "f73r", "Scorpio", "Post"), (12, "f73v", "Sagittarius", "Post"),
]
ZMAP = {f: (m, sg, ph) for m, f, sg, ph in ZODIAC_12}


def _suf6(w: str) -> str:
    for s in CLOSE_SUFS:
        if w.endswith(s) and len(w) > len(s) + 1:
            return s if s in SUFS6 else ""
    return ""


def _loo_eval(X: np.ndarray, y: np.ndarray) -> dict:
    n = len(y)
    preds = np.zeros(n)
    for i in range(n):
        mask = np.arange(n) != i
        beta, *_ = np.linalg.lstsq(X[mask], y[mask], rcond=None)
        preds[i] = float(X[i] @ beta)
    rmse = float(np.sqrt(np.mean((y - preds) ** 2)))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    loo_r2 = 1.0 - float(np.sum((y - preds) ** 2)) / max(ss_tot, 1e-9)
    # In-sample R^2 & AICc
    beta_all, *_ = np.linalg.lstsq(X, y, rcond=None)
    rss = float(np.sum((y - X @ beta_all) ** 2))
    r2_in = 1.0 - rss / max(ss_tot, 1e-9)
    k = X.shape[1] + 1
    aic = n * np.log(max(rss / n, 1e-9)) + 2 * k + (2 * k * (k + 1)) / max(n - k - 1, 1)
    return {
        "loo_rmse": round(rmse, 3),
        "loo_r2": round(loo_r2, 4),
        "in_sample_r2": round(r2_in, 4),
        "aicc": round(float(aic), 2),
    }


def run_exp580() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    lab_s = defaultdict(Counter)
    rng_s = defaultdict(Counter)
    pol_s = defaultdict(Counter)
    pol_stems = defaultdict(Counter)
    tot_stems = Counter()

    for ln in lines_obj:
        if ln.folio not in ZMAP:
            continue
        lt = str(ln.locus_type or "")
        is_l = "L" in lt
        is_r = ("C" in lt or "R" in lt) and not is_l
        if not (is_l or is_r):
            continue
        for t in ln.tokens:
            s = _suf6(t.word)
            if s:
                if is_l:
                    lab_s[ln.folio][s] += 1
                else:
                    rng_s[ln.folio][s] += 1
                pol_s[ln.folio][s] += 1
            st = _peel(t.word, ROT_PREFS, CLOSE_SUFS)
            if st:
                pol_stems[ln.folio][st] += 1
                tot_stems[st] += 1

    months = np.array([m for m, _, _, _ in ZODIAC_12], dtype=float)
    fols = [f for _, f, _, _ in ZODIAC_12]

    # Part A: 12-month Spearman scan across all 6 suffixes (Labels, Rings, Pooled)
    suf_scan = {}
    for s in SUFS6:
        vl = [100.0 * lab_s[f][s] / max(sum(lab_s[f].values()), 1) for f in fols]
        vr = [100.0 * rng_s[f][s] / max(sum(rng_s[f].values()), 1) for f in fols]
        vp = [100.0 * pol_s[f][s] / max(sum(pol_s[f].values()), 1) for f in fols]
        rl, pl = spearmanr(months, vl)
        rr, pr = spearmanr(months, vr)
        rp, pp = spearmanr(months, vp)
        suf_scan[s] = {
            "label_r": round(float(rl), 4), "label_p": float(f"{pl:.3e}"),
            "ring_r": round(float(rr), 4), "ring_p": float(f"{pr:.3e}"),
            "pooled_r": round(float(rp), 4), "pooled_p": float(f"{pp:.3e}"),
            "pre_mean_lab_pct": round(float(np.mean(vl[:6])), 1),
            "post_mean_lab_pct": round(float(np.mean(vl[6:])), 1),
        }

    # Top-15 dual-peeled stems 12-month scan
    top15 = [st for st, _ in tot_stems.most_common(15)]
    stem_scan = []
    for st in top15:
        v = [100.0 * pol_stems[f][st] / max(sum(pol_stems[f].values()), 1) for f in fols]
        r, p = spearmanr(months, v)
        stem_scan.append({
            "stem": st, "n_total": tot_stems[st],
            "r_12month": round(float(r), 4), "p": float(f"{p:.3e}"),
            "pre_mean_pct": round(float(np.mean(v[:6])), 2),
            "post_mean_pct": round(float(np.mean(v[6:])), 2),
        })
    stem_scan.sort(key=lambda x: x["p"])

    # Part B: Model-Selection Showdown (M0 Null vs M1 Linear vs M2 Solstice Step vs M3 Periodic Sinusoid)
    y_lab = np.array([100.0 * lab_s[f]["edy"] / max(sum(lab_s[f].values()), 1) for f in fols])
    y_pol = np.array([100.0 * pol_s[f]["edy"] / max(sum(pol_s[f].values()), 1) for f in fols])

    X0 = np.ones((12, 1))
    X1 = np.column_stack([np.ones(12), months])
    X2 = np.column_stack([np.ones(12), (months >= 7).astype(float)])
    X3 = np.column_stack([np.ones(12), np.sin(2 * np.pi * months / 12.0), np.cos(2 * np.pi * months / 12.0)])

    models = {
        "M0_Constant_Null": X0,
        "M1_Monotonic_Linear_1to12": X1,
        "M2_Binary_Solstice_Step": X2,
        "M3_Circular_Solar_Sinusoid": X3,
    }
    showdown_lab = {nm: _loo_eval(X, y_lab) for nm, X in models.items()}
    showdown_pol = {nm: _loo_eval(X, y_pol) for nm, X in models.items()}

    out = {
        "experiment": "Exp580 (580-Exp Milestone): Zodiac 12-Month Full Suffix/Stem Scan & Linear vs Solstice-Step vs Solar-Cycle Showdown",
        "part_a_6suffix_12month_scan": suf_scan,
        "part_a_top_shifting_stems": stem_scan[:8],
        "part_b_model_showdown_labels_edy": showdown_lab,
        "part_b_model_showdown_pooled_edy": showdown_pol,
        "label_edy_curve_12months": [round(float(x), 2) for x in y_lab],
        "pooled_edy_curve_12months": [round(float(x), 2) for x in y_pol],
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Exp580 Part A (6-Suffix 12-Month Scan):")
    for s in SUFS6:
        d = suf_scan[s]
        print(f"  -{s:3s}: Label r={d['label_r']:+.3f} (p={d['label_p']:.2e}) | Ring r={d['ring_r']:+.3f} (p={d['ring_p']:.2e}) | Pooled r={d['pooled_r']:+.3f} (p={d['pooled_p']:.2e})")
    print("Exp580 Part A (Top Shifting Stems):", [(x["stem"], x["r_12month"], x["p"]) for x in stem_scan[:5]])
    print("Exp580 Part B (LOO Model Showdown on Label -edy%):")
    for nm, d in showdown_lab.items():
        print(f"  {nm:28s}: LOO_R2={d['loo_r2']:+.4f} | LOO_RMSE={d['loo_rmse']:.3f} | AICc={d['aicc']:.2f}")
    print("Exp580 Part B (LOO Model Showdown on Pooled -edy%):")
    for nm, d in showdown_pol.items():
        print(f"  {nm:28s}: LOO_R2={d['loo_r2']:+.4f} | LOO_RMSE={d['loo_rmse']:.3f} | AICc={d['aicc']:.2f}")
    return out


if __name__ == "__main__":
    run_exp580()
