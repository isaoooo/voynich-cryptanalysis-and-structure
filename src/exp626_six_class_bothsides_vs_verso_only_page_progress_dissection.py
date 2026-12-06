#!/usr/bin/env python3
"""
Exp626: 6-Class Morphological Dissection of Universal Both-Sides (`Recto + Verso`) vs
Verso-Only (`V - R`) Page-Progress Drift in Currier-B (`P:qo`, `S:edy`, `S:ey`, `S:in`,
`S:ol/al`, `S:or/ar`), with Paired-Leaf Interaction Tests & Blind Odd->Even Replication.

Prior-check context (src/check_prior_experiments.py):
  - Directly resolves Exp624's double dissociation: composite `Comm A -> Comm B` page drift
    occurs on BOTH Recto (p=3.14e-7) and Verso (p=5.01e-9), whereas `-ey` surge was Verso-only
    (Exp606/609).
  - Measures all 6 major Currier-B morphological classes independently on Recto vs Verso
    (full-page Spearman r & p, Q1 vs Q5 shift, and exact paired-leaf `Delta_seesaw = (V_Q5-V_Q1)-(R_Q5-R_Q1)`
    Wilcoxon p) to separate:
      * BOTH-SIDES universal page-progress drivers (significant on BOTH Recto and Verso, paired V-R NULL), vs
      * VERSO-SPECIFIC drivers (significant on Verso, flat on Recto, paired V-R significant!).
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

OUT_JSON = ROOT / "results" / "exp626_six_class_bothsides_vs_verso_only_page_progress_dissection.json"


def _safe_wilcoxon(arr: np.ndarray) -> float:
    nz = arr[np.abs(arr) > 1e-12]
    return float(wilcoxon(nz, alternative="two-sided").pvalue) if len(nz) >= 4 else 1.0


def run_exp626() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    fol_lines = defaultdict(list)
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 2 or str(ln.language) != "B":
            continue
        fol_lines[ln.folio].append([t.word for t in ln.tokens])

    classes = [
        ("P:qo", lambda w: w.startswith("qo")),
        ("S:edy", lambda w: w.endswith("edy")),
        ("S:ey", lambda w: w.endswith("ey")),
        ("S:in", lambda w: w.endswith(("aiin", "ain", "in"))),
        ("S:ol/al", lambda w: w.endswith(("ol", "al"))),
        ("S:or/ar", lambda w: w.endswith(("or", "ar"))),
    ]

    leaves = sorted({f[:-1] for f in fol_lines if f[-1:] in ("r", "v")})
    rows = []
    for cname, pred in classes:
        pts = {"r": [], "v": []}
        pts_o = {"r": [], "v": []}
        pts_e = {"r": [], "v": []}
        for fol, lns in sorted(fol_lines.items()):
            if fol[-1:] not in ("r", "v") or len(lns) < 6:
                continue
            sd = fol[-1]
            fn = _fnum(fol)
            body = lns[1:]
            nb = len(body)
            for idx, ws in enumerate(body):
                rel = idx / max(nb - 1, 1)
                rate = sum(1 for w in ws if pred(w)) / len(ws)
                pts[sd].append((rel, rate))
                if fn % 2 == 1:
                    pts_o[sd].append((rel, rate))
                else:
                    pts_e[sd].append((rel, rate))

        def _side_stats(arr_list):
            arr = np.array(arr_list)
            xs, ys = arr[:, 0], arr[:, 1]
            r, p = spearmanr(xs, ys)
            q1 = 100.0 * float(ys[xs < 0.2].mean())
            q5 = 100.0 * float(ys[xs >= 0.8].mean())
            return {
                "spearman_r": round(float(r), 4),
                "spearman_p": float(f"{p:.3e}"),
                "Q1_pct": round(q1, 2),
                "Q5_pct": round(q5, 2),
                "Q5_minus_Q1_pp": round(q5 - q1, 2),
            }

        sr = _side_stats(pts["r"])
        sv = _side_stats(pts["v"])

        # Paired-leaf seesaw (V_Q5 - V_Q1) - (R_Q5 - R_Q1)
        seesaws = []
        for lf in leaves:
            fr, fv = lf + "r", lf + "v"
            if fr not in fol_lines or fv not in fol_lines or len(fol_lines[fr]) < 6 or len(fol_lines[fv]) < 6:
                continue
            def _dq(lns):
                body = lns[1:]
                nb = len(body)
                ys = np.array([sum(1 for w in ws if pred(w)) / len(ws) for ws in body]) * 100.0
                xs = np.array([i / max(nb - 1, 1) for i in range(nb)])
                return float(ys[xs >= 0.8].mean() - ys[xs < 0.2].mean())
            seesaws.append(_dq(fol_lines[fv]) - _dq(fol_lines[fr]))
        sw = np.array(seesaws)
        sw_p = _safe_wilcoxon(sw)

        if sr["spearman_p"] < 0.01 and sv["spearman_p"] < 0.01:
            regime = "BOTH_SIDES_UNIVERSAL"
        elif sv["spearman_p"] < 0.01 and sr["spearman_p"] >= 0.05:
            regime = "VERSO_ONLY_SPECIFIC"
        elif sr["spearman_p"] < 0.01 and sv["spearman_p"] >= 0.05:
            regime = "RECTO_ONLY_SPECIFIC"
        else:
            regime = "WEAK_OR_FLAT"

        rows.append({
            "class": cname,
            "regime": regime,
            "recto": sr,
            "verso": sv,
            "paired_leaf_V_minus_R_seesaw_pp": round(float(sw.mean()), 2),
            "paired_leaf_seesaw_wilcoxon_p": float(f"{sw_p:.3e}"),
            "odd_recto_r": round(float(spearmanr(np.array(pts_o["r"])[:, 0], np.array(pts_o["r"])[:, 1])[0]), 4),
            "even_recto_r": round(float(spearmanr(np.array(pts_e["r"])[:, 0], np.array(pts_e["r"])[:, 1])[0]), 4),
            "odd_verso_r": round(float(spearmanr(np.array(pts_o["v"])[:, 0], np.array(pts_o["v"])[:, 1])[0]), 4),
            "even_verso_r": round(float(spearmanr(np.array(pts_e["v"])[:, 0], np.array(pts_e["v"])[:, 1])[0]), 4),
        })

    out = {
        "experiment": "Exp626: 6-Class Morphological Dissection of Both-Sides Universal vs Verso-Only Page-Progress Drift in Currier-B",
        "n_paired_leaves": len(seesaws),
        "classes": rows,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp626()
