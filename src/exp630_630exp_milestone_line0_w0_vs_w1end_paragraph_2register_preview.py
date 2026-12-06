#!/usr/bin/env python3
"""
Exp630 (630-Experiment Milestone): Line-0 `W_0` vs `W_1..end` Dissection of Within-Folio
Paragraph 2-Register Preview (`Comm A` vs `Comm B`), With Blind Odd->Even Replication and
200x Within-Folio Shuffle Negative Control.

Prior-check context (src/check_prior_experiments.py):
  - Directly extends Exp627, which proved Line-0 register score predicts its own paragraph
    body's 2-register score strictly within the same folio (demeaned r=+0.198, p=6.72e-5;
    200x shuffle p=0.005), independent of p/f gallows headers (p=0.535).
  - Dissects whether the within-folio preview lives in:
      1. `W_0` (first word of Line 0) alone, vs
      2. `W_1..end` (strictly excluding `W_0`), vs
      3. `Non-p/f words in W_1..end` (strictly excluding BOTH `W_0` and decorative `p/f` words),
    and tests `Comm A` density (`-edy/qo-`) and `Comm B` density (`ol/ar/al/or/aiin/-ey`) separately!
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import _fnum
from exp621_two_register_line_score_autocorrelation_and_continuing_m_flip import _reg_score_morph

OUT_JSON = ROOT / "results" / "exp630_630exp_milestone_line0_w0_vs_w1end_paragraph_2register_preview.json"


def _comm_a_rate(ws: list[str]) -> float:
    return sum(1 for w in ws if w.startswith("qo") or w.endswith("edy")) / max(len(ws), 1)


def _comm_b_rate(ws: list[str]) -> float:
    return sum(1 for w in ws if (not (w.startswith("qo") or w.endswith("edy"))) and w.endswith(("aiin", "ain", "in", "ol", "al", "or", "ar", "ey"))) / max(len(ws), 1)


def run_exp630() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    fol_paras = defaultdict(list)
    cur_fol = None
    cur_p = []
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3 or str(ln.language) != "B":
            continue
        is_start = bool(getattr(ln, "is_para_start_line", False))
        ws = [t.word for t in ln.tokens]
        if ln.folio != cur_fol or (is_start and cur_p):
            if cur_fol and len(cur_p) >= 3:
                fol_paras[cur_fol].append(cur_p)
            cur_fol = ln.folio
            cur_p = [ws]
        else:
            cur_p.append(ws)
    if cur_fol and len(cur_p) >= 3:
        fol_paras[cur_fol].append(cur_p)

    recs = []
    for fol, plist in sorted(fol_paras.items()):
        if len(plist) < 2:
            continue
        fn = _fnum(fol)
        body_r = [float(np.mean([_reg_score_morph(ws) for ws in p[1:]])) for p in plist]
        body_a = [float(np.mean([_comm_a_rate(ws) for ws in p[1:]])) for p in plist]
        body_b = [float(np.mean([_comm_b_rate(ws) for ws in p[1:]])) for p in plist]
        w0_r = [_reg_score_morph(p[0][:1]) for p in plist]
        w1e_r = [_reg_score_morph(p[0][1:]) for p in plist]
        nonpf_r = [_reg_score_morph([w for w in p[0][1:] if "p" not in w and "f" not in w]) for p in plist]
        w1e_a = [_comm_a_rate(p[0][1:]) for p in plist]
        w1e_b = [_comm_b_rate(p[0][1:]) for p in plist]

        def _dm(arr):
            m = float(np.mean(arr))
            return [v - m for v in arr]

        for i in range(len(plist)):
            recs.append({
                "folio": fol,
                "fnum": fn,
                "body_r_dm": _dm(body_r)[i],
                "body_a_dm": _dm(body_a)[i],
                "body_b_dm": _dm(body_b)[i],
                "w0_r_dm": _dm(w0_r)[i],
                "w1e_r_dm": _dm(w1e_r)[i],
                "nonpf_r_dm": _dm(nonpf_r)[i],
                "w1e_a_dm": _dm(w1e_a)[i],
                "w1e_b_dm": _dm(w1e_b)[i],
            })

    rng = random.Random(42)
    by_f = defaultdict(list)
    for x in recs:
        by_f[x["folio"]].append(x)

    def _test_pair(xk: str, yk: str) -> dict:
        xs = [r[xk] for r in recs]
        ys = [r[yk] for r in recs]
        r_all, p_all = spearmanr(xs, ys)
        r_odd, p_odd = spearmanr([r[xk] for r in recs if r["fnum"] % 2 == 1], [r[yk] for r in recs if r["fnum"] % 2 == 1])
        r_even, p_even = spearmanr([r[xk] for r in recs if r["fnum"] % 2 == 0], [r[yk] for r in recs if r["fnum"] % 2 == 0])
        nulls = []
        for _ in range(200):
            nx, ny = [], []
            for fol, items in by_f.items():
                yv = [it[yk] for it in items]
                rng.shuffle(yv)
                for it, y in zip(items, yv):
                    nx.append(it[xk])
                    ny.append(y)
            nulls.append(float(spearmanr(nx, ny)[0]))
        arr = np.array(nulls)
        pp = (int(np.sum(arr >= r_all)) + 1) / 201.0
        return {
            "all_spearman_r": round(float(r_all), 4),
            "all_spearman_p": float(f"{p_all:.3e}"),
            "within_folio_shuf_perm_p_200x": round(float(pp), 4),
            "odd_r": round(float(r_odd), 4),
            "odd_p": float(f"{p_odd:.3e}"),
            "even_r": round(float(r_even), 4),
            "even_p": float(f"{p_even:.3e}"),
        }

    out = {
        "experiment": "Exp630 (630-Experiment Milestone): Line-0 `W_0` vs `W_1..end` Dissection of Within-Folio Paragraph 2-Register Preview",
        "n_paragraphs": len(recs),
        "predictors": {
            "W0_only_reg_vs_body_reg": _test_pair("w0_r_dm", "body_r_dm"),
            "W1_to_end_reg_vs_body_reg": _test_pair("w1e_r_dm", "body_r_dm"),
            "Non_pf_W1_to_end_reg_vs_body_reg": _test_pair("nonpf_r_dm", "body_r_dm"),
            "W1_to_end_CommA_rate_vs_body_CommA": _test_pair("w1e_a_dm", "body_a_dm"),
            "W1_to_end_CommB_rate_vs_body_CommB": _test_pair("w1e_b_dm", "body_b_dm"),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp630()
