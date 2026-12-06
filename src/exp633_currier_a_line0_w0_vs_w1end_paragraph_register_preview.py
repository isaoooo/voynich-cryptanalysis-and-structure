#!/usr/bin/env python3
"""
Exp633: Currier-A Multi-Paragraph Line-0 `W_0` vs `W_1..end` Register Preview Audit —
Does Currier-A Exhibit the Same "`W_0` NULL vs `W_1..end` Paragraph-Body Preview" Rule
Established for Currier-B in Exp630?

Prior-check context (src/check_prior_experiments.py):
  - Directly tests whether Exp630's 630-Exp Milestone discovery in Currier-B (Line-0 `W_1..end`
    predicts paragraph-body 2-register score within the same folio, r=+0.193, p=1.01e-4, 200x
    shuffle p=0.005, while `W_0` alone is NULL p=0.726) generalizes to Currier-A multi-paragraph
    folios!
  - Tests both the Currier-A native morphological axes (`P:qo`, `P:ch/sh`, `S:ol/al/or/ar/in`,
    `S:y/dy/ody`, and composite `A_reg = P:ch/sh + P:qo - S:ol/al/or/ar/in`) AND the exact
    Exp630 `_reg_score_morph`, under within-folio demeaning, 200x within-folio shuffle negative
    control, and blind Odd->Even folio replication!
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

OUT_JSON = ROOT / "results" / "exp633_currier_a_line0_w0_vs_w1end_paragraph_register_preview.json"


def _a_chsh_rate(ws: list[str]) -> float:
    return sum(1 for w in ws if w.startswith(("ch", "sh"))) / max(len(ws), 1)


def _a_qo_rate(ws: list[str]) -> float:
    return sum(1 for w in ws if w.startswith("qo")) / max(len(ws), 1)


def _a_liqnas_rate(ws: list[str]) -> float:
    return sum(1 for w in ws if w.endswith(("ol", "al", "or", "ar", "aiin", "ain", "in"))) / max(len(ws), 1)


def _a_y_rate(ws: list[str]) -> float:
    return sum(1 for w in ws if w.endswith("y")) / max(len(ws), 1)


def _a_composite(ws: list[str]) -> float:
    """Currier-A morphological register index: bench/qo prefixes minus liquid/nasal suffixes."""
    return (_a_chsh_rate(ws) + _a_qo_rate(ws)) - _a_liqnas_rate(ws)


METRICS = {
    "A_composite_bench_qo_minus_liqnas": _a_composite,
    "A_P_ch_sh": _a_chsh_rate,
    "A_P_qo": _a_qo_rate,
    "A_S_liq_nas": _a_liqnas_rate,
    "A_S_y": _a_y_rate,
    "Exp630_B_reg_score": _reg_score_morph,
}


def _extract_paras(lines_obj, min_lines: int) -> dict[str, list]:
    fol_paras = defaultdict(list)
    cur_fol = None
    cur_p = []
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3 or str(ln.language) != "A":
            continue
        is_start = bool(getattr(ln, "is_para_start_line", False))
        ws = [t.word for t in ln.tokens]
        if ln.folio != cur_fol or (is_start and cur_p):
            if cur_fol and len(cur_p) >= min_lines:
                fol_paras[cur_fol].append(cur_p)
            cur_fol = ln.folio
            cur_p = [ws]
        else:
            cur_p.append(ws)
    if cur_fol and len(cur_p) >= min_lines:
        fol_paras[cur_fol].append(cur_p)
    return {f: ps for f, ps in sorted(fol_paras.items()) if len(ps) >= 2}


def _eval_cohort(fol_paras: dict[str, list], seed: int = 42) -> dict:
    rng = random.Random(seed)
    n_folios = len(fol_paras)
    n_paras = sum(len(ps) for ps in fol_paras.values())

    def _dm(arr: list[float]) -> list[float]:
        m = float(np.mean(arr))
        return [v - m for v in arr]

    metric_results = {}
    for mname, mfn in METRICS.items():
        recs = []
        for fol, plist in fol_paras.items():
            fn = _fnum(fol)
            body_v = [float(np.mean([mfn(ws) for ws in p[1:]])) for p in plist]
            w0_v = [mfn(p[0][:1]) for p in plist]
            w1e_v = [mfn(p[0][1:]) for p in plist]
            nonpf_v = [mfn([w for w in p[0][1:] if "p" not in w and "f" not in w]) for p in plist]
            full0_v = [mfn(p[0]) for p in plist]
            bdm, w0dm, w1dm, npdm, f0dm = _dm(body_v), _dm(w0_v), _dm(w1e_v), _dm(nonpf_v), _dm(full0_v)
            for i in range(len(plist)):
                recs.append({
                    "folio": fol, "fnum": fn,
                    "body": bdm[i], "w0": w0dm[i], "w1e": w1dm[i], "nonpf": npdm[i], "full0": f0dm[i],
                })
        by_f = defaultdict(list)
        for x in recs:
            by_f[x["folio"]].append(x)

        sub = {}
        for slot in ("full0", "w0", "w1e", "nonpf"):
            xs = [r[slot] for r in recs]
            ys = [r["body"] for r in recs]
            r_all, p_all = spearmanr(xs, ys)
            xo = [r[slot] for r in recs if r["fnum"] % 2 == 1]
            yo = [r["body"] for r in recs if r["fnum"] % 2 == 1]
            xe = [r[slot] for r in recs if r["fnum"] % 2 == 0]
            ye = [r["body"] for r in recs if r["fnum"] % 2 == 0]
            r_odd, p_odd = spearmanr(xo, yo) if len(xo) >= 5 else (0.0, 1.0)
            r_even, p_even = spearmanr(xe, ye) if len(xe) >= 5 else (0.0, 1.0)
            nulls = []
            for _ in range(200):
                nx, ny = [], []
                for fol, items in by_f.items():
                    yv = [it["body"] for it in items]
                    rng.shuffle(yv)
                    for it, y in zip(items, yv):
                        nx.append(it[slot])
                        ny.append(y)
                val = float(spearmanr(nx, ny)[0])
                nulls.append(0.0 if np.isnan(val) else val)
            arr = np.array(nulls)
            obs = 0.0 if np.isnan(r_all) else float(r_all)
            pp = (int(np.sum(arr >= obs)) + 1) / 201.0
            sub[slot] = {
                "all_spearman_r": round(obs, 4),
                "all_spearman_p": float(f"{(1.0 if np.isnan(p_all) else p_all):.3e}"),
                "odd_r": round(0.0 if np.isnan(r_odd) else float(r_odd), 4),
                "odd_p": float(f"{(1.0 if np.isnan(p_odd) else p_odd):.3e}"),
                "even_r": round(0.0 if np.isnan(r_even) else float(r_even), 4),
                "even_p": float(f"{(1.0 if np.isnan(p_even) else p_even):.3e}"),
                "perm200_null_mean": round(float(arr.mean()), 4),
                "perm200_p": round(float(pp), 4),
            }
        metric_results[mname] = sub

    return {"n_folios": n_folios, "n_paragraphs": n_paras, "metrics": metric_results}


def run_exp633() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    cohort_ge3 = _eval_cohort(_extract_paras(lines_obj, min_lines=3), seed=42)
    cohort_ge2 = _eval_cohort(_extract_paras(lines_obj, min_lines=2), seed=43)

    out = {
        "experiment": "Exp633: Currier-A Multi-Paragraph Line-0 `W_0` vs `W_1..end` Register Preview Audit",
        "strict_ge3_lines_per_para": cohort_ge3,
        "broad_ge2_lines_per_para": cohort_ge2,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp633()
