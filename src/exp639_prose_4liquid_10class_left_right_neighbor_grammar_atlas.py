#!/usr/bin/env python3
"""
Exp639: Full 10-Class Left & Right Neighbor Context Atlas of the 4 Liquid Nominal Suffixes
(`-al, -ol, -ar, -or`) in Currier-B & Currier-A Prose — Pinning Down the Exact Grammatical
Division of Labor Between the `V:a/V:o` Axis and the `-l/-r` Axis!

Prior-check context (src/check_prior_experiments.py):
  - Directly extends Exp636's prose 2D factorial anatomy (`V:a/V:o` x `-l/-r`; CurB blind O->E
    r=+0.926, CurA same-stem 13/13 ar>or & 26/31 ol>or).
  - Maps the complete 10-class Left (`W_{i-1}`) and Right (`W_{i+1}`) morphological neighbor
    distributions for `-al, -ol, -ar, -or` in BOTH Currier-B and Currier-A:
      1. Global 4x10 chi-square on Left neighbors and Right neighbors.
      2. Exact 2x2 orthogonal JSD decomposition (`V:a vs V:o` vs `-l vs -r`) on Left vs Right
         contexts: does `a/o` vs `l/r` separate LEFT selection or RIGHT government?
      3. Blind Odd->Even replication of the full 40-cell Left and 40-cell Right profiles!
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import chi2_contingency, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import _fnum

OUT_JSON = ROOT / "results" / "exp639_prose_4liquid_10class_left_right_neighbor_grammar_atlas.json"
LIQUIDS = ["al", "ol", "ar", "or"]
NB_CATS = ["BOUNDARY", "P:qo", "S:edy", "S:ey", "S:in", "S:ol/al", "S:or/ar", "S:y_other", "P:ch/sh_other", "OTHER"]


def _nb_cat(w: str | None) -> str:
    if w is None:
        return "BOUNDARY"
    if w.startswith("qo"):
        return "P:qo"
    if w.endswith("edy"):
        return "S:edy"
    if w.endswith("ey"):
        return "S:ey"
    if w.endswith(("aiin", "ain", "in")):
        return "S:in"
    if w.endswith(("ol", "al")):
        return "S:ol/al"
    if w.endswith(("or", "ar")):
        return "S:or/ar"
    if w.endswith("y"):
        return "S:y_other"
    if w.startswith(("ch", "sh")):
        return "P:ch/sh_other"
    return "OTHER"


def _liq(w: str):
    for s in LIQUIDS:
        if w.endswith(s) and len(w) > 2:
            return s
    return None


def _jsd_bits(c1: np.ndarray, c2: np.ndarray) -> float:
    p = (c1 + 0.5) / (c1.sum() + 0.5 * len(c1))
    q = (c2 + 0.5) / (c2.sum() + 0.5 * len(c2))
    return float(jensenshannon(p, q, base=2.0) ** 2)


def run_exp639() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    counts = {
        lang: {
            side: {par: {s: Counter() for s in LIQUIDS} for par in ("all", "odd", "even")}
            for side in ("left", "right")
        }
        for lang in ("B", "A")
    }

    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3:
            continue
        lang = str(ln.language)
        if lang not in ("A", "B"):
            continue
        par = "odd" if (_fnum(ln.folio) % 2 == 1) else "even"
        ws = [t.word for t in ln.tokens]
        L = len(ws)
        for j, w in enumerate(ws):
            s = _liq(w)
            if s is None:
                continue
            lc = _nb_cat(ws[j - 1] if j > 0 else None)
            rc = _nb_cat(ws[j + 1] if j + 1 < L else None)
            counts[lang]["left"]["all"][s][lc] += 1
            counts[lang]["left"][par][s][lc] += 1
            counts[lang]["right"]["all"][s][rc] += 1
            counts[lang]["right"][par][s][rc] += 1

    def _analyze_side(lang: str, side: str) -> dict:
        mat = np.array([[counts[lang][side]["all"][s][c] for c in NB_CATS] for s in LIQUIDS], dtype=float)
        valid_cols = mat.sum(axis=0) > 0
        chi2_v, pv, dof, _ = chi2_contingency(mat[:, valid_cols])
        n_tot = mat.sum()
        cramers_v = float(np.sqrt(chi2_v / (n_tot * (min(mat[:, valid_cols].shape) - 1))))

        # 2x2 orthogonal JSDs
        # Vowel axis: (al+ar) vs (ol+or), and individual (al vs ol), (ar vs or)
        va_vec = mat[0] + mat[2]
        vo_vec = mat[1] + mat[3]
        vl_vec = mat[0] + mat[1]
        vr_vec = mat[2] + mat[3]

        jsd_ao = _jsd_bits(va_vec, vo_vec)
        jsd_lr = _jsd_bits(vl_vec, vr_vec)
        jsd_al_ol = _jsd_bits(mat[0], mat[1])
        jsd_ar_or = _jsd_bits(mat[2], mat[3])
        jsd_al_ar = _jsd_bits(mat[0], mat[2])
        jsd_ol_or = _jsd_bits(mat[1], mat[3])

        # Blind Odd->Even replication across 40 cells (deviation from column mean)
        mo = np.array([[counts[lang][side]["odd"][s][c] for c in NB_CATS] for s in LIQUIDS], dtype=float)
        me = np.array([[counts[lang][side]["even"][s][c] for c in NB_CATS] for s in LIQUIDS], dtype=float)
        po = mo / np.maximum(mo.sum(axis=1, keepdims=True), 1.0)
        pe = me / np.maximum(me.sum(axis=1, keepdims=True), 1.0)
        do = (po - po.mean(axis=0, keepdims=True)).ravel()
        de = (pe - pe.mean(axis=0, keepdims=True)).ravel()
        r_oe, p_oe = spearmanr(do, de)

        # Top discriminating categories for a/o and l/r
        p_all = mat / np.maximum(mat.sum(axis=1, keepdims=True), 1.0) * 100.0
        p_va = va_vec / max(va_vec.sum(), 1.0) * 100.0
        p_vo = vo_vec / max(vo_vec.sum(), 1.0) * 100.0
        p_vl = vl_vec / max(vl_vec.sum(), 1.0) * 100.0
        p_vr = vr_vec / max(vr_vec.sum(), 1.0) * 100.0

        top_ao = sorted(
            [{"cat": NB_CATS[k], "Va_pct": round(float(p_va[k]), 2), "Vo_pct": round(float(p_vo[k]), 2), "Va_minus_Vo_pp": round(float(p_va[k] - p_vo[k]), 2)} for k in range(len(NB_CATS))],
            key=lambda x: abs(x["Va_minus_Vo_pp"]), reverse=True
        )[:5]
        top_lr = sorted(
            [{"cat": NB_CATS[k], "L_pct": round(float(p_vl[k]), 2), "R_pct": round(float(p_vr[k]), 2), "L_minus_R_pp": round(float(p_vl[k] - p_vr[k]), 2)} for k in range(len(NB_CATS))],
            key=lambda x: abs(x["L_minus_R_pp"]), reverse=True
        )[:5]

        return {
            "n_tokens": int(n_tot),
            "chi2_4x10": round(float(chi2_v), 3),
            "p_4x10": float(f"{pv:.3e}"),
            "cramers_v": round(cramers_v, 4),
            "jsd_bits": {
                "Va_vs_Vo": round(jsd_ao, 5),
                "L_vs_R": round(jsd_lr, 5),
                "ratio_VaVo_over_LR": round(jsd_ao / max(jsd_lr, 1e-9), 3),
                "al_vs_ol": round(jsd_al_ol, 5),
                "ar_vs_or": round(jsd_ar_or, 5),
                "al_vs_ar": round(jsd_al_ar, 5),
                "ol_vs_or": round(jsd_ol_or, 5),
            },
            "blind_odd_even_40cell_dev": {
                "spearman_r": round(float(r_oe), 4),
                "spearman_p": float(f"{p_oe:.3e}"),
            },
            "top5_Va_vs_Vo_drivers": top_ao,
            "top5_L_vs_R_drivers": top_lr,
            "pct_matrix": {f"-{s}": {NB_CATS[k]: round(float(p_all[i, k]), 2) for k in range(len(NB_CATS))} for i, s in enumerate(LIQUIDS)},
        }

    out = {
        "experiment": "Exp639: Full 10-Class Left & Right Neighbor Context Atlas of the 4 Liquid Nominal Suffixes (`-al, -ol, -ar, -or`)",
        "Currier_B": {
            "left_neighbors": _analyze_side("B", "left"),
            "right_neighbors": _analyze_side("B", "right"),
        },
        "Currier_A": {
            "left_neighbors": _analyze_side("A", "left"),
            "right_neighbors": _analyze_side("A", "right"),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp639()
