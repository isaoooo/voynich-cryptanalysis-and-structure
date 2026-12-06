#!/usr/bin/env python3
"""
Exp585: Codicological & Structural Dissection of the Verso 4-Feature Sawtooth Shift
(Middle-Paragraphs-Only Control, Paragraph-Count Stratification & Quire Outer/Inner Bifolium Audit).

Prior-check context (src/check_prior_experiments.py):
  - Attacks W4 (pinpointing whether Exp582's cross-scribe Verso 4-feature shift is a continuous
    page-wide progression or driven by a special top/bottom paragraph or quire bifolium position).
  - Exp582 proved Q20 Verso (S3) and Balneo Verso (S2) share the exact same 12-feature shift
    (r=+0.706, p=0.010; +ey, -edy, -word_len, -qo).

Tests on Q20 + Balneo Verso pages (n=178 paragraphs):
  1. Top/Bottom-Paragraph Removal Control:
     Does the Verso Top->Bottom `-edy/(edy+ey)` gradient STILL hold strictly among INTERIOR
     paragraphs (`pidx = 1..K-2`, removing BOTH the top paragraph AND the bottom paragraph)?
  2. Low- vs High-Paragraph-Count Stratification:
     Compare Verso pages with `<= 6` paragraphs vs `>= 7` paragraphs.
  3. Quire Half / Bifolium Position Control:
     In Quire 13 (Balneo, `f75–f84`) and Quire 20 (Recipes, `f103–f116`), compare First-Half vs
     Second-Half of the quire and Outer vs Inner bifolium leaves.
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
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import _fnum

OUT_JSON = ROOT / "results" / "exp585_verso_4feature_sawtooth_codicological_quire_and_layout_audit.json"


def _edy_ratio(words: list[str]) -> tuple[float | None, int]:
    ne = sum(1 for w in words if w.endswith("edy") and len(w) > 4)
    ny = sum(1 for w in words if w.endswith("ey") and not w.endswith("edy") and len(w) > 3)
    tot = ne + ny
    return (ne / tot if tot >= 1 else None), tot


def run_exp585() -> dict:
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

    all_v, no_top_v, no_bot_v, interior_only_v = [], [], [], []
    low_k_v, high_k_v = [], []
    first_half_q, second_half_q = [], []
    outer_bf, inner_bf = [], []

    for fol, plist in sorted(paras_by_fol.items()):
        if not fol.endswith("v"):
            continue
        fn = _fnum(fol)
        sec = fol_sec[fol]
        # Quire boundaries: Balneo Q13 = 75..84 (mid=79.5), Q20 = 103..116 (mid=109.5)
        if sec == "Balneo":
            q_first = fn <= 79
            dist_center = abs(fn - 79.5)
            is_outer = dist_center >= 2.5
        else:
            q_first = fn <= 109
            dist_center = abs(fn - 109.5)
            is_outer = dist_center >= 3.5

        valid_p = []
        for pidx, pl in enumerate(plist):
            bd = [w for ln_ in pl[1:] for w in ln_]
            r, n = _edy_ratio(bd)
            if n >= 3 and r is not None:
                valid_p.append((pidx, r, len(plist)))
        if len(valid_p) < 2:
            continue
        fmean = float(np.mean([x[1] for x in valid_p]))
        K = len(valid_p)
        for idx, (pidx, r, n_tot) in enumerate(valid_p):
            vp = pidx / max(n_tot - 1, 1)
            rc = r - fmean
            all_v.append((vp, rc))
            if idx > 0:
                no_top_v.append((vp, rc))
            if idx < K - 1:
                no_bot_v.append((vp, rc))
            if 0 < idx < K - 1:
                interior_only_v.append((vp, rc))
            (low_k_v if n_tot <= 6 else high_k_v).append((vp, rc))
            (first_half_q if q_first else second_half_q).append((vp, rc))
            (outer_bf if is_outer else inner_bf).append((vp, rc))

    def _sp(arr):
        if len(arr) < 10:
            return {"n": len(arr)}
        r, p = spearmanr([x[0] for x in arr], [x[1] for x in arr])
        return {"n": len(arr), "r": round(float(r), 4), "p": float(f"{p:.3e}")}

    out = {
        "experiment": "Exp585: Codicological & Interior-Paragraph Dissection of the Verso Sawtooth Shift",
        "all_verso": _sp(all_v),
        "endpoint_removal_controls": {
            "remove_top_para_only": _sp(no_top_v),
            "remove_bottom_para_only": _sp(no_bot_v),
            "strictly_interior_paragraphs_only": _sp(interior_only_v),
        },
        "paragraph_density_stratification": {
            "low_density_le6_paras": _sp(low_k_v),
            "high_density_ge7_paras": _sp(high_k_v),
        },
        "quire_codicology_controls": {
            "first_half_of_quire": _sp(first_half_q),
            "second_half_of_quire": _sp(second_half_q),
            "outer_bifolia": _sp(outer_bf),
            "inner_bifolia": _sp(inner_bf),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp585 All Verso: {out['all_verso']}")
    for k, v in out["endpoint_removal_controls"].items():
        print(f"  {k:34s}: {v}")
    for k, v in out["paragraph_density_stratification"].items():
        print(f"  {k:34s}: {v}")
    for k, v in out["quire_codicology_controls"].items():
        print(f"  {k:34s}: {v}")
    return out


if __name__ == "__main__":
    run_exp585()
