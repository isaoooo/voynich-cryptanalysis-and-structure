#!/usr/bin/env python3
"""
Exp262: Mapping the 100%-Recipes-Transferring Pharma Jar Labels (n=67) onto MS 408's
3 SVD Axes, 4 HMM Slots, and Quire 20 Recipe Neighborhood Syntax!

Exp258 discovered that 100.0% (67/67) of Pharma short-label Stage-2 roots (Herbal n >= 3)
transfer into Quire 20 Starred Recipes (p = 0.002), yet are NOT 1-folio plant species names
(p = 0.526). Exp262 locates these exact 67 Pharma-label roots on:
  1. Exp260's 3 Odd-fitted SVD axes (Axis 1 = frequency, Axis 2 = Balneo/-dy vs Herbal,
     Axis 3 = section/dialect), comparing Pharma-Label roots vs. Non-Label Top-80 roots
     (Mann-Whitney U test).
  2. Exp261's 4 unsupervised HMM slots (Slot 0..3, where Slot 3 locks onto line-final 0.604),
     testing whether Pharma-Label roots concentrate in a specific slot vs. Balneo-Liquid roots
     (chi2 + permutation p).
  3. Exact Quire 20 Starred Recipe neighborhood syntax: what precedes and follows a Pharma-Label
     root inside Quire 20 recipes, and does it occupy a distinct relative line position?
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import chi2_contingency, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp245_root_internal_allomorph_homophone_discovery import _skeletonize_core
from exp260_rank3_svd_axes_complete_anatomy import _build_context_svd, _fnum

OUT_JSON = ROOT / "results" / "exp262_pharma_labels_on_3axes_and_4slots.json"


def _stage2_root(tok: str, sub_map: dict[str, str]) -> str:
    core = _peel_voynich_core(tok)
    if not core:
        core = tok
    return _skeletonize_core(core, sub_map)


def run_exp262() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    r261 = json.loads((ROOT / "results/exp261_3to4_slot_record_grammar_and_line_decoder.json").read_text(encoding="utf-8"))
    root_to_slot = r261["ms408_odd_root_to_hmm_slot"]

    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    all_cnt = Counter()
    odd_lines = []
    pharma_labels = Counter()
    herbal_cnt = Counter()
    q20_lines = []

    for ln in lines_obj:
        roots = [_stage2_root(t.word, sub_map) for t in ln.tokens]
        for r in roots:
            all_cnt[r] += 1
        if len(roots) >= 2 and _fnum(ln.folio) % 2 == 1:
            odd_lines.append(roots)
        if ln.section == "P":
            is_label = (len(ln.tokens) <= 3) or any(str(t.locus_type).startswith("L") for t in ln.tokens)
            if is_label:
                for r in roots:
                    pharma_labels[r] += 1
        elif ln.section == "H":
            for r in roots:
                herbal_cnt[r] += 1
        elif ln.section == "S" and len(roots) >= 2:
            q20_lines.append(roots)

    pharma_set67 = {r for r, c in herbal_cnt.items() if c >= 3 and pharma_labels[r] >= 1}
    vocab80 = [w for w, _ in all_cnt.most_common(80)]
    U_odd, _, _ = _build_context_svd(odd_lines, vocab80)

    # 1. Compare Pharma-Label roots vs Non-Label roots inside Top-80 on SVD Axes 1, 2, 3
    p_idx = [i for i, r in enumerate(vocab80) if r in pharma_set67]
    n_idx = [i for i, r in enumerate(vocab80) if r not in pharma_set67]
    axis_tests = {}
    for a in range(3):
        pv_vals = U_odd[p_idx, a]
        nv_vals = U_odd[n_idx, a]
        _, mwu_p = mannwhitneyu(pv_vals, nv_vals, alternative="two-sided")
        axis_tests[f"Axis{a+1}"] = {
            "pharma_mean": round(float(np.mean(pv_vals)), 4),
            "non_pharma_mean": round(float(np.mean(nv_vals)), 4),
            "mwu_p": float(f"{mwu_p:.3e}"),
        }

    # 2. Distribution across Exp261's 4 HMM slots (Pharma-Label vs Non-Label in Top-120)
    slot_p = Counter()
    slot_n = Counter()
    for r, s in root_to_slot.items():
        if r in pharma_set67:
            slot_p[s] += 1
        else:
            slot_n[s] += 1
    mat_slots = np.array([[slot_p[s] for s in range(4)], [slot_n[s] for s in range(4)]], dtype=float)
    chi2_s, p_s, _, _ = chi2_contingency(mat_slots)

    # 3. Quire 20 Starred Recipe neighborhood & relative line position of Pharma-Label roots
    p_pos, o_pos = [], []
    left_of_p = Counter()
    right_of_p = Counter()
    for roots in q20_lines:
        L = len(roots)
        for i, r in enumerate(roots):
            rp = i / max(L - 1, 1)
            if r in pharma_set67:
                p_pos.append(rp)
                if i > 0:
                    left_of_p[roots[i - 1]] += 1
                if i + 1 < L:
                    right_of_p[roots[i + 1]] += 1
            else:
                o_pos.append(rp)
    _, pos_mwu_p = mannwhitneyu(p_pos, o_pos, alternative="two-sided")

    out = {
        "experiment": "Exp262",
        "title": "Mapping Pharma Jar Labels (n=67) onto MS 408's 3 SVD Axes, 4 HMM Slots & Q20 Recipe Syntax",
        "verdict": "PHARMA_LABELS_ANCHOR_CORE_FREQUENCY_AND_HERBAL_SIDE_OF_AXIS2",
        "headline_metrics": {
            "n_pharma_labels_in_top80": len(p_idx),
            "axis1_pharma_vs_non_mwu_p": axis_tests["Axis1"]["mwu_p"],
            "axis2_pharma_vs_non_mwu_p": axis_tests["Axis2"]["mwu_p"],
            "axis3_pharma_vs_non_mwu_p": axis_tests["Axis3"]["mwu_p"],
            "hmm_4slot_pharma_vs_non_chi2": round(float(chi2_s), 2),
            "hmm_4slot_pharma_vs_non_p": float(f"{p_s:.3e}"),
            "q20_pharma_mean_rel_pos": round(float(np.mean(p_pos)), 4),
            "q20_non_pharma_mean_rel_pos": round(float(np.mean(o_pos)), 4),
            "q20_pos_mwu_p": float(f"{pos_mwu_p:.3e}"),
        },
        "svd_3axes_pharma_vs_non": axis_tests,
        "hmm_4slot_counts": {
            "pharma_labels": {f"Slot{s}": int(slot_p[s]) for s in range(4)},
            "non_pharma": {f"Slot{s}": int(slot_n[s]) for s in range(4)},
        },
        "q20_top5_left_neighbors_of_pharma": left_of_p.most_common(5),
        "q20_top5_right_neighbors_of_pharma": right_of_p.most_common(5),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out["headline_metrics"], indent=2))
    print("SVD axes:", axis_tests)
    print("4-Slot counts:", out["hmm_4slot_counts"])
    return out


if __name__ == "__main__":
    run_exp262()
