#!/usr/bin/env python3
"""
Exp622 (External Decipherment Confrontation / 勝負手):
Authentic 2-Register Latin & Romance Line-Mixture Showdown in 3D `(Antisymmetry %, r_S, r_A)`
Space — Testing Exp617's Mechanistic Prediction Against MS 408 Currier-B!

Prior-check context (src/check_prior_experiments.py):
  - Directly tests Exp617's breakthrough mechanism after BOTH homophonic splitting (Exp616)
    and local word-swapping (Exp619) failed to match MS 408 Currier-B's exact 3D coordinate
    `(A=38.21%, r_S=+0.693, r_A=+0.589)` because both degraded `r_A`.
  - Constructs authentic 50/50 2-register line mixtures (interleaving intact lines from two
    distinct historical texts/registers, matched to <=2,200 lines total):
      * `Mix_Apicius_plus_Celsus` (terse Latin recipes + continuous Latin medical prose)
      * `Mix_Macer_plus_Apicius` (Latin herbal verse + terse Latin recipes)
      * `Mix_Pliny_plus_Apicius` (Latin natural history + terse Latin recipes)
      * `Mix_Celsus_plus_Macer` (Latin medical prose + Latin herbal verse)
      * `Mix_Celsus_plus_OldItalian` (cross-register bilingual Latin + Old Italian)
      * `Mix_Celsus_HighVerb_vs_HighNoun_Lines` (strictly within-Celsus 2-register line split)
  - Evaluates BOTH raw 3D convergence `(A%, r_S, r_A)` onto MS 408 AND within-line shuffle
    subtraction (`M_pure`) recovery!
"""
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp604_external_top15_function_word_transition_network_qap_showdown import _chunk_words
from exp616_external_apicius_celsus_homophonic_split_3d_convergence_showdown import _dist3d, _metrics
from exp620_620exp_milestone_within_line_shuffle_subtraction_pure_wordorder_pmi import _pure_wordorder_matrix
from exp610_external_pure_antisymmetric_directed_flow_qap_showdown import _decompose

OUT_JSON = ROOT / "results" / "exp622_external_2register_latin_line_mixture_3d_convergence_showdown.json"


def _interleave(l1: list[list[str]], l2: list[list[str]], max_total: int = 2200) -> list[list[str]]:
    # Pair-block interleaving (2 lines of l1, then 2 lines of l2) so BOTH odd [0::2] and even [1::2]
    # halves receive an exact 50/50 mixture of both registers!
    half = min(len(l1), len(l2), max_total // 2)
    half = (half // 2) * 2
    out = []
    for i in range(0, half, 2):
        out.append(l1[i])
        out.append(l1[i + 1])
        out.append(l2[i])
        out.append(l2[i + 1])
    return out


def run_exp622() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_b = [[t.word for t in ln.tokens] for ln in lines_obj if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and str(ln.language) == "B"][:2200]
    ms_ref = _metrics(ms_b)

    lat_data = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text())["corpora"]
    ap_l = _chunk_words([w.lower() for w in lat_data["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha()], 9)
    mc_l = _chunk_words([w.lower() for w in lat_data["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha()], 9)
    pl_l = _chunk_words([w.lower() for w in lat_data["Pliny_NaturalisHistoria_XXV_XXVI"]["words"] if w.isalpha()], 9)
    ce_w = [w.lower() for w in re.findall(r"[A-Za-z]+", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text())]
    ce_l = _chunk_words(ce_w, 9)
    it_w = [w.lower() for w in re.findall(r"[A-Za-z]+", (ROOT / "data/corpora_compact/italian_old_words.txt").read_text())]
    it_l = _chunk_words(it_w, 9)

    # Also build a strictly within-Celsus 2-register extreme-line mixture (top 1100 vs bottom 1100 on et/in/ad vs est/si/aut)
    def _ce_reg(ws: list[str]) -> int:
        return sum(1 for w in ws if w in ("et", "in", "ad", "cum", "ex")) - sum(1 for w in ws if w in ("est", "si", "aut", "non", "sed"))

    ce_scored = sorted(ce_l[:4000], key=_ce_reg)
    ce_2reg = _interleave(ce_scored[:1100], ce_scored[-1100:], 2200)

    mixtures = [
        ("Single_Latin_Apicius_Baseline", ap_l),
        ("Single_Latin_Celsus_Baseline", ce_l[:2200]),
        ("Mix_Apicius_plus_Celsus", _interleave(ap_l, ce_l, 2200)),
        ("Mix_Macer_plus_Apicius", _interleave(mc_l, ap_l, 2200)),
        ("Mix_Pliny_plus_Apicius", _interleave(pl_l, ap_l, 2200)),
        ("Mix_Celsus_plus_Macer", _interleave(ce_l, mc_l, 2200)),
        ("Mix_Celsus_plus_OldItalian", _interleave(ce_l, it_l, 2200)),
        ("Mix_WithinCelsus_2Register_Lines", ce_2reg),
    ]

    rows = []
    for label, lns in mixtures:
        a, rs, ra = _metrics(lns)
        d3 = _dist3d(a, rs, ra, ms_ref)
        v15 = [w for w, _ in Counter(w for ws in lns for w in ws).most_common(15)]
        _, M_pure = _pure_wordorder_matrix(lns, v15, n_shuf=25, seed=42)
        _, _, fa_pure = _decompose(M_pure)
        rows.append({
            "label": label,
            "n_lines": len(lns),
            "raw_antisym_pct": round(a, 2),
            "pure_wordorder_antisym_pct": round(100.0 * fa_pure, 2),
            "delta_pure_minus_raw_pp": round(100.0 * fa_pure - a, 2),
            "odd_even_S_r": round(rs, 4),
            "odd_even_A_r": round(ra, 4),
            "dist_3d_to_ms408": round(d3, 3),
        })

    ranked = sorted(rows, key=lambda x: x["dist_3d_to_ms408"])
    out = {
        "experiment": "Exp622 (External Decipherment Confrontation): Authentic 2-Register Latin & Romance Line-Mixture 3D Convergence Showdown",
        "ms408_currier_b_target": {
            "antisym_var_pct": round(ms_ref[0], 2),
            "odd_even_S_r": round(ms_ref[1], 4),
            "odd_even_A_r": round(ms_ref[2], 4),
        },
        "all_mixtures": rows,
        "ranked_closest_to_ms408_3d": ranked,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp622()
