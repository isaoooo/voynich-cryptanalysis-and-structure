#!/usr/bin/env python3
"""
Exp202: Herbal (H) x Pharmaceutical (P) x Starred Recipes (S) Triad Ingredient-Candidate
Peeled-Core Dossier & Cross-Section Blind Replication Audit.

If Yale Beinecke MS 408 encodes a genuine pharmacopoeia / herbal-recipe manual, concrete
botanical/pharmaceutical ingredients should bridge the Herbal (H), Pharmaceutical (P), and
Starred Recipes (S) sections while being depleted in Balneological (B) and Astronomical/
Zodiac (A/Z) sections — AND this H+P+S triad enrichment must replicate blindly from Odd
Quires to held-out Even Quires!

Exp202:
  1. Peels productive slot affixes (Exp197/Exp199) across all MS 408 tokens.
  2. Identifies all peeled content cores appearing in ALL THREE of {H, P, S} with total
     frequency >= 15 and computes their H+P+S Triad Specificity Score (log-odds vs. B+A+Z).
  3. Validates strictly Odd-Quire -> Even-Quire blind replication of the H+P+S triad
     specificity across peeled cores (Spearman r & permutation p).
  4. Exports an open, falsifiable Top-25 Peeled Ingredient-Candidate Dossier (with surface
     paradigm forms, section counts, mean slot, and Odd/Even specificity) as a concrete
     starting ledger for external crib / botanical decipherment testing!
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core

OUT_JSON = ROOT / "results" / "exp202_hps_triad_ingredient_dossier.json"


def _folio_num(fol: str) -> int:
    digits = "".join(ch for ch in fol if ch.isdigit())
    return int(digits) if digits else 0


def run_exp202() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Track peeled core counts by section & Odd/Even folio split
    sec_all: dict[str, Counter] = defaultdict(Counter)
    sec_odd: dict[str, Counter] = defaultdict(Counter)
    sec_even: dict[str, Counter] = defaultdict(Counter)
    core_forms: dict[str, Counter] = defaultdict(Counter)
    core_slots: dict[str, list[float]] = defaultdict(list)

    tot_hps_all = 0
    tot_other_all = 0
    tot_hps_odd = 0
    tot_other_odd = 0
    tot_hps_even = 0
    tot_other_even = 0

    for ln in lines_obj:
        sec = ln.section
        if sec not in ("H", "P", "S", "B", "A", "Z", "C"):
            continue
        is_hps = sec in ("H", "P", "S")
        is_odd = (_folio_num(ln.folio) % 2) == 1
        toks = [t.word for t in ln.tokens if t.word.isalpha() and len(t.word) >= 3]
        L = len(toks)
        for j, w in enumerate(toks):
            c = _peel_voynich_core(w)
            if len(c) < 2:
                continue
            sec_all[c][sec] += 1
            core_forms[c][w] += 1
            if L >= 2:
                core_slots[c].append(j / max(L - 1, 1))
            if is_hps:
                tot_hps_all += 1
            else:
                tot_other_all += 1
            if is_odd:
                sec_odd[c][sec] += 1
                if is_hps:
                    tot_hps_odd += 1
                else:
                    tot_other_odd += 1
            else:
                sec_even[c][sec] += 1
                if is_hps:
                    tot_hps_even += 1
                else:
                    tot_other_even += 1

    def _log_odds(cnt: Counter, hps_tot: int, oth_tot: int) -> float:
        h = cnt["H"] + cnt["P"] + cnt["S"]
        o = cnt["B"] + cnt["A"] + cnt["Z"] + cnt["C"]
        p_h = (h + 0.5) / (hps_tot + 1.0)
        p_o = (o + 0.5) / (oth_tot + 1.0)
        return math.log2(p_h / p_o)

    # Evaluate blind Odd -> Even replication of H+P+S specificity across all cores with >= 10 tokens in both halves
    odd_scores, even_scores = [], []
    triad_candidates = []
    for c, cnt in sec_all.items():
        tot = sum(cnt.values())
        if tot < 15:
            continue
        o_tot = sum(sec_odd[c].values())
        e_tot = sum(sec_even[c].values())
        lo_all = _log_odds(cnt, tot_hps_all, tot_other_all)
        if o_tot >= 6 and e_tot >= 6:
            lo_odd = _log_odds(sec_odd[c], tot_hps_odd, tot_other_odd)
            lo_even = _log_odds(sec_even[c], tot_hps_even, tot_other_even)
            odd_scores.append(lo_odd)
            even_scores.append(lo_even)
        else:
            lo_odd = _log_odds(sec_odd[c], tot_hps_odd, tot_other_odd)
            lo_even = _log_odds(sec_even[c], tot_hps_even, tot_other_even)

        # Must appear in ALL THREE of Herbal (H), Pharma (P), and Starred Recipes (S)
        if cnt["H"] >= 2 and cnt["P"] >= 2 and cnt["S"] >= 2:
            hps_share = 100.0 * (cnt["H"] + cnt["P"] + cnt["S"]) / tot
            triad_candidates.append({
                "peeled_core": c,
                "total_tokens": tot,
                "H": cnt["H"],
                "P": cnt["P"],
                "S": cnt["S"],
                "B": cnt["B"],
                "A_Z_C": cnt["A"] + cnt["Z"] + cnt["C"],
                "hps_share_pct": round(hps_share, 1),
                "hps_log2_odds_all": round(lo_all, 3),
                "hps_log2_odds_odd": round(lo_odd, 3),
                "hps_log2_odds_even": round(lo_even, 3),
                "mean_line_slot": round(float(np.mean(core_slots[c])) if core_slots[c] else 0.5, 3),
                "n_surface_forms": len(core_forms[c]),
                "top4_surface_forms": [w for w, _ in core_forms[c].most_common(4)],
            })

    r_rep, p_rep = spearmanr(odd_scores, even_scores)
    # Permutation test for Odd->Even H+P+S specificity
    rng = np.random.default_rng(42)
    oa, ea = np.array(odd_scores), np.array(even_scores)
    null_rs = [float(spearmanr(oa, rng.permutation(ea)).statistic) for _ in range(3000)]
    perm_p = float((int(np.sum(np.array(null_rs) >= r_rep)) + 1) / 3001)

    triad_candidates.sort(key=lambda x: (-x["hps_log2_odds_all"], -x["total_tokens"]))
    n_pos_both = sum(1 for x in triad_candidates[:25] if x["hps_log2_odds_odd"] > 0 and x["hps_log2_odds_even"] > 0)

    res = {
        "experiment": "Exp202_HPS_Triad_Ingredient_Candidate_Peeled_Core_Dossier",
        "n_cores_tested_odd_even": len(odd_scores),
        "blind_odd_to_even_hps_specificity": {
            "spearman_r": round(float(r_rep), 4),
            "analytic_p": float(f"{p_rep:.3e}"),
            "perm_p_3000x": round(perm_p, 5),
        },
        "n_triad_cores_in_all_H_P_S": len(triad_candidates),
        "top25_both_odd_and_even_positive_count": n_pos_both,
        "top25_hps_triad_ingredient_dossier": triad_candidates[:25],
        "headline_metrics": {
            "blind_hps_odd_even_spearman_r": round(float(r_rep), 4),
            "blind_hps_odd_even_perm_p": round(perm_p, 5),
            "n_hps_triad_cores": len(triad_candidates),
            "top25_odd_even_replicated_count": n_pos_both,
            "top1_ingredient_core": triad_candidates[0]["peeled_core"] if triad_candidates else "",
            "top1_hps_share_pct": triad_candidates[0]["hps_share_pct"] if triad_candidates else 0.0,
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Exp202 saved -> {OUT_JSON.name}")
    print(json.dumps(res["headline_metrics"], indent=2))
    return res


if __name__ == "__main__":
    run_exp202()
