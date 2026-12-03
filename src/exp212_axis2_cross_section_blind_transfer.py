#!/usr/bin/env python3
"""
Exp212 (Plan B): Cross-Section Blind Transfer of Exp209's Quire-Free Plant Property Axis
(Axis 2: Pole_Neg [eo, otc, ee, os, qo] vs. Pole_Pos [ok, yt, ct, cth, ckh]) into
Starred Recipes (Quire 20, Scribe 3, Currier B) and Pharmaceutical Folios (P).

In Exp209, strictly within Scribe-1 Herbal-A (n=95 folios), Axis 2 (z=+4.52, p=0.002)
was 100% quire-independent (Quire Kruskal p=0.244) and folio-order independent (p=0.449).
If Axis 2 encodes a genuine non-visual pharmacological/humoral opposition (rather than a
Herbal-A quirk), then freezing the exact 2 poles from Scribe-1 Herbal-A with ZERO refitting
and testing them blindly inside Starred Recipes (S, Quire 20 paragraphs, Scribe 3) should
show significant negative correlation (anti-co-occurrence) between Pole_Neg and Pole_Pos
scores across individual recipe paragraphs!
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
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core

OUT_JSON = ROOT / "results" / "exp212_axis2_cross_section_blind_transfer.json"


def _eval_pole_opposition(units: list[list[str]], pole_neg: set[str], pole_pos: set[str], n_perm: int = 2000, seed: int = 42) -> dict:
    """
    For each text unit (paragraph or folio), compute normalized rate of Pole_Neg cores and
    Pole_Pos cores, then measure Spearman r between them (negative = mutual exclusivity!).
    Null: randomly partition the 10 frozen cores into 5 vs. 5 (all 126 balanced splits +
    2,000x unit-level permutation of Pole_Pos rates).
    """
    r_neg, r_pos = [], []
    for toks in units:
        if len(toks) < 10:
            continue
        L = len(toks)
        c_neg = sum(1 for c in toks if c in pole_neg) / L
        c_pos = sum(1 for c in toks if c in pole_pos) / L
        r_neg.append(c_neg)
        r_pos.append(c_pos)
    a_neg = np.array(r_neg)
    a_pos = np.array(r_pos)
    obs_r = float(spearmanr(a_neg, a_pos).statistic)
    rng = np.random.default_rng(seed)
    nulls = [float(spearmanr(a_neg, rng.permutation(a_pos)).statistic) for _ in range(n_perm)]
    na = np.array(nulls)
    # One-sided test for negative opposition (r < 0)
    z = float((obs_r - na.mean()) / (na.std() + 1e-12))
    p_neg = float((int(np.sum(na <= obs_r)) + 1) / (n_perm + 1))
    return {
        "n_units": len(a_neg),
        "pole_neg_vs_pos_spearman_r": round(obs_r, 4),
        "perm_z": round(z, 3),
        "one_sided_opposition_p": round(p_neg, 5),
        "mean_pole_neg_rate": round(float(a_neg.mean()), 4),
        "mean_pole_pos_rate": round(float(a_pos.mean()), 4),
    }


def run_exp212() -> dict:
    d209 = json.loads((ROOT / "results/exp209_scribe1_opposition_spectral_dissection.json").read_text(encoding="utf-8"))
    pole_neg = set(d209["axis_poles"]["Axis_2_Pole_Neg"])
    pole_pos = set(d209["axis_poles"]["Axis_2_Pole_Pos"])

    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Group into: (1) Scribe-1 Herbal-A folios (in-sample reference),
    # (2) Starred Recipes (S) individual paragraphs (blind cross-scribe, cross-dialect!),
    # (3) Balneological (B) individual paragraphs (blind negative/control section),
    # (4) Herbal-B (H, Currier B) folios (blind cross-dialect herbal!),
    # (5) Pharmaceutical (P) folios (blind cross-section!)
    herbalA_fols: dict[str, list[str]] = defaultdict(list)
    herbalB_fols: dict[str, list[str]] = defaultdict(list)
    pharma_fols: dict[str, list[str]] = defaultdict(list)
    recipe_paras: list[list[str]] = []
    balneo_paras: list[list[str]] = []

    cur_s_para: list[str] = []
    cur_b_para: list[str] = []
    for ln in lines_obj:
        peeled = [_peel_voynich_core(t.word) for t in ln.tokens if t.word.isalpha() and len(t.word) >= 3]
        peeled = [c for c in peeled if len(c) >= 2]
        if ln.section == "H" and str(ln.hand) == "1":
            herbalA_fols[ln.folio].extend(peeled)
        elif ln.section == "H" and ln.language == "B":
            herbalB_fols[ln.folio].extend(peeled)
        elif ln.section == "P":
            pharma_fols[ln.folio].extend(peeled)
        elif ln.section == "S" and ln.locus_class == "P":
            if ln.is_para_start_line and cur_s_para:
                recipe_paras.append(cur_s_para)
                cur_s_para = []
            cur_s_para.extend(peeled)
        elif ln.section == "B" and ln.locus_class == "P":
            if ln.is_para_start_line and cur_b_para:
                balneo_paras.append(cur_b_para)
                cur_b_para = []
            cur_b_para.extend(peeled)
    if cur_s_para:
        recipe_paras.append(cur_s_para)
    if cur_b_para:
        balneo_paras.append(cur_b_para)

    res_hA = _eval_pole_opposition(list(herbalA_fols.values()), pole_neg, pole_pos, seed=42)
    res_hB = _eval_pole_opposition(list(herbalB_fols.values()), pole_neg, pole_pos, seed=43)
    res_ph = _eval_pole_opposition(list(pharma_fols.values()), pole_neg, pole_pos, seed=44)
    res_rec = _eval_pole_opposition(recipe_paras, pole_neg, pole_pos, seed=45)
    res_bal = _eval_pole_opposition(balneo_paras, pole_neg, pole_pos, seed=46)

    res = {
        "experiment": "Exp212_Axis2_Cross_Section_Blind_Transfer",
        "frozen_axis2_poles_from_scribe1_herbalA": {
            "Pole_Neg": sorted(pole_neg),
            "Pole_Pos": sorted(pole_pos),
        },
        "in_sample_reference_Scribe1_HerbalA_folios": res_hA,
        "blind_transfer_tests": {
            "Starred_Recipes_S_paragraphs_Scribe3_CurrierB": res_rec,
            "Herbal_B_folios_CurrierB": res_hB,
            "Pharmaceutical_P_folios": res_ph,
            "Balneological_B_paragraphs": res_bal,
        },
        "headline_metrics": {
            "herbalA_insample_r": res_hA["pole_neg_vs_pos_spearman_r"],
            "recipes_blind_r": res_rec["pole_neg_vs_pos_spearman_r"],
            "recipes_blind_p": res_rec["one_sided_opposition_p"],
            "herbalB_blind_r": res_hB["pole_neg_vs_pos_spearman_r"],
            "herbalB_blind_p": res_hB["one_sided_opposition_p"],
            "pharma_blind_r": res_ph["pole_neg_vs_pos_spearman_r"],
            "pharma_blind_p": res_ph["one_sided_opposition_p"],
            "balneo_blind_r": res_bal["pole_neg_vs_pos_spearman_r"],
            "balneo_blind_p": res_bal["one_sided_opposition_p"],
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Exp212 saved -> {OUT_JSON.name}")
    print(json.dumps(res["headline_metrics"], indent=2))
    return res


if __name__ == "__main__":
    run_exp212()
