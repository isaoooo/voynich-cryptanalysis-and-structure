#!/usr/bin/env python3
"""
Exp483: Cross-Genre Abjad-Latin QAP Replication (Macer Herbal, Apicius Recipes,
Pliny Naturalis Historia, Vitruvius NegCtrl, and Abjad Old Italian) Under Both
Raw Standardized PMI AND Double-Centered Zero-Diagonal PMI!

Tests whether Exp480's Abjad-Latin Celsus holdout signal generalizes to:
  1. Abjad_Macer_Floridus_Herbal (11c herbal)
  2. Abjad_Apicius_Recipes (culinary/medical recipes)
  3. Abjad_Pliny_Herbal (Naturalis Historia XXV-XXVI)
  4. Abjad_Vitruvius_Architecture (non-medical NegCtrl)
  5. Abjad_Old_Italian (non-Latin romance NegCtrl)
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp480_480exp_milestone_abjad_latin_vs_ms408_core_stems_qap_attack import (
    _abjad, _pmi_matrix, _eval_holdout_qap,
)
from exp482_abjad_latin_qap_double_centered_zero_diagonal_torture_test import _transform

OUT_JSON = ROOT / "results" / "exp483_abjad_latin_macer_apicius_replication_and_30pair_inspection.json"


def run_exp483() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_odd, ms_even = [], []
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3:
            continue
        ps = [_peel(t.word, ROT_PREFS, CLOSE_SUFS) for t in ln.tokens]
        if _fnum(ln.folio) % 2 == 1:
            ms_odd.extend(ps)
        else:
            ms_even.extend(ps)
    ms_top30 = [w for w, _ in Counter(ms_odd + ms_even).most_common(30)]
    M_ms_odd = _pmi_matrix(ms_odd, ms_top30)
    M_ms_even = _pmi_matrix(ms_even, ms_top30)

    lat_db = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    it_raw = [w.lower() for w in re.findall(r"[A-Za-z]{2,}", (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8", errors="ignore"))][:24000]

    targets = {
        "Abjad_Macer_Herbal": [w.lower() for w in lat_db["Macer_Floridus_DeViribusHerbarum_11c"]["words"]],
        "Abjad_Apicius_Recipes": [w.lower() for w in lat_db["Apicius_DeReCoquinaria_LibriI_III"]["words"]],
        "Abjad_Pliny_Herbal": [w.lower() for w in lat_db["Pliny_NaturalisHistoria_XXV_XXVI"]["words"]],
        "Abjad_Vitruvius_NegCtrl": [w.lower() for w in lat_db["Vitruvius_DeArchitectura_LiberII_NegCtrl"]["words"]],
        "Abjad_Old_Italian_NegCtrl": it_raw,
    }

    out_corpora = {}
    for idx, (name, raw_ws) in enumerate(targets.items()):
        abj = [_abjad(w) for w in raw_ws]
        mid = len(abj) // 2
        top30 = [w for w, _ in Counter(abj).most_common(30)]
        M1 = _pmi_matrix(abj[:mid], top30)
        M2 = _pmi_matrix(abj[mid:], top30)
        raw_res = _eval_holdout_qap(M_ms_odd, M_ms_even, M1, M2, seed=4830 + idx)
        dc_res = _eval_holdout_qap(
            _transform(M_ms_odd, "Double_Centered_Zero_Diag"),
            _transform(M_ms_even, "Double_Centered_Zero_Diag"),
            _transform(M1, "Double_Centered_Zero_Diag"),
            _transform(M2, "Double_Centered_Zero_Diag"),
            seed=4850 + idx,
        )
        out_corpora[name] = {
            "n_words": len(abj),
            "raw_standardized_pmi": raw_res,
            "double_centered_zero_diag": dc_res,
        }

    result = {
        "experiment": "Exp483",
        "corpora": out_corpora,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp483 (Cross-Genre Abjad-Latin QAP Replication) saved to {OUT_JSON}")
    for name, d in out_corpora.items():
        rw = d["raw_standardized_pmi"]
        dc = d["double_centered_zero_diag"]
        print(f"  {name:26s} (n={d['n_words']:5d}) | Raw: z={rw['holdout_z']:+5.2f} (p={rw['holdout_perm_p']:.4f}) | DC-ZeroDiag: z={dc['holdout_z']:+5.2f} (p={dc['holdout_perm_p']:.4f})")
    return result


if __name__ == "__main__":
    run_exp483()
