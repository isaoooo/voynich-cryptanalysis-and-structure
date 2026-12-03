#!/usr/bin/env python3
"""
Exp301: The Exact Bit-Level Boundary Between Decodable 5-Slot Taxonomic Code and Opaque
Folio-Specific Root IDs — MS 408 vs. Real Medieval Latin!

Measures the exact information-theoretic decomposition of Domain Identity (D) and Folio Identity (F)
carried by a word W into:
  1. I(5-Slot Code C; D) : Domain information already explained by the 5 compositional character slots.
  2. I(Word W; D | C)    : Residual Domain information locked inside opaque word/root IDs.
  3. I(5-Slot Code C; F) vs. I(Word W; F | C) : Folio-level topic information split between
     compositional 5-slot code vs. opaque folio-specific root IDs!
  4. Direct comparison against real Medieval Latin (Macer + Pliny + Apicius 3-genre chunks)
     using matched 5-slot character decomposition!
"""
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp301_5slot_code_vs_residual_root_id_information_budget.json"


def _H(cnt: Counter) -> float:
    tot = sum(cnt.values())
    if tot <= 0:
        return 0.0
    return float(-sum((c / tot) * math.log2(c / tot) for c in cnt.values() if c > 0))


def _mi_decomposition(records: list[tuple[str, str, str, str]]) -> dict:
    """records: (word, code5_str, domain, folio)"""
    cW = Counter(w for w, _, _, _ in records)
    cC = Counter(c for _, c, _, _ in records)
    cD = Counter(d for _, _, d, _ in records)
    cF = Counter(f for _, _, _, f in records)
    cWC = Counter((w, c) for w, c, _, _ in records)  # Note: C is deterministic function of W -> H(W,C)=H(W)
    cCD = Counter((c, d) for _, c, d, _ in records)
    cWD = Counter((w, d) for w, _, d, _ in records)
    cCF = Counter((c, f) for _, c, _, f in records)
    cWF = Counter((w, f) for w, _, _, f in records)

    HW, HC, HD, HF = _H(cW), _H(cC), _H(cD), _H(cF)
    I_C_D = HC + HD - _H(cCD)
    I_W_D = HW + HD - _H(cWD)
    I_W_D_given_C = max(I_W_D - I_C_D, 0.0)

    I_C_F = HC + HF - _H(cCF)
    I_W_F = HW + HF - _H(cWF)
    I_W_F_given_C = max(I_W_F - I_C_F, 0.0)

    return {
        "n_tokens": len(records),
        "H_word": round(HW, 4),
        "H_5slot_code": round(HC, 4),
        "code_fraction_of_word_entropy_pct": round(100.0 * HC / max(HW, 1e-9), 2),
        "H_domain": round(HD, 4),
        "I_code_domain_bits": round(I_C_D, 4),
        "I_word_domain_total_bits": round(I_W_D, 4),
        "I_residual_root_domain_bits": round(I_W_D_given_C, 4),
        "code_share_of_domain_mi_pct": round(100.0 * I_C_D / max(I_W_D, 1e-9), 2),
        "H_folio": round(HF, 4),
        "I_code_folio_bits": round(I_C_F, 4),
        "I_word_folio_total_bits": round(I_W_F, 4),
        "I_residual_root_folio_bits": round(I_W_F_given_C, 4),
        "code_share_of_folio_mi_pct": round(100.0 * I_C_F / max(I_W_F, 1e-9), 2),
    }


def run_exp301() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    ms_recs = []
    for ln in lines_obj:
        if ln.section not in ("H", "P", "B", "S"):
            continue
        for t in ln.tokens:
            w = t.word
            c5 = "|".join(_extract_5slots(w, sub_map))
            ms_recs.append((w, c5, ln.section, ln.folio))

    # Matched Latin control (Macer + Pliny + Apicius, 72 chunks of 150 words)
    med_lat = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    vset = set("aeiou")
    lat_recs = []
    for lbl, key in [("H", "Macer_Floridus_DeViribusHerbarum_11c"), ("P", "Pliny_NaturalisHistoria_XXV_XXVI"), ("S", "Apicius_DeReCoquinaria_LibriI_III")]:
        ws = [w.lower() for w in med_lat[key]["words"]]
        step = max((len(ws) - 150) // 23, 1)
        for ci in range(24):
            folio = f"{lbl}_{ci:02d}"
            for w in ws[ci * step:ci * step + 150]:
                p = w[:2] if len(w) >= 2 else w
                s = w[-2:] if len(w) >= 2 else w
                stem = w[1:-2] if len(w) >= 4 else w
                g = next((ch for ch in stem if ch not in vset), "NONE")
                v = next((ch for ch in ("e", "o", "a") if ch in stem), "NONE")
                rf = stem[-1] if stem else "NONE"
                c5 = f"{p}|{g}|{v}|{rf}|{s}"
                lat_recs.append((w, c5, lbl, folio))

    ms_dec = _mi_decomposition(ms_recs)
    lat_dec = _mi_decomposition(lat_recs)

    res = {
        "experiment": "Exp301_5Slot_Code_vs_Residual_Root_ID_Information_Budget",
        "ms408_budget": ms_dec,
        "latin_3genre_budget": lat_dec,
        "headline_metrics": {
            "ms408_code_share_of_word_entropy_pct": ms_dec["code_fraction_of_word_entropy_pct"],
            "ms408_code_share_of_domain_mi_pct": ms_dec["code_share_of_domain_mi_pct"],
            "ms408_code_share_of_folio_mi_pct": ms_dec["code_share_of_folio_mi_pct"],
            "ms408_residual_root_folio_bits": ms_dec["I_residual_root_folio_bits"],
            "latin_code_share_of_domain_mi_pct": lat_dec["code_share_of_domain_mi_pct"],
            "latin_code_share_of_folio_mi_pct": lat_dec["code_share_of_folio_mi_pct"],
            "claimed_historical_plaintext_words": 0,
        },
        "verdict": (
            f"Exact Bit-Level Decipherment Budget: MS 408's 5-slot compositional character code "
            f"captures {ms_dec['code_fraction_of_word_entropy_pct']:.1f}% of word entropy, "
            f"{ms_dec['code_share_of_domain_mi_pct']:.1f}% of ALL word->domain mutual information "
            f"({ms_dec['I_code_domain_bits']:.3f}/{ms_dec['I_word_domain_total_bits']:.3f} bits), and "
            f"{ms_dec['code_share_of_folio_mi_pct']:.1f}% of ALL word->folio topic information "
            f"({ms_dec['I_code_folio_bits']:.3f}/{ms_dec['I_word_folio_total_bits']:.3f} bits), leaving "
            f"exactly {ms_dec['I_residual_root_folio_bits']:.3f} bits/token locked inside opaque "
            f"folio-specific root IDs (vs. Latin's {lat_dec['code_share_of_folio_mi_pct']:.1f}%)."
        ),
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON.name}")
    print(f"  MS 408: Code/Word H={ms_dec['code_fraction_of_word_entropy_pct']}% | Domain MI={ms_dec['code_share_of_domain_mi_pct']}% ({ms_dec['I_code_domain_bits']}/{ms_dec['I_word_domain_total_bits']}b) | Folio MI={ms_dec['code_share_of_folio_mi_pct']}% (Residual Root={ms_dec['I_residual_root_folio_bits']}b)")
    print(f"  Latin : Code/Word H={lat_dec['code_fraction_of_word_entropy_pct']}% | Domain MI={lat_dec['code_share_of_domain_mi_pct']}% ({lat_dec['I_code_domain_bits']}/{lat_dec['I_word_domain_total_bits']}b) | Folio MI={lat_dec['code_share_of_folio_mi_pct']}% (Residual Root={lat_dec['I_residual_root_folio_bits']}b)")
    return res


if __name__ == "__main__":
    run_exp301()
