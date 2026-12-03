#!/usr/bin/env python3
"""
Exp235 (v9.5.0): Unified 235-Experiment Synthesis, Nomenclator v1->v4 Pareto Frontier
& Open-Archive Preprint Integrity Audit.

Synthesizes the six empirical pillars established across Exp1–Exp234:
  Pillar 1: 12-Cipher Elimination Scorecard (10/12 Falsified, 2/12 Surviving: Exp217)
  Pillar 2: Final 2-Class Showdown (Class [11] Nomenclator 1.76x closer on peeled cores: Exp218)
  Pillar 3: Stem+Slot-Invariant Circumfix Government (+0.1597b, z=+63.5, 4.1x Latin: Exp226-227)
  Pillar 4: Exact Currier B -edy <-> Currier A {-ol,-or,-ody} Replacement Law (Exp229-230, 233)
  Pillar 5: Real-Latin Nomenclator v1->v4 Pareto Frontier (v1/v2 3/3 Paradox vs v3 ECC 48.8% & H2 1.945b vs v4 max|d| 2.60: Exp223-234)
  Pillar 6: Open Epistemic Integrity Audit across all 4 exported CSV ledgers (0 plaintext words claimed)
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "results" / "exp235_unified_235exp_preprint_audit.json"


def run_exp235() -> dict:
    def _load(name: str) -> dict:
        return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))

    r217 = _load("exp217_12cipher_elimination_scorecard.json")
    r218 = _load("exp218_final_2class_nomenclator_vs_notation_showdown.json")
    r219 = _load("exp219_nomenclator_word_graphlet_attack.json")
    r220 = _load("exp220_nomenclator_crib_targets_dossier.json")
    r222 = _load("exp222_herbal_line1_plant_name_extractor.json")
    r225 = _load("exp225_fused_nomenclator_graduation_audit.json")
    r226 = _load("exp226_prepositional_government_prefix_suffix.json")
    r227 = _load("exp227_circumfix_inventory_and_replication.json")
    r228 = _load("exp228_compact_circumfix_nomenclator_v2.json")
    r230 = _load("exp230_currier_b_edy_replacement_map.json")
    r231 = _load("exp231_rigid_phonotactic_nomenclator_v3.json")
    r232 = _load("exp232_circumfix_paradigm_export.json")
    r233 = _load("exp233_currier_ab_unified_normalization_test.json")
    r234 = _load("exp234_calibrated_nomenclator_v4_showdown.json")

    # Audit all 4 open CSV ledgers
    csv_files = [
        "data/ms408_stem_role_lexicon.csv",
        "data/ms408_stem_hypothesis_ledger.csv",
        "data/ms408_nomenclator_crib_targets_top100.csv",
        "data/ms408_circumfix_paradigm_table.csv",
    ]
    csv_audit = {}
    for rel in csv_files:
        p = ROOT / rel
        with p.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        csv_audit[rel] = {"exists": True, "n_rows": len(rows), "n_cols": len(rows[0]) if rows else 0}

    pareto_v1_v4 = [
        {
            "generation": "v1_Uncoupled_Fused_Latin (Exp223/225)",
            "paradox_of_3": 3,
            "ecc_5gram_pct": r225["headline_metrics"]["fused_latin_ecc_5gram_pct"],
            "char_H2": r225["headline_metrics"]["fused_latin_char_H2"],
            "max_abs_d": r225["headline_metrics"]["fused_latin_max_abs_d"],
        },
        {
            "generation": "v2_Compact_Circumfix_Latin (Exp228)",
            "paradox_of_3": r228["headline_metrics"]["v2_paradox_of_3"],
            "ecc_5gram_pct": r228["headline_metrics"]["v2_ecc_5gram_pct"],
            "char_H2": r228["headline_metrics"]["v2_char_H2"],
            "max_abs_d": r228["headline_metrics"]["v2_max_abs_cohens_d"],
        },
        {
            "generation": "v3_Rigid_Phonotactic_Latin (Exp231)",
            "paradox_of_3": r231["headline_metrics"]["v3_paradox_of_3"],
            "ecc_5gram_pct": r231["headline_metrics"]["v3_ecc_5gram_pct"],
            "char_H2": r231["headline_metrics"]["v3_char_H2"],
            "max_abs_d": r231["headline_metrics"]["v3_max_abs_cohens_d"],
        },
        {
            "generation": "v4_Calibrated_Compact_Latin (Exp234)",
            "paradox_of_3": r234["headline_metrics"]["v4_paradox_of_3"],
            "ecc_5gram_pct": r234["headline_metrics"]["v4_ecc_5gram_pct"],
            "char_H2": r234["headline_metrics"]["v4_char_H2"],
            "max_abs_d": r234["headline_metrics"]["v4_max_abs_cohens_d"],
        },
        {
            "generation": "MS408_Real_Target",
            "paradox_of_3": 3,
            "ecc_5gram_pct": r234["headline_metrics"]["ms408_ecc_5gram_pct"],
            "char_H2": r234["v4_vs_ms408_metrics"]["MS408_Real"]["char_H2"],
            "max_abs_d": 0.0,
        },
    ]

    res = {
        "experiment": "Exp235_Unified_235Exp_Preprint_Synthesis_Audit",
        "six_empirical_pillars": {
            "P1_12cipher_falsified_of_12": r217["headline_metrics"]["n_falsified"],
            "P2_2class_closest": r218["headline_metrics"]["closest_class"],
            "P2_nomenclator_vs_notation_4d": [
                r218["headline_metrics"]["class11_nomenclator_dist_4d"],
                r218["headline_metrics"]["class12_notation_dist_4d"],
            ],
            "P3_circumfix_cmi_bits_given_core_slot": r226["headline_metrics"]["ms408_coreslot_excess_cmi_bits"],
            "P3_circumfix_odd_even_pmi_r": r227["headline_metrics"]["blind_odd_even_pmi_r"],
            "P4_currier_b_edy_to_a_ol_or_gain_pp": [
                r230["headline_metrics"]["top1_A_gain_pp"],
                r230["headline_metrics"]["top2_A_gain_pp"],
            ],
            "P4_ab_jaccard_raw_norm_peel": [
                r233["headline_metrics"]["raw_ab_top80_jaccard"],
                r233["headline_metrics"]["norm_ab_top80_jaccard"],
                r233["headline_metrics"]["peel_ab_top80_jaccard"],
            ],
            "P5_herbal_line1_macer_vs_ms408_z": [
                r222["headline_metrics"]["macer_line12_enrichment_z"],
                r222["headline_metrics"]["ms408_peeled_line12_enrichment_z"],
            ],
            "P6_word_graphlet_celsus_z_and_top100_hub_r": [
                r219["headline_metrics"]["ms408_vs_celsus_graphlet_z"],
                r220["headline_metrics"]["blind_odd_even_top100_hub_r"],
            ],
        },
        "nomenclator_v1_to_v4_pareto_frontier": pareto_v1_v4,
        "open_csv_ledgers_audit": csv_audit,
        "plaintext_words_claimed": 0,
        "headline_metrics": {
            "n_open_csv_ledgers_verified": len(csv_audit),
            "total_csv_rows_exported": sum(v["n_rows"] for v in csv_audit.values()),
            "best_nomenclator_ecc_pct": max(x["ecc_5gram_pct"] for x in pareto_v1_v4[:4]),
            "best_nomenclator_max_abs_d": min(x["max_abs_d"] for x in pareto_v1_v4[:4]),
            "plaintext_words_claimed": 0,
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Exp235 saved -> {OUT_JSON.name}")
    print(json.dumps(res["headline_metrics"], indent=2))
    return res


if __name__ == "__main__":
    run_exp235()
