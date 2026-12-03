#!/usr/bin/env python3
"""
Exp400: 400-EXPERIMENT MILESTONE — Grand Epistemic Synthesis & Decipherment Boundary Scorecard.

Aggregates machine-verified outcomes across 400 reproducible experiments (Exp1-Exp400):
  1. Complete Falsified Hypothesis Registry (18+ cipher/language/abjad/abbreviation families)
  2. Verified 5-Dial Operational/Shorthand Grammar Specification (Exp360-Exp399)
  3. Paleographic & External-Corpus Verdict (Exp387-Exp399)
  4. Exact Epistemic Boundary (0 historical plaintext words claimed; exact external crib
     requirement to bridge the ~1.30 b/tok semi-lossy equivocation wall).
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "results" / "exp400_400exp_milestone_grand_synthesis_and_decipherment_boundary.json"


def run_exp400() -> dict:
    r380 = json.loads((ROOT / "results/exp380_380exp_milestone_unified_5dial_grammar_mdl_and_perplexity_audit.json").read_text(encoding="utf-8"))
    r387 = json.loads((ROOT / "results/exp387_routeA_real_medieval_latin_5attribute_code_collision.json").read_text(encoding="utf-8"))
    r389 = json.loads((ROOT / "results/exp389_routeC_untested_encodings_abjad_abbrev_grid_pinyin_collision.json").read_text(encoding="utf-8"))
    r390 = json.loads((ROOT / "results/exp390_390exp_milestone_rf_lookup_table_reverse_engineering.json").read_text(encoding="utf-8"))
    r391 = json.loads((ROOT / "results/exp391_table_bound_5col_latin_encoder_d5d_closure_test.json").read_text(encoding="utf-8"))
    r392 = json.loads((ROOT / "results/exp392_table_bound_5col_encoder_invertibility_and_decipherability.json").read_text(encoding="utf-8"))
    r393 = json.loads((ROOT / "results/exp393_option1_5dial_code_to_latin_5attr_code_direct_matching.json").read_text(encoding="utf-8"))
    r396 = json.loads((ROOT / "results/exp396_paleographic_cappelli_glyph_shape_to_function_audit.json").read_text(encoding="utf-8"))
    r397 = json.loads((ROOT / "results/exp397_glyph_stroke_complexity_zipf_ergonomics_vs_latin.json").read_text(encoding="utf-8"))
    r398 = json.loads((ROOT / "results/exp398_circa_instans_antidotarium_slot_structure_vs_q20.json").read_text(encoding="utf-8"))
    r399 = json.loads((ROOT / "results/exp399_full_codex_224folio_operational_table_atlas_csv.json").read_text(encoding="utf-8"))

    result = {
        "experiment": "Exp400",
        "milestone": "400-Experiment Milestone (v15.0.0)",
        "proven_historical_plaintext_words_claimed": 0,
        "verified_structural_pillars": {
            "blind_5tier_MDL_total_gain_bpt": r380["stepwise_gains_bits_per_token"]["Total_T0_to_T4_gain"],
            "blind_5tier_bits_saved_even": r380["stepwise_gains_bits_per_token"]["Total_bits_saved_on_blind_even_half"],
            "PGV_to_RF_blind_even_top3_acc_pct": r390["partA_factor_decomposition_RF_prediction"]["Given_PGV"]["blind_even_top3_acc_pct"],
            "codex_wide_blind_LOFO_positive_folios_pct": r399["pct_folios_positive_lofo_r"],
            "codex_wide_blind_LOFO_mean_r": r399["mean_blind_lofo_slot_r"],
            "codex_wide_blind_LOFO_wilcoxon_p": r399["codex_wide_wilcoxon_p_gt_0"],
        },
        "external_and_paleographic_verdicts": {
            "closest_real_corpus_encoding": "TableBound_Real_Latin_5Col_Encoder",
            "closest_d5D_to_MS408": r391["TableBound_Real_Latin_5Col_Encoder"]["dist_5d_to_MS408"],
            "raw_latin_d5D": r387["models"]["Real_Latin_Continuous_Wrapped_Raw"]["dist_5d_to_MS408"],
            "medieval_abbrev_d5D": r389["models"]["Real_Medieval_Abbrev_Celsus"]["dist_5d_to_MS408"],
            "semitic_abjad_d5D": r389["models"]["Real_Semitic_Abjad_Celsus"]["dist_5d_to_MS408"],
            "old_italian_d5D": r389["models"]["Real_Old_Italian_Wrapped"]["dist_5d_to_MS408"],
            "paleographic_cappelli_shape_r": r396["observed_visual_bijection_spearman_r"],
            "paleographic_cappelli_shape_perm_p": r396["perm_10000x_p"],
            "zipf_stroke_law_MS408_r": r397["zipf_stroke_law_MS408"]["spearman_r_strokes_vs_freq"],
            "antidotarium_opener_OR": r398["Antidotarium_CircaInstans_Latin"]["opener_start_vs_end_OR"],
            "q20_opener_OR": r398["MS408_Q20_StarParagraphs"]["GpGf_opener_start_vs_end_OR"],
        },
        "decipherment_boundary": {
            "code_to_latin_blind_pos_p": r393["blind_even_line_position_alignment"]["p"],
            "semi_lossy_equivocation_lost_bpt": r392["information_theoretic_budget"]["Equivocation_Lost_H_Word_given_Code_bits"],
            "keyed_word_top1_ceiling_pct": r392["keyed_blind_even_decryption"]["exact_word_top1_acc_pct"],
            "epistemic_verdict": "MS 408 behaves across 400 experiments as a 1-line autonomous, table-bound 5-dial operational/shorthand notation (universally slot-ordered across the codex) that is formally underdetermined for unique historical plaintext word recovery without an external bilingual crib.",
        },
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp400 (400-EXPERIMENT MILESTONE) saved to {OUT_JSON}")
    print(f"  Codex-Wide Blind LOFO: {r399['pct_folios_positive_lofo_r']}% positive (mean r={r399['mean_blind_lofo_slot_r']:+.4f}, p={r399['codex_wide_wilcoxon_p_gt_0']:.2e})")
    print(f"  Paleographic Cappelli Shape Match: r={r396['observed_visual_bijection_spearman_r']:+.4f} (perm_p={r396['perm_10000x_p']:.5f})")
    print(f"  Zipf Stroke Law MS408: r={r397['zipf_stroke_law_MS408']['spearman_r_strokes_vs_freq']:+.4f}")
    print(f"  Closest Real-Corpus Encoding: d5D={r391['TableBound_Real_Latin_5Col_Encoder']['dist_5d_to_MS408']:.3f} vs Raw Latin {r387['models']['Real_Latin_Continuous_Wrapped_Raw']['dist_5d_to_MS408']:.3f}")
    return result


if __name__ == "__main__":
    run_exp400()
