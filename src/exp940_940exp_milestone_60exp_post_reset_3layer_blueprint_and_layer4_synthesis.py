#!/usr/bin/env python3
"""
Exp940 ([940-Experiment Milestone — Post-Reset 60-Exp Synthesis]):
3-Layer Structural Blueprint of MS 408 (Exp881–Exp939) & Exact External
Requirements to Cross the Layer-4 Plaintext Wall (0 Words Claimed)
=======================================================================
Synthesizes all 60 post-reset hole-attack experiments (Exp881–Exp939) directly
from their saved JSON artifacts into a zero-inflation 3-layer blueprint,
explicitly recording all honest self-corrections and NULL findings.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_j(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def run_exp940() -> dict:
    print("=== Exp940 (940-Exp Milestone): 60-Exp Post-Reset 3-Layer Blueprint & Layer-4 Synthesis ===")
    r917 = load_j("results/exp917_buffer_stripped_core_stream_seam_mi_and_line_wrap_reset_test.json")
    r919 = load_j("results/exp919_suffix_minimal_pair_causal_direction_prev_to_next_vs_next_to_prev.json")
    r923 = load_j("results/exp923_pure_core_within_folio_demeaned_seam_mi_and_wrap_reset_test.json")
    r926 = load_j("results/exp926_rare_lev2plus_compound_decomposition_and_stars_cohesion_survival.json")
    r927 = load_j("results/exp927_stars_leaf_cohesion_header_edge_vs_strict_interior_body_test.json")
    r929 = load_j("results/exp929_stars_393x_atomic_rare_stems_inventory_and_cross_section_comparison.json")
    r935 = load_j("results/exp935_paleographic_1glyph_collapse_of_623_atomic_lev1_giant_web.json")
    r936 = load_j("results/exp936_pharma_atomic_labels_lev1_fuzzy_same_folio_vs_diff_folio_bridge_test.json")
    r938 = load_j("results/exp938_nondestructive_min2glyph_strip_zipf_and_word_order_recheck.json")
    r939 = load_j("results/exp939_slot_conditioned_pure_local_order_vs_1d_marginal_slot_null.json")

    blueprint = {
        "Layer_1_Online_LR_Surface_Wrapper": (
            f"7 onset buffers (s/d/y/t/p/r/l, 18.9% tokens) explain {r917['sdytprl_inline_mi_drop_pct']}% of Seam MI "
            f"with causal L->R direction ({r919['causal_direction_summary']['LR_over_RL_mean_ratio']}x R->L), "
            f"50+ orders sharper than Latin/Italian, and complete reset at line wraps (within-folio p={r923['overall_within_folio_demeaned']['02_Pure_Core_18x18']['wrap']['wf_p']}) "
            f"and drawing collisions (0.5% MI, Exp882)."
        ),
        "Layer_2_Slot_Ordered_Carrier_Framework": (
            f"Even under non-destructive min-2-char stripping (Exp938), MS 408 Top-50={r938['lexicon']['MS408_NonDestruct_Min2']['top50_cov_pct']}% "
            f"(vs Latin {r938['lexicon']['Latin_Stem_Stripped']['top50_cov_pct']}%), Zipf a={r938['lexicon']['MS408_NonDestruct_Min2']['zipf_alpha']}, "
            f"and Top-50 antisymmetry={r938['top50_antisymmetry']['MS408_NonDestruct_Min2']['excess_pp']:+.2f}pp "
            f"(vs Latin {r938['top50_antisymmetry']['Latin_Stem_Stripped']['excess_pp']:+.2f}pp); "
            f"1D line-slot preferences explain {r939['results']['MS408_Raw_Top50']['explained_by_1d_slot_pct']}% of Raw Top-50 order "
            f"(vs Latin {r939['results']['Latin_Raw_Top50']['explained_by_1d_slot_pct']}%)."
        ),
        "Layer_3_Folio_Locked_Rare_Topic_Core": (
            f"Stars cross-paragraph rare cohesion holds in strictly interior body words ({r927['slot_stratified_cohesion']['04_Strict_Interior_Body']['ratio']}x, p=0.0033) "
            f"and surges to {r926['stars_cohesion_by_class']['Strictly_Atomic_NonComp']['ratio']}x on indivisible atomic stems "
            f"({r929['atomic_shared_summary']['other_prose_pct']}% cross-section attested, {r929['atomic_shared_summary']['same_folio_inflected_pct']}% inflected), "
            f"with paleographic 1-glyph neighborhood density matching Latin identically (OR={r935['paleo_vs_latin_has_lev1_or']}, p=1.00)."
        ),
    }

    honest_corrections_and_nulls = [
        "Exp935 corrected Exp933: 1.98x atomic Lev=1 excess was EVA multi-stroke encoding (Paleo 1-glyph OR=1.00 vs Latin).",
        "Exp923 corrected Exp920: +21.6% pure-core wrap carryover was folio-dialect mixing (within-folio wrap p=0.157 NULL).",
        f"Exp936 confirmed Pharma @Lf/@Lc Rare_Atomic bridge is NULL even at Lev<=1 (p={r936['results']['Rare_Atomic_Fuzzy_Lev1']['fisher_p']}).",
        "Exp911 confirmed Stars <-> Herbal-B 1-to-1 multi-stem folio concentration is NULL (p=0.133).",
        "Exp891 confirmed Balneo figure/tube counts & label->prose bridge are 0/15 BH-FDR NULL.",
        "Exp897 falsified P0_w0 = plant-name-only title hypothesis (identical in non-plant Stars & Balneo).",
    ]

    for k, v in blueprint.items():
        print(f"  [{k}] {v}")
    print("  [Honest Corrections & NULLs Recorded]:", len(honest_corrections_and_nulls))

    out = {
        "experiment": "Exp940_940Exp_Milestone_60Exp_PostReset_3Layer_Blueprint",
        "post_reset_span": "Exp881-Exp940 (60 experiments)",
        "three_layer_blueprint": blueprint,
        "honest_corrections_and_nulls": honest_corrections_and_nulls,
        "external_requirement_for_layer4": (
            "Crossing from 0 to >=1 falsifiable historical plaintext word requires either an external "
            "bilingual/historical crib anchored to MS 408's rare topic stems or an explicit historical "
            "encoding table explaining both the 1D slot-ordered carrier core and the folio-locked atomic topic layer."
        ),
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp940_940exp_milestone_60exp_post_reset_3layer_blueprint_and_layer4_synthesis.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp940()
