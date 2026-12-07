#!/usr/bin/env python3
"""
Exp970 (970-Experiment Milestone): 90-Experiment Post-Reset (`Exp881`-`Exp970`)
Zero-Inflation Synthesis, 7-Item Self-Correction Ledger & Roadmap to `Exp1000`
===============================================================================
Freezes the complete empirical ledger across all 90 post-reset experiments
(`Exp881`-`Exp970`) by reading live JSON outputs from key milestones:
  1. Complete 3-Axis Structural Closure (Layers 1-3: Horizontal + Vertical + Spatial)
  2. Complete 7-Item Honest Self-Correction Ledger (confounds caught & downgraded)
  3. Concrete Layer-4 Operational Boundary (`0` historical plaintext words claimed)
     and exact roadmap for the final 30 experiments (`Exp971`-`Exp1000`).
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_j(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def run_exp970() -> dict:
    print("=== Exp970 (970-Experiment Milestone): 90-Exp Post-Reset Synthesis & Roadmap to Exp1000 ===")
    r953 = load_j("results/exp953_unified_4component_model_horizontal_and_vertical_m5_sufficiency.json")
    r954 = load_j("results/exp954_external_historical_genre_and_synthetic_cipher_8d_showdown.json")
    r956 = load_j("results/exp956_unified_4comp_untuned_oos_dual_stress_test_rareclump_and_parareset.json")
    r958 = load_j("results/exp958_falsifiable_4hypothesis_x_4component_origin_scorecard.json")
    r961 = load_j("results/exp961_960exp_milestone_open_layer4_physical_anchor_crib_benchmark.json")
    r962 = load_j("results/exp962_cmh_vowel_x_ending_confound_control_of_pharma_and_zodiac_dissociations.json")
    r964 = load_j("results/exp964_33anchor_cross_channel_folio_cooccurrence_integration_vs_segregation.json")
    r965 = load_j("results/exp965_pharma_lf_wlast_joint_multivariate_and_stemlevel_confound_check.json")
    r966 = load_j("results/exp966_29x29_seeded_qap_scaling_test_celsus_posctrl.json")
    r967 = load_j("results/exp967_physical_leaf_cliff_spatial_closure_of_unified_4comp_model.json")
    r968 = load_j("results/exp968_real_ms408_29x29_blind_qap_vs_celsus_29_stems.json")
    r969 = load_j("results/exp969_marginalia_folios_lx_and_f66r_keycolumn_audit_vs_33_anchors.json")

    pos_k5 = [c for c in r966["crib_power_curve_29x29"] if c["k_cribs"] == 5][0]
    pos_k7 = [c for c in r966["crib_power_curve_29x29"] if c["k_cribs"] == 7][0]

    three_axis_closure = {
        "horizontal_vertical_9of9_exp953": {
            "passed": r953["n_hit_of_9"],
            "total": 9,
            "oos_left_prefix_pct": r953["oos_stars_over_inflection"]["left_prefix_pct"],
            "ms408_left_prefix_pct": 62.5,
        },
        "external_8d_showdown_exp954": {
            "unified_4comp_d8d": r954["ranked_models_and_corpora"][0]["d_8D_norm"],
            "nearest_external_name": r954["ranked_models_and_corpora"][1]["name"],
            "nearest_external_d8d": r954["ranked_models_and_corpora"][1]["d_8D_norm"],
            "margin_ratio": round(
                r954["ranked_models_and_corpora"][1]["d_8D_norm"]
                / r954["ranked_models_and_corpora"][0]["d_8D_norm"],
                2,
            ),
        },
        "untuned_oos_stress_tests_exp956": {
            "rare_clump_or": r956["oos1_rare_to_rare_clumping"]["model_4comp"]["rare_to_rare_or"],
            "cross_para_l0_pp": r956["oos2_cross_para_vertical_reset"]["model_4comp"]["drop_body_to_cross_l0_pp"],
            "cross_para_l1_pp": r956["oos2_cross_para_vertical_reset"]["model_4comp"]["drop_body_to_cross_l1_pp"],
        },
        "spatial_leaf_cliff_4zones_exp967": {
            "zones_passed": 4,
            "same_leaf_rv_probe": r967["leaf_locked_4comp_model"]["same_leaf_rv_ratio"],
            "facing_spread_probe": r967["leaf_locked_4comp_model"]["facing_spread_ratio"],
        },
        "origin_scorecard_exp958": r958["origin_scorecard"],
    }

    self_correction_ledger = [
        {"exp": "Exp889", "initial_claim": "Full 12-month circular zodiac wave", "correction": "Pisces f70v2 stays at 96.0% (no winter wrap-back)"},
        {"exp": "Exp897", "initial_claim": "Herbal-A P0_w0 as plant-name title", "correction": "Identical P0_w0 deviation occurs in plant-free Stars (+0.78b) and Balneo (+0.60b)"},
        {"exp": "Exp923", "initial_claim": "Bare-core line-break retention +21.6%", "correction": "Within-folio de-meaning collapses retention to NULL (p=0.157); dialect-mixing confound"},
        {"exp": "Exp935", "initial_claim": "Atomic stems 1.98x denser Lev=1 mesh than Latin", "correction": "Palaeographic 1-glyph encoding matches Latin exactly (65.7% vs 65.6%, OR=1.00)"},
        {"exp": "Exp962", "initial_claim": "Zodiac Early/Warm vs Late/Cool prose dissociation", "correction": "Collapses to NULL under CMH VowelxEnding control (W_last p=0.436, CurA p=0.148); only Pharma @Lf->W_last survives (CMH p=0.0405, Logistic Adj OR=2.80 p=0.0115 in Exp965)"},
        {"exp": "Exp968", "initial_claim": "29x29 blind QAP vs Celsus global folio-perm p=0.0385", "correction": "Collapses to honest NULL under Section-Stratified folio-perm control (r=0.6461 vs 0.6259, z=+1.24, p=0.1154)"},
        {"exp": "Exp969", "initial_claim": "Potential marginalia shortcut on f17r/f66r/f116v", "correction": "Honest NULL: 0/9 @Lx exact Anchor33 hits (p=0.622), 3/27 combined (11.1% vs bg 14.2%, OR=0.75, p=1.00)"},
    ]

    layer4_boundary = {
        "plaintext_words_claimed": 0,
        "integrated_anchor_network_nodes": r964["counts_in_prose"]["total"],
        "union_anchor_benchmark": r961["counts"]["unique_union_anchors"],
        "dual_channel_overlap_stems": r961["counts"]["overlap_stems"],
        "cross_channel_segregation_p": r964["segregation_test"]["perm_p_segregation"],
        "pharma_lf_wlast_multivariate_adj_or": r965["multivariate_logistic_regression"]["adjusted_or"],
        "pharma_lf_wlast_multivariate_p": r965["multivariate_logistic_regression"]["wald_p"],
        "celsus_29x29_k5_power_pct": pos_k5["power_p_lt_05_pct"],
        "celsus_29x29_k5_acc_lift": pos_k5["acc_lift_over_chance"],
        "celsus_29x29_k7_acc_lift": pos_k7["acc_lift_over_chance"],
        "ms408_29x29_blind_section_p": r968["blind_k0_qap"]["p_vs_section_null"],
        "marginalia_combined_exact_p": r969["summaries"]["combined_marginalia_24"]["exact_p"],
    }

    roadmap_to_1000 = [
        "1. (Exp971-980) Direct Botanical-Morphology & Pharma-Container Visual Feature Matrix vs the 12 Pharma Bridges and 5 Dual-Channel Anchors (testing whether non-textual visual traits like root/leaf/flower/jar-tier predict anchor identity).",
        "2. (Exp981-990) Historical 15c Northern-Italian / Alpine Medical-Botanical Lexicon & Zodiac-Melothesia Constraint Tables (testing constrained 5-to-7-crib hypotheses inside the 29x29 Seeded QAP engine with strict permutation FDR).",
        "3. (Exp991-1000) Final 1,000-Experiment Comprehensive Release & Publication-Ready Complete Synthesis (freezing the definitive Layers 1-3 closure and the exact Layer-4 verdict with zero inflation).",
    ]

    print(f"  3-Axis Closure: H+V {three_axis_closure['horizontal_vertical_9of9_exp953']['passed']}/9 | 8D Margin {three_axis_closure['external_8d_showdown_exp954']['margin_ratio']}x | Spatial Leaf-Cliff {three_axis_closure['spatial_leaf_cliff_4zones_exp967']['zones_passed']}/4")
    print(f"  Self-Corrections Logged: {len(self_correction_ledger)} (latest: Exp962 CMH NULL, Exp968 Section-Stratified NULL p={layer4_boundary['ms408_29x29_blind_section_p']}, Exp969 Marginalia NULL p={layer4_boundary['marginalia_combined_exact_p']})")
    print(f"  Layer-4 Operational Threshold: 29x29 integrated network, k>=5 verified external cribs -> {pos_k5['power_p_lt_05_pct']}% power ({pos_k5['acc_lift_over_chance']}x chance) | Plaintext words claimed: 0")

    out = {
        "experiment": "Exp970_970Exp_Milestone_90Exp_Post_Reset_Synthesis_and_Road_to_1000",
        "post_reset_span": "Exp881-Exp970 (90 experiments)",
        "three_axis_closure": three_axis_closure,
        "self_correction_ledger": self_correction_ledger,
        "layer4_operational_boundary": layer4_boundary,
        "roadmap_exp971_to_exp1000": roadmap_to_1000,
        "plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp970_970exp_milestone_90exp_post_reset_synthesis_and_road_to_1000.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_path}")
    return out


if __name__ == "__main__":
    run_exp970()
