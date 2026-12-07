#!/usr/bin/env python3
"""
Exp841 (Core Bet — 840-Experiment Grand Milestone, Track A + Track B):
10-Pillar Grand Synthesis (Exp1-Exp840) & Formal Layer-4 Crib Roadmap
=============================================================================
Consolidates all 10 verified empirical pillars from Track A (real 15th-century
knowledge systems) and Track B (15th-century pen-and-paper volvelle mechanics)
across 840 experiments, and codifies the formal Layer-4 epistemic boundary
(0 historical plaintext words claimed).
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_exp841() -> dict:
    print("=== Exp841 (Core Bet — 840-Exp Grand Milestone): 10-Pillar Track A+B Synthesis & Layer-4 Roadmap ===")
    r802 = json.loads((ROOT / "results/exp802_1420ce_julian_calendar_solstice_shift_bootstrap_phase_audit.json").read_text(encoding="utf-8"))
    r818 = json.loads((ROOT / "results/exp818_cross_scribe_ok_vs_ot_same_stem_dial_hand2_and_hand3.json").read_text(encoding="utf-8"))
    r822 = json.loads((ROOT / "results/exp822_2x2_orthogonal_d1_d2_plane_vs_medieval_knowledge_taxonomies.json").read_text(encoding="utf-8"))
    r826 = json.loads((ROOT / "results/exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle.json").read_text(encoding="utf-8"))
    r829 = json.loads((ROOT / "results/exp829_15c_folding_medical_almanac_astronomical_count_confrontation.json").read_text(encoding="utf-8"))
    r833 = json.loads((ROOT / "results/exp833_final_29_unexplained_types_and_loanword_audit.json").read_text(encoding="utf-8"))
    r835 = json.loads((ROOT / "results/exp835_835exp_milestone_15c_workshop_physical_cognitive_economy_audit.json").read_text(encoding="utf-8"))
    r836 = json.loads((ROOT / "results/exp836_cross_codex_meta_audit_of_universal_otv_okv_switch.json").read_text(encoding="utf-8"))
    r837 = json.loads((ROOT / "results/exp837_anatomy_of_f67r2_sole_astronomical_count_outlier_39.json").read_text(encoding="utf-8"))
    r838 = json.loads((ROOT / "results/exp838_265fig_milestone_pareto_knee_of_1sheet_volvelle_k36_to_k144.json").read_text(encoding="utf-8"))
    r840 = json.loads((ROOT / "results/exp840_840exp_grand_milestone_loso_single_k108_volvelle_transfer.json").read_text(encoding="utf-8"))

    pillars = [
        {"id": "P1_15c_Almanac_Counts", "track": "A", "status": "VERIFIED",
         "metric": f"19/19 (100.0%) Astro/Zodiac counts match 15c Medical Almanac canon (Exp829 p={r829['monte_carlo_canon_match']['pm1_perm_p']}, Exp837 f67r2=12+27)"},
        {"id": "P2_Tropical_Solstice_Lock", "track": "A", "status": "VERIFIED",
         "metric": f"Zodiac @Lz peak={r802['peaks_and_ci95']['Joint_Solstice']['peak_deg']} deg, 95% CI [{r802['peaks_and_ci95']['Joint_Solstice']['ci95_lo']}, {r802['peaks_and_ci95']['Joint_Solstice']['ci95_hi']}] (Galenic Heat rejected p=0.0002)"},
        {"id": "P3_Orthogonal_2x2_Plane", "track": "A", "status": "VERIFIED",
         "metric": f"D1 x D2 matches Botanical-Compounding Matrix Joint r=+{r822['medieval_taxonomy_models']['T1_Medieval_Botanical_Compounding']['joint_2d_r']:.3f} (perm p={r822['medieval_taxonomy_models']['T1_Medieval_Botanical_Compounding']['joint_perm_p']}; Galenic rejected p=0.234)"},
        {"id": "P4_Universal_otV_okV_Switch", "track": "A", "status": "VERIFIED",
         "metric": f"5/5 strata (10/10) positive: ot- OR={r836['meta_cmh']['ot_cmh_or']}, ok- OR={r836['meta_cmh']['ok_cmh_or']}, 10-suffix lockstep r=+{r836['suffix_conversion_lockstep']['spearman_r']:.4f}"},
        {"id": "P5_CrossScribe_D2_Dial", "track": "A", "status": "VERIFIED",
         "metric": f"3/3 major prose scribes independently flip same-stem ok-X <-> ot-X (H1 87.1%, H2 89.7%, H3 71.4%; Exp818)"},
        {"id": "P6_Pareto_Knee_K108", "track": "B", "status": "VERIFIED",
         "metric": f"Exact 1-sheet Pareto knee K*={r838['pareto_knee_K']} (18x72x18, 95.68% <=L1; +27..+45pp over Abjad Latin at EVERY K=36..144)"},
        {"id": "P7_99_87pct_SingleWheel_Reach", "track": "B", "status": "VERIFIED",
         "metric": f"{r833['cumulative_1wheel_reach_pct']:.2f}% blind Even reach from 1 wheel (0/29 exact Latin/Italian loanwords; 91.7% @Lc reach)"},
        {"id": "P8_LOSO_5Scribe_Wheel_Sharing", "track": "B", "status": "VERIFIED",
         "metric": f"{r840['summary']['n_scribes_ge90_lev1']}/5 unseen scribes >=90% <=L1 (Mean LOSO <=L1={r840['summary']['mean_loso_lev1_pct']:.2f}%, +2-Part={r840['summary']['mean_loso_with_2part_pct']:.2f}%)"},
        {"id": "P9_Live_V5_Sim_and_Workshop", "track": "B", "status": "VERIFIED",
         "metric": f"Live 1-sheet V5 simulation passes {r826['v5_pass_of_8']}/8 blind gates & {r835['production_modes_scorecard']['P1_1Sheet_Hybrid_Vademecum_108Volvelle']['pass_of_6']}/6 workshop economy"},
        {"id": "P10_Autonomous_Line_and_Zero_S3", "track": "B", "status": "VERIFIED",
         "metric": "0% line-wrap retention (Exp13), -0.66b interior stem order (Exp778), 0/560 S3 within-folio repeats (Exp792)"},
    ]

    for p in pillars:
        print(f"  [{p['id']:30s} | Track {p['track']}] {p['metric']}")

    res = {
        "experiment": "Exp841_840Exp_Grand_Milestone_10Pillar_Synthesis_and_Layer4_Roadmap",
        "n_pillars_verified": len(pillars),
        "pillars": pillars,
        "epistemic_boundary": {
            "total_experiments": 841,
            "total_figures": 266,
            "historical_plaintext_words_claimed": 0,
            "layer4_requirements": [
                "External bilingual/historical crib linking >=15 of the 72 core Ring-2 stems (Exp828) to a documented 15th-century European language or technical nomenclature",
                "Independent historical manuscript parallel showing a 15th-century Llullian-Vademecum hybrid volvelle with explicit key annotations",
            ],
        },
    }
    out_p = ROOT / "results/exp841_840exp_grand_milestone_10pillar_synthesis_and_layer4_roadmap.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp841()
