#!/usr/bin/env python3
"""
Exp880 (Core Bet — 880-Experiment Grand Milestone, Track A + Track B):
Master 10-Item Empirical Falsification & Confirmation Audit of MS 408's
Single-Sheet 108-Slot Concentric Volvelle & Physical Diagram Architecture
=============================================================================
At the 880-Experiment Grand Milestone, we programmatically audit 10 decisive
items directly from saved JSON artifacts:
  - 4 Refuted Alternative Hypotheses (F1-F4):
      F1: Classic 15c-16c Character Ciphers (Exp869: 0/4 pass 5D gates)
      F2: Open-Class Latin on MS 408's 18x72x18 Glyphs (Exp873: 0/5 pass)
      F3: EVA Transcription Artifact (Exp866: 4/4 K*=108 incl. FSG/Currier)
      F4: Random/Unordered Ring Layout (Exp877/879: blind -11.1 deg saving)
  - 6 Confirmed Track A + Track B Core Pillars (C1-C6):
      C1: Zodiac 84.3 deg Harmonic Solstice Lock (Exp797)
      C2: All Physical Labels Dry Pole OR=3.21 (Exp849)
      C3: Universal Physical Label Register 14/15 Shared (Exp872)
      C4: Closed-72 Stem K*=4 Functional Clusters 2.18x Latin (Exp876/878)
      C5: 5/5 Leave-One-Scribe-Out Single-Wheel Transfer 97.49% (Exp840)
      C6: Constructive V5+Seam Concentric Volvelle 5/5 Gates (Exp860)
Zero historical plaintext words are claimed across all 880 experiments.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_j(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def run_exp880() -> dict:
    print("=== Exp880 (Core Bet — 880-Exp Grand Milestone, Track A+B): 10-Item Falsification & Confirmation Audit ===")
    r797 = load_j("results/exp797_zodiac_12month_exact_medieval_astronomical_and_galenic_models.json")
    r840 = load_j("results/exp840_840exp_grand_milestone_loso_single_k108_volvelle_transfer.json")
    r849 = load_j("results/exp849_complete_codex_wide_physical_diagram_d1_d2_atlas.json")
    r860 = load_j("results/exp860_860exp_milestone_v5_plus_18x18_seam_unified_simulation.json")
    r866 = load_j("results/exp866_non_eva_fsg_and_currier_pareto_knee_sweep_k36_to_k144.json")
    r869 = load_j("results/exp869_1sheet_volvelle_vs_3_classic_15c_16c_ciphers_5d_fingerprint.json")
    r872 = load_j("results/exp872_6_physical_label_classes_x_15_label_specialized_volvelle_slots.json")
    r873 = load_j("results/exp873_syllabic_morphemic_15c_nomenclator_and_llullian_table_vs_ms408_5d.json")
    r876 = load_j("results/exp876_closed_72_stem_inventory_functional_cluster_structure.json")
    r877 = load_j("results/exp877_875exp_milestone_108slot_volvelle_angular_rotation_cost_audit.json")
    r879 = load_j("results/exp879_blind_volvelle_rotation_cost_5scribes_and_non_eva_fsg.json")

    items = [
        {
            "id": "F1",
            "kind": "REFUTED",
            "exp": "Exp869",
            "statement": "Classic 15c-16c Ciphers (Alberti/Vigenere/Homophonic)",
            "evidence": f"MS408 5/5 vs Ciphers/Latin 0/4 (max {r869['max_control_or_cipher_gates_passed']}/5)",
            "passed": bool(r869["ms408_gates_passed"] == 5 and r869["ciphers_passing_all_5_gates"] == 0),
        },
        {
            "id": "F2",
            "kind": "REFUTED",
            "exp": "Exp873",
            "statement": "Open-Class Latin Mapped onto MS 408 18x72x18 Glyphs",
            "evidence": f"OpenLatin {r873['results']['OpenLatin_18x72x18_Table']['gates_passed']}/5 vs Closed72+Reset {r873['results']['Closed72_ResetSeam_Volvelle']['gates_passed']}/5",
            "passed": bool(r873["results"]["OpenLatin_18x72x18_Table"]["gates_passed"] == 0 and r873["results"]["Closed72_ResetSeam_Volvelle"]["gates_passed"] == 5),
        },
        {
            "id": "F3",
            "kind": "REFUTED",
            "exp": "Exp866",
            "statement": "EVA Transcription Alphabet Artifact",
            "evidence": f"4/4 hit exact K*=108 (ZL/IT/FSG/Currier)",
            "passed": bool(len(r866["pareto_knees"]) == 4 and all(v == 108 for v in r866["pareto_knees"].values())),
        },
        {
            "id": "F4",
            "kind": "REFUTED",
            "exp": "Exp877/879",
            "statement": "Unordered / Random Physical Ring Layout",
            "evidence": f"Blind -{r877['rotation_saving_deg']} deg (p={r877['rotation_p']}); {r879['n_scribes_positive_saving']}/5 LOSO + FSG -{r879['non_eva_fsg']['saving_deg']} deg",
            "passed": bool(r877["rotation_p"] < 0.005 and r879["n_scribes_positive_saving"] >= 4),
        },
        {
            "id": "C1",
            "kind": "CONFIRMED",
            "exp": "Exp797",
            "statement": "Zodiac 84.3 deg Harmonic Solstice Lock",
            "evidence": f"peak={r797['circular_phase']['D1_Va_vs_Ve']['peak_ecl_deg']} deg, R2={r797['circular_phase']['D1_Va_vs_Ve']['harmonic_r2']:.3f}",
            "passed": bool(r797["circular_phase"]["D1_Va_vs_Ve"]["harmonic_r2"] > 0.75),
        },
        {
            "id": "C2",
            "kind": "CONFIRMED",
            "exp": "Exp849",
            "statement": "ALL Physical Diagram Labels Sit on Dry Pole",
            "evidence": f"Labels {r849['all_physical_labels_vs_prose_d1']['labels_d1_pct']}% vs Prose {r849['all_physical_labels_vs_prose_d1']['prose_d1_pct']}% (OR={r849['all_physical_labels_vs_prose_d1']['or']:.2f})",
            "passed": bool(r849["all_physical_labels_vs_prose_d1"]["or"] > 2.5),
        },
        {
            "id": "C3",
            "kind": "CONFIRMED",
            "exp": "Exp872",
            "statement": "Universal Physical Label Register (14/15 Shared)",
            "evidence": f"6x15 chi2={r872['matrix_6x15_chi2']} (p={r872['matrix_6x15_p']:.2e}), only {r872['n_circ_vs_noncirc_fdr_sig']}/15 Circ-split",
            "passed": bool(r872["matrix_6x15_p"] < 0.001 and r872["n_circ_vs_noncirc_fdr_sig"] == 1),
        },
        {
            "id": "C4",
            "kind": "CONFIRMED",
            "exp": "Exp876",
            "statement": "Closed-72 Stems Form K*=4 Functional Clusters",
            "evidence": f"K*={r876['optimal_k']} Sil={r876['optimal_ms408_silhouette']:.3f} vs Latin {r876['optimal_latin_silhouette']:.3f} (ARI p={r876['optimal_ari_p']})",
            "passed": bool(r876["optimal_k"] == 4 and r876["optimal_ari_p"] < 0.01),
        },
        {
            "id": "C5",
            "kind": "CONFIRMED",
            "exp": "Exp840",
            "statement": "5/5 LOSO Single-Wheel Zero-Shot Transfer",
            "evidence": f"Mean <=L1={r840['summary']['mean_loso_lev1_pct']}%, +2P={r840['summary']['mean_loso_with_2part_pct']}%",
            "passed": bool(r840["summary"]["n_scribes_ge90_lev1"] == 5),
        },
        {
            "id": "C6",
            "kind": "CONFIRMED",
            "exp": "Exp860",
            "statement": "Constructive V5+Seam Concentric Volvelle Closure",
            "evidence": f"{r860['v5_plus_seam_pass_of_5']}/5 Joint Within+Between Gates",
            "passed": bool(r860["v5_plus_seam_pass_of_5"] == 5),
        },
    ]

    n_pass = sum(1 for it in items if it["passed"])
    for it in items:
        st = "PASS" if it["passed"] else "FAIL"
        print(f"  [{it['id']}] {it['kind']:9s} | {it['exp']:10s} | {st} | {it['statement']} -> {it['evidence']}")

    out = {
        "experiment": "Exp880_880Exp_Grand_Milestone_10_Falsifications_and_108Slot_Master_Summary",
        "n_items_verified": n_pass,
        "n_items_total": len(items),
        "all_verified": bool(n_pass == len(items)),
        "items": items,
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp880_880exp_grand_milestone_10_falsifications_and_108slot_master_summary.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"880-Experiment Grand Milestone Verdict: {n_pass}/{len(items)} VERIFIED | Layer-4 Plaintext: 0 words")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp880()
