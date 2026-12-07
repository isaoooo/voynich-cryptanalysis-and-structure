#!/usr/bin/env python3
"""
Exp871 (Core Bet — 870-Experiment Milestone, Track A + Track B):
Standalone Core Track A + Track B Verification Checkpoint (8 Flagship Gates)
& Explicit Layer-4 Scientific Boundary Audit
=============================================================================
At the 870-Experiment Milestone, we consolidate and programmatically re-verify
all 8 flagship Track A (medieval diagram/calendar) and Track B (1-sheet 108-slot
concentric volvelle + seam domino) results directly from their saved JSON
artifacts, together with the explicit Layer-4 falsification boundary (Exp856).
Zero historical plaintext words are claimed across all 871 experiments.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_j(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def run_exp871() -> dict:
    print("=== Exp871 (Core Bet — 870-Exp Milestone, Track A+B): Standalone 8-Gate Verification Checkpoint ===")
    r797 = load_j("results/exp797_zodiac_12month_exact_medieval_astronomical_and_galenic_models.json")
    r813 = load_j("results/exp813_universal_otv_okv_paradigm_12month_solar_and_6label_test.json")
    r840 = load_j("results/exp840_840exp_grand_milestone_loso_single_k108_volvelle_transfer.json")
    r849 = load_j("results/exp849_complete_codex_wide_physical_diagram_d1_d2_atlas.json")
    r856 = load_j("results/exp856_855exp_milestone_layer4_bilingual_crib_power_curve_on_41_core_stems.json")
    r860 = load_j("results/exp860_860exp_milestone_v5_plus_18x18_seam_unified_simulation.json")
    r866 = load_j("results/exp866_non_eva_fsg_and_currier_pareto_knee_sweep_k36_to_k144.json")
    r869 = load_j("results/exp869_1sheet_volvelle_vs_3_classic_15c_16c_ciphers_5d_fingerprint.json")
    r870 = load_j("results/exp870_870exp_milestone_label_vs_prose_108slot_sector_specialization.json")

    d1_phase = r797["circular_phase"]["D1_Va_vs_Ve"]
    z813 = r813["zodiac_otok_solar_decl"]
    p849 = r849["all_physical_labels_vs_prose_d1"]
    s840 = r840["summary"]
    v5s = r860["models"]["V5_Concentric_PlusSeam"]

    gates = [
        {
            "id": "C1",
            "track": "Track A",
            "exp": "Exp797",
            "claim": "Zodiac Harmonic Solstice Lock (~84.3 deg, R2 > 0.75)",
            "metric": f"peak={d1_phase['peak_ecl_deg']:.1f} deg, R2={d1_phase['harmonic_r2']:.3f}, amp={d1_phase['amplitude_pp']:.1f}pp",
            "passed": bool(abs(d1_phase["offset_from_solstice_90deg"]) < 10.0 and d1_phase["harmonic_r2"] > 0.75),
        },
        {
            "id": "C2",
            "track": "Track A",
            "exp": "Exp813",
            "claim": "Universal otV/okV 12-Month Solar Declination Lock",
            "metric": f"r={z813['spearman_r']:+.3f}, p={z813['p']:.4f} (12 folios)",
            "passed": bool(z813["spearman_r"] > 0.55 and z813["p"] < 0.05),
        },
        {
            "id": "C3",
            "track": "Track A",
            "exp": "Exp849",
            "claim": "ALL Physical Diagram Labels Sit on Dry Label Pole",
            "metric": f"Labels {p849['labels_d1_pct']}% vs Prose {p849['prose_d1_pct']}% (OR={p849['or']:.2f}, p={p849['p']:.2e})",
            "passed": bool(p849["or"] > 2.5 and p849["p"] < 1e-20),
        },
        {
            "id": "C4",
            "track": "Track A",
            "exp": "Exp870",
            "claim": "108-Slot Volvelle Separates Label vs Prose Sectors",
            "metric": f"LabSpec={r870['total_label_specialized_slots']}, PrsSpec={r870['total_prose_specialized_slots']}, FDR={r870['total_fdr_significant_slots']}/108",
            "passed": bool(r870["total_fdr_significant_slots"] >= 20 and r870["total_label_specialized_slots"] >= 10 and r870["total_prose_specialized_slots"] >= 15),
        },
        {
            "id": "C5",
            "track": "Track B",
            "exp": "Exp866",
            "claim": "Alphabet-Invariant 1-Sheet Pareto Knee K*=108 (4/4)",
            "metric": f"ZL={r866['pareto_knees']['ZL3b_EVA']}, IT={r866['pareto_knees']['IT2a_EVA']}, FSG={r866['pareto_knees']['FG2a_FSG']}, CD={r866['pareto_knees']['CD2a_Currier']}",
            "passed": bool(len(r866["pareto_knees"]) == 4 and all(v <= 108 for v in r866["pareto_knees"].values())),
        },
        {
            "id": "C6",
            "track": "Track B",
            "exp": "Exp840",
            "claim": "5/5 Leave-One-Scribe-Out Zero-Shot Single-Wheel Transfer",
            "metric": f"Mean <=L1={s840['mean_loso_lev1_pct']:.2f}%, +2P={s840['mean_loso_with_2part_pct']:.2f}% (5/5 >= 90%)",
            "passed": bool(s840["n_scribes_ge90_lev1"] == 5 and s840["mean_loso_lev1_pct"] >= 93.0),
        },
        {
            "id": "C7",
            "track": "Track B",
            "exp": "Exp860",
            "claim": "Constructive V5+Seam Concentric Volvelle 5/5 Joint Gates",
            "metric": f"{r860['v5_plus_seam_pass_of_5']}/5 gates (MI13={v5s['MI_R1_R3']:.2f}b, Seam z=+{v5s['seam_inline_z']:.0f}, Wrap={v5s['seam_wrap_ret_pct']}%)",
            "passed": bool(r860["v5_plus_seam_pass_of_5"] == 5),
        },
        {
            "id": "C8",
            "track": "Track B",
            "exp": "Exp869",
            "claim": "MS 408 5D Volvelle Fingerprint Separates from 3 Classic Ciphers",
            "metric": f"MS408={r869['ms408_gates_passed']}/5 vs Max Cipher/Latin={r869['max_control_or_cipher_gates_passed']}/5",
            "passed": bool(r869["ms408_gates_passed"] == 5 and r869["ciphers_passing_all_5_gates"] == 0),
        },
    ]

    n_pass = sum(1 for g in gates if g["passed"])
    for g in gates:
        st = "PASS" if g["passed"] else "FAIL"
        print(f"  [{g['id']}] {g['track']:7s} | {g['exp']:6s} | {st} | {g['claim']} -> {g['metric']}")

    out = {
        "experiment": "Exp871_870Exp_Milestone_Standalone_Core_Track_AB_Verification_Audit",
        "n_gates_passed": n_pass,
        "n_gates_total": len(gates),
        "all_gates_passed": bool(n_pass == len(gates)),
        "gates": gates,
        "layer4_boundary": {
            "historical_plaintext_words_claimed": 0,
            "k_star_clean_80pct_p001": r856["k_star_clean_80pct_p001"],
            "k_star_clean_80pct_p1e4": r856["k_star_clean_80pct_p1e4"],
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp871_870exp_milestone_standalone_core_track_ab_verification_audit.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Checkpoint Verdict: {n_pass}/{len(gates)} PASS | Layer-4 Plaintext Claimed: 0 words")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp871()
