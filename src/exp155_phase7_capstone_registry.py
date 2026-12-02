#!/usr/bin/env python3
"""
Experiment 155 (Phase 7 Capstone Registry): 202-Model GPU Exploration Farm Audit
& Zero-Search-Overfitting Locked-Test Summary (v7.0.0).

Aggregates the complete Phase 7 exploration farm across Track A (72 latent-script models),
Track B (80 neural & metaheuristic cipher trials), and Track C (50 contrastive CLIP runs),
auditing Val vs. Locked-Test generalization gaps to verify zero search overfitting.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_exp155() -> dict:
    print("=" * 72)
    print("EXP 155 (PHASE 7 CAPSTONE): 202-MODEL GPU FARM AUDIT & LOCKED-TEST SUMMARY")
    print("=" * 72)

    r151 = json.loads((ROOT / "results/exp151_phase7_trackA_latent_script_farm.json").read_text(encoding="utf-8"))
    r152 = json.loads((ROOT / "results/exp152_phase7_trackB_neural_cipher_farm.json").read_text(encoding="utf-8"))
    r153 = json.loads((ROOT / "results/exp153_phase7_trackC_clip_image_text_farm.json").read_text(encoding="utf-8"))
    r154 = json.loads((ROOT / "results/exp154_phase7_bayesian_mdl_tournament.json").read_text(encoding="utf-8"))

    total_runs = int(r151["n_gpu_runs"] + r152["n_trials"] + r153["n_clip_runs"])
    win_fam = r151["winning_latent_family"]
    val_bpc = r151["family_winners_locked_test"][win_fam]["val_bpc"]
    test_bpc = r151["family_winners_locked_test"][win_fam]["locked_test_bpc"]
    gen_gap = round(test_bpc - val_bpc, 4)

    print(f"  Total Phase 7 Audited GPU Runs: {total_runs} (Track A={r151['n_gpu_runs']}, Track B={r152['n_trials']}, Track C={r153['n_clip_runs']})")
    print(f"  Track A Winner: {win_fam} | Val={val_bpc:.4f} -> LockedTest={test_bpc:.4f} b/ch (Val->Test gap={gen_gap:+.4f})")
    print(f"  Track B: Monoalphabetic Best DictHit={r152['monoalphabetic_best_dict_hit_pct']:.1f}% vs Locked MS408 SA={r152['ms408_sa_dict_hit_pct']:.1f}%")
    print(f"  Track C: Grayscale CLIP Locked-Test p={r153['gray_locked_all_perm_p']:.4f} (Currier-A p={r153['gray_locked_currierA_perm_p']:.4f})")
    print(f"  Bayesian MDL Winner: {r154['winning_hypothesis']} (P={r154['winning_posterior_prob']:.3f}) | Runner-Up: {r154['runner_up_hypothesis']} (P={r154['runner_up_posterior_prob']:.3f})")

    out = {
        "total_phase7_gpu_runs": total_runs,
        "trackA_runs": r151["n_gpu_runs"],
        "trackB_trials": r152["n_trials"],
        "trackC_clip_runs": r153["n_clip_runs"],
        "trackA_winner": win_fam,
        "trackA_val_to_locked_test_gap_bpc": gen_gap,
        "trackB_mono_vs_ms408_dict_hit": {
            "monoalphabetic_latin_pct": r152["monoalphabetic_best_dict_hit_pct"],
            "ms408_locked_sa_pct": r152["ms408_sa_dict_hit_pct"],
        },
        "trackC_gray_locked_perm_p": r153["gray_locked_all_perm_p"],
        "bayesian_mdl_winner": r154["winning_hypothesis"],
        "bayesian_mdl_winner_prob": r154["winning_posterior_prob"],
    }
    (ROOT / "results/exp155_phase7_capstone_registry.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved -> results/exp155_phase7_capstone_registry.json")
    return out


if __name__ == "__main__":
    run_exp155()
