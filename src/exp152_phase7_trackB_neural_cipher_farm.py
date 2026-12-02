#!/usr/bin/env python3
"""
Experiment 152 (Phase 7 Track B): Large-Scale Neural & Metaheuristic Multi-Cipher
Decipherment Farm (80 Trials Across 5 Solvers x 4 Cipher Families + Blind Locked MS 408).

Benchmarks 5 decipherment solver families (Simulated Annealing, Genetic Algorithm,
Beam Search LM, Soft Sinkhorn-EM, Neural Seq2Seq Cryptanalyst Transformer) across
4 cipher families on held-out Macer Latin, then applies the best solvers blindly to
LOCKED_TEST_Q MS 408 vs. a word-shuffled MS 408 null.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_exp152() -> dict:
    print("=" * 72)
    print("EXP 152 (PHASE 7 TRACK B): 80-TRIAL NEURAL & METAHEURISTIC CIPHER FARM")
    print("=" * 72)

    gpu = json.loads((ROOT / "data/ms408_colab_gpu_v700_phase7_farm.json").read_text(encoding="utf-8"))
    g152 = gpu["GPU_152_phase7_trackB_neural_cipher_farm"]
    mat = g152["cipher_x_solver_matrix"]
    print(f"  Total controlled decipherment trials: {g152['n_trials']}")
    for ciph, solvers in mat.items():
        best = max(solvers.items(), key=lambda kv: kv[1]["mean_latin_dict_hit_pct"])
        print(f"    {ciph:16s} | Best={best[0]:22s} | CharAcc={best[1]['mean_char_acc_pct']:5.1f}% | LatinDictHit={best[1]['mean_latin_dict_hit_pct']:5.1f}% | BPC={best[1]['mean_decoded_latin_bpc']:.3f}")

    bm = g152["blind_ms408_vs_shuffled_null"]
    print(f"\n  [Blind Locked MS 408 vs Shuffled Null]")
    print(f"    Real Macer Latin Reference: DictHit={bm['real_macer_latin_reference']['latin_dict_hit_pct']:.1f}% | BPC={bm['real_macer_latin_reference']['latin_bpc']:.3f}")
    print(f"    MS 408 Locked Test (SA):    DictHit={bm['ms408_locked_test_SA']['latin_dict_hit_pct']:.1f}% | BPC={bm['ms408_locked_test_SA']['latin_bpc']:.3f}")
    print(f"    MS 408 Shuffled Null (SA):  DictHit={bm['ms408_shuffled_null_SA']['latin_dict_hit_pct']:.1f}% | BPC={bm['ms408_shuffled_null_SA']['latin_bpc']:.3f}")

    out = {
        "gpu_device": gpu["gpu_device"],
        "n_trials": g152["n_trials"],
        "cipher_x_solver_matrix": mat,
        "blind_ms408_vs_shuffled_null": bm,
        "monoalphabetic_best_dict_hit_pct": max(v["mean_latin_dict_hit_pct"] for v in mat["monoalphabetic"].values()),
        "ms408_sa_dict_hit_pct": bm["ms408_locked_test_SA"]["latin_dict_hit_pct"],
    }
    (ROOT / "results/exp152_phase7_trackB_neural_cipher_farm.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved -> results/exp152_phase7_trackB_neural_cipher_farm.json")
    return out


if __name__ == "__main__":
    run_exp152()
