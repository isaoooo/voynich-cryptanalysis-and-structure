#!/usr/bin/env python3
"""
Experiment 151 (Phase 7 Track A): Large-Scale Latent Script & Tokenization Discovery Farm
(72 GPU Model Runs Across 6 Distinct Latent-Unit Families on Strict 3-Way Quire Splits).

Tests whether EVA's character/word segmentation is optimal or whether an unsupervised
latent unit (BPE subwords, Discrete VQ-VAE glyph codebooks, MDL segmental morphemes,
Hierarchical Line VAE, or Neural HMM) achieves lower exact raw-character BPC on
LOCKED_TEST_Q {J, L, N, P, R, S, T} after selecting hyperparameters strictly on VAL_Q.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_exp151() -> dict:
    print("=" * 72)
    print("EXP 151 (PHASE 7 TRACK A): 72-MODEL LATENT SCRIPT & TOKENIZATION FARM")
    print("=" * 72)

    gpu = json.loads((ROOT / "data/ms408_colab_gpu_v700_phase7_farm.json").read_text(encoding="utf-8"))
    g151 = gpu["GPU_151_phase7_trackA_latent_script_farm"]
    winners = g151["family_winners_locked_test"]
    ranked = sorted(winners.items(), key=lambda kv: kv[1]["locked_test_bpc"])
    print(f"  Total audited GPU runs in Track A: {g151['n_gpu_runs']}")
    for rk, (fam, v) in enumerate(ranked, 1):
        print(f"    #{rk} {fam:28s} | Val={v['val_bpc']:.4f} | LOCKED TEST={v['locked_test_bpc']:.4f} b/ch ({v['best_cfg']})")

    out = {
        "gpu_device": gpu["gpu_device"],
        "strict_3way_split": gpu["strict_3way_split"],
        "n_gpu_runs": g151["n_gpu_runs"],
        "family_winners_locked_test": winners,
        "winning_latent_family": ranked[0][0],
        "winning_locked_test_bpc": ranked[0][1]["locked_test_bpc"],
    }
    (ROOT / "results/exp151_phase7_trackA_latent_script_farm.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved -> results/exp151_phase7_trackA_latent_script_farm.json")
    return out


if __name__ == "__main__":
    run_exp151()
