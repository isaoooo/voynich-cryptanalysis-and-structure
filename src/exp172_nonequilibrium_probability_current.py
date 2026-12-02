#!/usr/bin/env python3
"""
Experiment 172: Non-Equilibrium Statistical Mechanics — Probability Current J_ij &
Schnakenberg Entropy Production Rate (sigma) + Top Directed 3-Word Cycles (v7.5.0).

Consumes GPU results from `data/ms408_colab_gpu_v750_physics_and_grid_suite.json`.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_exp172() -> dict:
    print("=" * 80)
    print("EXP 172: NON-EQUILIBRIUM PROBABILITY CURRENT & ENTROPY PRODUCTION RATE")
    print("=" * 80)
    gpu = json.loads((ROOT / "data/ms408_colab_gpu_v750_physics_and_grid_suite.json").read_text(encoding="utf-8"))
    g172 = gpu["GPU_172_nonequilibrium_probability_current"]
    for name, v in g172.items():
        print(f"  {name:26s} | ExcessSigma={v['excess_entropy_production_sigma']:+.5f} (p={v['perm_p_200x']:.4f}) | Asym={v['net_current_asymmetry_ratio']:.3f} | 3-Cycles={v['n_positive_3cycles_top25']}")
    ms = g172["MS408_Voynich"]
    out = {
        "gpu_device": gpu["gpu_device"],
        "corpora": g172,
        "ms408_excess_sigma": ms["excess_entropy_production_sigma"],
        "ms408_sigma_perm_p": ms["perm_p_200x"],
        "ms408_asymmetry_ratio": ms["net_current_asymmetry_ratio"],
        "ms408_n_positive_3cycles": ms["n_positive_3cycles_top25"],
        "ms408_top5_cycles": ms["top5_3word_cycles"],
    }
    (ROOT / "results/exp172_nonequilibrium_probability_current.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp172()
