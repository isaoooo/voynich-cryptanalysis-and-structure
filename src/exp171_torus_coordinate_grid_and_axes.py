#!/usr/bin/env python3
"""
Experiment 171: 2D Torus Coordinate Grid Discreteness & Orthogonal Axis Semantics (v7.5.0).

Consumes GPU torus-coordinate outputs from `data/ms408_colab_gpu_v750_physics_and_grid_suite.json`
to test whether MS 408's low-stress 2D torus coordinates snap onto a discrete K1 x K2 lookup grid
and whether the two circular axes align with line position, Currier dialect, word length, or endings.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_exp171() -> dict:
    print("=" * 80)
    print("EXP 171: 2D TORUS COORDINATE GRID DISCRETENESS & AXIS SEMANTICS")
    print("=" * 80)
    gpu = json.loads((ROOT / "data/ms408_colab_gpu_v750_physics_and_grid_suite.json").read_text(encoding="utf-8"))
    g171 = gpu["GPU_171_torus_grid_and_axes"]
    for name, v in g171.items():
        print(f"  {name:26s} | T2={v['t2_stress']:.4f} | GridR={v['mean_grid_harmonic_R']:.4f} (null={v['uniform_null_mean_R']:.4f}, p={v['grid_discreteness_perm_p']:.4f}, k={v['axis1_best_k']}x{v['axis2_best_k']})")
    ms = g171["MS408_Voynich"]
    sem = ms["ms408_axis_semantics"]
    best_sem = max(sem.items(), key=lambda kv: kv[1]["R"])
    print(f"  MS 408 strongest circular-linear axis link: {best_sem[0]} R={best_sem[1]['R']:.4f} (p={best_sem[1]['p']:.4f})")
    out = {
        "gpu_device": gpu["gpu_device"],
        "corpora": g171,
        "ms408_grid_harmonic_R": ms["mean_grid_harmonic_R"],
        "ms408_grid_perm_p": ms["grid_discreteness_perm_p"],
        "ms408_strongest_axis_feature": best_sem[0],
        "ms408_strongest_axis_R": best_sem[1]["R"],
        "ms408_strongest_axis_p": best_sem[1]["p"],
    }
    (ROOT / "results/exp171_torus_coordinate_grid_and_axes.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp171()
