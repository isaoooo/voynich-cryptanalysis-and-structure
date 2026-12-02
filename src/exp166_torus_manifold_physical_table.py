#!/usr/bin/env python3
"""
Experiment 166: Differentiable 2D Torus (T^2) & Circle (S^1) Physical-Table Embedding (v7.4.0).

Consumes GPU manifold-optimization results from `data/ms408_colab_gpu_v740_unconventional_suite.json`
comparing how cleanly MS 408's word-boundary affinity graph folds onto S^1, R^2, and T^2
versus Real Nottingham ABC Music, Real SMILES Chemistry, and Macer Latin.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_exp166() -> dict:
    print("=" * 80)
    print("EXP 166: DIFFERENTIABLE 2D TORUS (T^2) / CIRCLE (S^1) PHYSICAL TABLE EMBEDDING")
    print("=" * 80)
    gpu = json.loads((ROOT / "data/ms408_colab_gpu_v740_unconventional_suite.json").read_text(encoding="utf-8"))
    g166 = gpu["GPU_166_torus_manifold_embedding"]
    ranked = sorted(
        [{"corpus": k, "t2_stress": v["T2_Torus"]["weighted_stress"], "t2_r": v["T2_Torus"]["dist_pearson_r"],
          "r2_stress": v["R2_Plane"]["weighted_stress"], "s1_stress": v["S1_Circle"]["weighted_stress"]}
         for k, v in g166.items()],
        key=lambda d: d["t2_stress"],
    )
    for rk, it in enumerate(ranked, 1):
        print(f"  #{rk} {it['corpus']:28s} | T2 Stress={it['t2_stress']:.4f} (r={it['t2_r']:+.3f}) | R2={it['r2_stress']:.4f} | S1={it['s1_stress']:.4f}")
    ms = g166["MS408_Voynich"]["T2_Torus"]["weighted_stress"]
    mac = g166["Macer_Latin_Inflected"]["T2_Torus"]["weighted_stress"]
    out = {
        "gpu_device": gpu["gpu_device"],
        "manifolds": g166,
        "ranked_by_t2_stress": ranked,
        "lowest_t2_stress_corpus": ranked[0]["corpus"],
        "ms408_t2_stress": ms,
        "macer_t2_stress": mac,
        "ms408_stress_reduction_vs_latin_pct": round(100.0 * (mac - ms) / max(mac, 1e-6), 1),
    }
    (ROOT / "results/exp166_torus_manifold_physical_table.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp166()
