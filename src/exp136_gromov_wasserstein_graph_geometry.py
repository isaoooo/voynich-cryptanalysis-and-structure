#!/usr/bin/env python3
"""
Experiment 136: Entropic Gromov-Wasserstein (GW) Optimal Transport Graph Geometry
Comparing MS 408's Currier-B Co-Occurrence Metric Space vs. Medieval Corpora & Shuffled Null.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_exp136() -> dict:
    print("=" * 72)
    print("EXP 136: GROMOV-WASSERSTEIN OPTIMAL TRANSPORT GRAPH GEOMETRY (GPU)")
    print("=" * 72)

    gpu = json.loads((ROOT / "data/ms408_colab_gpu_v670_suite.json").read_text(encoding="utf-8"))
    g = gpu["GPU_136_gromov_wasserstein_graph_geometry"]

    ranked = sorted(g.items(), key=lambda kv: kv[1]["gw_distance_vs_ms408"])
    for rk, (name, v) in enumerate(ranked, 1):
        print(f"  #{rk} {name:26s} | GW_dist = {v['gw_distance_vs_ms408']:.6f} (mean_D={v['mean_pairwise_dist']:.3f})")

    out = {
        "gpu_device": gpu["gpu_device"],
        "136_gromov_wasserstein_graph_geometry": g,
        "closest_corpus_by_gw": ranked[0][0],
    }
    (ROOT / "results/exp136_gromov_wasserstein_graph_geometry.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved -> results/exp136_gromov_wasserstein_graph_geometry.json")
    return out


if __name__ == "__main__":
    run_exp136()
