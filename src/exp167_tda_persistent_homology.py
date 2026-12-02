#!/usr/bin/env python3
"""
Experiment 167: Topological Data Analysis (TDA — Exact Vietoris-Rips Persistent Homology H0 / H1) (v7.4.0).

Consumes GPU/ripser persistence diagram summaries from `data/ms408_colab_gpu_v740_unconventional_suite.json`
comparing 1D topological loop lifetimes (beta_1) across MS 408, Real Nottingham ABC Music,
Real SMILES Chemistry, and Macer Latin.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_exp167() -> dict:
    print("=" * 80)
    print("EXP 167: TOPOLOGICAL DATA ANALYSIS (PERSISTENT HOMOLOGY H0 / H1)")
    print("=" * 80)
    gpu = json.loads((ROOT / "data/ms408_colab_gpu_v740_unconventional_suite.json").read_text(encoding="utf-8"))
    g167 = gpu["GPU_167_tda_persistent_homology"]
    for k, v in g167.items():
        print(f"  {k:28s} | H1_loops={v['n_h1_loops_total']:3d} | Long(>0.08)={v['n_h1_long_loops_gt_008']:2d} | MaxH1={v['h1_max_persistence']:.4f} | H1/H0={v['h1_to_h0_persistence_ratio']:.4f}")
    ranked = sorted(g167.items(), key=lambda kv: -kv[1]["h1_to_h0_persistence_ratio"])
    out = {
        "gpu_device": gpu["gpu_device"],
        "tda_by_corpus": g167,
        "highest_h1_loop_corpus": ranked[0][0],
        "ms408_h1_to_h0_ratio": g167["MS408_Voynich"]["h1_to_h0_persistence_ratio"],
        "abc_h1_to_h0_ratio": g167["Real_Nottingham_ABC_Music"]["h1_to_h0_persistence_ratio"],
        "ms408_max_h1": g167["MS408_Voynich"]["h1_max_persistence"],
    }
    (ROOT / "results/exp167_tda_persistent_homology.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp167()
