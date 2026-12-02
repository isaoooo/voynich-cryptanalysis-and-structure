#!/usr/bin/env python3
"""
Experiment 145: Meaning-Bearing vs. Structure-Matched Meaningless Discrimination Benchmark
(Leave-One-Corpus-Out Evaluation Beyond the 19 Structural Gates + Blind MS 408 Projection).

Tests whether genuine semantic corpora (medieval herbals, recipes, medical treatises,
encyclopedias) can be separated from structure-matched meaningless generators
(5-Slot Asemic, Pitman-Yor + Cache Asemic, Word-Shuffled Latin) under strict
Leave-One-Corpus-Out (LOCO) validation, and blindly projects Real MS 408 (All,
Currier A, Currier B) onto the learned Semantic-vs-Meaningless decision axis.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_exp145() -> dict:
    print("=" * 72)
    print("EXP 145: SEMANTIC VS STRUCTURE-MATCHED MEANINGLESS LOCO BENCHMARK")
    print("=" * 72)

    gpu = json.loads((ROOT / "data/ms408_colab_gpu_v690_suite.json").read_text(encoding="utf-8"))
    g145 = gpu["GPU_145_semantic_vs_asemic_loco"]

    print(f"  [145A LOCO Semantic vs Meaningless AUROC] = {g145['loco_auroc']:.4f}")
    for cname, v in sorted(g145["per_corpus_loco"].items(), key=lambda kv: -kv[1]["mean_semantic_prob"]):
        tag = "SEMANTIC   " if v["true_label"] == 1 else "MEANINGLESS"
        print(f"    {cname:38s} [{tag}] -> LOCO P(semantic) = {v['mean_semantic_prob']:.4f} (n={v['n_folios']})")

    proj = g145["ms408_blind_even_projection"]
    print(f"\n  [145B Blind MS 408 Even-Quire Projection]")
    print(f"    All Blind Even (n={proj['n_even_folios']}): P(semantic) = {proj['all_mean_p_semantic']:.4f} +/- {proj['all_std']:.4f}")
    print(f"    Currier A: P(semantic) = {proj['currier_a_mean_p_semantic']} | Currier B: P(semantic) = {proj['currier_b_mean_p_semantic']}")

    out = {
        "gpu_device": gpu["gpu_device"],
        "145A_loco_semantic_vs_meaningless_auroc": g145["loco_auroc"],
        "145A_per_corpus_loco": g145["per_corpus_loco"],
        "145B_ms408_blind_even_projection": proj,
        "interpretation_note": (
            "Measures where MS 408 falls on an alphabet-agnostic distributional axis separating "
            "authentic semantic texts from structure-matched meaningless generators; this is a "
            "distributional diagnostic and NOT a plaintext decipherment proof."
        ),
    }
    (ROOT / "results/exp145_semantic_vs_meaningless_loco_benchmark.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved -> results/exp145_semantic_vs_meaningless_loco_benchmark.json")
    return out


if __name__ == "__main__":
    run_exp145()
