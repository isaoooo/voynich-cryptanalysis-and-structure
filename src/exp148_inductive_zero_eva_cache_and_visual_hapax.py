#!/usr/bin/env python3
"""
Experiment 148: Strictly Inductive Zero-EVA Within-Folio Working-Memory Cache Decay
(Lag 1..12) & Visual Folio Hapax Novelty — Completing the 3-Pillar Pixel-Only Proof.

Uses strictly Odd-only frozen DINOv2 K=40 centroids (zero human EVA transcription,
zero Even-page leakage) to test whether MS 408's third core pillar — within-folio
working-memory lexical cache decay (Lag 1 > Lag 10 > Cross-Folio) and folio-specific
hapax novelty — reproduces directly on raw binarized manuscript pixels.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_exp148() -> dict:
    print("=" * 72)
    print("EXP 148: STRICTLY INDUCTIVE ZERO-EVA CACHE DECAY & VISUAL FOLIO HAPAX")
    print("=" * 72)

    gpu = json.loads((ROOT / "data/ms408_colab_gpu_v690_suite.json").read_text(encoding="utf-8"))
    g148 = gpu["GPU_148_inductive_zero_eva_cache_and_hapax"]

    lags = g148["lag_jaccard_by_line_distance"]
    print(f"  Odd-only fit glyphs: {g148['n_odd_glyphs_fit']} (SHA-256={g148['odd_frozen_k40_centroid_sha256_16']}) -> {g148['n_blind_even_pages']} Blind Even pages")
    print(f"  Zero-EVA Lag Jaccard: Lag1={lags.get('lag_1', 0):.5f} | Lag2={lags.get('lag_2', 0):.5f} | Lag6={lags.get('lag_6', 0):.5f} | Lag10={lags.get('lag_10', 0):.5f} | Cross-Folio={g148['cross_folio_baseline_jaccard']:.5f}")
    print(f"  Mann-Whitney p(Lag1 > Cross-Folio) = {g148['p_lag1_gt_cross_folio']:.2e} | p(Lag1 > Lag10) = {g148['p_lag1_gt_lag10']:.4f} | Half-Life = {g148['estimated_half_life_lines']} lines")
    print(f"  Zero-EVA Visual Hapax Ratio: Observed = {g148['visual_folio_hapax_mean']:.4f} vs Cross-Page Null = {g148['cross_page_null_hapax_mean']:.4f}")

    out = {
        "gpu_device": gpu["gpu_device"],
        "148_inductive_zero_eva_cache_and_hapax": g148,
        "p_lag1_gt_cross_folio": g148["p_lag1_gt_cross_folio"],
        "lag1_over_cross_ratio": round(lags.get("lag_1", 0.0) / max(g148["cross_folio_baseline_jaccard"], 1e-6), 3),
    }
    (ROOT / "results/exp148_inductive_zero_eva_cache_and_visual_hapax.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved -> results/exp148_inductive_zero_eva_cache_and_visual_hapax.json")
    return out


if __name__ == "__main__":
    run_exp148()
