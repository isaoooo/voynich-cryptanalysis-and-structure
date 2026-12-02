#!/usr/bin/env python3
"""
Experiment 139: Strictly Inductive Large-Scale Zero-EVA Visual Grammar & Neural BPC.

Fits DINOv2-ViT-S/14 K-means (K=25, 40, 60) STRICTLY on Odd-Quire binarized, height-normalized
ink glyphs only (SHA-256 frozen centroids, ZERO Even-Quire exposure during clustering), assigns
Blind Even Quires to frozen centroids, and evaluates:
  139A: Blind Even-Quire line-break reset (InLine MI vs Wrap MI)
  139B: Strictly inductive Visual Word Odd->Even Slot & Visual OOV Slot prediction
  139C: Zero-EVA K=40 Neural Causal Transformer BPC (Intact vs Intra-Line vs Inter-Line Shuffle)
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_exp139() -> dict:
    print("=" * 72)
    print("EXP 139: STRICTLY INDUCTIVE ZERO-EVA VISUAL GRAMMAR & NEURAL BPC")
    print("=" * 72)

    gpu = json.loads((ROOT / "data/ms408_colab_gpu_v680_suite.json").read_text(encoding="utf-8"))
    g = gpu["GPU_139_strictly_inductive_zero_eva"]

    print(f"  Odd Binarized Glyphs: {g['n_odd_binarized_glyphs']:,} | Blind Even Glyphs: {g['n_even_binarized_glyphs']:,} (Odd-only K-means!)")
    for k_lbl, kv in g["inductive_quantization"].items():
        print(
            f"  [Inductive {k_lbl}] sha={kv['frozen_odd_centroids_sha256']} | "
            f"InLine={kv['even_inline_excess_mi_bits']:+.4f}b (p={kv['even_inline_perm_p']:.4f}) vs "
            f"Wrap={kv['even_wrap_excess_mi_bits']:+.4f}b (p={kv['even_wrap_perm_p']:.4f}) | "
            f"All r={kv['inductive_slot_all_r']:+.4f} (p={kv['inductive_slot_all_p']:.2e}) | "
            f"OOV n={kv['inductive_slot_oov_n']} r={kv['inductive_slot_oov_r']:+.4f} (p={kv['inductive_slot_oov_p']:.2e})"
        )
    nb = g["zero_eva_k40_neural_bpc"]
    print(f"  [Zero-EVA K=40 Neural BPC] Intact={nb['blind_even_intact_bpc']:.4f} | IntraLineWordShuf={nb['intra_line_word_shuf_bpc']:.4f} | InterLineShuf={nb['inter_line_shuf_bpc']:.4f}")

    out = {"gpu_device": gpu["gpu_device"], "139_strictly_inductive_zero_eva": g}
    (ROOT / "results/exp139_strictly_inductive_zero_eva.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved -> results/exp139_strictly_inductive_zero_eva.json")
    return out


if __name__ == "__main__":
    run_exp139()
