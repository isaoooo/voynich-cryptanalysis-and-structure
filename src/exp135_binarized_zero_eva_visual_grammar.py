#!/usr/bin/env python3
"""
Experiment 135: Strictly Binarized & Height-Normalized Zero-EVA Visual Grammar & OOV
(DINOv2-ViT-S/14 on pure black-on-white height-normalized ink glyphs from Yale Beinecke MS 408 PDF).

Physically eliminates illumination, parchment tint, and line-height continuity leaks, then tests:
  135A: Mid-paragraph line-break reset directly on binarized visual glyph sequences (K=40)
  135B: Zero-EVA Visual Morphology -> Blind Odd-to-Even Slot Prediction (All & Visual OOV words)
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_exp135() -> dict:
    print("=" * 72)
    print("EXP 135: BINARIZED & HEIGHT-NORMALIZED ZERO-EVA VISUAL GRAMMAR & OOV")
    print("=" * 72)

    gpu = json.loads((ROOT / "data/ms408_colab_gpu_v670_suite.json").read_text(encoding="utf-8"))
    g = gpu["GPU_135_binarized_zero_eva_visual_grammar"]

    print(f"  Binarized Ink Glyphs: {g['n_binarized_glyphs']:,} across {g['n_folios']} folios (K={g['K']}, ZERO EVA text!)")
    print(f"  [135A] Line-Break Reset: InLine MI={g['within_line_excess_mi_bits']:+.4f}b (p={g['within_line_perm_p']:.4f}) | Wrap MI={g['line_wrap_excess_mi_bits']:+.4f}b (p={g['line_wrap_perm_p']:.4f}) | Retention={g['wrap_retention_pct']:.1f}%")
    print(f"  [135B] Visual Slot Odd->Even: All n={g['visual_slot_all_even_n']:,}: r={g['visual_slot_all_even_r']:+.4f} (p={g['visual_slot_all_even_p']:.2e}) | Visual OOV n={g['visual_slot_oov_even_n']:,}: r={g['visual_slot_oov_even_r']:+.4f} (p={g['visual_slot_oov_even_p']:.2e})")

    out = {"gpu_device": gpu["gpu_device"], "135_binarized_zero_eva_visual_grammar": g}
    (ROOT / "results/exp135_binarized_zero_eva_visual_grammar.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved -> results/exp135_binarized_zero_eva_visual_grammar.json")
    return out


if __name__ == "__main__":
    run_exp135()
