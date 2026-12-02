#!/usr/bin/env python3
"""
Experiment 173: Signal Processing — Modulation Spectrum (PSD) & DFA Hurst Exponent (v7.5.0).

Consumes GPU results from `data/ms408_colab_gpu_v750_physics_and_grid_suite.json`.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_exp173() -> dict:
    print("=" * 80)
    print("EXP 173: MODULATION SPECTRUM (PSD) & DFA HURST EXPONENT")
    print("=" * 80)
    gpu = json.loads((ROOT / "data/ms408_colab_gpu_v750_physics_and_grid_suite.json").read_text(encoding="utf-8"))
    g173 = gpu["GPU_173_modulation_spectrum_and_hurst"]
    for name, v in g173.items():
        print(f"  {name:26s} | H_wlen={v['hurst_word_len_dfa']:.4f} | H_surp={v['hurst_char_surprisal_dfa']:.4f} | PSD_Peak={v['psd_peak_to_mean_ratio']:6.2f}x | LF/HF={v['psd_low_to_high_freq_ratio']:.3f}")
    ms = g173["MS408_Voynich"]
    out = {
        "gpu_device": gpu["gpu_device"],
        "corpora": g173,
        "ms408_hurst_word_len": ms["hurst_word_len_dfa"],
        "ms408_hurst_char_surprisal": ms["hurst_char_surprisal_dfa"],
        "ms408_psd_peak_ratio": ms["psd_peak_to_mean_ratio"],
        "ms408_lf_hf_ratio": ms["psd_low_to_high_freq_ratio"],
    }
    (ROOT / "results/exp173_modulation_spectrum_and_hurst.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp173()
