#!/usr/bin/env python3
"""
Experiment 137: Single RoPE Causal Transformer (4L d=192) Inference-Window Scaling
W in {16, 32, 64, 128, 256, 512, 1024} (Zero Training-Budget Confound).

Resolves Exp130's training-budget confound by training ONE single RoPE Transformer on Odd Quires
and measuring Blind Even-Quire BPC across sliding inference attention windows W=16..1024.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_exp137() -> dict:
    print("=" * 72)
    print("EXP 137: SINGLE ROPE TRANSFORMER INFERENCE-WINDOW SCALING (W=16..1024)")
    print("=" * 72)

    gpu = json.loads((ROOT / "data/ms408_colab_gpu_v670_suite.json").read_text(encoding="utf-8"))
    g = gpu["GPU_137_rope_single_model_window_scaling"]
    wb = g["window_bpc"]
    for k, v in wb.items():
        print(f"  {k:6s} -> Blind Even BPC = {v:.5f} b/ch")

    g_16_to_64 = round(wb["W=16"] - wb["W=64"], 5)
    g_64_to_512 = round(wb["W=64"] - wb["W=512"], 5)
    g_512_to_1024 = round(wb["W=512"] - wb["W=1024"], 5)
    print(f"  Marginal Gains: 16->64 = {g_16_to_64:+.5f} | 64->512 = {g_64_to_512:+.5f} | 512->1024 (RoPE extrapolation beyond ctx=512) = {g_512_to_1024:+.5f} b/ch")

    out = {
        "gpu_device": gpu["gpu_device"],
        "n_params": g["n_params"],
        "train_ctx_len": 512,
        "window_bpc": wb,
        "marginal_gains_bpc": {
            "W16_to_W64": g_16_to_64,
            "W64_to_W512": g_64_to_512,
            "W512_to_W1024_extrapolation_beyond_train_ctx": g_512_to_1024,
        },
    }
    (ROOT / "results/exp137_rope_single_model_window_scaling.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved -> results/exp137_rope_single_model_window_scaling.json")
    return out


if __name__ == "__main__":
    run_exp137()
