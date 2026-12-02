#!/usr/bin/env python3
"""
Experiment 178: Experimental Manuscript Genesis — 4-Workshop Manufacturing Fingerprint Showdown
& Evolutionary Scribe Search on Blind Locked-Test Quires (v7.6.0).

Consumes GPU results from `data/ms408_colab_gpu_v760_ecc_and_genesis_suite.json`.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_exp178() -> dict:
    print("=" * 80)
    print("EXP 178: EXPERIMENTAL MANUSCRIPT GENESIS — 4-WORKSHOP BLIND SHOWDOWN")
    print("=" * 80)
    gpu = json.loads((ROOT / "data/ms408_colab_gpu_v760_ecc_and_genesis_suite.json").read_text(encoding="utf-8"))
    g178 = gpu["GPU_178_manuscript_genesis_4workshops"]
    for name, v in g178["workshops"].items():
        print(f"  {name:44s} | Locked 9D Dist={v['locked_test_9d_fingerprint_dist']:.3f} | CNN AUROC={v['locked_test_1d_cnn_auroc']:.4f}")
    out = {
        "gpu_device": gpu["gpu_device"],
        **g178,
    }
    (ROOT / "results/exp178_manuscript_genesis_4workshops.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp178()
