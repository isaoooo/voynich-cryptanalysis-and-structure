#!/usr/bin/env python3
"""
Experiment 176: Coding Theory — Error-Correcting Code (ECC) Audit of MS 408 vs. Controls (v7.6.0).

Consumes GPU bidirectional masked character Transformer results from
`data/ms408_colab_gpu_v760_ecc_and_genesis_suite.json`.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_exp176() -> dict:
    print("=" * 80)
    print("EXP 176: CODING THEORY — ERROR-CORRECTING CODE (ECC) AUDIT")
    print("=" * 80)
    gpu = json.loads((ROOT / "data/ms408_colab_gpu_v760_ecc_and_genesis_suite.json").read_text(encoding="utf-8"))
    g176 = gpu["GPU_176_error_correcting_code_audit"]
    for name, v in g176.items():
        print(f"  {name:26s} | Erasure Top1={v['erasure_top1_recovery_pct']:5.2f}% | BlindSub Detect={v['blind_sub_error_detection_pct']:5.2f}% Corr={v['blind_sub_full_correction_pct']:5.2f}% | InvalidCodeword={v['lexical_invalid_codeword_detect_pct']:5.2f}%")
    ms = g176["MS408_Voynich"]
    mac = g176["Macer_Latin_Inflected"]
    out = {
        "gpu_device": gpu["gpu_device"],
        "corpora": g176,
        "ms408_erasure_top1_pct": ms["erasure_top1_recovery_pct"],
        "macer_erasure_top1_pct": mac["erasure_top1_recovery_pct"],
        "ms408_blind_sub_detect_pct": ms["blind_sub_error_detection_pct"],
        "ms408_blind_sub_correct_pct": ms["blind_sub_full_correction_pct"],
        "macer_blind_sub_correct_pct": mac["blind_sub_full_correction_pct"],
        "ms408_invalid_codeword_detect_pct": ms["lexical_invalid_codeword_detect_pct"],
    }
    (ROOT / "results/exp176_error_correcting_code_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp176()
