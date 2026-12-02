#!/usr/bin/env python3
"""
Experiment 169: Algorithmic Discovery — Minimal Discrete Probabilistic Finite-State Transducer (PFST)
(S = 4, 8, 12, 16 Explicit States) vs. Adversarial 1D-CNN Critic (v7.4.0).

Consumes GPU exact-forward-algorithm PFST results from `data/ms408_colab_gpu_v740_unconventional_suite.json`
to bound how few explicit discrete states capture MS 408's character BPC vs. 1D-CNN realism.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_exp169() -> dict:
    print("=" * 80)
    print("EXP 169: MINIMAL DISCRETE PFST DISCOVERY (S = 4, 8, 12, 16 STATES)")
    print("=" * 80)
    gpu = json.loads((ROOT / "data/ms408_colab_gpu_v740_unconventional_suite.json").read_text(encoding="utf-8"))
    g169 = gpu["GPU_169_minimal_discrete_pfst"]
    for k, v in g169.items():
        print(f"  {k:8s} ({v['n_explicit_params']:3d} params) | Even BPC={v['val_even_bpc']:.4f} | CNN AUROC={v['cnn_5fold_auroc']:.4f} | Domino KL={v['cross_word_domino_kl_bits']:.4f}b")
    s16 = g169["PFST_S16"]
    out = {
        "gpu_device": gpu["gpu_device"],
        "pfst_models": g169,
        "s16_even_bpc": s16["val_even_bpc"],
        "s16_cnn_auroc": s16["cnn_5fold_auroc"],
        "s16_domino_kl_bits": s16["cross_word_domino_kl_bits"],
        "s16_n_explicit_params": s16["n_explicit_params"],
    }
    (ROOT / "results/exp169_minimal_discrete_pfst_discovery.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp169()
