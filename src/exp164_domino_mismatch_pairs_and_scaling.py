#!/usr/bin/env python3
"""
Experiment 164: Direct Top-20 Cross-Word Domino Mismatch Pair Audit &
300 -> 1,200 Step / 4-Layer -> 6-Layer Scaling Under Pure Unbiased T = 1.00 Sampling (v7.3.0).

Consumes GPU outputs from `data/ms408_colab_gpu_v730_domino_and_fixes.json` and
summarizes whether Exp161B's `T = 1.00` domino residual (`KL = 0.1604b`, CNN `AUROC = 0.974`)
was due to 300-step under-training or specific cross-word `(prev_last, next_first)` constraints.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_exp164() -> dict:
    print("=" * 80)
    print("EXP 164: TOP-20 DOMINO MISMATCH PAIRS & 300->1200 STEP SCALING (T=1.00)")
    print("=" * 80)
    gpu = json.loads((ROOT / "data/ms408_colab_gpu_v730_domino_and_fixes.json").read_text(encoding="utf-8"))
    g164 = gpu["exp164_domino_pairs_and_scaling"]

    for name, v in g164.items():
        top5 = ", ".join(f"{d['pair']}({d['real_prob_pct']:.2f}% vs {d['syn_prob_pct']:.2f}%)" for d in v["top20_domino_mismatch_pairs"][:5])
        print(f"  {name:20s} | Even BPC={v['val_even_bpc']:.4f} | CNN AUROC={v['cnn_5fold_auroc']:.4f} | Domino KL={v['cross_word_domino_kl_bits']:.4f}b")
        print(f"    Top-5 KL pairs: {top5}")

    base = g164["L4_300steps_T1.00"]
    long4 = g164["L4_1200steps_T1.00"]
    deep6 = g164["L6_1200steps_T1.00"]
    best_model = min(g164.items(), key=lambda kv: kv[1]["cross_word_domino_kl_bits"])

    out = {
        "gpu_device": gpu["gpu_device"],
        "models": g164,
        "l4_300_domino_kl": base["cross_word_domino_kl_bits"],
        "l4_1200_domino_kl": long4["cross_word_domino_kl_bits"],
        "l6_1200_domino_kl": deep6["cross_word_domino_kl_bits"],
        "l4_300_cnn_auroc": base["cnn_5fold_auroc"],
        "l4_1200_cnn_auroc": long4["cnn_5fold_auroc"],
        "l6_1200_cnn_auroc": deep6["cnn_5fold_auroc"],
        "kl_reduction_300_to_1200_pct": round(100.0 * (base["cross_word_domino_kl_bits"] - best_model[1]["cross_word_domino_kl_bits"]) / max(base["cross_word_domino_kl_bits"], 1e-6), 1),
        "best_domino_model": best_model[0],
        "best_domino_kl_bits": best_model[1]["cross_word_domino_kl_bits"],
        "top5_residual_pairs_best_model": best_model[1]["top20_domino_mismatch_pairs"][:5],
    }
    (ROOT / "results/exp164_domino_mismatch_pairs_and_scaling.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Best model: {out['best_domino_model']} (KL={out['best_domino_kl_bits']:.4f}b, -{out['kl_reduction_300_to_1200_pct']}% vs 300 steps)")
    return out


if __name__ == "__main__":
    run_exp164()
