#!/usr/bin/env python3
"""
Experiment 161 (Final Capstone): Non-Linguistic Formal Grammar Diagnostics
(Nesting/Dyck Dependency, Self-Similarity Bar Periodicity, LZMA State Density)
& T=1.00 Unbiased Sampling Cross-Word Domino Audit.

161A: Directly compares MS 408 against Real Nottingham ABC Music, Real SMILES
      Chemistry, Real Medieval Gregorian GABC Neumes, and Real Macer Latin on
      long-range open->close nesting excess MI (d=2..4), SSM bar/refrain periodicity,
      and LZMA compressibility.
161B: Tests whether Exp158A's 1D-CNN AUROC=0.9927 was caused by temperature T=0.90
      sampling sharpness or a genuine cross-word domino KL divergence by comparing
      pure unbiased T=1.00 sampling (lam=0.00 and lam=0.15) vs T=0.90.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_exp161() -> dict:
    print("=" * 72)
    print("EXP 161: FORMAL GRAMMAR (NESTING/PERIODICITY) & T=1.00 DOMINO AUDIT")
    print("=" * 72)

    gpu = json.loads((ROOT / "data/ms408_colab_gpu_v720_final_capstone.json").read_text(encoding="utf-8"))
    g161 = dict(gpu["GPU_161_formal_grammar_and_temp1_audit"])
    # Use the v7.3.0 fixed random-pair denominator len(lsets[a] | lsets[b]) for 161A SSM_BarRatio
    v730_path = ROOT / "data/ms408_colab_gpu_v730_domino_and_fixes.json"
    if v730_path.is_file():
        g730 = json.loads(v730_path.read_text(encoding="utf-8"))
        if "exp161A_formal_grammar_fixed_rand_j" in g730:
            g161["161A_formal_grammar_diagnostics"] = g730["exp161A_formal_grammar_fixed_rand_j"]

    print("  [161A Formal Grammar Diagnostics]")
    for nm, v in g161["161A_formal_grammar_diagnostics"].items():
        print(f"    {nm:36s} | NestMI={v['mean_nesting_excess_mi_d2_4']:+.4f}b | SSM_Bar={v['ssm_bar_periodicity_ratio']:.2f}x | LZMA={v['lzma_bpc']:.3f}b | 3gDens={v['char3gram_state_density']:.4f}")

    print("\n  [161B Pure T=1.00 vs T=0.90 @P0-Conditioned kNN-LM + Domino KL]")
    for k, v in g161["161B_temp1_vs_temp09_domino_audit"].items():
        print(f"    {k:16s} | 1D-CNN AUROC={v['cnn_5fold_auroc']:.4f} | Cross-Word Domino KL={v['cross_word_domino_kl_bits']:.4f} bits")

    out = {
        "gpu_device": gpu["gpu_device"],
        **g161,
        "ms408_mean_nesting_mi": g161["161A_formal_grammar_diagnostics"]["MS408_Voynich"]["mean_nesting_excess_mi_d2_4"],
        "t100_lam015_cnn_auroc": g161["161B_temp1_vs_temp09_domino_audit"]["T1.00_lam0.15"]["cnn_5fold_auroc"],
        "t100_lam015_domino_kl": g161["161B_temp1_vs_temp09_domino_audit"]["T1.00_lam0.15"]["cross_word_domino_kl_bits"],
    }
    (ROOT / "results/exp161_formal_grammar_nesting_and_temp1_domino.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved -> results/exp161_formal_grammar_nesting_and_temp1_domino.json")
    return out


if __name__ == "__main__":
    run_exp161()
