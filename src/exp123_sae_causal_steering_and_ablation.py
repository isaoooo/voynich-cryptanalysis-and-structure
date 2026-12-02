#!/usr/bin/env python3
"""
Experiment 123: Causal Activation Steering & Feature Ablation on the `128 -> 512`
Transformer Sparse Autoencoder (`data/ms408_colab_gpu_sae_causal_steering.json`).

Moves mechanistic interpretability from **correlation** (`exp119`) to **causal intervention**:
  - [123A] **Causal Feature-Group Zero-Ablation**: Compares Blind Even-Quire `b/ch` degradation
           when zero-ablating `rel_pos`, `currier_B`, `ends_y_dy`, and `ends_m_g` SAE features
           vs. a size-matched `random_12_ctrl` feature group.
  - [123B] **Currier A -> B Causal Activation Steering**: Injects `+α * v_CurrierB` into Layer-2
           activations on Blind Even Currier-A lines and measures causal shifts in Currier-B
           characteristic suffix continuations (`P('d' | 'e')` and `P('y' | 'd')`, i.e., `-edy`!)
           vs. `-α` (Currier-A direction) and `random_ctrl`.
  - [123C] **`rel_pos` Line-End Causal Steering**: Injects `+α * v_rel_pos` into interior tokens
           and measures causal shifts in line-closing probabilities (`P('m')`, `P('\\n')`) vs.
           `-α` and `random_ctrl`.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_exp123() -> dict:
    print("=" * 72)
    print("EXP 123: CAUSAL ACTIVATION STEERING & FEATURE ABLATION ON GPU SAE")
    print("=" * 72)

    gpu = json.loads((ROOT / "data/ms408_colab_gpu_sae_causal_steering.json").read_text(encoding="utf-8"))
    ab = gpu["intervention_A_causal_sae_ablation"]
    sb = gpu["intervention_B_currierA_to_B_steering"]
    sp = gpu["intervention_C_rel_pos_line_end_steering"]

    # Compute causal steering lift ratios
    base_ed = sb["alpha_0_baseline"]["p_d_after_e"]
    pos_ed = sb["alpha_pos1_5_currierB"]["p_d_after_e"]
    neg_ed = sb["alpha_neg1_5_currierA"]["p_d_after_e"]
    rnd_ed = sb["alpha_pos1_5_random_ctrl"]["p_d_after_e"]

    base_m = sp["alpha_0_baseline"]["mean_p_m"]
    pos_m = sp["alpha_pos1_5_toward_line_end"]["mean_p_m"]
    neg_m = sp["alpha_neg1_5_toward_line_start"]["mean_p_m"]
    base_nl = sp["alpha_0_baseline"]["mean_p_newline"]
    pos_nl = sp["alpha_pos1_5_toward_line_end"]["mean_p_newline"]
    neg_nl = sp["alpha_neg1_5_toward_line_start"]["mean_p_newline"]

    print(f"\n[123A] Causal SAE Zero-Ablation (SAE Passthrough = {ab['sae_passthrough_bpc']:.4f} b/ch):")
    for k in ("ablate_rel_pos", "ablate_ends_y_dy", "ablate_currier_B", "ablate_ends_m_g", "ablate_random_12_ctrl"):
        d = ab[k]
        print(f"  {k:24s} (n={d['n_features_ablated']:2d}): Δbpc = {d['delta_bpc_vs_sae_passthrough']:+.5f} b/ch")

    print(f"\n[123B] Currier A -> B Causal Activation Steering on Blind Even Currier-A:")
    print(f"  P('d'|'e'): Base={base_ed:.4f} | +1.5*v_CurB={pos_ed:.4f} ({pos_ed/max(base_ed,1e-6):.2f}x) | -1.5*v_CurB={neg_ed:.4f} | Rand={rnd_ed:.4f}")
    print(f"  P('y'|'d'): Base={sb['alpha_0_baseline']['p_y_after_d']:.4f} | +1.5*v_CurB={sb['alpha_pos1_5_currierB']['p_y_after_d']:.4f} | -1.5*v_CurB={sb['alpha_neg1_5_currierA']['p_y_after_d']:.4f}")

    print(f"\n[123C] rel_pos Line-End Causal Activation Steering:")
    print(f"  P('m')  : Base={base_m:.5f} | +1.5*v_pos={pos_m:.5f} ({pos_m/max(base_m,1e-6):.2f}x) | -1.5*v_pos={neg_m:.5f}")
    print(f"  P('\\n') : Base={base_nl:.5f} | +1.5*v_pos={pos_nl:.5f} ({pos_nl/max(base_nl,1e-6):.2f}x) | -1.5*v_pos={neg_nl:.5f}")

    out = {
        "gpu_device": gpu["gpu_device"],
        "123A_causal_sae_ablation": ab,
        "123B_currierA_to_B_steering": {
            **sb,
            "currierB_ed_lift_ratio": round(pos_ed / max(base_ed, 1e-6), 3),
            "currierB_vs_neg_ed_ratio": round(pos_ed / max(neg_ed, 1e-6), 3),
        },
        "123C_rel_pos_line_end_steering": {
            **sp,
            "line_end_m_lift_ratio": round(pos_m / max(base_m, 1e-6), 3),
            "line_end_newline_lift_ratio": round(pos_nl / max(base_nl, 1e-6), 3),
        },
    }
    (ROOT / "results/exp123_sae_causal_steering_and_ablation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved -> results/exp123_sae_causal_steering_and_ablation.json")
    return out


if __name__ == "__main__":
    run_exp123()
