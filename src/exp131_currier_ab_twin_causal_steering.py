#!/usr/bin/env python3
"""
Experiment 131: Word-Level Currier A -> B Causal Steering onto Odd-Learned Lag-2 Twin Pairs.

Tests whether adding a single linear Currier-B activation vector (+2.0 * v_CurB) inside a
3-layer word-level Causal Transformer selectively lifts the log-probability of the exact
paired Currier-B Lag-2 twin over frequency-matched non-twin Currier-B words on Blind Even
Currier-A contexts.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_exp131() -> dict:
    print("=" * 72)
    print("EXP 131: WORD-LEVEL CURRIER A -> B CAUSAL STEERING ONTO LAG-2 TWINS")
    print("=" * 72)

    gpu = json.loads((ROOT / "data/ms408_colab_gpu_v660_breakthrough.json").read_text(encoding="utf-8"))
    g131 = gpu["GPU_131_currier_ab_twin_causal_steering"]

    b0 = g131["alpha_0_base"]
    p2 = g131["alpha_pos2_currierB"]
    n2 = g131["alpha_neg2_currierA"]
    rd = g131["alpha_pos2_random_ctrl"]

    print(f"  Odd Lag-2 Twin Pairs: {g131['n_odd_twin_pairs']} | Blind Even Currier-A Eval Positions: {g131['n_blind_even_eval_positions']}")
    print(f"  Base (alpha=0)     : Twin={b0['twin_logp']:.4f} | NonTwin={b0['nontwin_b_logp']:.4f} | Margin={b0['twin_minus_nontwin']:+.4f}")
    print(f"  +2.0 * v_CurB      : Twin={p2['twin_logp']:.4f} | NonTwin={p2['nontwin_b_logp']:.4f} | Margin={p2['twin_minus_nontwin']:+.4f} (Specific Twin Lift={p2['specific_twin_lift']:+.4f})")
    print(f"  -2.0 * v_CurA      : Twin={n2['twin_logp']:.4f} | NonTwin={n2['nontwin_b_logp']:.4f} | Margin={n2['twin_minus_nontwin']:+.4f}")
    print(f"  +2.0 * Random Ctrl : Twin={rd['twin_logp']:.4f} | NonTwin={rd['nontwin_b_logp']:.4f} | Margin={rd['twin_minus_nontwin']:+.4f}")

    out = {
        "gpu_device": gpu["gpu_device"],
        "131_word_level_currier_ab_twin_steering": g131,
    }
    (ROOT / "results/exp131_currier_ab_twin_causal_steering.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved -> results/exp131_currier_ab_twin_causal_steering.json")
    return out


if __name__ == "__main__":
    run_exp131()
