#!/usr/bin/env python3
"""
Experiment 156 (Phase 8): Padding-Free HierLineVAE Audit & Strictly Causal
Hierarchical Line+Folio VAE `P(x_t | x_<t, z_prev_line, z_folio_past)` on Locked Test.

Fixes both Exp151 caveats:
  1. Strictly masks padding (`ignore_index=PAD_ID`), dividing ONLY by exact real target chars.
  2. Builds vocabulary strictly on TRAIN_Q ONLY (zero Locked-Test vocab leakage).
  3. Compares non-causal reconstruction ELBO vs. strictly CAUSAL past-line+folio latent
     prediction against a matched line-only causal GRU on identical Locked-Test characters,
     and probes whether causal `z_past` blindly encodes Currier A/B dialect.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_exp156() -> dict:
    print("=" * 72)
    print("EXP 156 (PHASE 8): PADDING-FREE AUDIT & STRICTLY CAUSAL HIERARCHICAL VAE")
    print("=" * 72)

    gpu = json.loads((ROOT / "data/ms408_colab_gpu_v710_phase8_suite.json").read_text(encoding="utf-8"))
    g = gpu["GPU_156_causal_hier_vae_and_padding_fix"]
    print(f"  [156A Padding-Free Audit] Non-Causal HierVAE (Real Chars Only): ELBO={g['noncausal_hier_vae_padding_free_elbo_bpc']:.4f} b/ch (Rec={g['noncausal_hier_vae_padding_free_rec_bpc']:.4f}) [correcting Exp151 padded 1.7296]")
    print(f"  [156B Strictly Causal]    Line-Only GRU={g['causal_line_only_baseline_bpc']:.4f} vs Causal HierVAE ({g['causal_hier_vae_best_cfg']})={g['causal_hier_vae_locked_test_bpc']:.4f} (Gain={g['causal_hier_gain_over_line_only_bpc']:+.4f} b/ch)")
    print(f"  [156C Causal z Probe]     Blind Locked-Test Currier A/B AUROC from past-line z = {g['causal_z_blind_currier_ab_auroc']:.4f}")

    out = {"gpu_device": gpu["gpu_device"], **g}
    (ROOT / "results/exp156_causal_hierarchical_vae_and_padding_fix.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved -> results/exp156_causal_hierarchical_vae_and_padding_fix.json")
    return out


if __name__ == "__main__":
    run_exp156()
