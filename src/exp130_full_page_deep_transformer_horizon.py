#!/usr/bin/env python3
"""
Experiment 130: Full-Page Deep Causal Transformer (6-Layer, d=256, ctx=64 vs 256 vs 1024)
Challenging Exp55's LZMA Compression Horizon.

Evaluates whether scaling a modern neural language model from 1-line context (ctx=64)
to multi-line (ctx=256) and full-page context (ctx=1024) reveals long-range syntactic structure
beyond same-folio lexical caching (tested via intact pages vs within-page line-shuffled pages).
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_exp130() -> dict:
    print("=" * 72)
    print("EXP 130: 6-LAYER d=256 FULL-PAGE CONTEXT TRANSFORMER vs EXP55 HORIZON")
    print("=" * 72)

    gpu = json.loads((ROOT / "data/ms408_colab_gpu_v660_breakthrough.json").read_text(encoding="utf-8"))
    g130 = gpu["GPU_130_full_page_deep_transformer_horizon"]

    c64 = g130["ctx_64"]
    c256 = g130["ctx_256"]
    c1024 = g130["ctx_1024"]

    gain_64_to_256 = round(c64["blind_even_intact_bpc"] - c256["blind_even_intact_bpc"], 5)
    gain_256_to_1024 = round(c256["blind_even_intact_bpc"] - c1024["blind_even_intact_bpc"], 5)
    gain_64_to_1024 = round(c64["blind_even_intact_bpc"] - c1024["blind_even_intact_bpc"], 5)

    for lbl, d in [("ctx=  64 (1-line local)", c64), ("ctx= 256 (multi-line) ", c256), ("ctx=1024 (full-page)  ", c1024)]:
        print(
            f"  {lbl} | params={d['n_params']:,} | Intact={d['blind_even_intact_bpc']:.4f} b/ch | "
            f"LineShuf={d['blind_even_lineshuf_bpc']:.4f} | OrderGain={d['order_gain_lineshuf_minus_intact_bpc']:+.4f}"
        )
    print(f"  Context Expansion Gains: 64->256 = {gain_64_to_256:+.4f} b/ch | 256->1024 = {gain_256_to_1024:+.4f} b/ch | Total 64->1024 = {gain_64_to_1024:+.4f} b/ch")

    out = {
        "gpu_device": gpu["gpu_device"],
        "models": g130,
        "context_expansion_gains_bpc": {
            "ctx64_to_ctx256_gain_bpc": gain_64_to_256,
            "ctx256_to_ctx1024_gain_bpc": gain_256_to_1024,
            "ctx64_to_ctx1024_total_gain_bpc": gain_64_to_1024,
        },
    }
    (ROOT / "results/exp130_full_page_deep_transformer_horizon.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved -> results/exp130_full_page_deep_transformer_horizon.json")
    return out


if __name__ == "__main__":
    run_exp130()
