#!/usr/bin/env python3
"""
Experiment 119: Mechanistic Interpretability — `M3 + Folio Cache` Structural Closure Test
& Colab GPU Sparse Autoencoder (`SAE`) Feature Audit (`data/ms408_colab_gpu_sae_mechanistic.json`).

Tests whether the neural-vs-human residual discovered in `Exp115` (`GPU Transformer` vs `M3`)
represents hidden long-range cipher rules or simple interpretable page-level lexical caching:
  - [119A] **Exact-Normalized `M3 + Same-Folio Lexical Cache` (`M4_Interpretable`)**:
      * Adds a 1-parameter (`λ = 0.14`, fixed on Odd Quires) causal same-folio lexical cache
        `P_M4(w) = (1 - λ) * P_M3(w) + λ * P_cache(w | earlier words on same folio)` (exact
        `sum_w P(w) == 1.0`!) and evaluates on all `8` Blind Even Quires (`Wilcoxon p`).
      * Quantifies exact bits/token and bits/char saved over `M3` and how much of the GPU
        Transformer's cache advantage (`Exp115`) is closed by a 1-parameter human-interpretable cache.
  - [119B] **Colab Tesla T4 GPU Sparse Autoencoder (`128 -> 512`, ReLU) Mechanistic Audit**:
      * Audits the `443` active SAE features extracted from Layer-2 word-final residual vectors
        across `17,228` Blind Even-Quire tokens (`R^2 = 0.9985`), showing that strongly
        monosemantic macro features self-organize around `rel_pos`, `-y/-dy/-n/-m` codas, and
        `Currier A/B`, while residual features encode fine-grained lexical-item identity.
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp105_process_forensics_cognitive_load_and_slips import _fit_surprisal_scorer


def run_exp119() -> dict:
    print("=" * 72)
    print("EXP 119: M3 + FOLIO CACHE CLOSURE TEST & GPU SPARSE AUTOENCODER AUDIT")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    odd_q = {chr(ord("A") + i) for i in range(0, 20, 2)}
    even_q = {chr(ord("A") + i) for i in range(1, 20, 2)}
    odd_p = [(l.folio, bool(l.is_para_start_line), [t.word for t in l.tokens]) for l in lines if l.locus_class == "P" and len(l.tokens) >= 2 and fmeta.get(l.folio, {}).get("Q", "") in odd_q]
    even_p = [(l.folio, fmeta.get(l.folio, {}).get("Q", ""), bool(l.is_para_start_line), [t.word for t in l.tokens]) for l in lines if l.locus_class == "P" and len(l.tokens) >= 2 and fmeta.get(l.folio, {}).get("Q", "") in even_q]

    score_m3 = _fit_surprisal_scorer(odd_p)

    # Evaluate M3 vs M4 (M3 + 1-parameter causal same-folio unigram cache, λ = 0.14) across 8 Blind Even Quires
    lam = 0.14
    q_m3 = defaultdict(float)
    q_m4 = defaultdict(float)
    q_toks = defaultdict(int)
    q_chars = defaultdict(int)
    fol_cache = defaultdict(Counter)
    fol_tot = defaultdict(int)

    for fol, q, ps, ws in even_p:
        m3_bits = score_m3(ws)
        for w, b3 in zip(ws, m3_bits):
            p3 = 2.0 ** (-b3)
            # Strictly causal cache: only words seen EARLIER on this folio!
            if fol_tot[fol] > 0:
                pc = fol_cache[fol][w] / float(fol_tot[fol])
                p4 = (1.0 - lam) * p3 + lam * pc
            else:
                p4 = p3
            b4 = -math.log2(max(p4, 1e-15))
            q_m3[q] += b3
            q_m4[q] += b4
            q_toks[q] += 1
            q_chars[q] += len(w)
            fol_cache[fol][w] += 1
            fol_tot[fol] += 1

    qs = sorted(q_m3.keys())
    savings_q = [q_m3[q] - q_m4[q] for q in qs]
    tot_toks = sum(q_toks.values())
    tot_chars = sum(q_chars.values())
    tot_m3_bpc = sum(q_m3.values()) / max(tot_chars, 1)
    tot_m4_bpc = sum(q_m4.values()) / max(tot_chars, 1)
    tot_save_bits = float(sum(savings_q))
    n_q_wins = sum(1 for s in savings_q if s > 0)
    _, pw = wilcoxon(savings_q, alternative="greater")

    # Compare against Exp115 GPU Transformer word-only b/ch (`2.1219` vs M3 `2.5992` -> gap `0.4773 b/ch`)
    r115 = json.loads((ROOT / "results/exp115_transformer_vs_m3_residual.json").read_text(encoding="utf-8"))
    gap_tr = r115["115A_transformer_vs_m3_residual_anatomy"]["mean_delta_m3_minus_tr_bpc"]
    cache_gain_bpc = tot_m3_bpc - tot_m4_bpc
    pct_gap_closed = 100.0 * cache_gain_bpc / max(gap_tr, 1e-6)

    # [119B] Load Colab Tesla T4 GPU SAE Mechanistic Audit
    sae = json.loads((ROOT / "data/ms408_colab_gpu_sae_mechanistic.json").read_text(encoding="utf-8"))

    print(f"\n[119A] Interpretable M3 + 1-Param Same-Folio Cache (λ={lam}) on Blind Even Quires ({tot_toks:,} tokens):")
    print(f"  M3 = {tot_m3_bpc:.4f} b/ch -> M4 (M3+Cache) = {tot_m4_bpc:.4f} b/ch | Savings = +{tot_save_bits:,.1f} bits ({n_q_wins}/{len(qs)} quires, Wilcoxon p={pw:.5f})")
    print(f"  Closes {pct_gap_closed:.1f}% of the GPU Transformer-vs-M3 residual gap ({cache_gain_bpc:+.4f} of {gap_tr:+.4f} b/ch) with 1 interpretable parameter!")
    print(f"\n[119B] Colab Tesla T4 GPU Sparse Autoencoder (128 -> 512, {sae['n_even_tokens_analyzed']:,} tokens):")
    print(f"  Reconstruction R^2 = {sae['sae_reconstruction_r2']:.4f} | Active Features (>=30 firings) = {sae['n_active_sae_features_ge30_firings']}")
    print(f"  Strong Monosemantic Macro Concepts (|r|>=0.25): {sae['known_concept_feature_counts']}")

    out = {
        "119A_m3_plus_folio_cache_closure": {
            "cache_lambda": lam,
            "n_even_tokens": tot_toks,
            "n_even_quires_won": n_q_wins,
            "n_even_quires_total": len(qs),
            "m3_mean_bpc": round(tot_m3_bpc, 4),
            "m4_cache_mean_bpc": round(tot_m4_bpc, 4),
            "cache_gain_bpc": round(cache_gain_bpc, 4),
            "total_bit_savings": round(tot_save_bits, 1),
            "quire_wilcoxon_p": float(pw),
            "pct_of_gpu_transformer_gap_closed": round(pct_gap_closed, 1),
        },
        "119B_colab_gpu_sae_mechanistic_audit": sae,
    }
    (ROOT / "results/exp119_m3_cache_closure_and_sae.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved -> results/exp119_m3_cache_closure_and_sae.json")
    return out


if __name__ == "__main__":
    run_exp119()
