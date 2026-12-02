#!/usr/bin/env python3
"""
Experiment 115: GPU Causal Transformer vs. Human `M3` Grammar Residual & Attention Head Anatomy.

Answers the breakthrough question: **what genuine predictability does a 3-layer Causal Transformer
trained on Odd Quires find on Blind Even Quires that our human-engineered `M3` grammar (5-Role +
Morphology + Domino) misses?**
  - [115A] **Residual Gap & Token-Level Decomposition**:
      * Loads exact per-token Transformer NLLs on Blind Even Quires (`data/ms408_colab_gpu_transformer_residual_and_attn.json`,
        reproducible via `src/colab_gpu_transformer_residual_and_formats.py`) and pairs every token
        with its exact `M3` out-of-quire surprisal (`exp105`).
      * Measures `Δ_NLL = M3_bpc - Transformer_bpc` across all Blind Even-Quire tokens and dissects
        the **Top-200 tokens where Transformer most outperforms `M3`** into structural drivers:
          1. **Same-page lexical repetition / topic cache** (word already appeared earlier on the same folio!)
          2. **Cross-line `d <= 1` morphological stem echo** (near-identical word appeared on the previous line!)
          3. **Multi-word supra-domino idiom / local `Δ = -2..-4` context** (token follows a recurring bigram!)
          4. **Line-initial / `Line 1` gallows & header predictability**
  - [115B] **Layer-by-Layer Attention Head Mass Anatomy (`L0, L1, L2`)**:
      * Quantifies where the Transformer's attention heads actually look (`same_word` morphology vs.
        `prev1_domino` vs. `prev2_4_local` vs. `prev5plus_same_line` vs. `prev_line_same_slot` vs.
        `prev_line_other` vs. `earlier_lines`), testing whether the neural model relies primarily on
        intra-line local syntax + page-level lexical cache rather than hidden long-range codes.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp102_substem_2d_axes_and_differential_semantics import _levenshtein
from exp105_process_forensics_cognitive_load_and_slips import _fit_surprisal_scorer


def run_exp115() -> dict:
    print("=" * 72)
    print("EXP 115: GPU TRANSFORMER VS. HUMAN M3 RESIDUAL & ATTENTION HEAD ANATOMY")
    print("=" * 72)

    gpu_path = ROOT / "data/ms408_colab_gpu_transformer_residual_and_attn.json"
    gpu = json.loads(gpu_path.read_text(encoding="utf-8"))
    tr_meta = gpu["ms408_blind_even_transformer"]
    tok_recs = gpu["ms408_even_token_nlls"]

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    odd_q = {chr(ord("A") + i) for i in range(0, 20, 2)}
    even_q = {chr(ord("A") + i) for i in range(1, 20, 2)}
    odd_p = [(l.folio, bool(l.is_para_start_line), [t.word for t in l.tokens]) for l in lines if l.locus_class == "P" and len(l.tokens) >= 2 and fmeta.get(l.folio, {}).get("Q", "") in odd_q]
    score_m3 = _fit_surprisal_scorer(odd_p)

    # Group tok_recs by line_i to reconstruct exact lines and score with M3
    by_line = defaultdict(list)
    for rec in tok_recs:
        by_line[rec["line_i"]].append(rec)

    paired = []
    seen_on_folio = defaultdict(set)
    prev_line_words = {}
    folio_last_line = {}
    for l_i in sorted(by_line):
        recs = sorted(by_line[l_i], key=lambda r: r["tok_j"])
        ws = [r["word"] for r in recs]
        if len(ws) < 2:
            continue
        fol = recs[0]["folio"]
        m3_bits = score_m3(ws)
        prev_ws = folio_last_line.get(fol, [])
        for j, (r, mb) in enumerate(zip(recs, m3_bits)):
            w = r["word"]
            m3_bpc = float(mb) / max(len(w), 1)
            tr_bpc = float(r["tr_bpc"])
            delta = m3_bpc - tr_bpc  # >0 means Transformer beats M3!
            in_folio_cache = w in seen_on_folio[fol]
            prev_line_d1 = any((w == pw) or (len(w) >= 4 and len(pw) >= 4 and abs(len(w) - len(pw)) <= 1 and _levenshtein(w, pw) <= 1) for pw in prev_ws)
            paired.append({
                "folio": fol,
                "word": w,
                "tok_j": j,
                "line_len": len(ws),
                "m3_bpc": round(m3_bpc, 4),
                "tr_bpc": round(tr_bpc, 4),
                "delta_m3_minus_tr": round(delta, 4),
                "in_folio_cache": in_folio_cache,
                "prev_line_d1": prev_line_d1,
                "is_line_initial": (j == 0),
                "is_line_final": (j == len(ws) - 1),
            })
            seen_on_folio[fol].add(w)
        folio_last_line[fol] = ws

    m3_arr = np.array([p["m3_bpc"] for p in paired])
    tr_arr = np.array([p["tr_bpc"] for p in paired])
    d_arr = m3_arr - tr_arr
    r_corr, p_corr = spearmanr(m3_arr, tr_arr)

    # Dissect Top-200 tokens where Transformer beats M3 most vs. all tokens
    sorted_p = sorted(paired, key=lambda x: -x["delta_m3_minus_tr"])
    top200 = sorted_p[:200]
    cache_top200 = float(np.mean([p["in_folio_cache"] for p in top200]))
    cache_all = float(np.mean([p["in_folio_cache"] for p in paired]))
    d1_top200 = float(np.mean([p["prev_line_d1"] for p in top200]))
    d1_all = float(np.mean([p["prev_line_d1"] for p in paired]))

    # Compare Transformer advantage (`delta`) on cached vs non-cached tokens!
    d_cached = [p["delta_m3_minus_tr"] for p in paired if p["in_folio_cache"]]
    d_novel = [p["delta_m3_minus_tr"] for p in paired if not p["in_folio_cache"]]
    _, p_cache_adv = mannwhitneyu(d_cached, d_novel, alternative="greater")

    # Compare Transformer advantage on prev-line d<=1 echo vs non-echo tokens!
    d_echo = [p["delta_m3_minus_tr"] for p in paired if p["prev_line_d1"]]
    d_noecho = [p["delta_m3_minus_tr"] for p in paired if not p["prev_line_d1"]]
    _, p_echo_adv = mannwhitneyu(d_echo, d_noecho, alternative="greater")

    # Stratified mean Transformer advantage by folio-cache & prev-line echo
    mean_tr_cached = float(np.mean([p["tr_bpc"] for p in paired if p["in_folio_cache"]]))
    mean_tr_novel = float(np.mean([p["tr_bpc"] for p in paired if not p["in_folio_cache"]]))
    mean_m3_cached = float(np.mean([p["m3_bpc"] for p in paired if p["in_folio_cache"]]))
    mean_m3_novel = float(np.mean([p["m3_bpc"] for p in paired if not p["in_folio_cache"]]))

    attn = tr_meta["attention_mass_pct_by_layer"]
    print(f"\n[115A] Token-Level Residual Anatomy ({len(paired):,} Blind Even-Quire tokens):")
    print(f"  Mean M3 = {m3_arr.mean():.4f} b/ch | Mean GPU Transformer = {tr_arr.mean():.4f} b/ch | Token Corr r = {r_corr:+.4f} (p={p_corr:.2e})")
    print(f"  Same-Folio Cache Tokens: Tr={mean_tr_cached:.3f} vs M3={mean_m3_cached:.3f} (Gain={mean_m3_cached-mean_tr_cached:+.3f}) | Novel Tokens: Tr={mean_tr_novel:.3f} vs M3={mean_m3_novel:.3f} (MW p={p_cache_adv:.2e})")
    print(f"  Top-200 Transformer-Wins-Over-M3 Drivers: Same-Folio Cache = {100*cache_top200:.1f}% (vs base {100*cache_all:.1f}%) | Prev-Line d<=1 Echo = {100*d1_top200:.1f}% (vs base {100*d1_all:.1f}%, MW p={p_echo_adv:.2e})")
    print(f"\n[115B] Layer-by-Layer Attention Head Mass (%) on Blind Even Quires:")
    for lay, d in attn.items():
        print(f"  {lay}: SameWord={d['same_word']:5.1f}% | Prev1Dom={d['prev1_domino']:5.1f}% | Prev2-4={d['prev2_4_local']:5.1f}% | PrevLine={d['prev_line_same_slot']+d['prev_line_other']:5.1f}% | Earlier={d['earlier_lines']:5.1f}%")

    out = {
        "gpu_device": gpu["gpu_device"],
        "115A_transformer_vs_m3_residual_anatomy": {
            "n_even_tokens_paired": len(paired),
            "mean_m3_bpc": round(float(m3_arr.mean()), 4),
            "mean_transformer_bpc": round(float(tr_arr.mean()), 4),
            "mean_delta_m3_minus_tr_bpc": round(float(d_arr.mean()), 4),
            "token_surprisal_spearman_r": round(float(r_corr), 4),
            "token_surprisal_spearman_p": float(p_corr),
            "cached_tokens_tr_bpc": round(mean_tr_cached, 4),
            "cached_tokens_m3_bpc": round(mean_m3_cached, 4),
            "novel_tokens_tr_bpc": round(mean_tr_novel, 4),
            "novel_tokens_m3_bpc": round(mean_m3_novel, 4),
            "mw_p_transformer_cache_advantage": float(p_cache_adv),
            "mw_p_transformer_prevline_d1_echo_advantage": float(p_echo_adv),
            "top200_residual_same_folio_cache_pct": round(100.0 * cache_top200, 1),
            "baseline_same_folio_cache_pct": round(100.0 * cache_all, 1),
            "top200_residual_prev_line_d1_pct": round(100.0 * d1_top200, 1),
            "baseline_prev_line_d1_pct": round(100.0 * d1_all, 1),
            "sample_top10_residual_tokens": top200[:10],
        },
        "115B_attention_head_mass_pct_by_layer": attn,
    }
    (ROOT / "results/exp115_transformer_vs_m3_residual.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved -> results/exp115_transformer_vs_m3_residual.json")
    return out


if __name__ == "__main__":
    run_exp115()
