#!/usr/bin/env python3
"""
Exp981 ([Hole L4-1 / L4-2]): Complete Conditional Information Budget of
MS 408's +3.12 bits/word Circumfix Wrapper Entropy
=======================================================================
Exp978 revealed that MS 408 places 32.3% of its total word entropy
(H(Wrap|Stem) = 3.12 bits/word = 5.05x Euro prose mean) into the circumfix
wrapper (Prefix | Suffix).

Critical Layer-4 question:
  Does this 3.12-bit wrapper carry a hidden second semantic/topic channel
  (leaf-level topic MI inside the wrapper itself), OR is it dominated by
  dialect/section register + online L->R context + free stylistic variation?

We compute exact shuffle-corrected excess mutual information I_excess(Wrapper ; X)
for every major predictor X (separately for Prefix, Suffix, and Joint Wrapper):
  1. Core Stem (`I(Wrap ; Stem)`)
  2. Online Local Context (`Slot + PrevEnd`)
  3. Macro Section / Dialect (`Currier A/B + Section`)
  4. Within-Section Folio/Leaf (`I_excess(Wrap ; Leaf | Section)` on Stars 25 folios!)
  5. Exact decomposition `H(Wrap|Stem) = H(Prefix|Stem) + H(Suffix|Stem, Prefix)`

Zero historical plaintext words are claimed.
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)
from exp979_stars_25leaves_topic_mutual_information_vs_apicius_celsus_and_4comp import (
    compute_mi_leaf,
)


def ent(seq: list) -> float:
    n = len(seq)
    cnt = Counter(seq)
    return -sum((c / n) * math.log2(c / n) for c in cnt.values())


def excess_mi_xy(xs: list, ys: list, n_shuf: int = 30, seed: int = 981) -> dict:
    n = len(xs)
    hx = ent(xs)
    hy = ent(ys)
    hxy = ent(list(zip(xs, ys)))
    obs = hx + hy - hxy
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    nulls = []
    for _ in range(n_shuf):
        p = rng.permutation(idx)
        h_sh = ent([(xs[i], ys[p[i]]) for i in range(n)])
        nulls.append(hx + hy - h_sh)
    nm, ns = float(np.mean(nulls)), float(np.std(nulls))
    return {
        "obs_mi_bits": round(obs, 4),
        "null_mi_bits": round(nm, 4),
        "excess_mi_bits": round(obs - nm, 4),
        "z_score": round((obs - nm) / max(ns, 1e-6), 2),
    }


def cond_ent_xy(xs: list, ys: list) -> float:
    """H(Y | X) = H(X, Y) - H(X)."""
    return ent(list(zip(xs, ys))) - ent(xs)


def run_exp981() -> dict:
    print("=== Exp981 ([Hole L4-1/L4-2]): Complete Conditional Budget of Wrapper Entropy ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def ms_split(w: str) -> tuple[str, str, str]:
        p, rem, s = strip_with_rings(w, r1_s, r3_s)
        return p, (rem if rem else w), s

    prefs, stems, sufs, wraps = [], [], [], []
    slots, prevs, secs, fols = [], [], [], []
    stars_wrap_by_fol = defaultdict(list)
    stars_pref_by_fol = defaultdict(list)
    stars_suf_by_fol = defaultdict(list)

    for r in lines:
        if r.locus_class != "P":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        sec = "H_A" if (r.section == "H" and r.language == "A") else ("H_B" if r.section == "H" else r.section)
        n = len(ws)
        for i, w in enumerate(ws):
            p, st, s = ms_split(w)
            wr = f"{p}|{s}"
            prefs.append(p)
            stems.append(st)
            sufs.append(s)
            wraps.append(wr)
            slots.append(0 if i == 0 else (2 if i == n - 1 else 1))
            prevs.append("<BOS>" if i == 0 else ws[i - 1][-1])
            secs.append(sec)
            fols.append(r.folio)
            if r.section == "S":
                stars_wrap_by_fol[r.folio].append(wr)
                stars_pref_by_fol[r.folio].append(p)
                stars_suf_by_fol[r.folio].append(s)

    h_wrap = ent(wraps)
    h_pref = ent(prefs)
    h_suf = ent(sufs)
    h_wrap_g_stem = cond_ent_xy(stems, wraps)
    h_pref_g_stem = cond_ent_xy(stems, prefs)
    h_suf_g_stem_pref = cond_ent_xy(list(zip(stems, prefs)), sufs)

    # Excess MI predictors on full codex prose (subsample 12,000 evenly for fast exact 30x shuffle)
    N = 12000
    step = len(wraps) / N
    idxs = [int(i * step) for i in range(N)]
    w_s = [wraps[i] for i in idxs]
    p_s = [prefs[i] for i in idxs]
    s_s = [sufs[i] for i in idxs]
    st_s = [stems[i] for i in idxs]
    ctx_s = [(slots[i], prevs[i]) for i in idxs]
    sec_s = [secs[i] for i in idxs]

    mi_stem = excess_mi_xy(st_s, w_s, n_shuf=20, seed=9811)
    mi_ctx = excess_mi_xy(ctx_s, w_s, n_shuf=20, seed=9812)
    mi_sec = excess_mi_xy(sec_s, w_s, n_shuf=20, seed=9813)
    mi_ctx_pref = excess_mi_xy(ctx_s, p_s, n_shuf=20, seed=9814)
    mi_ctx_suf = excess_mi_xy(ctx_s, s_s, n_shuf=20, seed=9815)

    # Strictly within-section (Stars 25 leaves): does the wrapper carry leaf-level topic MI?
    s_fols = [f for f in sorted(stars_wrap_by_fol) if len(stars_wrap_by_fol[f]) >= 100][:25]
    stars_wr_mi = compute_mi_leaf([stars_wrap_by_fol[f] for f in s_fols], n_shuf=40, seed=9816)
    stars_pr_mi = compute_mi_leaf([stars_pref_by_fol[f] for f in s_fols], n_shuf=40, seed=9817)
    stars_sf_mi = compute_mi_leaf([stars_suf_by_fol[f] for f in s_fols], n_shuf=40, seed=9818)

    # Residual unpredicted wrapper entropy (upper bound after subtracting Stem + Ctx + Sec)
    # Using exact H(Wrap | Stem) minus non-overlapping online ctx + within-section leaf MI
    h_wrap_g_stem_ctx = cond_ent_xy(list(zip(stems, slots, prevs)), wraps)

    print(f"  Full Codex (N={len(wraps)}): H(Wrap)={h_wrap:.3f}b (H(Pref)={h_pref:.3f}b, H(Suf)={h_suf:.3f}b)")
    print(f"  Exact Chain Split: H(Wrap|Stem)={h_wrap_g_stem:.3f}b = H(Pref|Stem)={h_pref_g_stem:.3f}b ({h_pref_g_stem/h_wrap_g_stem*100:.1f}%) + H(Suf|Stem,Pref)={h_suf_g_stem_pref:.3f}b ({h_suf_g_stem_pref/h_wrap_g_stem*100:.1f}%)")
    print(f"  Shuffle-Corrected Excess MI with Wrapper:")
    print(f"    I_excess(Wrap ; Stem)         = {mi_stem['excess_mi_bits']:.4f}b (z={mi_stem['z_score']:+.1f})")
    print(f"    I_excess(Wrap ; Slot+PrevEnd) = {mi_ctx['excess_mi_bits']:.4f}b (Pref={mi_ctx_pref['excess_mi_bits']:.4f}b, Suf={mi_ctx_suf['excess_mi_bits']:.4f}b)")
    print(f"    I_excess(Wrap ; Section)      = {mi_sec['excess_mi_bits']:.4f}b (z={mi_sec['z_score']:+.1f})")
    print(f"    Stars 25-Leaf I_excess(Wrap ; Leaf) = {stars_wr_mi['excess_mi_bits']:.4f}b (z={stars_wr_mi['z_score']:+.1f}; Pref={stars_pr_mi['excess_mi_bits']:.4f}b, Suf={stars_sf_mi['excess_mi_bits']:.4f}b)")
    print(f"  Empirical Residual H(Wrap | Stem, Slot, PrevEnd) = {h_wrap_g_stem_ctx:.3f}b")

    out = {
        "experiment": "Exp981_Wrapper_Entropy_312Bits_Complete_Conditional_Budget_Decomposition",
        "n_tokens": len(wraps),
        "marginal_entropies_bits": {
            "h_wrap": round(h_wrap, 3),
            "h_prefix": round(h_pref, 3),
            "h_suffix": round(h_suf, 3),
        },
        "chain_decomposition_given_stem_bits": {
            "h_wrap_given_stem": round(h_wrap_g_stem, 3),
            "h_pref_given_stem": round(h_pref_g_stem, 3),
            "h_pref_share_pct": round(h_pref_g_stem / h_wrap_g_stem * 100.0, 1),
            "h_suf_given_stem_pref": round(h_suf_g_stem_pref, 3),
            "h_suf_share_pct": round(h_suf_g_stem_pref / h_wrap_g_stem * 100.0, 1),
            "h_wrap_given_stem_slot_prevend": round(h_wrap_g_stem_ctx, 3),
        },
        "excess_mi_predictors": {
            "stem": mi_stem,
            "slot_prevend": mi_ctx,
            "slot_prevend_prefix_only": mi_ctx_pref,
            "slot_prevend_suffix_only": mi_ctx_suf,
            "section": mi_sec,
            "stars_25leaf_wrapper": stars_wr_mi,
            "stars_25leaf_prefix": stars_pr_mi,
            "stars_25leaf_suffix": stars_sf_mi,
        },
        "plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp981_wrapper_entropy_312bits_complete_conditional_budget_decomposition.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_path}")
    return out


if __name__ == "__main__":
    run_exp981()
