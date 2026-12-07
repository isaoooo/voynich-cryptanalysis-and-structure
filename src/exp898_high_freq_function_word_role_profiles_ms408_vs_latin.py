#!/usr/bin/env python3
"""
Exp898 ([Hole L4-2]): 5D Grammatical Role Profiles of MS 408's Top-12 High-
Frequency Words (Incl. f116v 'sheey') vs Medieval Latin Function Words
=============================================================================
Exp895 found that f116v's inline Voynichese word 'sheey' is an everyday
high-frequency word (148x across 79 folios).

Here we profile MS 408's Top-12 high-frequency words + 'sheey' on 5 objective
distributional role axes:
  1. Mean within-line position (0.0 = start, 1.0 = end)
  2. Line-initial W_0 rate (%) & Line-final W_last rate (%)
  3. Left-neighbor entropy H(Left | w) & Right-neighbor entropy H(Right | w)
     (In natural languages like Latin, prepositions/articles/conjunctions have
     DISTINCT Left vs Right neighbor entropies and strongly asymmetric roles!)
  4. Compare MS 408's Top-12 function-word Left-vs-Right entropy asymmetry
     and positional dispersion directly against Celsus Latin's Top-12 words!
Zero historical plaintext words are claimed.
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    load_latin_benchmark,
    shannon_entropy,
)


def profile_top_words(lines_ws: list[list[str]], extra_words: list[str] | None = None, top_k: int = 12) -> dict:
    cnt = Counter(w for ln in lines_ws for w in ln)
    targets = [w for w, _ in cnt.most_common(top_k)]
    if extra_words:
        for ew in extra_words:
            if ew not in targets and cnt[ew] >= 20:
                targets.append(ew)

    t_set = set(targets)
    pos_d = defaultdict(list)
    w0_c = Counter()
    wl_c = Counter()
    left_c = defaultdict(Counter)
    right_c = defaultdict(Counter)

    for ln in lines_ws:
        n = len(ln)
        if n < 2:
            continue
        for j, w in enumerate(ln):
            if w not in t_set:
                continue
            pos_d[w].append(j / (n - 1))
            if j == 0:
                w0_c[w] += 1
            if j == n - 1:
                wl_c[w] += 1
            if j > 0:
                left_c[w][ln[j - 1]] += 1
            if j + 1 < n:
                right_c[w][ln[j + 1]] += 1

    rows = []
    for w in targets:
        n = max(len(pos_d[w]), 1)
        hl = shannon_entropy(left_c[w])
        hr = shannon_entropy(right_c[w])
        rows.append({
            "word": w,
            "freq": cnt[w],
            "mean_pos": round(float(np.mean(pos_d[w])), 3),
            "w0_pct": round(100.0 * w0_c[w] / n, 1),
            "wlast_pct": round(100.0 * wl_c[w] / n, 1),
            "H_left": round(hl, 3),
            "H_right": round(hr, 3),
            "H_diff_L_minus_R": round(hl - hr, 3),
        })

    pos_sd = float(np.std([r["mean_pos"] for r in rows[:top_k]]))
    abs_hdiff = float(np.mean([abs(r["H_diff_L_minus_R"]) for r in rows[:top_k]]))
    return {
        "top_words": rows,
        "pos_dispersion_sd": round(pos_sd, 4),
        "mean_abs_LR_entropy_asym": round(abs_hdiff, 4),
    }


def run_exp898() -> dict:
    print("=== Exp898 ([Hole L4-2]): 5D Role Profiles of MS 408 Top-12 + 'sheey' vs Celsus Latin ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    ms_lines = [[t.word for t in r.tokens] for r in lines if r.locus_class == "P" and len(r.tokens) >= 2]
    ms_prof = profile_top_words(ms_lines, extra_words=["sheey"], top_k=12)

    _, lat_ws = load_latin_benchmark(max_tokens=33000)
    lat_lines = [lat_ws[i : i + 8] for i in range(0, len(lat_ws) - 8, 8)]
    lat_prof = profile_top_words(lat_lines, top_k=12)

    print(f"  MS 408 Top-12: PosDisp SD={ms_prof['pos_dispersion_sd']:.4f} | Mean |H_L - H_R|={ms_prof['mean_abs_LR_entropy_asym']:.4f}b")
    for r in ms_prof["top_words"]:
        print(f"    {r['word']:8s} (n={r['freq']:4d}) | pos={r['mean_pos']:.3f} W0={r['w0_pct']:4.1f}% WL={r['wlast_pct']:4.1f}% | H_L={r['H_left']:.2f} H_R={r['H_right']:.2f} (L-R={r['H_diff_L_minus_R']:+.2f}b)")

    print(f"  Latin  Top-12: PosDisp SD={lat_prof['pos_dispersion_sd']:.4f} | Mean |H_L - H_R|={lat_prof['mean_abs_LR_entropy_asym']:.4f}b")
    for r in lat_prof["top_words"][:6]:
        print(f"    {r['word']:8s} (n={r['freq']:4d}) | pos={r['mean_pos']:.3f} W0={r['w0_pct']:4.1f}% WL={r['wlast_pct']:4.1f}% | H_L={r['H_left']:.2f} H_R={r['H_right']:.2f} (L-R={r['H_diff_L_minus_R']:+.2f}b)")

    out = {
        "experiment": "Exp898_HighFreq_Function_Word_Role_Profiles_MS408_vs_Latin",
        "ms408": ms_prof,
        "celsus_latin": lat_prof,
        "pos_dispersion_ratio_ms_over_latin": round(ms_prof["pos_dispersion_sd"] / max(lat_prof["pos_dispersion_sd"], 1e-6), 2),
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp898_high_freq_function_word_role_profiles_ms408_vs_latin.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp898()
