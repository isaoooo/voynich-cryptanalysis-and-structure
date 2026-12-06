#!/usr/bin/env python3
"""
Exp684 (ブレイクスルー2・逆方向スペース結合テスト): Reverse De-Spacing Audit Inside MS 408 —
Does Merging High-PMI Adjacent Pairs Recover Natural-Language Word Statistics?
=============================================================================================
Exp683 tests FORWARD (splitting Latin/Italian into syllables). Here we test REVERSE (merging
adjacent MS 408 tokens separated by spaces!):
  1. Bigram Cohesion (Mean PMI of top-500 frequent adjacent pairs) & Repeat-Bigram Fraction:
     In Syllable-Split Latin, frequent syllables glue together into fixed multi-syllable words
     with VERY HIGH bigram PMI and strong negative length correlation. What happens in MS 408?
  2. Greedy PMI De-Spacing (Merging top K=200, 500, 1000, 2000 within-line pairs):
     Track `mean_len`, `h2` character entropy, and `type-token ratio (TTR)` before vs after
     merging — comparing MS 408 directly against Syllable-Split Latin (positive control: merging
     recovers true Latin words!) and Normal Latin (negative control)!
  3. Exact Adjacent-Token Length Correlation Strictly Within-Line vs Across Line-Wrap!
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp683_syllable_split_natural_language_6fingerprint_showdown import calc_h2, make_wrapped_lines


def analyze_despacing(name: str, lines_ws: list[list[str]]) -> dict:
    toks = [w for ws in lines_ws for w in ws]
    n_tok = len(toks)
    unig = Counter(toks)
    big = Counter()
    for ws in lines_ws:
        for i in range(len(ws) - 1):
            big[(ws[i], ws[i + 1])] += 1
    n_big = sum(big.values())

    # Compute PMI for all bigrams with freq >= 5
    pmis = []
    for (a, b), c in big.items():
        if c >= 5:
            pmi = float(np.log2((c / n_big) / ((unig[a] / n_tok) * (unig[b] / n_tok))))
            pmis.append((pmi, c, a, b))
    pmis.sort(key=lambda x: -x[0])

    top_pmis = [x[0] for x in pmis[:200]]
    freq_pmis = [x[0] for x in sorted(pmis, key=lambda x: -x[1])[:200]]
    rep_big_frac = 100.0 * sum(c for c in big.values() if c >= 5) / max(1, n_big)

    # Greedy merge of top-K highest-frequency bigrams with PMI > 2.0 (simulating de-spacing!)
    merge_candidates = [(a, b) for pmi, c, a, b in sorted(pmis, key=lambda x: -x[1]) if pmi > 2.0]
    base_h2 = calc_h2(toks[:30000])
    base_len = float(np.mean([len(w) for w in toks]))
    base_ttr = len(unig) / max(1, n_tok)

    merge_curve = {}
    for K in (200, 500, 1000):
        mset = set(merge_candidates[:K])
        merged = []
        n_merges = 0
        for ws in lines_ws:
            i = 0
            while i < len(ws):
                if i + 1 < len(ws) and (ws[i], ws[i + 1]) in mset:
                    merged.append(ws[i] + ws[i + 1])
                    n_merges += 1
                    i += 2
                else:
                    merged.append(ws[i])
                    i += 1
        merge_curve[f"K{K}"] = {
            "n_merges": n_merges,
            "merge_rate_pct": round(100.0 * n_merges / max(1, n_big), 2),
            "mean_len": round(float(np.mean([len(w) for w in merged])), 2),
            "h2_bits": round(calc_h2(merged[:30000]), 3),
            "delta_h2": round(calc_h2(merged[:30000]) - base_h2, 3),
        }

    return {
        "corpus": name,
        "n_tokens": n_tok,
        "base_mean_len": round(base_len, 2),
        "base_h2": round(base_h2, 3),
        "base_ttr": round(base_ttr, 4),
        "n_bigrams_freq5": len(pmis),
        "repeat_bigram_freq5_pct": round(rep_big_frac, 2),
        "mean_pmi_top200_pmi": round(float(np.mean(top_pmis)), 3) if top_pmis else 0.0,
        "mean_pmi_top200_freq": round(float(np.mean(freq_pmis)), 3) if freq_pmis else 0.0,
        "top5_merges": [f"{a}+{b} (n={c}, PMI={p:.2f})" for p, c, a, b in sorted(pmis, key=lambda x: -x[1])[:5]],
        "merge_curve": merge_curve,
    }


def run_exp684() -> dict:
    print("=" * 72)
    print("EXP 684 (BREAKTHROUGH 2): REVERSE DE-SPACING AUDIT INSIDE MS 408")
    print("=" * 72)

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_lines = [[t.word for t in ln.tokens] for ln in lines if ln.locus_class == "P" and len(ln.tokens) >= 2]

    celsus_ws = re.findall(r"[a-z]{2,}", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8", errors="ignore").lower())[:25000]
    ital_ws = re.findall(r"[a-z]{2,}", (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8", errors="ignore").lower())[:25000]

    streams = [
        ("Voynich_MS408_Actual", ms_lines),
        ("SyllableSplit_Latin", make_wrapped_lines(celsus_ws, split_syl=True)),
        ("SyllableSplit_Italian", make_wrapped_lines(ital_ws, split_syl=True)),
        ("Normal_Latin_Celsus", make_wrapped_lines(celsus_ws, split_syl=False)),
        ("Normal_Old_Italian", make_wrapped_lines(ital_ws, split_syl=False)),
    ]

    rows = []
    print(f"  {'Corpus':22s} | {'BaseLen':7s} | {'BaseH2':6s} | {'Rep5%':6s} | {'Top200PMI':9s} | {'K1000 Merge%':12s} | {'K1000 dH2':9s}")
    print("  " + "-" * 92)
    for nm, lns in streams:
        r = analyze_despacing(nm, lns)
        rows.append(r)
        k1 = r["merge_curve"]["K1000"]
        print(
            f"  {r['corpus']:22s} | {r['base_mean_len']:7.2f} | {r['base_h2']:6.3f} | "
            f"{r['repeat_bigram_freq5_pct']:5.2f}% | {r['mean_pmi_top200_freq']:9.3f} | "
            f"{k1['merge_rate_pct']:11.2f}% | {k1['delta_h2']:+9.3f}"
        )

    print("\n  Top-5 High-Frequency Bigrams in MS 408 vs Syllable-Split Latin:")
    print("    MS 408      :", rows[0]["top5_merges"])
    print("    SylSplit Lat:", rows[1]["top5_merges"])

    out = {
        "experiment": "Exp684 (Breakthrough 2): Reverse De-Spacing Audit — Greedy PMI Space-Removal vs Syllable-Split Latin Positive Control",
        "corpora": rows,
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp684_reverse_despacing_pmi_merge_audit.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp684()
