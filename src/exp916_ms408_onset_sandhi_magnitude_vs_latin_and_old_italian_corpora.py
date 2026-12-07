#!/usr/bin/env python3
"""
Exp916 ([Hole L4-2 / L3-1]): How Extreme Is MS 408's `s-/d-` vs `o-` Onset
Alternation Compared to Authentic Medieval Latin & Old Italian Corpora?
==========================================================================
Exp913 & Exp914 showed MS 408's `s-` (7/7 pairs: W_0 +46.8pp, prev_-y +51.1pp,
prev_-r -30.1pp) and `d-` (13/14 pairs: W_0 +29.6pp, prev_-y +36.4pp, prev_-r -27.8pp)
obey an almost unanimous context-conditioned onset alternation.

Crucial external benchmark:
  Run the EXACT SAME minimal-pair `(bare_X, P+X)` scan across ALL 26 single-letter
  prefixes `a..z` on:
    1. MS 408 (comma-fused clear-'.' prose, ~31k words)
    2. Celsus Medieval Latin (31k words, 9-word lines)
    3. Old Italian (`data/corpora_compact/italian_old_words.txt`, 31k words, 9-word lines)

Compare for each corpus:
  - Maximum `|W_0 diff|` across all single-char prefixes with >= 5 minimal pairs
  - Maximum `|prev-ending diff|` (comparing top-2 most frequent word-final chars of each corpus!)
  - Fraction of single-char prefixes passing `p < 1e-4` on `W_0` or `prev-ending` alternation!

Zero historical plaintext words are claimed.
"""
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp903_clear_space_s_or_aiin_syntax_frame_vs_latin_prepositions import (
    parse_comma_fused_lines,
)


def load_words_file(rel_path: str, max_words: int = 31000) -> list[list[str]]:
    txt = (ROOT / rel_path).read_text(encoding="utf-8").lower()
    ws = re.findall(r"[a-z]+", txt)[:max_words]
    return [ws[i : i + 9] for i in range(0, len(ws) - 9, 9)]


def scan_corpus_onset_alternation(
    lines: list[list[str]], name: str, min_freq: int = 10, min_pairs: int = 5
) -> dict:
    word_freq = Counter(w for ws in lines for w in ws)
    # Find the top-3 most common word-final characters in this corpus (fair, corpus-native test!)
    end_cnt = Counter(w[-1] for ws in lines for w in ws)
    top3_ends = [ch for ch, _ in end_cnt.most_common(3)]

    w_stats = {
        w: {"n": 0, "w0": 0, "nb": 0, "ends": Counter()}
        for w, fq in word_freq.items()
        if fq >= min_freq
    }
    for ws in lines:
        for i, w in enumerate(ws):
            if w not in w_stats:
                continue
            st = w_stats[w]
            st["n"] += 1
            if i == 0:
                st["w0"] += 1
            else:
                st["nb"] += 1
                st["ends"][ws[i - 1][-1]] += 1

    best_w0 = {"pref": "", "abs_diff_pp": 0.0, "p": 1.0, "n_pairs": 0}
    best_prev = {"pref": "", "end_char": "", "abs_diff_pp": 0.0, "p": 1.0, "n_pairs": 0}
    n_tested = 0
    n_sig_w0 = 0
    n_sig_prev = 0
    per_pref = {}

    for ch in "abcdefghijklmnopqrstuvwxyz":
        pairs = []
        for bw, bst in w_stats.items():
            if len(bw) < 2:
                continue
            pw = ch + bw
            if pw in w_stats and bst["n"] >= min_freq and w_stats[pw]["n"] >= min_freq:
                pairs.append((bw, pw))
        if len(pairs) < min_pairs:
            continue
        n_tested += 1
        tb_w0 = sum(w_stats[b]["w0"] for b, _ in pairs)
        tb_n = sum(w_stats[b]["n"] for b, _ in pairs)
        tp_w0 = sum(w_stats[p]["w0"] for _, p in pairs)
        tp_n = sum(w_stats[p]["n"] for _, p in pairs)
        _, fp_w0 = fisher_exact([[tp_w0, tp_n - tp_w0], [tb_w0, tb_n - tb_w0]])
        dw0 = abs(tp_w0 / tp_n * 100.0 - tb_w0 / tb_n * 100.0)
        if fp_w0 < 1e-4:
            n_sig_w0 += 1
        if dw0 > best_w0["abs_diff_pp"]:
            best_w0 = {"pref": ch, "abs_diff_pp": round(dw0, 2), "p": float(fp_w0), "n_pairs": len(pairs)}

        # Strongest prev-ending contrast among corpus top-3 final chars
        tb_nb = sum(w_stats[b]["nb"] for b, _ in pairs)
        tp_nb = sum(w_stats[p]["nb"] for _, p in pairs)
        pref_max_d = 0.0
        pref_min_p = 1.0
        pref_best_e = ""
        for ec in top3_ends:
            tb_e = sum(w_stats[b]["ends"][ec] for b, _ in pairs)
            tp_e = sum(w_stats[p]["ends"][ec] for _, p in pairs)
            _, fp_e = fisher_exact([[tp_e, tp_nb - tp_e], [tb_e, tb_nb - tb_e]])
            de = abs(tp_e / max(tp_nb, 1) * 100.0 - tb_e / max(tb_nb, 1) * 100.0)
            if de > pref_max_d:
                pref_max_d = de
                pref_min_p = float(fp_e)
                pref_best_e = ec
        if pref_min_p < 1e-4:
            n_sig_prev += 1
        if pref_max_d > best_prev["abs_diff_pp"]:
            best_prev = {
                "pref": ch,
                "end_char": pref_best_e,
                "abs_diff_pp": round(pref_max_d, 2),
                "p": pref_min_p,
                "n_pairs": len(pairs),
            }
        per_pref[ch] = {
            "n_pairs": len(pairs),
            "abs_w0_diff_pp": round(dw0, 2),
            "w0_p": float(fp_w0),
            "max_prev_end_diff_pp": round(pref_max_d, 2),
            "prev_end_p": pref_min_p,
        }

    print(
        f"  [{name:12s}] tested={n_tested:2d} prefs | top3_ends={top3_ends} | "
        f"Best W0: '{best_w0['pref']}-' {best_w0['abs_diff_pp']:5.1f}pp (p={best_w0['p']:.1e}, sig={n_sig_w0}/{n_tested}) | "
        f"Best PrevEnd: '{best_prev['pref']}-'(-{best_prev['end_char']}) {best_prev['abs_diff_pp']:5.1f}pp (p={best_prev['p']:.1e}, sig={n_sig_prev}/{n_tested})"
    )
    return {
        "n_prefixes_tested": n_tested,
        "top3_final_chars": top3_ends,
        "n_sig_w0_1e4": n_sig_w0,
        "n_sig_prev_1e4": n_sig_prev,
        "best_w0": best_w0,
        "best_prev_end": best_prev,
        "per_prefix": per_pref,
    }


def run_exp916() -> dict:
    print("=== Exp916 ([Hole L4-2/L3-1]): MS 408 Onset Sandhi Magnitude vs Medieval Latin & Old Italian ===")
    ms_lines = parse_comma_fused_lines()
    lat_lines = load_words_file("data/corpora_compact/celsus_latin_words.txt", 31000)
    ita_lines = load_words_file("data/corpora_compact/italian_old_words.txt", 31000)

    r_ms = scan_corpus_onset_alternation(ms_lines, "MS408_f10", min_freq=10, min_pairs=5)
    r_lat = scan_corpus_onset_alternation(lat_lines, "Celsus_f10", min_freq=10, min_pairs=5)
    r_ita = scan_corpus_onset_alternation(ita_lines, "Italian_f10", min_freq=10, min_pairs=5)

    print("  --- Relaxed Threshold (min_freq=3, min_pairs=3) so Latin & Italian yield active pairs ---")
    r_ms3 = scan_corpus_onset_alternation(ms_lines, "MS408_f3", min_freq=3, min_pairs=3)
    r_lat3 = scan_corpus_onset_alternation(lat_lines, "Celsus_f3", min_freq=3, min_pairs=3)
    r_ita3 = scan_corpus_onset_alternation(ita_lines, "Italian_f3", min_freq=3, min_pairs=3)

    ratio_prev_vs_lat = r_ms3["best_prev_end"]["abs_diff_pp"] / max(r_lat3["best_prev_end"]["abs_diff_pp"], 0.01)
    ratio_prev_vs_ita = r_ms3["best_prev_end"]["abs_diff_pp"] / max(r_ita3["best_prev_end"]["abs_diff_pp"], 0.01)
    print(
        f"  [Relaxed Ratios (f>=3)] MS408 max PrevEnd shift = {ratio_prev_vs_lat:.1f}x Celsus Latin & {ratio_prev_vs_ita:.1f}x Old Italian!"
    )

    res = {
        "experiment": "Exp916_MS408_Onset_Sandhi_Magnitude_vs_Latin_and_Old_Italian",
        "strict_f10_p5": {
            "MS408": r_ms,
            "Celsus_Latin": r_lat,
            "Old_Italian": r_ita,
        },
        "relaxed_f3_p3": {
            "MS408": r_ms3,
            "Celsus_Latin": r_lat3,
            "Old_Italian": r_ita3,
        },
        "ms408_vs_latin_prev_ratio_f3": round(ratio_prev_vs_lat, 2),
        "ms408_vs_italian_prev_ratio_f3": round(ratio_prev_vs_ita, 2),
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp916_ms408_onset_sandhi_magnitude_vs_latin_and_old_italian_corpora.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    run_exp916()
