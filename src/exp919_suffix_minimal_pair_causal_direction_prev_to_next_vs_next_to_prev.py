#!/usr/bin/env python3
"""
Exp919 ([Hole L4-2]): Right-Edge Suffix Minimal-Pair Alternation (`X` vs `X+S`)
& Direct Causal-Direction Test (`prev_end -> onset` vs `next_onset -> suffix`)
===============================================================================
Exp914 proved massive Left-Edge conditioning (`prev_end -y/-r -> onset p/s/t/d/r/l`,
up to +55.1pp, p = 3e-48).

Now we mirror the EXACT SAME minimal-pair test on the RIGHT EDGE (`X` vs `X+S`
for single-letter suffixes `-y, -r, -l, -n, -m, -s, -d`, both members freq >= 10
on comma-fused clear-'.' prose):
  1. Line-Final `W_last` shift (`X+S` minus `bare_X`)
  2. Next-Word Onset shift (`next starts with q-/d-/s-` vs `next starts with o-/a-`)
  3. Direct Causal-Direction Asymmetry:
     Compare max & mean cross-word conditioning magnitude of:
       - Left-to-Right (`prev_end -> next_onset_buffer`, Exp914)
       - Right-to-Left (`next_onset -> prev_suffix_buffer`, Exp919)

If `L -> R` massively beats `R -> L` across words while `W_last` still strongly
triggers `-m / -y`, that proves strictly causal online Left-to-Right writing
with right-margin lookahead only at the physical line end!

Zero historical plaintext words are claimed.
"""
import json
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


def run_exp919() -> dict:
    print("=== Exp919 ([Hole L4-2]): Right-Edge Suffix Minimal Pairs & Causal Direction (L->R vs R->L) ===")
    lines = parse_comma_fused_lines()
    word_freq = Counter(w for ws in lines for w in ws)
    w_stats = {
        w: {"n": 0, "wlast": 0, "non_eos": 0, "next_onsets": Counter()}
        for w, fq in word_freq.items()
        if fq >= 10
    }
    for ws in lines:
        L = len(ws)
        for i, w in enumerate(ws):
            if w not in w_stats:
                continue
            st = w_stats[w]
            st["n"] += 1
            if i == L - 1:
                st["wlast"] += 1
            else:
                st["non_eos"] += 1
                st["next_onsets"][ws[i + 1][0]] += 1

    # Top-3 most frequent word-initial characters in MS 408 prose
    onset_cnt = Counter(w[0] for ws in lines for w in ws)
    top4_onsets = [ch for ch, _ in onset_cnt.most_common(4)]  # typically q, o, c, d

    suffixes = ["y", "r", "l", "n", "m", "s", "d"]
    suf_matrix = {}
    for suf in suffixes:
        pairs = []
        for bw, bst in sorted(w_stats.items()):
            if len(bw) < 2:
                continue
            sw = bw + suf
            if sw in w_stats and bst["n"] >= 10 and w_stats[sw]["n"] >= 10:
                pairs.append((bw, sw))
        n_p = len(pairs)
        if n_p < 3:
            suf_matrix[suf] = {"n_pairs": n_p, "status": "INSUFFICIENT_PAIRS"}
            continue
        tb_wl = sum(w_stats[b]["wlast"] for b, _ in pairs)
        tb_n = sum(w_stats[b]["n"] for b, _ in pairs)
        ts_wl = sum(w_stats[s]["wlast"] for _, s in pairs)
        ts_n = sum(w_stats[s]["n"] for _, s in pairs)
        _, fp_wl = fisher_exact([[ts_wl, ts_n - ts_wl], [tb_wl, tb_n - tb_wl]])
        dwl = ts_wl / ts_n * 100.0 - tb_wl / tb_n * 100.0

        tb_ne = sum(w_stats[b]["non_eos"] for b, _ in pairs)
        ts_ne = sum(w_stats[s]["non_eos"] for _, s in pairs)
        best_o = ""
        max_do = 0.0
        min_po = 1.0
        for oc in top4_onsets:
            tb_o = sum(w_stats[b]["next_onsets"][oc] for b, _ in pairs)
            ts_o = sum(w_stats[s]["next_onsets"][oc] for _, s in pairs)
            _, fp_o = fisher_exact([[ts_o, ts_ne - ts_o], [tb_o, tb_ne - tb_o]])
            do = ts_o / max(ts_ne, 1) * 100.0 - tb_o / max(tb_ne, 1) * 100.0
            if abs(do) > abs(max_do):
                max_do = do
                min_po = float(fp_o)
                best_o = oc

        suf_matrix[suf] = {
            "n_pairs": n_p,
            "suf_wlast_pct": round(ts_wl / ts_n * 100.0, 1),
            "bare_wlast_pct": round(tb_wl / tb_n * 100.0, 1),
            "wlast_diff_pp": round(dwl, 1),
            "wlast_fisher_p": float(fp_wl),
            "best_next_onset": best_o,
            "max_next_onset_diff_pp": round(max_do, 1),
            "next_onset_fisher_p": min_po,
        }
        print(
            f"  [-{suf} n={n_p:2d}] Wlast={dwl:+5.1f}pp ({ts_wl/ts_n*100:.1f}% vs {tb_wl/tb_n*100:.1f}%, p={fp_wl:.1e}) | "
            f"MaxNextOnset('{best_o}-')={max_do:+5.1f}pp (p={min_po:.1e})"
        )

    # Compare directly with Exp914 Left-Edge single-char prefixes
    r914 = json.loads(
        (ROOT / "results/exp914_all_12_onset_prefixes_context_sandhi_classification_matrix.json").read_text(
            encoding="utf-8"
        )
    )
    single_prefs = ["s", "d", "y", "l", "r", "o", "k", "t", "p"]
    lr_shifts = [abs(r914["matrix"][p]["prev_y_diff_pp"]) for p in single_prefs if "prev_y_diff_pp" in r914["matrix"].get(p, {})]
    rl_shifts = [abs(v["max_next_onset_diff_pp"]) for v in suf_matrix.values() if "max_next_onset_diff_pp" in v]

    mean_lr = float(np.mean(lr_shifts))
    mean_rl = float(np.mean(rl_shifts))
    max_lr = float(np.max(lr_shifts))
    max_rl = float(np.max(rl_shifts))
    print(
        f"  [Causal Direction Summary] L->R (prev_end->onset) mean={mean_lr:.1f}pp (max={max_lr:.1f}pp) "
        f"vs R->L (next_onset->suffix) mean={mean_rl:.1f}pp (max={max_rl:.1f}pp) | Ratio={mean_lr/max(mean_rl,0.01):.2f}x"
    )

    res = {
        "experiment": "Exp919_RightEdge_Suffix_MinimalPairs_and_Causal_Direction_LR_vs_RL",
        "top4_next_onsets_tested": top4_onsets,
        "suffix_matrix": suf_matrix,
        "causal_direction_summary": {
            "L_to_R_mean_abs_pp": round(mean_lr, 2),
            "L_to_R_max_abs_pp": round(max_lr, 2),
            "R_to_L_mean_abs_pp": round(mean_rl, 2),
            "R_to_L_max_abs_pp": round(max_rl, 2),
            "LR_over_RL_mean_ratio": round(mean_lr / max(mean_rl, 0.01), 2),
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp919_suffix_minimal_pair_causal_direction_prev_to_next_vs_next_to_prev.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    run_exp919()
