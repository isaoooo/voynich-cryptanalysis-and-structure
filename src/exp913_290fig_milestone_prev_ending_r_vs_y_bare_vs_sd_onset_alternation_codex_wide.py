#!/usr/bin/env python3
"""
Exp913 ([Hole L4-2 · 290-Fig Milestone]): Is `prev -r -> bare_X` vs `prev -y / W_0 -> d+X / s+X`
a Codex-Wide Morphophonological Alternation Rule Beyond `aiin`?
================================================================================================
Exp910 found a massive alternation on `aiin`:
  - bare `aiin` occurs 0.0% at W_0 (0/284), 48% after `-r`, and only 6% after `-y`
  - fused `daiin` / `saiin` occur 23.8% at W_0 (p=4.9e-29) and 49%-58% after `-y`

Out-of-sample codex-wide test (EXCLUDING `aiin` completely!):
  Find ALL minimal pairs `(bare_X, d+X)` and `(bare_X, s+X)` on comma-fused clear-'.'
  prose where BOTH members occur >= 15 times and `bare_X != 'aiin'`.
  For each minimal pair, measure:
    1. `W_0` rate of `d+X` (or `s+X`) minus `W_0` rate of `bare_X`
    2. `prev -r` share of `bare_X` minus `prev -r` share of `d+X` (or `s+X`)
    3. `prev -y` share of `d+X` (or `s+X`) minus `prev -y` share of `bare_X`
  Run paired Wilcoxon signed-rank tests across all minimal pairs + pooled Fisher tests!

Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp903_clear_space_s_or_aiin_syntax_frame_vs_latin_prepositions import (
    parse_comma_fused_lines,
)


def run_exp913() -> dict:
    print("=== Exp913 ([Hole L4-2 · 290-Fig Milestone]): Codex-Wide Minimal-Pair (bare_X vs d+X / s+X) Alternation ===")
    lines = parse_comma_fused_lines()

    word_freq = Counter(w for ws in lines for w in ws)
    w_stats = {}
    for w, fq in word_freq.items():
        if fq >= 10:
            w_stats[w] = {"n": 0, "w0": 0, "non_bos": 0, "prev_r": 0, "prev_y": 0, "prev_l": 0}

    for ws in lines:
        for i, w in enumerate(ws):
            if w not in w_stats:
                continue
            st = w_stats[w]
            st["n"] += 1
            if i == 0:
                st["w0"] += 1
            else:
                st["non_bos"] += 1
                pe = ws[i - 1][-1]
                if pe == "r":
                    st["prev_r"] += 1
                elif pe == "y":
                    st["prev_y"] += 1
                elif pe == "l":
                    st["prev_l"] += 1

    def eval_prefix(pref: str) -> dict:
        pairs = []
        for bare_w, bst in sorted(w_stats.items()):
            if bare_w == "aiin" or len(bare_w) < 2:
                continue
            pref_w = pref + bare_w
            if pref_w not in w_stats:
                continue
            pst = w_stats[pref_w]
            if bst["n"] >= 15 and pst["n"] >= 15:
                b_w0 = bst["w0"] / bst["n"] * 100.0
                p_w0 = pst["w0"] / pst["n"] * 100.0
                b_pr = bst["prev_r"] / max(bst["non_bos"], 1) * 100.0
                p_pr = pst["prev_r"] / max(pst["non_bos"], 1) * 100.0
                b_py = bst["prev_y"] / max(bst["non_bos"], 1) * 100.0
                p_py = pst["prev_y"] / max(pst["non_bos"], 1) * 100.0
                pairs.append(
                    {
                        "bare": bare_w,
                        "pref": pref_w,
                        "bare_n": bst["n"],
                        "pref_n": pst["n"],
                        "bare_w0": round(b_w0, 1),
                        "pref_w0": round(p_w0, 1),
                        "diff_w0_pref_minus_bare": round(p_w0 - b_w0, 1),
                        "bare_prev_r": round(b_pr, 1),
                        "pref_prev_r": round(p_pr, 1),
                        "diff_prev_r_bare_minus_pref": round(b_pr - p_pr, 1),
                        "bare_prev_y": round(b_py, 1),
                        "pref_prev_y": round(p_py, 1),
                        "diff_prev_y_pref_minus_bare": round(p_py - b_py, 1),
                    }
                )
        n_p = len(pairs)
        dw0 = [x["diff_w0_pref_minus_bare"] for x in pairs]
        dpr = [x["diff_prev_r_bare_minus_pref"] for x in pairs]
        dpy = [x["diff_prev_y_pref_minus_bare"] for x in pairs]

        def safe_wilc(vals: list[float]) -> float:
            nz = [v for v in vals if abs(v) > 1e-9]
            if len(nz) < 4:
                return 1.0
            return float(wilcoxon(nz, alternative="greater").pvalue)

        p_w0 = safe_wilc(dw0)
        p_pr = safe_wilc(dpr)
        p_py = safe_wilc(dpy)

        # Pooled Fisher across all pairs
        tot_b_w0 = sum(w_stats[x["bare"]]["w0"] for x in pairs)
        tot_b_n = sum(w_stats[x["bare"]]["n"] for x in pairs)
        tot_p_w0 = sum(w_stats[x["pref"]]["w0"] for x in pairs)
        tot_p_n = sum(w_stats[x["pref"]]["n"] for x in pairs)
        _, fp_w0 = fisher_exact([[tot_p_w0, tot_p_n - tot_p_w0], [tot_b_w0, tot_b_n - tot_b_w0]])

        tot_b_r = sum(w_stats[x["bare"]]["prev_r"] for x in pairs)
        tot_b_nb = sum(w_stats[x["bare"]]["non_bos"] for x in pairs)
        tot_p_r = sum(w_stats[x["pref"]]["prev_r"] for x in pairs)
        tot_p_nb = sum(w_stats[x["pref"]]["non_bos"] for x in pairs)
        _, fp_r = fisher_exact([[tot_b_r, tot_b_nb - tot_b_r], [tot_p_r, tot_p_nb - tot_p_r]])

        tot_b_y = sum(w_stats[x["bare"]]["prev_y"] for x in pairs)
        tot_p_y = sum(w_stats[x["pref"]]["prev_y"] for x in pairs)
        _, fp_y = fisher_exact([[tot_p_y, tot_p_nb - tot_p_y], [tot_b_y, tot_b_nb - tot_b_y]])

        print(
            f"  [Prefix '{pref}-' (n={n_p} pairs, excl aiin)] "
            f"W0: pref {tot_p_w0/max(tot_p_n,1)*100:.1f}% vs bare {tot_b_w0/max(tot_b_n,1)*100:.1f}% "
            f"(+{np.mean(dw0):.1f}pp, {sum(1 for v in dw0 if v>0)}/{n_p}, Wilc p={p_w0:.2e}, Fish p={fp_w0:.2e}) | "
            f"prev_-r: bare {tot_b_r/max(tot_b_nb,1)*100:.1f}% vs pref {tot_p_r/max(tot_p_nb,1)*100:.1f}% "
            f"(+{np.mean(dpr):.1f}pp, Wilc p={p_pr:.2e}, Fish p={fp_r:.2e}) | "
            f"prev_-y: pref {tot_p_y/max(tot_p_nb,1)*100:.1f}% vs bare {tot_b_y/max(tot_b_nb,1)*100:.1f}% "
            f"(+{np.mean(dpy):.1f}pp, Wilc p={p_py:.2e}, Fish p={fp_y:.2e})"
        )
        return {
            "n_pairs": n_p,
            "pooled_pref_w0_pct": round(tot_p_w0 / max(tot_p_n, 1) * 100.0, 2),
            "pooled_bare_w0_pct": round(tot_b_w0 / max(tot_b_n, 1) * 100.0, 2),
            "mean_w0_diff_pp": round(float(np.mean(dw0)), 2) if dw0 else 0.0,
            "n_pos_w0": sum(1 for v in dw0 if v > 0),
            "w0_wilcoxon_p": p_w0,
            "w0_fisher_p": float(fp_w0),
            "pooled_bare_prev_r_pct": round(tot_b_r / max(tot_b_nb, 1) * 100.0, 2),
            "pooled_pref_prev_r_pct": round(tot_p_r / max(tot_p_nb, 1) * 100.0, 2),
            "mean_prev_r_diff_pp": round(float(np.mean(dpr)), 2) if dpr else 0.0,
            "prev_r_wilcoxon_p": p_pr,
            "prev_r_fisher_p": float(fp_r),
            "pooled_pref_prev_y_pct": round(tot_p_y / max(tot_p_nb, 1) * 100.0, 2),
            "pooled_bare_prev_y_pct": round(tot_b_y / max(tot_b_nb, 1) * 100.0, 2),
            "mean_prev_y_diff_pp": round(float(np.mean(dpy)), 2) if dpy else 0.0,
            "prev_y_wilcoxon_p": p_py,
            "prev_y_fisher_p": float(fp_y),
            "top_pairs": sorted(pairs, key=lambda x: -(x["bare_n"] + x["pref_n"]))[:12],
        }

    res_d = eval_prefix("d")
    res_s = eval_prefix("s")
    res_o = eval_prefix("o")

    res = {
        "experiment": "Exp913_290Fig_Milestone_CodexWide_Bare_vs_d_s_o_Onset_Alternation",
        "prefix_d": res_d,
        "prefix_s": res_s,
        "prefix_o": res_o,
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp913_290fig_milestone_prev_ending_r_vs_y_bare_vs_sd_onset_alternation_codex_wide.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    run_exp913()
