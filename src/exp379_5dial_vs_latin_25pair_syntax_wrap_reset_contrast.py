#!/usr/bin/env python3
"""
Exp379: Positive-Control Contrast — 25-Pair `Inline vs. Line-Wrap` Transition Matrix on
Authentic Medieval Latin Prose (*Apicius* & *Macer*) Wrapped to Exact MS 408 Line Lengths!

Exp377 showed that in MS 408, the 25-pair 5-dial MI drops from 0.8032b inline to 0.1734b across
mid-paragraph line wraps (`21.6%` overall retention, with `S->P` at `7.9%` and `S->G` at `0.0%`).

This positive-control experiment runs the EXACT same 25-pair bias-corrected MI calculation on
authentic *Apicius* (recipes) and *Macer Floridus* (herbal) wrapped to MS 408's exact line-length
distribution (`~9` words/line), quantifying the exact Wrap-Retention Gap between MS 408 and
wrapped natural Latin prose!
"""
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

OUT_JSON = ROOT / "results" / "exp379_5dial_vs_latin_25pair_syntax_wrap_reset_contrast.json"

SLOT_NAMES = ["P", "G", "V", "RF", "S"]


def _latin_5seg(w: str) -> tuple[str, str, str, str, str]:
    w = w.lower()
    return (
        w[:2] if len(w) >= 2 else w,
        w[2:3] if len(w) >= 3 else "NONE",
        next((c for c in w if c in "aeiou"), "NONE"),
        w[-3:-2] if len(w) >= 4 else "NONE",
        w[-2:] if len(w) >= 2 else w,
    )


def _mi_bc(pairs: list[tuple[str, str]], rng: random.Random, n_shuf: int = 10) -> float:
    n = len(pairs)
    if n < 10:
        return 0.0

    def _raw(ps):
        cx = Counter(x for x, _ in ps)
        cy = Counter(y for _, y in ps)
        cxy = Counter(ps)
        return float(sum((c / n) * math.log2((c / n) / ((cx[x] / n) * (cy[y] / n))) for (x, y), c in cxy.items()))

    obs = _raw(pairs)
    xs = [x for x, _ in pairs]
    ys = [y for _, y in pairs]
    nulls = []
    for _ in range(n_shuf):
        rng.shuffle(ys)
        nulls.append(_raw(list(zip(xs, ys))))
    return max(0.0, obs - float(np.mean(nulls)))


def _eval_wrapped_latin(words: list[str], line_len: int = 9, seed: int = 379) -> dict:
    tups = [_latin_5seg(w) for w in words[:30000]]
    inline_p, wrap_p = [], []
    for i in range(len(tups) - 1):
        if (i + 1) % line_len == 0:
            wrap_p.append((tups[i], tups[i + 1]))
        else:
            inline_p.append((tups[i], tups[i + 1]))

    rng = random.Random(seed)
    tot_in = tot_wr = 0.0
    sp_in = sp_wr = 0.0
    rets = []
    for i in range(5):
        for j in range(5):
            mi_i = _mi_bc([(a[i], b[j]) for a, b in inline_p], rng, n_shuf=10)
            mi_w = _mi_bc([(a[i], b[j]) for a, b in wrap_p], rng, n_shuf=10)
            tot_in += mi_i
            tot_wr += mi_w
            if mi_i > 0.005:
                rets.append(100.0 * mi_w / mi_i)
            if i == 4 and j == 0:
                sp_in, sp_wr = mi_i, mi_w
    return {
        "n_inline": len(inline_p),
        "n_wrap": len(wrap_p),
        "total_25pair_inline_bits": round(tot_in, 4),
        "total_25pair_wrap_bits": round(tot_wr, 4),
        "overall_wrap_retention_pct": round(100.0 * tot_wr / max(tot_in, 1e-12), 1),
        "S_to_P_inline_bits": round(sp_in, 4),
        "S_to_P_wrap_bits": round(sp_wr, 4),
        "S_to_P_retention_pct": round(100.0 * sp_wr / max(sp_in, 1e-12), 1),
        "median_channel_retention_pct": round(float(np.median(rets)), 1) if rets else 0.0,
    }


def run_exp379() -> dict:
    r377 = json.loads((ROOT / "results/exp377_5dial_bigram_transition_grammar_and_markov_predictability.json").read_text(encoding="utf-8"))
    lat_db = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))

    api_words = [w for w in lat_db["corpora"]["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha()]
    mac_words = [w for w in lat_db["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha()]

    api_res = _eval_wrapped_latin(api_words, line_len=9, seed=3791)
    mac_res = _eval_wrapped_latin(mac_words, line_len=9, seed=3792)

    ms_res = {
        "n_inline": r377["n_inline_bigrams"],
        "n_wrap": r377["n_midpara_wrap_bigrams"],
        "total_25pair_inline_bits": r377["total_25pair_inline_mi_bits"],
        "total_25pair_wrap_bits": r377["total_25pair_wrap_mi_bits"],
        "overall_wrap_retention_pct": r377["overall_wrap_retention_pct"],
        "S_to_P_inline_bits": r377["key_channels"]["S_to_P_domino"]["inline_mi_bits"],
        "S_to_P_wrap_bits": r377["key_channels"]["S_to_P_domino"]["wrap_mi_bits"],
        "S_to_P_retention_pct": r377["key_channels"]["S_to_P_domino"]["wrap_retention_pct"],
    }

    result = {
        "experiment": "Exp379",
        "MS408_Observed_25Pair": ms_res,
        "Latin_Apicius_Wrapped_25Pair": api_res,
        "Latin_Macer_Wrapped_25Pair": mac_res,
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp379 saved to {OUT_JSON}")
    for k, d in [("MS408_Observed", ms_res), ("Latin_Apicius_Wrapped", api_res), ("Latin_Macer_Wrapped", mac_res)]:
        print(f"  {k:24s}: Inline={d['total_25pair_inline_bits']:.3f}b -> Wrap={d['total_25pair_wrap_bits']:.3f}b (overall={d['overall_wrap_retention_pct']:5.1f}% | S->P={d['S_to_P_retention_pct']:5.1f}%)")
    return result


if __name__ == "__main__":
    run_exp379()
