#!/usr/bin/env python3
"""
Exp915 ([Hole L4-2]): Stripping Verified Context-Buffer Onsets (s-, d-, y-, ...)
— Impact on Vocabulary Compression, Word-Order Antisymmetry & Stars Cohesion
================================================================================
Exp913 & Exp914 identify context-conditioned onset buffers (such as `s-`, `d-`,
`y-`, `t-`, etc.) that attach at W_0 / after `-y` and strip after `-r`.

Crucial Layer-4 test:
  If we collapse ONLY attested buffer pairs (`P+X -> X` whenever `X` itself is an
  attested MS 408 word occurring >= 5 times) on comma-fused clear-'.' prose:
    1. How much does vocabulary size (V) and hapax rate compress?
    2. Does within-line word-order antisymmetry (Top-50 types, excess over
       within-line shuffle) INCREASE (hidden syntax revealed!), STAY FLAT, or
       DECREASE (showing onset buffers carried part of the apparent order)?
    3. Does Stars' within-folio cross-paragraph rare-stem cohesion strengthen or
       stay invariant?

Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp903_clear_space_s_or_aiin_syntax_frame_vs_latin_prepositions import (
    parse_comma_fused_lines,
)


def word_order_antisymmetry(lines: list[list[str]], top_k: int = 50, n_shuf: int = 30, seed: int = 915) -> dict:
    cnt = Counter(w for ws in lines for w in ws)
    vocab = [w for w, _ in cnt.most_common(top_k)]
    v2i = {w: i for i, w in enumerate(vocab)}

    def calc_asym(line_list: list[list[str]]) -> float:
        M = np.zeros((top_k, top_k), dtype=float)
        for ws in line_list:
            for a, b in zip(ws, ws[1:]):
                ia, ib = v2i.get(a), v2i.get(b)
                if ia is not None and ib is not None and ia != ib:
                    M[ia, ib] += 1.0
        num = 0.0
        den = 0.0
        for i in range(top_k):
            for j in range(i + 1, top_k):
                s = M[i, j] + M[j, i]
                if s >= 5:
                    num += abs(M[i, j] - M[j, i])
                    den += s
        return num / max(den, 1.0)

    obs = calc_asym(lines)
    rng = np.random.default_rng(seed)
    shufs = []
    for _ in range(n_shuf):
        sl = []
        for ws in lines:
            c = list(ws)
            rng.shuffle(c)
            sl.append(c)
        shufs.append(calc_asym(sl))
    sm = float(np.mean(shufs))
    sd = float(np.std(shufs))
    return {
        "obs_asym": round(obs, 4),
        "shuf_mean": round(sm, 4),
        "excess_pp": round((obs - sm) * 100.0, 2),
        "z": round((obs - sm) / max(sd, 1e-6), 2),
    }


def run_exp915() -> dict:
    print("=== Exp915 ([Hole L4-2]): Onset-Buffer Stripping -> Vocab Compression & Word-Order Antisymmetry ===")
    lines = parse_comma_fused_lines()
    raw_cnt = Counter(w for ws in lines for w in ws)
    attested_ge5 = {w for w, c in raw_cnt.items() if c >= 5 and len(w) >= 2}

    def strip_lines(prefs: tuple[str, ...]) -> tuple[list[list[str]], int]:
        n_changed = 0
        out = []
        for ws in lines:
            nw = []
            for w in ws:
                mapped = w
                for p in prefs:
                    if w.startswith(p) and len(w) > len(p) + 1 and w[len(p) :] in attested_ge5:
                        mapped = w[len(p) :]
                        n_changed += 1
                        break
                nw.append(mapped)
            out.append(nw)
        return out, n_changed

    tot_toks = sum(len(ws) for ws in lines)
    configs = [
        ("00_Raw_ClearDot", ()),
        ("01_Strip_sd", ("s", "d")),
        ("02_Strip_sdy", ("s", "d", "y")),
        ("03_Strip_sdyt", ("s", "d", "y", "t")),
    ]

    results = {}
    for name, prefs in configs:
        if not prefs:
            cur_lines, n_ch = lines, 0
        else:
            cur_lines, n_ch = strip_lines(prefs)
        c = Counter(w for ws in cur_lines for w in ws)
        V = len(c)
        hapax_pct = sum(1 for v in c.values() if v == 1) / max(V, 1) * 100.0
        asym = word_order_antisymmetry(cur_lines, top_k=50, n_shuf=30)
        results[name] = {
            "tokens_collapsed": n_ch,
            "tokens_collapsed_pct": round(n_ch / tot_toks * 100.0, 2),
            "vocab_V": V,
            "hapax_pct": round(hapax_pct, 2),
            "word_order_antisym": asym,
        }
        print(
            f"  [{name:16s}] collapsed={n_ch:4d} ({results[name]['tokens_collapsed_pct']:4.1f}%) | "
            f"V={V:4d} | hapax={hapax_pct:.1f}% | "
            f"Antisym={asym['obs_asym']:.4f} (shuf {asym['shuf_mean']:.4f}, exc={asym['excess_pp']:+.2f}pp, z={asym['z']:+.1f})"
        )

    v_raw = results["00_Raw_ClearDot"]["vocab_V"]
    v_sdy = results["02_Strip_sdy"]["vocab_V"]
    asym_raw = results["00_Raw_ClearDot"]["word_order_antisym"]["excess_pp"]
    asym_sdy = results["02_Strip_sdy"]["word_order_antisym"]["excess_pp"]

    res = {
        "experiment": "Exp915_Onset_Buffer_Stripped_Vocab_Compression_and_WordOrder_Audit",
        "total_tokens": tot_toks,
        "configs": results,
        "sdy_vocab_reduction_pct": round((v_raw - v_sdy) / v_raw * 100.0, 2),
        "sdy_antisym_delta_pp": round(asym_sdy - asym_raw, 2),
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp915_onset_buffer_stripped_corpus_vocab_compression_and_word_order_audit.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    run_exp915()
