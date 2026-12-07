#!/usr/bin/env python3
"""
Exp917 ([Hole L4-2 / L3-1]): Does Stripping All Verified Buffer Onsets
(s/d/y/t/p/r/l) Eliminate MS 408's Within-Line Seam MI & Line-Wrap Reset?
=========================================================================
Exp914 proved that `p/s/t/d` (W_0 + prev -y), `r/l/k/qo` (prev -y), and `y`
(W_0-only) act as context-conditioned onset buffers.

Crucial mechanistic test:
  When we progressively strip attested buffer onsets (`P+X -> X` whenever `X`
  is an attested MS 408 word occurring >= 5 times) across continuous `@P`
  paragraphs:
    - How much of MS 408's within-line `Ending -> Onset` excess MI (+0.185b)
      vanishes, and how much SURVIVES on the stripped core stream?
    - Does the mid-paragraph line-wrap reset (~0% retention) still hold on
      the stripped core stream?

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


def mutual_info(pairs: list[tuple[str, str]]) -> float:
    n = len(pairs)
    if n < 20:
        return 0.0
    ca = Counter(a for a, _ in pairs)
    cb = Counter(b for _, b in pairs)
    cab = Counter(pairs)
    mi = 0.0
    for (a, b), c in cab.items():
        mi += (c / n) * math.log2((c * n) / (ca[a] * cb[b]))
    return mi


def excess_mi(pairs: list[tuple[str, str]], n_shuf: int = 50, seed: int = 917) -> dict:
    obs = mutual_info(pairs)
    rng = np.random.default_rng(seed)
    a_list = [a for a, _ in pairs]
    b_list = [b for _, b in pairs]
    shufs = []
    for _ in range(n_shuf):
        bp = list(b_list)
        rng.shuffle(bp)
        shufs.append(mutual_info(list(zip(a_list, bp))))
    sm = float(np.mean(shufs))
    sd = float(np.std(shufs))
    return {
        "n_pairs": len(pairs),
        "raw_mi": round(obs, 5),
        "excess_mi": round(obs - sm, 5),
        "z": round((obs - sm) / max(sd, 1e-6), 2),
    }


def run_exp917() -> dict:
    print("=== Exp917 ([Hole L4-2/L3-1]): Buffer-Stripped Core Stream — Seam MI & Line-Wrap Reset ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    # Group continuous @P prose lines by folio, tracking paragraph breaks (@P0 vs +P0)
    para_lines = []
    cur_fol = None
    cur_para = []
    for r in lines:
        if r.locus_class != "P" or not r.tokens:
            if cur_para:
                para_lines.append(cur_para)
                cur_para = []
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.folio != cur_fol or r.is_para_start_line:
            if cur_para:
                para_lines.append(cur_para)
            cur_para = [ws]
            cur_fol = r.folio
        else:
            cur_para.append(ws)
    if cur_para:
        para_lines.append(cur_para)

    all_ws = [w for para in para_lines for ws in para for w in ws]
    cnt = Counter(all_ws)
    att5 = {w for w, c in cnt.items() if c >= 5 and len(w) >= 2}

    def transform_word(w: str, prefs: tuple[str, ...]) -> str:
        for p in prefs:
            if w.startswith(p) and len(w) > len(p) + 1 and w[len(p) :] in att5:
                return w[len(p) :]
        return w

    configs = [
        ("00_Raw", ()),
        ("01_Strip_sd", ("s", "d")),
        ("02_Strip_sdy", ("s", "d", "y")),
        ("03_Strip_sdytp", ("s", "d", "y", "t", "p")),
        ("04_Strip_sdytprl", ("s", "d", "y", "t", "p", "r", "l")),
    ]

    results = {}
    base_inline = None
    for cname, prefs in configs:
        inline_pairs = []
        wrap_pairs = []
        n_changed = 0
        tot = 0
        for para in para_lines:
            t_para = []
            for ws in para:
                tws = []
                for w in ws:
                    tot += 1
                    nw = transform_word(w, prefs) if prefs else w
                    if nw != w:
                        n_changed += 1
                    tws.append(nw)
                t_para.append(tws)
            for li, ws in enumerate(t_para):
                for a, b in zip(ws, ws[1:]):
                    inline_pairs.append((a[-1], b[0]))
                if li + 1 < len(t_para):
                    wrap_pairs.append((ws[-1][-1], t_para[li + 1][0][0]))

        in_res = excess_mi(inline_pairs, n_shuf=40, seed=917)
        wr_res = excess_mi(wrap_pairs, n_shuf=40, seed=918)
        if base_inline is None:
            base_inline = in_res["excess_mi"]
        retained_of_raw_pct = in_res["excess_mi"] / max(base_inline, 1e-9) * 100.0
        wrap_ret_pct = wr_res["excess_mi"] / max(in_res["excess_mi"], 1e-9) * 100.0
        results[cname] = {
            "collapsed_pct": round(n_changed / max(tot, 1) * 100.0, 2),
            "inline": in_res,
            "wrap": wr_res,
            "inline_mi_retained_vs_raw_pct": round(retained_of_raw_pct, 1),
            "wrap_retention_pct": round(wrap_ret_pct, 2),
        }
        print(
            f"  [{cname:17s} -{results[cname]['collapsed_pct']:4.1f}%] "
            f"InLine MI={in_res['excess_mi']:.5f}b (z={in_res['z']:+5.1f}, {retained_of_raw_pct:5.1f}% of Raw) | "
            f"Wrap MI={wr_res['excess_mi']:+.5f}b (z={wr_res['z']:+4.1f}, ret={wrap_ret_pct:+.1f}%)"
        )

    res = {
        "experiment": "Exp917_Buffer_Stripped_Core_Stream_Seam_MI_and_LineWrap_Reset",
        "configs": results,
        "sdytprl_inline_mi_drop_pct": round(100.0 - results["04_Strip_sdytprl"]["inline_mi_retained_vs_raw_pct"], 1),
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp917_buffer_stripped_core_stream_seam_mi_and_line_wrap_reset_test.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    run_exp917()
