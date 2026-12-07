#!/usr/bin/env python3
"""
Exp920 ([920-Experiment Milestone — Hole L4-2 / L3-1]):
Decomposition of the Remaining 60.8% Within-Line Seam MI After 7-Buffer Strip
=============================================================================
Exp917 showed that stripping the 7 attested single-letter onset buffers
(s/d/y/t/p/r/l; 18.9% of tokens) removes 39.2% of within-line Seam MI, while
60.8% (0.11427b, z=+247.9) and complete mid-paragraph line-wrap reset (+4.0%,
NULL) survive underneath.

This experiment decomposes that 60.8% residual step-by-step:
  1. Which exact `(prev_end, next_onset)` character transitions drive the 60.8%
     residual after 7-buffer stripping?
  2. How much drops when we additionally strip `qo-`, `o-`, `ch-/sh-`, ALL 18
     canonical prefixes, ALL 18 canonical suffixes (suffix-only), and BOTH
     prefixes + suffixes down to pure bare core stems?
  3. Does the mid-paragraph line-wrap reset still hold even on pure bare core
     stems?

Zero historical plaintext words are claimed.
"""
import json
import math
import re
import sys
from collections import Counter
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


def top_mi_contributors(pairs: list[tuple[str, str]], top_k: int = 10) -> list[dict]:
    n = len(pairs)
    if n < 20:
        return []
    ca = Counter(a for a, _ in pairs)
    cb = Counter(b for _, b in pairs)
    cab = Counter(pairs)
    tot_mi = mutual_info(pairs)
    rows = []
    for (a, b), c in cab.items():
        contrib = (c / n) * math.log2((c * n) / (ca[a] * cb[b]))
        obs_rate = c / ca[a]
        exp_rate = cb[b] / n
        rows.append(
            {
                "pair": f"-{a} -> {b}-",
                "count": c,
                "contrib_bits": round(contrib, 5),
                "share_of_mi_pct": round(contrib / max(tot_mi, 1e-9) * 100.0, 2),
                "lift": round(obs_rate / max(exp_rate, 1e-9), 2),
            }
        )
    rows.sort(key=lambda x: x["contrib_bits"], reverse=True)
    return rows[:top_k]


def excess_mi(pairs: list[tuple[str, str]], n_shuf: int = 40, seed: int = 920) -> dict:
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


def run_exp920() -> dict:
    print("=== Exp920 (920-Exp Milestone): Decomposing the Residual 60.8% Within-Line Seam MI ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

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

    # Canonical 18 prefixes & 18 suffixes
    r1_set, _, r3_set, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def strip_att_prefs(w: str, prefs: tuple[str, ...]) -> str:
        for p in prefs:
            if w.startswith(p) and len(w) > len(p) + 1 and w[len(p) :] in att5:
                return w[len(p) :]
        return w

    def strip_7buf_plus_qo_uncond(w: str) -> str:
        if w.startswith("qo") and len(w) > 3:
            return w[2:]
        return strip_att_prefs(w, ("s", "d", "y", "t", "p", "r", "l"))

    def strip_all_18pre(w: str) -> str:
        _, rem, _ = strip_with_rings(w, r1_s, [])
        return rem if rem else w

    def strip_all_18suf(w: str) -> str:
        _, rem, _ = strip_with_rings(w, [], r3_s)
        return rem if rem else w

    def strip_core_stem(w: str) -> str:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        return rem if rem else w

    stages = [
        ("00_Raw", lambda w: w),
        ("01_Strip_7buf", lambda w: strip_att_prefs(w, ("s", "d", "y", "t", "p", "r", "l"))),
        ("02_Strip_7buf_plus_qo_att", lambda w: strip_att_prefs(w, ("qo", "s", "d", "y", "t", "p", "r", "l"))),
        ("03_Strip_7buf_plus_qo_all", strip_7buf_plus_qo_uncond),
        ("04_Strip_7buf_qo_o_chsh", lambda w: strip_att_prefs(w, ("qo", "ch", "sh", "s", "d", "y", "t", "p", "r", "l", "o"))),
        ("05_Strip_All_18Pre", strip_all_18pre),
        ("06_Strip_All_18Suf_Only", strip_all_18suf),
        ("07_Pure_Core_Stem_18x18", strip_core_stem),
    ]

    results = {}
    base_inline = None
    top_resid_7buf = []
    top_resid_core = []

    for name, fn in stages:
        inline_pairs = []
        wrap_pairs = []
        changed = 0
        tot = 0
        for para in para_lines:
            t_para = []
            for ws in para:
                tws = []
                for w in ws:
                    tot += 1
                    nw = fn(w)
                    if nw != w:
                        changed += 1
                    tws.append(nw)
                t_para.append(tws)
            for li, ws in enumerate(t_para):
                for a, b in zip(ws, ws[1:]):
                    inline_pairs.append((a[-1], b[0]))
                if li + 1 < len(t_para):
                    wrap_pairs.append((ws[-1][-1], t_para[li + 1][0][0]))

        in_res = excess_mi(inline_pairs, n_shuf=40, seed=920)
        wr_res = excess_mi(wrap_pairs, n_shuf=40, seed=921)
        if base_inline is None:
            base_inline = in_res["excess_mi"]
        ret_raw = in_res["excess_mi"] / max(base_inline, 1e-9) * 100.0
        wrap_ret = wr_res["excess_mi"] / max(in_res["excess_mi"], 1e-9) * 100.0

        if name == "01_Strip_7buf":
            top_resid_7buf = top_mi_contributors(inline_pairs, top_k=10)
        if name == "07_Pure_Core_Stem_18x18":
            top_resid_core = top_mi_contributors(inline_pairs, top_k=10)

        results[name] = {
            "changed_pct": round(changed / max(tot, 1) * 100.0, 2),
            "inline": in_res,
            "wrap": wr_res,
            "inline_retained_vs_raw_pct": round(ret_raw, 1),
            "wrap_retention_pct": round(wrap_ret, 2),
        }
        print(
            f"  [{name:25s} -{results[name]['changed_pct']:5.1f}%] "
            f"InLine MI={in_res['excess_mi']:.5f}b (z={in_res['z']:+6.1f}, {ret_raw:5.1f}% Raw) | "
            f"Wrap MI={wr_res['excess_mi']:+.5f}b (z={wr_res['z']:+4.1f}, ret={wrap_ret:+5.1f}%)"
        )

    print("  Top-5 residual transitions after 7-buffer strip:")
    for row in top_resid_7buf[:5]:
        print(
            f"    {row['pair']:10s} n={row['count']:4d} contrib={row['contrib_bits']:.5f}b "
            f"({row['share_of_mi_pct']:4.1f}% MI, lift={row['lift']:.2f}x)"
        )
    print("  Top-5 residual transitions on Pure Core Stem (18x18 stripped):")
    for row in top_resid_core[:5]:
        print(
            f"    {row['pair']:10s} n={row['count']:4d} contrib={row['contrib_bits']:.5f}b "
            f"({row['share_of_mi_pct']:4.1f}% MI, lift={row['lift']:.2f}x)"
        )

    out = {
        "experiment": "Exp920_920Exp_Milestone_Residual_61pct_Seam_MI_Decomposition",
        "stages": results,
        "top_residual_after_7buf": top_resid_7buf,
        "top_residual_on_pure_core": top_resid_core,
        "r1_prefixes_used": r1_s,
        "r3_suffixes_used": r3_s,
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp920_920exp_milestone_residual_61pct_seam_mi_qo_ch_sh_o_decomposition.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp920()
