#!/usr/bin/env python3
"""
Exp499: Top-30 Consonant-Skeleton Directed Bigram Grammar (30x30) & Fixed Idioms!

Exp495 showed that Top-30 consonant skeletons cover 88.74% of all MS 408 prose with
r = +0.8763 line-position replication. Here we audit their 30x30 DIRECTED inline
transition matrix (s_i -> s_{i+1}):
  1. Blind Odd -> Even replication of the 900-cell directed PMI matrix (Spearman r, p).
  2. Currier A (Herbal-A) vs Currier B (Balneo + Q20) directed skeleton grammar
     alignment (Spearman r, p).
  3. Top-12 highest-PMI recurring consonant-skeleton idioms (count >= 30), and test
     whether they avoid mid-paragraph line wraps (Inline vs Wrap Fisher p)!
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp492_vowel_neutralized_consonant_skeleton_cohesion_and_compression import _cons_skel

OUT_JSON = ROOT / "results" / "exp499_top30_consonant_skeleton_bigram_syntax_and_fixed_idioms.json"


def _pmi_matrix(lines: list[list[str]], vocab: list[str]) -> tuple[np.ndarray, Counter]:
    idx = {w: i for i, w in enumerate(vocab)}
    k = len(vocab)
    bi = np.zeros((k, k), dtype=float)
    bi_cnt = Counter()
    for ln in lines:
        for j in range(len(ln) - 1):
            a, b = ln[j], ln[j + 1]
            if a in idx and b in idx:
                bi[idx[a], idx[b]] += 1.0
                bi_cnt[(a, b)] += 1
    tot = max(bi.sum(), 1.0)
    pa = bi.sum(axis=1, keepdims=True) / tot
    pb = bi.sum(axis=0, keepdims=True) / tot
    pab = (bi + 0.5) / (tot + 0.5 * k * k)
    pmi = np.log2(pab / np.maximum(pa @ pb, 1e-12))
    return pmi, bi_cnt


def run_exp499() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    all_lines, odd_lines, even_lines = [], [], []
    curA_lines, curB_lines = [], []
    skel_cnt = Counter()

    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3:
            continue
        fn = _fnum(ln.folio)
        sks = [_cons_skel(_peel(t.word, ROT_PREFS, CLOSE_SUFS)) for t in ln.tokens]
        all_lines.append((ln.folio, sks))
        for s in sks:
            skel_cnt[s] += 1
        if fn % 2 == 1:
            odd_lines.append(sks)
        else:
            even_lines.append(sks)
        if str(ln.language) == "A":
            curA_lines.append(sks)
        elif str(ln.language) == "B":
            curB_lines.append(sks)

    top30 = [s for s, _ in skel_cnt.most_common(30)]
    pmi_o, _ = _pmi_matrix(odd_lines, top30)
    pmi_e, _ = _pmi_matrix(even_lines, top30)
    pmi_a, _ = _pmi_matrix(curA_lines, top30)
    pmi_b, _ = _pmi_matrix(curB_lines, top30)
    pmi_all, bi_all = _pmi_matrix([x[1] for x in all_lines], top30)

    r_oe, p_oe = spearmanr(pmi_o.ravel(), pmi_e.ravel())
    r_ab, p_ab = spearmanr(pmi_a.ravel(), pmi_b.ravel())

    # Extract Top-12 fixed idioms (count >= 30, a != b)
    idx = {w: i for i, w in enumerate(top30)}
    idioms = []
    for (a, b), c in bi_all.items():
        if c >= 30 and a != b:
            idioms.append((float(pmi_all[idx[a], idx[b]]), int(c), a, b))
    idioms.sort(reverse=True)
    top12 = idioms[:12]
    top12_set = {(a, b) for _, _, a, b in top12}

    # Test whether Top-12 fixed skeleton idioms avoid mid-folio line wraps!
    in_hit, in_tot = 0, 0
    wr_hit, wr_tot = 0, 0
    for i in range(len(all_lines)):
        fol, sks = all_lines[i]
        for j in range(len(sks) - 1):
            in_tot += 1
            if (sks[j], sks[j + 1]) in top12_set:
                in_hit += 1
        if i + 1 < len(all_lines) and all_lines[i + 1][0] == fol:
            wr_tot += 1
            if (sks[-1], all_lines[i + 1][1][0]) in top12_set:
                wr_hit += 1

    or_wrap, p_wrap = fisher_exact([[in_hit, in_tot - in_hit], [wr_hit, wr_tot - wr_hit]])

    out = {
        "experiment": "Exp499",
        "blind_odd_even_30x30_pmi": {
            "n_cells": 900,
            "spearman_r": round(float(r_oe), 4),
            "p_value": float(f"{p_oe:.3e}") if p_oe < 1e-4 else round(float(p_oe), 5),
        },
        "currier_ab_30x30_pmi": {
            "n_cells": 900,
            "spearman_r": round(float(r_ab), 4),
            "p_value": float(f"{p_ab:.3e}") if p_ab < 1e-4 else round(float(p_ab), 5),
        },
        "top12_fixed_skeleton_idioms": [
            {"pair": f"{a} -> {b}", "pmi_bits": round(pmi, 3), "count": c}
            for pmi, c, a, b in top12
        ],
        "top12_idiom_line_wrap_avoidance": {
            "inline_rate_pct": round(in_hit / max(in_tot, 1) * 100.0, 3),
            "wrap_rate_pct": round(wr_hit / max(wr_tot, 1) * 100.0, 3),
            "inline_over_wrap_OR": round(float(or_wrap), 3),
            "fisher_p": float(f"{p_wrap:.3e}") if p_wrap < 1e-4 else round(float(p_wrap), 5),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp499 (Top-30 Consonant-Skeleton 30x30 Bigram Grammar) saved to {OUT_JSON}")
    print(f"  Blind Odd->Even 900-cell PMI: r={r_oe:+.4f} (p={p_oe:.2e}) | Currier A vs B: r={r_ab:+.4f} (p={p_ab:.2e})")
    print(f"  Top-12 Idioms Wrap Avoidance: InLine={out['top12_idiom_line_wrap_avoidance']['inline_rate_pct']:.3f}% vs Wrap={out['top12_idiom_line_wrap_avoidance']['wrap_rate_pct']:.3f}% (OR={or_wrap:.2f}x, p={p_wrap:.2e})")
    return out


if __name__ == "__main__":
    run_exp499()
