#!/usr/bin/env python3
"""
Exp511: Exact Grammatical Effect of Each of MS 408's 15 Left-Head Blocks —
Paired Same-Root Line-Position Shift Atlas (pos(L + R) - pos(R))!

Exp509 isolated 15 LEFT_HEAD_DOMINANT blocks (o, c, a, d, r, qo, ...).
For each left block L, we find every root R where BOTH the compound (L + R) and
the standalone root R occur, and compute the paired line-position shift:
    delta(L, R) = mean_pos(L + R) - mean_pos(R)
Tests:
  1. Overall pooled shift across all 15 left blocks (do left blocks pull roots
     earlier or push them later?).
  2. Per-block mean shift & Wilcoxon p-value for every testable left block L.
  3. Blind Odd -> Even replication of the 15 left blocks' paired shifts (Spearman r, p)!
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp494_core_stem_strict_char_dag_topological_order_audit import _learn_dag_order
from exp502_atomic_dag_block_vocabulary_compression_and_typology import _split_atomic

OUT_JSON = ROOT / "results" / "exp511_15_left_head_blocks_paired_line_position_shift_atlas.json"


def run_exp511() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    odd_core = []
    for ln in lines_obj:
        if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and _fnum(ln.folio) % 2 == 1:
            for t in ln.tokens:
                odd_core.append(_peel(t.word, ROT_PREFS, CLOSE_SUFS))
    order = _learn_dag_order([list(w) for w in odd_core], max_chars=16)
    pos = {c: i for i, c in enumerate(order)}
    cset = set(order)

    tot_blk = Counter()
    role_cnt = defaultdict(Counter)
    standalone_pos_all = defaultdict(list)
    standalone_pos_odd = defaultdict(list)
    standalone_pos_even = defaultdict(list)
    comp_pos_all = defaultdict(list)
    comp_pos_odd = defaultdict(list)
    comp_pos_even = defaultdict(list)

    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3:
            continue
        fn = _fnum(ln.folio)
        is_odd = (fn % 2 == 1)
        n = len(ln.tokens)
        for j, t in enumerate(ln.tokens):
            pl = _peel(t.word, ROT_PREFS, CLOSE_SUFS)
            blks = _split_atomic(pl, pos, cset)
            rel = j / (n - 1)
            for bi, b in enumerate(blks):
                tot_blk[b] += 1
                r_lbl = "STANDALONE" if len(blks) == 1 else ("LEFT_A" if bi == 0 else "RIGHT_B")
                role_cnt[b][r_lbl] += 1
            if len(blks) == 1:
                standalone_pos_all[blks[0]].append(rel)
                (standalone_pos_odd if is_odd else standalone_pos_even)[blks[0]].append(rel)
            elif len(blks) == 2:
                pair = (blks[0], blks[1])
                comp_pos_all[pair].append(rel)
                (comp_pos_odd if is_odd else comp_pos_even)[pair].append(rel)

    top97 = [b for b, _ in tot_blk.most_common(97)]
    left15 = [
        b for b in top97
        if (role_cnt[b]["STANDALONE"] / max(sum(role_cnt[b].values()), 1) < 0.50)
        and (role_cnt[b]["LEFT_A"] >= role_cnt[b]["RIGHT_B"])
    ]

    # Measure paired shift delta(L, R) = pos(L+R) - pos(R)
    block_rows = []
    all_deltas = []
    odd_means, even_means = [], []

    for L in left15:
        deltas = []
        d_odd, d_even = [], []
        for (a, b), rps in comp_pos_all.items():
            if a == L and len(rps) >= 3 and len(standalone_pos_all[b]) >= 5:
                d = float(np.mean(rps) - np.mean(standalone_pos_all[b]))
                deltas.append(d)
                all_deltas.append(d)
            if a == L and len(comp_pos_odd[(a, b)]) >= 2 and len(standalone_pos_odd[b]) >= 3:
                d_odd.append(float(np.mean(comp_pos_odd[(a, b)]) - np.mean(standalone_pos_odd[b])))
            if a == L and len(comp_pos_even[(a, b)]) >= 2 and len(standalone_pos_even[b]) >= 3:
                d_even.append(float(np.mean(comp_pos_even[(a, b)]) - np.mean(standalone_pos_even[b])))

        mean_d = float(np.mean(deltas)) if deltas else 0.0
        wp = float(wilcoxon(deltas).pvalue) if len(deltas) >= 6 else 1.0
        if d_odd and d_even:
            odd_means.append(float(np.mean(d_odd)))
            even_means.append(float(np.mean(d_even)))

        direction = "PULLS_EARLY" if mean_d <= -0.04 else ("PUSHES_LATE" if mean_d >= 0.04 else "NEUTRAL")
        block_rows.append({
            "left_block": L,
            "n_paired_roots": len(deltas),
            "mean_pos_shift": round(mean_d, 4),
            "wilcoxon_p": round(wp, 5) if wp >= 1e-4 else float(f"{wp:.3e}"),
            "direction": direction,
        })

    block_rows.sort(key=lambda d: d["mean_pos_shift"])
    r_oe, p_oe = spearmanr(odd_means, even_means) if len(odd_means) >= 5 else (0.0, 1.0)
    w_all = wilcoxon(all_deltas) if len(all_deltas) >= 10 else None

    out = {
        "experiment": "Exp511",
        "n_left_blocks": len(left15),
        "pooled_paired_shift_all_15": {
            "n_root_pairs": len(all_deltas),
            "mean_shift": round(float(np.mean(all_deltas)), 4) if all_deltas else 0.0,
            "wilcoxon_p": float(f"{w_all.pvalue:.3e}") if (w_all and w_all.pvalue < 1e-4) else (round(float(w_all.pvalue), 5) if w_all else 1.0),
        },
        "blind_odd_even_shift_replication": {
            "n_blocks_tested": len(odd_means),
            "spearman_r": round(float(r_oe), 4),
            "p_value": float(f"{p_oe:.3e}") if p_oe < 1e-4 else round(float(p_oe), 5),
        },
        "left15_shift_atlas": block_rows,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp511 (15 Left-Head Blocks Paired Shift Atlas) saved to {OUT_JSON}")
    print(f"  Pooled (n={len(all_deltas)} pairs): mean={out['pooled_paired_shift_all_15']['mean_shift']:+.4f} (p={out['pooled_paired_shift_all_15']['wilcoxon_p']}) | Odd->Even r={r_oe:+.4f} (p={p_oe:.3e})")
    for row in block_rows[:5] + block_rows[-3:]:
        print(f"    {row['left_block']:4s} (n={row['n_paired_roots']:2d}): shift={row['mean_pos_shift']:+.4f} (p={row['wilcoxon_p']}) -> {row['direction']}")
    return out


if __name__ == "__main__":
    run_exp511()
