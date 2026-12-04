#!/usr/bin/env python3
"""
Exp513: Exact Grammatical Effect of Each of MS 408's 14 Right-Core Blocks —
Paired Same-Root Line-Position Shift & Partner Selectivity Atlas!

Mirroring Exp511 on the opposite side of the compound, Exp509 isolated 14
RIGHT_CORE_DOMINANT blocks (l, e, k, th, kh, y, ...).
For each right block R, we find every left/root partner A where BOTH the
compound (A + R) and standalone A occur, and compute:
    delta(A, R) = mean_pos(A + R) - mean_pos(A)
Tests:
  1. Overall pooled shift across all 14 right blocks (do right blocks push
     roots later toward line-final positions?).
  2. Per-block mean shift, Wilcoxon p-value, partner entropy, and Top-3 partners.
  3. Blind Odd -> Even replication of the 14 right blocks' paired shifts!
"""
import json
import math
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

OUT_JSON = ROOT / "results" / "exp513_14_right_core_blocks_paired_shift_and_selectivity_atlas.json"


def _sec(folio: str) -> str:
    n = _fnum(folio)
    if n <= 57:
        return "Herbal_A"
    if 75 <= n <= 84:
        return "Balneo"
    if 103 <= n <= 116:
        return "Q20"
    return "Other"


def _entropy(cnt: Counter) -> float:
    tot = sum(cnt.values())
    if tot <= 0:
        return 0.0
    return float(-sum((c / tot) * math.log2(c / tot) for c in cnt.values() if c > 0))


def run_exp513() -> dict:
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
    left_partners = defaultdict(Counter)
    sec_cnt = defaultdict(Counter)

    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3:
            continue
        fn = _fnum(ln.folio)
        is_odd = (fn % 2 == 1)
        sec = _sec(ln.folio)
        n = len(ln.tokens)
        for j, t in enumerate(ln.tokens):
            pl = _peel(t.word, ROT_PREFS, CLOSE_SUFS)
            blks = _split_atomic(pl, pos, cset)
            rel = j / (n - 1)
            for bi, b in enumerate(blks):
                tot_blk[b] += 1
                r_lbl = "STANDALONE" if len(blks) == 1 else ("LEFT_A" if bi == 0 else "RIGHT_B")
                role_cnt[b][r_lbl] += 1
                sec_cnt[b][sec] += 1
            if len(blks) == 1:
                standalone_pos_all[blks[0]].append(rel)
                (standalone_pos_odd if is_odd else standalone_pos_even)[blks[0]].append(rel)
            elif len(blks) == 2:
                pair = (blks[0], blks[1])
                comp_pos_all[pair].append(rel)
                (comp_pos_odd if is_odd else comp_pos_even)[pair].append(rel)
                left_partners[blks[1]][blks[0]] += 1

    top97 = [b for b, _ in tot_blk.most_common(97)]
    right14 = [
        b for b in top97
        if (role_cnt[b]["STANDALONE"] / max(sum(role_cnt[b].values()), 1) < 0.50)
        and (role_cnt[b]["RIGHT_B"] > role_cnt[b]["LEFT_A"])
    ]

    block_rows = []
    all_deltas = []
    odd_means, even_means = [], []

    for R in right14:
        deltas = []
        d_odd, d_even = [], []
        for (a, b), rps in comp_pos_all.items():
            if b == R and len(rps) >= 3 and len(standalone_pos_all[a]) >= 5:
                d = float(np.mean(rps) - np.mean(standalone_pos_all[a]))
                deltas.append(d)
                all_deltas.append(d)
            if b == R and len(comp_pos_odd[(a, b)]) >= 2 and len(standalone_pos_odd[a]) >= 3:
                d_odd.append(float(np.mean(comp_pos_odd[(a, b)]) - np.mean(standalone_pos_odd[a])))
            if b == R and len(comp_pos_even[(a, b)]) >= 2 and len(standalone_pos_even[a]) >= 3:
                d_even.append(float(np.mean(comp_pos_even[(a, b)]) - np.mean(standalone_pos_even[a])))

        mean_d = float(np.mean(deltas)) if deltas else 0.0
        wp = float(wilcoxon(deltas).pvalue) if len(deltas) >= 6 else 1.0
        if d_odd and d_even:
            odd_means.append(float(np.mean(d_odd)))
            even_means.append(float(np.mean(d_even)))

        sc = sec_cnt[R]
        st = max(sc["Herbal_A"] + sc["Balneo"] + sc["Q20"], 1)
        direction = "PUSHES_LATE" if mean_d >= 0.04 else ("PULLS_EARLY" if mean_d <= -0.04 else "NEUTRAL")
        block_rows.append({
            "right_block": R,
            "total_count": int(tot_blk[R]),
            "n_paired_lefts": len(deltas),
            "mean_pos_shift": round(mean_d, 4),
            "wilcoxon_p": round(wp, 5) if wp >= 1e-4 else float(f"{wp:.3e}"),
            "direction": direction,
            "partner_entropy_bits": round(_entropy(left_partners[R]), 3),
            "top3_left_partners": [p for p, _ in left_partners[R].most_common(3)],
            "herbalA_pct": round(100.0 * sc["Herbal_A"] / st, 1),
            "balneo_pct": round(100.0 * sc["Balneo"] / st, 1),
            "q20_pct": round(100.0 * sc["Q20"] / st, 1),
        })

    block_rows.sort(key=lambda d: d["mean_pos_shift"], reverse=True)
    r_oe, p_oe = spearmanr(odd_means, even_means) if len(odd_means) >= 5 else (0.0, 1.0)
    w_all = wilcoxon(all_deltas) if len(all_deltas) >= 10 else None
    n_push_late = sum(1 for row in block_rows if row["direction"] == "PUSHES_LATE")
    n_pull_early = sum(1 for row in block_rows if row["direction"] == "PULLS_EARLY")

    out = {
        "experiment": "Exp513",
        "n_right_blocks": len(right14),
        "direction_counts": {
            "PUSHES_LATE": n_push_late,
            "NEUTRAL": len(right14) - n_push_late - n_pull_early,
            "PULLS_EARLY": n_pull_early,
        },
        "pooled_paired_shift_all_14": {
            "n_left_pairs": len(all_deltas),
            "mean_shift": round(float(np.mean(all_deltas)), 4) if all_deltas else 0.0,
            "wilcoxon_p": float(f"{w_all.pvalue:.3e}") if (w_all and w_all.pvalue < 1e-4) else (round(float(w_all.pvalue), 5) if w_all else 1.0),
        },
        "blind_odd_even_shift_replication": {
            "n_blocks_tested": len(odd_means),
            "spearman_r": round(float(r_oe), 4),
            "p_value": float(f"{p_oe:.3e}") if p_oe < 1e-4 else round(float(p_oe), 5),
        },
        "right14_shift_atlas": block_rows,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp513 (14 Right-Core Blocks Paired Shift Atlas) saved to {OUT_JSON}")
    print(f"  Pooled (n={len(all_deltas)} pairs): mean={out['pooled_paired_shift_all_14']['mean_shift']:+.4f} (p={out['pooled_paired_shift_all_14']['wilcoxon_p']}) | Odd->Even r={r_oe:+.4f} (p={p_oe:.3e})")
    for row in block_rows[:5] + block_rows[-3:]:
        print(f"    {row['right_block']:>5s}: shift={row['mean_pos_shift']:+.4f} (n={row['n_paired_lefts']:2d}, p={row['wilcoxon_p']}) [{row['direction']}] H_left={row['partner_entropy_bits']:.2f}b top={row['top3_left_partners']}")
    return out


if __name__ == "__main__":
    run_exp513()
