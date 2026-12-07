#!/usr/bin/env python3
"""
Exp892 ([Hole L3-1 Deepening]): Line-by-Line Trajectory of Within-Paragraph
Lev==1 Echo (Line k-1 -> Line k) & Line-0 Anchor Decay (Line 0 -> Line k)
=============================================================================
Exp886 proved that MS 408's adjacent-line Lev==1 echo (65% stem mutation +
35% inflection) is strictly paragraph-bounded (drops completely to zero at
paragraph breaks).

Here we trace HOW that echo unfolds line-by-line inside a paragraph (for
line index k = 1, 2, 3, 4, 5+):
  1. Adjacent-Line Echo (Line k-1 -> Line k): does the echo start weak at
     Line 0 -> Line 1 and ramp up, or stay constant from Line 1 onward?
  2. Line-0 Anchor Echo (Line 0 -> Line k, k = 1..5+): do lines 2, 3, 4, 5+
     still echo the paragraph's OPENING line (Line 0) above same-folio null,
     OR does Line 0 only affect Line 1 (pure rolling 1-line memory)?
Zero historical plaintext words are claimed.
"""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp881_pharma_sameblock_and_samefolio_label_to_prose_1to1_test import lev1
from exp886_adjacent_line_lev1_echo_inflection_vs_stem_mutation_anatomy import two_prop_z


def run_exp892() -> dict:
    print("=== Exp892 ([Hole L3-1 Deepening]): Within-Paragraph Line-by-Line Lev==1 & Line-0 Anchor Trajectory ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    by_fol = defaultdict(list)
    for r in lines:
        if r.locus_class == "P" or not r.tokens:
            if r.locus_class == "P" and r.tokens:
                by_fol[r.folio].append((r.locus_type.startswith("@"), [t.word for t in r.tokens]))

    # Build folio -> paragraphs -> lines
    folios = []
    for fol, seq in sorted(by_fol.items()):
        paras, cur = [], []
        for is_new, ws in seq:
            if is_new and cur:
                paras.append(cur)
                cur = []
            cur.append(ws)
        if cur:
            paras.append(cur)
        if sum(len(p) for p in paras) >= 6:
            folios.append(paras)

    rng = np.random.default_rng(892)
    # Track k = 1, 2, 3, 4, 5 (where 5 means k >= 5)
    adj_stats = {k: {"tot": 0, "obs": 0, "ctrl": 0} for k in range(1, 6)}
    anc_stats = {k: {"tot": 0, "obs": 0, "ctrl": 0} for k in range(1, 6)}

    for paras in folios:
        all_fol_lines = [ln for p in paras for ln in p if ln]
        if len(all_fol_lines) < 5:
            continue
        for p in paras:
            if len(p) < 2:
                continue
            l0_set = set(p[0])
            seen_para = set(p[0])
            for k in range(1, len(p)):
                kb = min(k, 5)
                prev_set = set(p[k - 1])
                # Random control line from the SAME folio (different line)
                rand_set = set(all_fol_lines[int(rng.integers(0, len(all_fol_lines)))])
                for w in p[k]:
                    if w in seen_para:
                        continue
                    adj_stats[kb]["tot"] += 1
                    if any(pw != w and lev1(w, pw) for pw in prev_set):
                        adj_stats[kb]["obs"] += 1
                    if any(rw != w and lev1(w, rw) for rw in rand_set):
                        adj_stats[kb]["ctrl"] += 1

                    anc_stats[kb]["tot"] += 1
                    if any(pw != w and lev1(w, pw) for pw in l0_set):
                        anc_stats[kb]["obs"] += 1
                    if any(rw != w and lev1(w, rw) for rw in rand_set):
                        anc_stats[kb]["ctrl"] += 1
                seen_para.update(p[k])

    adj_rows, anc_rows = [], []
    print("  [1. Adjacent-Line Echo: Line (k-1) -> Line k]")
    for k in range(1, 6):
        d = adj_stats[k]
        n = max(d["tot"], 1)
        o, c = 100.0 * d["obs"] / n, 100.0 * d["ctrl"] / n
        z = two_prop_z(d["obs"], n, d["ctrl"], n)
        lbl = f"L{k}" if k < 5 else "L5+"
        adj_rows.append({"line_k": lbl, "n": d["tot"], "obs_pct": round(o, 2), "ctrl_pct": round(c, 2), "excess_pp": round(o - c, 2), "z": round(z, 2)})
        print(f"    {lbl:3s} (n={d['tot']:5d}): {o:5.2f}% vs {c:5.2f}% ({o-c:+5.2f}pp, z={z:+5.2f})")

    print("  [2. Line-0 Anchor Echo: Line 0 -> Line k]")
    for k in range(1, 6):
        d = anc_stats[k]
        n = max(d["tot"], 1)
        o, c = 100.0 * d["obs"] / n, 100.0 * d["ctrl"] / n
        z = two_prop_z(d["obs"], n, d["ctrl"], n)
        lbl = f"L{k}" if k < 5 else "L5+"
        anc_rows.append({"line_k": lbl, "n": d["tot"], "obs_pct": round(o, 2), "ctrl_pct": round(c, 2), "excess_pp": round(o - c, 2), "z": round(z, 2)})
        print(f"    {lbl:3s} (n={d['tot']:5d}): {o:5.2f}% vs {c:5.2f}% ({o-c:+5.2f}pp, z={z:+5.2f})")

    out = {
        "experiment": "Exp892_WithinParagraph_LineByLine_Lev1_Echo_Trajectory_Audit",
        "adjacent_line_trajectory": adj_rows,
        "line0_anchor_trajectory": anc_rows,
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp892_within_paragraph_line_by_line_lev1_echo_trajectory_audit.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp892()
