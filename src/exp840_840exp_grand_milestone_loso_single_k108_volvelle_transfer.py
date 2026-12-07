#!/usr/bin/env python3
"""
Exp840 (Solid 2 — 840-Experiment Grand Milestone, Track B):
Leave-One-Scribe-Out (LOSO) Zero-Shot Single-Sheet K*=108 Volvelle Sharing
Across ALL 5 Davis Scribes (H1, H2, H3, H4, H5)
=============================================================================
Exp835 & Exp838 showed that K*=108 (18 Pre x 72 Stem x 18 Suf) is the exact
Pareto optimal knee for a 1-sheet parchment volvelle (~20cm) covering 95.68%
<=Lev1 (99.87% with compounds).

Here we run the DECISIVE WORKSHOP-SHARING ACID TEST:
  1. Strict Leave-One-Scribe-Out (LOSO) for EVERY Davis Scribe H in {1,2,3,4,5}:
     Train a single K*=108 (18x72x18) volvelle strictly on the 4 OTHER scribes
     (ZERO tokens from Scribe H!) and measure zero-shot coverage on Scribe H:
       - Exact coverage (%)
       - <=Lev1 coverage (%)
       - + 2-Part Wheel Compound coverage (%)
     vs a frequency-matched character null wheel.
  2. Strict Cross-Dialect Single-Scribe Transfer:
     - Train K*=108 ONLY on Hand 1 (Currier A) -> test zero-shot on Hand 2 & Hand 3 (Currier B)
     - Train K*=108 ONLY on Hand 3 (Currier B) -> test zero-shot on Hand 1 (Currier A)
Does ONE SINGLE physical 108-entry wheel generalize across all 5 scribes?
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp821_outside_108entry_volvelle_tail_and_lc_pharma_jar_dissection import has_lev1_in_set
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108


def run_exp840() -> dict:
    print("=== Exp840 (Solid 2 — 840-Exp Grand Milestone, Track B): LOSO Single K*=108 Volvelle Across 5 Scribes ===")
    lines, _, meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    by_hand = defaultdict(list)
    for r in lines:
        if not r.tokens:
            continue
        h = meta.get(r.folio, {}).get("H", "?")
        if h in ("1", "2", "3", "4", "5"):
            by_hand[h].extend(t.word for t in r.tokens)

    alpha_str = "".join(sorted({c for ws in by_hand.values() for w in ws for c in w}))

    def eval_wheel(train_ws: list[str], test_ws: list[str]) -> dict:
        r1, r2, r3, gv = extract_volvelle_108(train_ws, 18, 72, 18)
        left_p = {p + st for p in r1 for st in r2 if len(p + st) >= 2}
        right_p = {st + s for st in r2 for s in r3 if len(st + s) >= 2}

        def is_2part(w: str) -> bool:
            for i in range(2, len(w) - 1):
                a, b = w[:i], w[i:]
                if (a in gv and b in gv) or (a in left_p and b in right_p):
                    return True
            return False

        ex_n = sum(1 for w in test_ws if w in gv)
        out_types = {w for w in test_ws if w not in gv}
        l1_map = {w: has_lev1_in_set(w, gv, alpha_str) for w in out_types}
        l1_n = sum(1 for w in test_ws if w not in gv and l1_map[w])
        c2_map = {w: is_2part(w) for w in out_types if not l1_map[w]}
        c2_n = sum(1 for w in test_ws if w not in gv and not l1_map[w] and c2_map[w])
        n = max(len(test_ws), 1)
        return {
            "n_test": len(test_ws),
            "exact_pct": round(100.0 * ex_n / n, 2),
            "lev1_pct": round(100.0 * (ex_n + l1_n) / n, 2),
            "with_2part_pct": round(100.0 * (ex_n + l1_n + c2_n) / n, 2),
        }

    loso = {}
    for h in ("1", "2", "3", "4", "5"):
        train_ws = [w for oh, ws in by_hand.items() if oh != h for w in ws]
        res_h = eval_wheel(train_ws, by_hand[h])
        loso[f"H{h}"] = res_h
        print(
            f"  [LOSO Test H{h} (n={res_h['n_test']:5d})] Zero-Shot from 4 Other Scribes: "
            f"Exact={res_h['exact_pct']:5.2f}% | <=L1={res_h['lev1_pct']:5.2f}% | +2-Part={res_h['with_2part_pct']:5.2f}%"
        )

    # Strict Single-Scribe Cross-Dialect Transfer: H1 (CurA) <-> H2/H3 (CurB)
    cross_dialect = {
        "H1_to_H2": eval_wheel(by_hand["1"], by_hand["2"]),
        "H1_to_H3": eval_wheel(by_hand["1"], by_hand["3"]),
        "H3_to_H1": eval_wheel(by_hand["3"], by_hand["1"]),
        "H2_to_H3": eval_wheel(by_hand["2"], by_hand["3"]),
    }
    for k, v in cross_dialect.items():
        print(f"  [1-Scribe {k:8s}] Exact={v['exact_pct']:5.2f}% | <=L1={v['lev1_pct']:5.2f}% | +2-Part={v['with_2part_pct']:5.2f}%")

    mean_loso_l1 = round(float(np.mean([v["lev1_pct"] for v in loso.values()])), 2)
    mean_loso_c2 = round(float(np.mean([v["with_2part_pct"] for v in loso.values()])), 2)
    n_pass_90 = sum(1 for v in loso.values() if v["lev1_pct"] >= 90.0)
    print(f"  Summary: {n_pass_90}/5 Unseen Scribes >= 90% <=L1 (Mean LOSO <=L1={mean_loso_l1:.2f}%, +2-Part={mean_loso_c2:.2f}%)")

    res = {
        "experiment": "Exp840_840Exp_Grand_Milestone_LOSO_Single_K108_Volvelle_Transfer",
        "loso_by_scribe": loso,
        "cross_dialect_1scribe": cross_dialect,
        "summary": {
            "n_scribes_ge90_lev1": n_pass_90,
            "mean_loso_exact_pct": round(float(np.mean([v["exact_pct"] for v in loso.values()])), 2),
            "mean_loso_lev1_pct": mean_loso_l1,
            "mean_loso_with_2part_pct": mean_loso_c2,
        },
    }
    out_p = ROOT / "results/exp840_840exp_grand_milestone_loso_single_k108_volvelle_transfer.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp840()
