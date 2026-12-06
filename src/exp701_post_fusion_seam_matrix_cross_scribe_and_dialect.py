#!/usr/bin/env python3
"""
Exp701 (Solid 1): Is the Post-Fusion Seam Grammar Universal Across Currier A/B and All 5 Scribes?
==================================================================================================
Exp698 proved that after 100% comma fusion, Seam coupling (Suf_i -> Pref_{i+1}) persists even on
hapax pairs (z = +2.94) and replicates Odd->Even (r = +0.8423, p = 7.9e-42).

This experiment tests whether the exact (Suf_i, Pref_{i+1}) Seam PMI matrix and excess z are:
  1. Shared between Currier A and Currier B (Spearman r across shared cells >= 10),
  2. Shared across disjoint scribes (Hand 1 vs Hand 2, Hand 2 vs Hand 3, Hand 1 vs Hand 3),
  3. Present individually in every major scribe and both dialects after 100% comma fusion.
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp689_4channel_affix_length_coupling_and_top_drivers import split_morph
from exp695_comma_fusion_and_it2a_adj_len_r_survival_test import parse_zl_with_seps
from exp698_non_comma_seam_coupling_drivers_after_100pct_fusion import compute_seam_excess, fuse_commas


def build_seam_pmi_matrix(lines_ws: list[list[str]], min_cell: int = 10) -> dict[tuple[str, str], float]:
    cs, cp, csp = Counter(), Counter(), Counter()
    tot = 0
    for ws in lines_ws:
        ms = [split_morph(w) for w in ws]
        for j in range(len(ws) - 1):
            s1 = ms[j][2] or "BARE"
            p2 = ms[j + 1][0] or "BARE"
            cs[s1] += 1
            cp[p2] += 1
            csp[(s1, p2)] += 1
            tot += 1
    pmi = {}
    for (s1, p2), c in csp.items():
        if c >= min_cell:
            pmi[(s1, p2)] = math.log2((c / tot) / ((cs[s1] / tot) * (cp[p2] / tot)))
    return pmi


def compare_pmi(pmi_a: dict, pmi_b: dict) -> dict:
    shared = sorted(set(pmi_a.keys()) & set(pmi_b.keys()))
    if len(shared) < 10:
        return {"n_shared_cells": len(shared), "spearman_r": 0.0, "p": 1.0}
    r, p = spearmanr([pmi_a[k] for k in shared], [pmi_b[k] for k in shared])
    return {"n_shared_cells": len(shared), "spearman_r": round(float(r), 4), "p": float(p)}


def run_exp701() -> dict:
    print("=== Exp701: Post-Fusion Seam Grammar Across Currier A/B & 5 Scribes ===")
    meta_lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_dial = {}
    fol_hand = {}
    for rec in meta_lines:
        if rec.locus_class == "P":
            fol_dial[rec.folio] = rec.language
            fol_hand[rec.folio] = rec.hand

    zl_raw = parse_zl_with_seps(ROOT / "data/ZL3b-n.txt")
    by_dial = defaultdict(list)
    by_hand = defaultdict(list)
    for fol, toks, seps in zl_raw:
        fw = fuse_commas(toks, seps)
        if len(fw) < 3:
            continue
        d = fol_dial.get(fol, "?")
        h = fol_hand.get(fol, "?")
        if d in ("A", "B"):
            by_dial[d].append(fw)
        if h in ("1", "2", "3", "4", "5"):
            by_hand[f"Hand_{h}"].append(fw)

    dial_stats = {}
    dial_pmis = {}
    for d in ("A", "B"):
        dial_stats[f"Currier_{d}"] = compute_seam_excess(by_dial[d], None, n_shuf=100, seed=7010 + ord(d))
        dial_pmis[d] = build_seam_pmi_matrix(by_dial[d], min_cell=8)

    hand_stats = {}
    hand_pmis = {}
    for idx, hk in enumerate(("Hand_1", "Hand_2", "Hand_3", "Hand_4", "Hand_5")):
        if len(by_hand[hk]) >= 20:
            hand_stats[hk] = compute_seam_excess(by_hand[hk], None, n_shuf=100, seed=7015 + idx)
            hand_pmis[hk] = build_seam_pmi_matrix(by_hand[hk], min_cell=5)

    ab_comp = compare_pmi(dial_pmis["A"], dial_pmis["B"])
    h12_comp = compare_pmi(hand_pmis["Hand_1"], hand_pmis["Hand_2"])
    h23_comp = compare_pmi(hand_pmis["Hand_2"], hand_pmis["Hand_3"])
    h13_comp = compare_pmi(hand_pmis["Hand_1"], hand_pmis["Hand_3"])

    n_sig_hands = sum(1 for v in hand_stats.values() if v["perm_z"] >= 2.0)

    out = {
        "experiment": "Exp701_PostFusion_Seam_Matrix_Cross_Scribe_and_Dialect",
        "by_dialect": dial_stats,
        "by_scribe": hand_stats,
        "pmi_matrix_replication": {
            "Currier_A_vs_B": ab_comp,
            "Hand_1_vs_Hand_2": h12_comp,
            "Hand_2_vs_Hand_3": h23_comp,
            "Hand_1_vs_Hand_3": h13_comp,
        },
        "summary": {
            "curA_seam_z": dial_stats["Currier_A"]["perm_z"],
            "curB_seam_z": dial_stats["Currier_B"]["perm_z"],
            "curA_vs_B_pmi_r": ab_comp["spearman_r"],
            "curA_vs_B_pmi_p": ab_comp["p"],
            "h2_vs_h3_pmi_r": h23_comp["spearman_r"],
            "h1_vs_h2_pmi_r": h12_comp["spearman_r"],
            "n_scribes_sig_z_ge_2": n_sig_hands,
            "n_scribes_tested": len(hand_stats),
        },
        "historical_plaintext_words_claimed": 0,
    }

    out_path = ROOT / "results/exp701_post_fusion_seam_matrix_cross_scribe_and_dialect.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for k, v in dial_stats.items():
        print(f"  {k:10s}: n={v['n_pairs']:5d}  exc={v['excess_r']:+.4f}  z={v['perm_z']:+6.2f}")
    for k, v in hand_stats.items():
        print(f"  {k:10s}: n={v['n_pairs']:5d}  exc={v['excess_r']:+.4f}  z={v['perm_z']:+6.2f}")
    print(f"  CurA vs CurB PMI ({ab_comp['n_shared_cells']} cells): r={ab_comp['spearman_r']:+.4f}, p={ab_comp['p']:.2e}")
    print(f"  H1 vs H2: r={h12_comp['spearman_r']:+.4f} | H2 vs H3: r={h23_comp['spearman_r']:+.4f} | H1 vs H3: r={h13_comp['spearman_r']:+.4f}")
    return out


if __name__ == "__main__":
    run_exp701()
