#!/usr/bin/env python3
"""
Exp445: Within-Folio Cohesion of Herbal-A Line-Opening Headers (w0) —
Do w0 Headers on the SAME Plant Page Share Stems, Prefixes, or Vertical Column Priming?

Tests across all Herbal-A plant folios (f1r-f57r, >= 4 lines per folio):
  1. Same-Folio w0 Pair Similarity (Levenshtein <= 1 AND Same-Prefix rate) vs. 1,000x
     cross-folio w0-pool permutation (preserving exact folio line counts!).
  2. Vertical Column Priming (Adjacent lines i & i+1 w0 vs. Non-Adjacent lines on the
     SAME folio): Do consecutive line-opening headers repeat the same prefix or d<=1 form
     (like a vertical catalog column of parallel plant-part entries)?
"""
import json
import random
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots
from exp444_herbalA_para_first_word_p0_vs_subsequent_w0_headers import _lev1

OUT_JSON = ROOT / "results" / "exp445_herbalA_same_folio_w0_header_cohesion_and_stem_sharing.json"


def run_exp445() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    folio_w0 = defaultdict(list)
    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if ln.section == "H" and "P" in lt and str(ln.language) == "A" and len(ws) >= 4:
            folio_w0[ln.folio].append((ws[0], _extract_5slots(ws[0], sub_map)[0]))

    groups = [v for _, v in sorted(folio_w0.items()) if len(v) >= 4]
    sizes = [len(g) for g in groups]

    # 1. Same-folio w0 pair similarity vs 1,000x cross-folio pool shuffle
    def _group_rates(grps: list[list[tuple[str, str]]]) -> tuple[float, float]:
        lev_h = pref_h = tot = 0
        for g in grps:
            for (w1, p1), (w2, p2) in combinations(g, 2):
                tot += 1
                if _lev1(w1, w2):
                    lev_h += 1
                if p1 == p2:
                    pref_h += 1
        return lev_h / max(tot, 1), pref_h / max(tot, 1)

    obs_lev, obs_pref = _group_rates(groups)
    pool = [item for g in groups for item in g]
    rng = random.Random(445)
    null_lev, null_pref = [], []
    for _ in range(1000):
        p2 = list(pool)
        rng.shuffle(p2)
        g2 = []
        idx = 0
        for sz in sizes:
            g2.append(p2[idx:idx + sz])
            idx += sz
        lv, pf = _group_rates(g2)
        null_lev.append(lv)
        null_pref.append(pf)

    p_lev = (1 + sum(x >= obs_lev - 1e-12 for x in null_lev)) / 1001.0
    p_pref = (1 + sum(x >= obs_pref - 1e-12 for x in null_pref)) / 1001.0

    # 2. Within-folio vertical column priming: Adjacent (i, i+1) vs within-folio shuffled line order
    def _adj_rates(grps: list[list[tuple[str, str]]]) -> tuple[float, float]:
        lev_h = pref_h = tot = 0
        for g in grps:
            for i in range(len(g) - 1):
                tot += 1
                if _lev1(g[i][0], g[i + 1][0]):
                    lev_h += 1
                if g[i][1] == g[i + 1][1]:
                    pref_h += 1
        return lev_h / max(tot, 1), pref_h / max(tot, 1)

    obs_adj_lev, obs_adj_pref = _adj_rates(groups)
    null_adj_lev, null_adj_pref = [], []
    for _ in range(1000):
        g_sh = []
        for g in groups:
            g_copy = list(g)
            rng.shuffle(g_copy)
            g_sh.append(g_copy)
        lv, pf = _adj_rates(g_sh)
        null_adj_lev.append(lv)
        null_adj_pref.append(pf)

    p_adj_lev = (1 + sum(x >= obs_adj_lev - 1e-12 for x in null_adj_lev)) / 1001.0
    p_adj_pref = (1 + sum(x >= obs_adj_pref - 1e-12 for x in null_adj_pref)) / 1001.0

    result = {
        "experiment": "Exp445",
        "n_herbalA_folios_ge4_lines": len(groups),
        "n_total_w0_headers": len(pool),
        "same_folio_w0_cohesion_vs_cross_folio_null": {
            "lev1_obs_pct": round(obs_lev * 100.0, 3),
            "lev1_null_pct": round(float(np.mean(null_lev)) * 100.0, 3),
            "lev1_ratio": round(obs_lev / max(float(np.mean(null_lev)), 1e-9), 2),
            "lev1_perm_p_gt": round(float(p_lev), 4),
            "same_prefix_obs_pct": round(obs_pref * 100.0, 2),
            "same_prefix_null_pct": round(float(np.mean(null_pref)) * 100.0, 2),
            "same_prefix_perm_p_gt": round(float(p_pref), 4),
        },
        "vertical_adjacent_line_w0_priming": {
            "adj_lev1_obs_pct": round(obs_adj_lev * 100.0, 3),
            "adj_lev1_null_pct": round(float(np.mean(null_adj_lev)) * 100.0, 3),
            "adj_lev1_ratio": round(obs_adj_lev / max(float(np.mean(null_adj_lev)), 1e-9), 2),
            "adj_lev1_perm_p_gt": round(float(p_adj_lev), 4),
            "adj_prefix_obs_pct": round(obs_adj_pref * 100.0, 2),
            "adj_prefix_null_pct": round(float(np.mean(null_adj_pref)) * 100.0, 2),
            "adj_prefix_perm_p_gt": round(float(p_adj_pref), 4),
        },
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp445 (Herbal-A Same-Folio w0 Header Cohesion & Vertical Column Priming) saved to {OUT_JSON}")
    sf = result["same_folio_w0_cohesion_vs_cross_folio_null"]
    va = result["vertical_adjacent_line_w0_priming"]
    print(f"  Same-Folio w0 : Lev<=1={sf['lev1_obs_pct']}% vs null {sf['lev1_null_pct']}% ({sf['lev1_ratio']}x, p={sf['lev1_perm_p_gt']:.4f}) | SamePrefix={sf['same_prefix_obs_pct']}% vs {sf['same_prefix_null_pct']}% (p={sf['same_prefix_perm_p_gt']:.4f})")
    print(f"  Vertical Adj  : Lev<=1={va['adj_lev1_obs_pct']}% vs null {va['adj_lev1_null_pct']}% ({va['adj_lev1_ratio']}x, p={va['adj_lev1_perm_p_gt']:.4f}) | SamePrefix={va['adj_prefix_obs_pct']}% vs {va['adj_prefix_null_pct']}% (p={va['adj_prefix_perm_p_gt']:.4f})")
    return result


if __name__ == "__main__":
    run_exp445()
