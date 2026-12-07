#!/usr/bin/env python3
"""
Exp973 ([Hole L4-2]): 29x29 Integrated Anchor Network Centrality Ranking
& Optimal High-Centrality vs Random vs Peripheral k=5 Crib Seeding Test
========================================================================
Exp964 proved MS 408's 29 prose-attested Pharma+Zodiac anchors form one
integrated folio co-occurrence graph, and Exp966 proved k=5 external cribs
hits 100% power (7.75x chance) on Celsus 29x29 positive control.

Operational Layer-4 optimization:
  Part A: Rank all 29 MS 408 integrated anchors by weighted degree & eigenvector
          centrality to identify the exact Top-5 optimal external crib targets
          (and test whether the 5 Dual-Channel anchors have higher centrality).
  Part B: On Celsus 29x29 Odd<->Even positive control, directly compare k=5
          seeding strategies:
            - Top-5 Highest-Centrality Hubs
            - Random k=5 (12 trials)
            - Bottom-5 Lowest-Centrality Peripheral Nodes
          measuring free-node exact recovery accuracy and QAP correlation r.

Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    load_latin_benchmark,
    strip_with_rings,
)
from exp950_950exp_grand_milestone_15hubs_vs_latin_ingredients_blind_qap_test import (
    cosine_cooc_matrix,
)
from exp955_seeded_crib_power_and_minimum_bilingual_anchor_threshold_13x13 import (
    seeded_qap_2opt,
)
from exp966_29x29_seeded_qap_scaling_test_celsus_posctrl import MED_29_PREFIXES


def eigen_centrality(M: np.ndarray) -> np.ndarray:
    vals, vecs = np.linalg.eigh(M)
    v = np.abs(vecs[:, -1])
    return v / max(np.max(v), 1e-12)


def run_exp973() -> dict:
    print("=== Exp973 ([Hole L4-2]): 29x29 Network Centrality & Optimal k=5 Crib Seeding ===")
    r961 = json.loads((ROOT / "results/exp961_960exp_milestone_open_layer4_physical_anchor_crib_benchmark.json").read_text(encoding="utf-8"))
    att = [a for a in r961["anchors"] if a["prose_tokens"] >= 1]
    stems_29 = [a["stem"] for a in att]
    ch_map = {a["stem"]: a["channel"] for a in att}
    dual5 = set(r961["counts"]["overlap_stems"])

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def strip_core(w: str) -> str:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        return rem if rem else w

    v_fol_cnt = defaultdict(Counter)
    v_fols = set()
    for r in lines:
        if r.locus_class != "P" or not r.tokens:
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        v_fols.add(r.folio)
        for w in ws:
            v_fol_cnt[r.folio][strip_core(w)] += 1
    M_ms = cosine_cooc_matrix(v_fol_cnt, stems_29, sorted(v_fols))

    w_deg = np.sum(M_ms, axis=1)
    e_cen = eigen_centrality(M_ms)
    ranked_ms = []
    for i, st in enumerate(stems_29):
        ranked_ms.append({
            "stem": st,
            "channel": ch_map[st],
            "is_dual5": st in dual5,
            "weighted_degree": round(float(w_deg[i]), 4),
            "eigenvector_centrality": round(float(e_cen[i]), 4),
            "prose_tokens": att[i]["prose_tokens"],
            "n_prose_folios": att[i]["n_prose_folios"],
        })
    ranked_ms.sort(key=lambda x: (-x["weighted_degree"], -x["eigenvector_centrality"]))

    d5_deg = [x["weighted_degree"] for x in ranked_ms if x["is_dual5"]]
    o24_deg = [x["weighted_degree"] for x in ranked_ms if not x["is_dual5"]]
    _, p_d5_deg = mannwhitneyu(d5_deg, o24_deg, alternative="two-sided")

    print("  Part A (MS 408 29x29 Top-5 Highest-Centrality Crib Targets):")
    for idx, x in enumerate(ranked_ms[:5], 1):
        print(f"    #{idx}: {x['stem']:6s} ({x['channel']:18s}) WDeg={x['weighted_degree']:.3f} Eig={x['eigenvector_centrality']:.3f} Fols={x['n_prose_folios']}")
    print(f"  Dual5 mean WDeg={np.mean(d5_deg):.3f} vs Other24={np.mean(o24_deg):.3f} (MW p={p_d5_deg:.4f})")

    # Part B: Celsus 29x29 Odd<->Even Positive Control: Top-5 vs Random-5 vs Bottom-5 Seeding
    _, lat_ws = load_latin_benchmark(max_tokens=35000)
    lat_ws = lat_ws[:34826]
    n_fols = 150
    chunk = max(1, len(lat_ws) // n_fols)
    lat_fol_cnt = defaultdict(Counter)
    lat_fols = []
    tot_c = Counter()
    for i in range(n_fols):
        f = f"L{i:03d}"
        lat_fols.append(f)
        for w in lat_ws[i * chunk : (i + 1) * chunk]:
            for p in MED_29_PREFIXES:
                if w.startswith(p):
                    lat_fol_cnt[f][p] += 1
                    tot_c[p] += 1
                    break
    med29 = [p for p, _ in tot_c.most_common(29)]
    A_odd = cosine_cooc_matrix(lat_fol_cnt, med29, lat_fols[0::2])
    A_even = cosine_cooc_matrix(lat_fol_cnt, med29, lat_fols[1::2])

    c_deg = np.sum(A_odd, axis=1)
    order_c = np.argsort(-c_deg).tolist()
    top5_idx = sorted(order_c[:5])
    bot5_idx = sorted(order_c[-5:])

    rng = np.random.default_rng(973)
    def eval_strategy(fixed_list: list[list[int]], base_seed: int) -> dict:
        rs, accs = [], []
        for ti, fixed in enumerate(fixed_list):
            free = [i for i in range(29) if i not in set(fixed)]
            r_opt, perm = seeded_qap_2opt(A_odd, A_even, fixed, n_restarts=10, seed=base_seed + ti)
            rs.append(r_opt)
            accs.append(sum(1 for i in free if perm[i] == i) / len(free) * 100.0)
        chance = 100.0 / 24.0
        return {
            "n_trials": len(fixed_list),
            "mean_free_acc_pct": round(float(np.mean(accs)), 2),
            "std_free_acc_pct": round(float(np.std(accs)), 2),
            "acc_lift_over_chance": round(float(np.mean(accs) / chance), 2),
            "mean_r": round(float(np.mean(rs)), 4),
        }

    # Run 8 independent seeds for Top-5 hubs & Bottom-5 peripheral, and 12 random k=5 draws
    res_top5 = eval_strategy([top5_idx for _ in range(8)], 97300)
    res_bot5 = eval_strategy([bot5_idx for _ in range(8)], 97400)
    rand_sets = [sorted(rng.choice(29, size=5, replace=False).tolist()) for _ in range(12)]
    res_rand5 = eval_strategy(rand_sets, 97500)

    print("  Part B (Celsus 29x29 PosCtrl k=5 Seeding Strategy Showdown):")
    print(f"    Top-5 Hubs      : FreeAcc={res_top5['mean_free_acc_pct']:5.1f}% ({res_top5['acc_lift_over_chance']:.2f}x chance) | r={res_top5['mean_r']:.4f}")
    print(f"    Random k=5      : FreeAcc={res_rand5['mean_free_acc_pct']:5.1f}% ({res_rand5['acc_lift_over_chance']:.2f}x chance) | r={res_rand5['mean_r']:.4f}")
    print(f"    Bottom-5 Periph : FreeAcc={res_bot5['mean_free_acc_pct']:5.1f}% ({res_bot5['acc_lift_over_chance']:.2f}x chance) | r={res_bot5['mean_r']:.4f}")

    out = {
        "experiment": "Exp973_29x29_Integrated_Anchor_Graph_Centrality_and_Optimal_5Crib_Seeding",
        "part_a_ms408_29_centrality": {
            "top5_priority_crib_targets": ranked_ms[:5],
            "bottom5_peripheral_anchors": ranked_ms[-5:],
            "dual5_mean_weighted_degree": round(float(np.mean(d5_deg)), 4),
            "other24_mean_weighted_degree": round(float(np.mean(o24_deg)), 4),
            "dual5_vs_other24_mw_p": round(float(p_d5_deg), 4),
            "full_29_ranking": ranked_ms,
        },
        "part_b_celsus_29x29_k5_seeding_strategies": {
            "top5_hubs": res_top5,
            "random_k5": res_rand5,
            "bottom5_peripheral": res_bot5,
            "top5_celsus_stems": [med29[i] for i in top5_idx],
            "bottom5_celsus_stems": [med29[i] for i in bot5_idx],
        },
        "plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp973_29x29_integrated_anchor_graph_centrality_and_optimal_5crib_seeding.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_path}")
    return out


if __name__ == "__main__":
    run_exp973()
