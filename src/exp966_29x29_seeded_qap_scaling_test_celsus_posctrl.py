#!/usr/bin/env python3
"""
Exp966 ([Hole L4-2]): Scaling Seeded QAP Crib Power from 13x13 to 29x29
(Matching MS 408's 29 Integrated Pharma+Zodiac Physical Anchors)
========================================================================
Exp964 proved that MS 408's 29 prose-attested Pharma+Zodiac anchors share
one integrated folio co-occurrence graph.

Operational Layer-4 scaling question:
  When we expand the medical folio co-occurrence network from 13x13 (Exp955)
  to 29x29 on Celsus Latin Odd<->Even Positive Control, does a larger graph
  make k=3, 5, 7, 10 external cribs MORE effective (richer edge constraints)
  or LESS effective (larger combinatorial search space)?

Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    load_latin_benchmark,
)
from exp950_950exp_grand_milestone_15hubs_vs_latin_ingredients_blind_qap_test import (
    cosine_cooc_matrix,
    pearson_r,
    upper_vec,
)
from exp955_seeded_crib_power_and_minimum_bilingual_anchor_threshold_13x13 import (
    seeded_qap_2opt,
)

MED_29_PREFIXES = [
    "aqu", "ole", "mel", "vin", "radic", "foli", "semin", "acet", "sal", "lact",
    "cer", "pic", "sanguin", "oss", "capit", "ventr", "febr", "dolor", "vulner", "cut",
    "ocul", "aur", "nerv", "ven", "urin", "calid", "frigid", "humid", "sicc", "medic",
    "cib", "pot", "balne", "unguent",
]


def run_exp966() -> dict:
    print("=== Exp966 ([Hole L4-2]): 29x29 Seeded QAP Scaling Test on Celsus Odd<->Even ===")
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
    true_r = pearson_r(upper_vec(A_odd), upper_vec(A_even))

    rng = np.random.default_rng(966)
    ks = [0, 3, 5, 7, 10]
    n_trials = 12
    n_null = 15
    curve = []
    for k_c in ks:
        n_free = 29 - k_c
        chance = 1.0 / n_free * 100.0
        null_rs = []
        for nt in range(n_null):
            fixed = sorted(rng.choice(29, size=k_c, replace=False).tolist()) if k_c > 0 else []
            p_rand = rng.permutation(29)
            B_shuf = A_even[np.ix_(p_rand, p_rand)]
            nr, _ = seeded_qap_2opt(A_odd, B_shuf, fixed, n_restarts=5, seed=96600 + k_c * 100 + nt)
            null_rs.append(nr)
        nm, ns = float(np.mean(null_rs)), float(np.std(null_rs))
        n_p95 = float(np.percentile(null_rs, 95))

        obs_rs, accs = [], []
        for tr in range(n_trials):
            fixed = sorted(rng.choice(29, size=k_c, replace=False).tolist()) if k_c > 0 else []
            free = [i for i in range(29) if i not in set(fixed)]
            r_opt, perm = seeded_qap_2opt(A_odd, A_even, fixed, n_restarts=8, seed=96700 + k_c * 100 + tr)
            obs_rs.append(r_opt)
            accs.append(sum(1 for i in free if perm[i] == i) / n_free * 100.0)

        mr = float(np.mean(obs_rs))
        ma = float(np.mean(accs))
        z_v = (mr - nm) / max(ns, 1e-6)
        pow95 = sum(1 for v in obs_rs if v > n_p95) / len(obs_rs) * 100.0
        curve.append({
            "k_cribs": k_c,
            "n_free_nodes": n_free,
            "chance_acc_pct": round(chance, 2),
            "free_recovery_acc_pct": round(ma, 2),
            "acc_lift_over_chance": round(ma / chance, 2),
            "pos_ctrl_mean_r": round(mr, 4),
            "null_mean_r": round(nm, 4),
            "z_vs_null": round(z_v, 2),
            "power_p_lt_05_pct": round(pow95, 1),
        })
        print(
            f"  29x29 k={k_c:2d} ({n_free:2d} free): FreeAcc={ma:5.1f}% (chance {chance:4.1f}%, {ma/chance:4.2f}x) | "
            f"r={mr:.4f} vs Null={nm:.4f} (z={z_v:+5.2f}, Power@p<.05={pow95:5.1f}%)"
        )

    out = {
        "experiment": "Exp966_29x29_Seeded_QAP_Scaling_Test_Celsus_PosCtrl",
        "n_nodes": 29,
        "celsus_29_stems": med29,
        "celsus_true_identity_r": round(true_r, 4),
        "crib_power_curve_29x29": curve,
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp966_29x29_seeded_qap_scaling_test_celsus_posctrl.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp966()
