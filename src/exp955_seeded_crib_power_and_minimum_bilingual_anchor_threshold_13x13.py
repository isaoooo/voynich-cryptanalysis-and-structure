#!/usr/bin/env python3
"""
Exp955 ([Hole L4-2]): Exact Seeded Crib-Power & Minimum Bilingual Anchor
Requirement on the 13x13 Hub Co-Occurrence Network (Celsus Positive Control
vs MS 408 Unaligned Negative Control)
===========================================================================
Exp950 proved that blind (k=0) 13x13 QAP between MS 408's 13 universal hubs
and Celsus Latin's 13 base medical ingredients is NULL (p=0.3171), even
though the Celsus Odd<->Even Positive Control passes (r=0.7291, p=0.0244).

Operational Layer-4 question:
  In a 13x13 medical-ingredient co-occurrence network with realistic folio
  noise (Celsus Odd vs Even), how many externally confirmed bilingual cribs
  `k in {0, 1, 2, 3, 5, 7}` are required for Seeded QAP to:
    (a) recover the remaining `13 - k` unknown words strictly above chance,
    (b) achieve high statistical detection power (`p < 0.01` vs shuffled null),
  while verifying on MS 408 <-> Celsus that arbitrary false seeds do NOT
  create spurious free-edge correlation?

Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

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
    pearson_r,
    upper_vec,
)


def seeded_qap_2opt(
    A: np.ndarray,
    B: np.ndarray,
    fixed_idx: list[int],
    n_restarts: int = 25,
    seed: int = 955,
) -> tuple[float, list[int]]:
    rng = np.random.default_rng(seed)
    k = A.shape[0]
    fixed_set = set(fixed_idx)
    free_idx = [i for i in range(k) if i not in fixed_set]
    va = upper_vec(A)
    best_r = -2.0
    best_perm = list(range(k))
    for _ in range(n_restarts):
        perm = list(range(k))
        free_vals = list(free_idx)
        rng.shuffle(free_vals)
        for pos, val in zip(free_idx, free_vals):
            perm[pos] = val
        cur_r = pearson_r(va, upper_vec(B[np.ix_(perm, perm)]))
        improved = True
        while improved:
            improved = False
            for a_i in range(len(free_idx)):
                i = free_idx[a_i]
                for a_j in range(a_i + 1, len(free_idx)):
                    j = free_idx[a_j]
                    perm[i], perm[j] = perm[j], perm[i]
                    nr = pearson_r(va, upper_vec(B[np.ix_(perm, perm)]))
                    if nr > cur_r + 1e-9:
                        cur_r = nr
                        improved = True
                    else:
                        perm[i], perm[j] = perm[j], perm[i]
        if cur_r > best_r:
            best_r = cur_r
            best_perm = list(perm)
    return best_r, best_perm


def run_exp955() -> dict:
    print("=== Exp955 ([Hole L4-2]): Seeded Crib-Power Curve (k=0,1,2,3,5,7) on 13x13 Network ===")
    r946 = json.loads((ROOT / "results/exp946_21_highest_confidence_anchor_stems_cross_section_semantic_profile.json").read_text(encoding="utf-8"))
    hubs_sorted = sorted(
        [p for p in r946["anchor_profiles"] if p["role_class"] == "Universal_CrossCodex_Hub"],
        key=lambda x: (-x["n_prose_tokens"], x["stem"]),
    )
    hubs13 = [p["stem"] for p in hubs_sorted[:13]]

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def strip_core(w: str) -> str:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        return rem if rem else w

    ms_fol_cnt = defaultdict(Counter)
    ms_fols_set = set()
    for r in lines:
        if r.locus_class != "P" or not r.tokens:
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        ms_fols_set.add(r.folio)
        for w in ws:
            ms_fol_cnt[r.folio][strip_core(w)] += 1
    ms_fols = sorted(ms_fols_set)
    n_fols = len(ms_fols)

    _, lat_ws = load_latin_benchmark(max_tokens=len(all_ws))
    lat_ws = lat_ws[: len(all_ws)]
    chunk = max(1, len(lat_ws) // n_fols)
    ing_prefixes = ["aqu", "ole", "mel", "vin", "radic", "foli", "semin", "acet", "sal", "lact", "cer", "pic", "sanguin", "oss", "capit"]
    lat_fol_cnt = defaultdict(Counter)
    lat_fols = []
    tot_ing = Counter()
    for i in range(n_fols):
        f = f"L{i:03d}"
        lat_fols.append(f)
        for w in lat_ws[i * chunk : (i + 1) * chunk]:
            for p in ing_prefixes:
                if w.startswith(p):
                    lat_fol_cnt[f][p] += 1
                    tot_ing[p] += 1
                    break
    ing13 = [p for p, c in tot_ing.most_common(13) if c >= 3]

    A_ms = cosine_cooc_matrix(ms_fol_cnt, hubs13, ms_fols)
    A_lat = cosine_cooc_matrix(lat_fol_cnt, ing13, lat_fols)
    A_odd = cosine_cooc_matrix(lat_fol_cnt, ing13, lat_fols[0::2])
    A_even = cosine_cooc_matrix(lat_fol_cnt, ing13, lat_fols[1::2])

    true_r_lat = pearson_r(upper_vec(A_odd), upper_vec(A_even))
    rng = np.random.default_rng(955)

    # Evaluate crib-power curve on Positive Control (Celsus Odd <-> Even)
    ks = [0, 1, 2, 3, 5, 7]
    n_trials = 25
    n_null_per_k = 30
    curve = []
    for k_c in ks:
        n_free = 13 - k_c
        chance_acc = 1.0 / n_free * 100.0
        obs_rs, accs = [], []
        ms_neg_rs = []

        # Build null distribution for this k_c by permuting B_even's free nodes randomly before seeding
        null_rs = []
        for nt in range(n_null_per_k):
            fixed = sorted(rng.choice(13, size=k_c, replace=False).tolist()) if k_c > 0 else []
            # Permute A_even completely so true seeds do NOT align with A_odd
            p_rand = rng.permutation(13)
            B_shuf = A_even[np.ix_(p_rand, p_rand)]
            nr, _ = seeded_qap_2opt(A_odd, B_shuf, fixed, n_restarts=12, seed=95500 + k_c * 100 + nt)
            null_rs.append(nr)
        null_mean = float(np.mean(null_rs))
        null_sd = float(np.std(null_rs))
        null_p99 = float(np.percentile(null_rs, 99))

        for tr in range(n_trials):
            fixed = sorted(rng.choice(13, size=k_c, replace=False).tolist()) if k_c > 0 else []
            free = [i for i in range(13) if i not in set(fixed)]
            r_opt, perm = seeded_qap_2opt(A_odd, A_even, fixed, n_restarts=20, seed=96000 + k_c * 100 + tr)
            obs_rs.append(r_opt)
            n_correct = sum(1 for i in free if perm[i] == i)
            accs.append(n_correct / n_free * 100.0)

            # Negative control: arbitrary seeds on MS 408 <-> Celsus
            r_ms, _ = seeded_qap_2opt(A_ms, A_lat, fixed, n_restarts=12, seed=97000 + k_c * 100 + tr)
            ms_neg_rs.append(r_ms)

        mean_r = float(np.mean(obs_rs))
        mean_acc = float(np.mean(accs))
        power_p01 = sum(1 for v in obs_rs if v > null_p99) / len(obs_rs) * 100.0
        z_vs_null = (mean_r - null_mean) / max(null_sd, 1e-6)
        mean_ms_r = float(np.mean(ms_neg_rs))
        curve.append({
            "k_cribs": k_c,
            "n_free_nodes": n_free,
            "chance_acc_pct": round(chance_acc, 2),
            "pos_ctrl_free_recovery_acc_pct": round(mean_acc, 2),
            "acc_lift_over_chance": round(mean_acc / chance_acc, 2),
            "pos_ctrl_mean_r": round(mean_r, 4),
            "null_mean_r": round(null_mean, 4),
            "null_sd_r": round(null_sd, 4),
            "pos_ctrl_z_vs_null": round(z_vs_null, 2),
            "power_p_lt_01_pct": round(power_p01, 1),
            "neg_ctrl_ms408_false_seed_r": round(mean_ms_r, 4),
        })
        print(
            f"  k={k_c} cribs ({n_free:2d} free): FreeAcc={mean_acc:5.1f}% (chance {chance_acc:4.1f}%, {mean_acc/chance_acc:4.2f}x) | "
            f"PosCtrl r={mean_r:.4f} vs Null={null_mean:.4f} (z={z_vs_null:+5.2f}, Power@p<.01={power_p01:5.1f}%) | MS408_FalseSeed r={mean_ms_r:.4f}"
        )

    out = {
        "experiment": "Exp955_Seeded_Crib_Power_and_Minimum_Bilingual_Anchor_Threshold_13x13",
        "celsus_true_identity_r": round(true_r_lat, 4),
        "crib_power_curve": curve,
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp955_seeded_crib_power_and_minimum_bilingual_anchor_threshold_13x13.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp955()
