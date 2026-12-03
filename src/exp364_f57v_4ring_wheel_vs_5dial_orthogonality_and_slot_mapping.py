#!/usr/bin/env python3
"""
Exp364: Coupling `f57v`'s 4-Ring Key Wheel (Exp332/Exp335) Directly to MS 408's 5-Dial
Compositional Architecture (`Exp360`: 67.6% Independence, Mean NMI = 0.231)!

Exp332 showed the union of `f57v`'s 4 circular rings covers 99.90% of all MS 408 prose tokens
(100% of Top-100), and Exp335 discovered an exact 4-fold period-13 repeating motif in Ring 3
(`o l d r v x k m f t r y c`, 92.3%, p = 0.00050).

This experiment tests TWO direct mechanistic hypotheses:
  1. Part A — Ring-to-Dial Character Affinity Matrix (`4 f57v Rings x 5 Dials [P, G, V, RF, S]`):
     Computes exact character-set Jaccard & weighted token-slot coverage of each `f57v` ring
     against the 5 dials `(P, G, V, RF, S)` — testing whether the 4 rings specialize in
     specific dials (e.g., Ring 3 = Consonant/Gallows/Root-Final vs Ring 1/2/4 = Vowel/Affix)!
  2. Part B — Combinatorial Multi-Ring Wheel Simulation vs. `Exp360` 5-Dial Information Profile:
     Simulates drawing words from a 5-dial combinatorial wheel (1) strictly independent,
     (2) with MS 408's observed `RF-S` rhyme coupling ONLY, and compares `(H_joint, independence_ratio,
     mean_NMI)` directly to MS 408 (`9.404b, 0.676, 0.231`) and Natural Latin (`41.3%, 0.443`)!
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp364_f57v_4ring_wheel_vs_5dial_orthogonality_and_slot_mapping.json"


def _entropy(counts: Counter) -> float:
    n = sum(counts.values())
    if n == 0:
        return 0.0
    return float(-sum((c / n) * math.log2(c / n) for c in counts.values() if c > 0))


def run_exp364() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    r360 = json.loads((ROOT / "results/exp360_360exp_milestone_5dial_compositional_independence_and_capacity.json").read_text(encoding="utf-8"))
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Extract f57v circular rings (locus_type containing C)
    f57v_rings = []
    for ln in lines_obj:
        if ln.folio == "f57v" and "C" in str(ln.locus_type or ""):
            ws = [t.word for t in ln.tokens]
            if len(ws) >= 8:
                chars = set("".join(ws))
                f57v_rings.append({
                    "line_id": ln.line_id,
                    "n_tokens": len(ws),
                    "chars": sorted(chars),
                    "char_set": chars,
                })

    # Collect MS 408 dial character sets & empirical marginals + RF-S joint
    slot_names = ["P", "G", "V", "RF", "S"]
    dial_char_counts = [Counter() for _ in range(5)]
    dial_val_counts = [Counter() for _ in range(5)]
    rfs_joint = Counter()
    all_tups = []

    for ln in lines_obj:
        if "P" not in str(ln.locus_type or ""):
            continue
        for t in ln.tokens:
            tup = _extract_5slots(t.word, sub_map)
            all_tups.append(tup)
            rfs_joint[(tup[3], tup[4])] += 1
            for i, val in enumerate(tup):
                dial_val_counts[i][val] += 1
                raw = val.split(":", 1)[1]
                if raw != "NONE":
                    for ch in raw:
                        dial_char_counts[i][ch] += 1

    # Part A: Ring x Dial weighted character coverage & Jaccard
    ring_dial_matrix = []
    for r_idx, ring in enumerate(f57v_rings):
        cset = ring["char_set"]
        row = {"ring_idx": r_idx + 1, "line_id": ring["line_id"], "n_unique_chars": len(cset), "dials": {}}
        for i, sname in enumerate(slot_names):
            tot_c = max(sum(dial_char_counts[i].values()), 1)
            cov = sum(cnt for ch, cnt in dial_char_counts[i].items() if ch in cset) / tot_c
            dset = set(dial_char_counts[i].keys())
            jac = len(cset & dset) / max(len(cset | dset), 1)
            row["dials"][sname] = {
                "weighted_char_coverage_pct": round(100.0 * cov, 2),
                "char_jaccard": round(jac, 3),
            }
        ring_dial_matrix.append(row)

    # Part B: Combinatorial 5-Dial Wheel Simulations vs MS 408 (Exp360)
    rng = np.random.default_rng(364)
    n_sim = len(all_tups)

    def _draw_from_counter(cnt: Counter, n: int):
        keys = list(cnt.keys())
        probs = np.array([cnt[k] for k in keys], dtype=float)
        probs /= probs.sum()
        idx = rng.choice(len(keys), size=n, p=probs)
        return [keys[i] for i in idx]

    # Sim 1: Strictly independent 5-ring wheel (draws P, G, V, RF, S independently)
    sim_indep = list(zip(*[_draw_from_counter(dial_val_counts[i], n_sim) for i in range(5)]))

    # Sim 2: 4-Ring Wheel (P, G, V independent + coupled RF-S rhyme wheel)
    s_P = _draw_from_counter(dial_val_counts[0], n_sim)
    s_G = _draw_from_counter(dial_val_counts[1], n_sim)
    s_V = _draw_from_counter(dial_val_counts[2], n_sim)
    s_RFS = _draw_from_counter(rfs_joint, n_sim)
    sim_4wheel = [(s_P[k], s_G[k], s_V[k], s_RFS[k][0], s_RFS[k][1]) for k in range(n_sim)]

    def _profile(tups):
        mH = [_entropy(Counter(t[i] for t in tups)) for i in range(5)]
        jH = _entropy(Counter(tups))
        sH = sum(mH)
        nmis = []
        for i in range(5):
            for j in range(i + 1, 5):
                hij = _entropy(Counter((t[i], t[j]) for t in tups))
                mi = max(0.0, mH[i] + mH[j] - hij)
                nmis.append(mi / max(min(mH[i], mH[j]), 1e-12))
        return {
            "joint_H_bits": round(jH, 4),
            "sum_H_bits": round(sH, 4),
            "independence_ratio": round(jH / max(sH, 1e-12), 4),
            "mean_pairwise_nmi": round(float(np.mean(nmis)), 4),
        }

    p_indep = _profile(sim_indep)
    p_4wheel = _profile(sim_4wheel)
    ms_obs = {
        "joint_H_bits": r360["MS408_All"]["joint_H_5slot_bits"],
        "sum_H_bits": r360["MS408_All"]["sum_marginal_H_bits"],
        "independence_ratio": r360["MS408_All"]["independence_ratio_joint_over_sum"],
        "mean_pairwise_nmi": r360["MS408_All"]["mean_pairwise_nmi"],
    }
    lat_obs = {
        "joint_H_bits": r360["Latin_Apicius_5seg_Ctrl"]["joint_H_5slot_bits"],
        "sum_H_bits": r360["Latin_Apicius_5seg_Ctrl"]["sum_marginal_H_bits"],
        "independence_ratio": r360["Latin_Apicius_5seg_Ctrl"]["independence_ratio_joint_over_sum"],
        "mean_pairwise_nmi": r360["Latin_Apicius_5seg_Ctrl"]["mean_pairwise_nmi"],
    }

    result = {
        "experiment": "Exp364",
        "n_f57v_rings_analyzed": len(f57v_rings),
        "partA_f57v_rings_vs_5dials_coverage": ring_dial_matrix,
        "partB_wheel_simulation_vs_ms408_and_latin": {
            "Sim1_5Ring_StrictlyIndependent": p_indep,
            "Sim2_4Ring_Wheel_with_RFS_Coupling": p_4wheel,
            "MS408_Observed": ms_obs,
            "Latin_Apicius_Observed": lat_obs,
        },
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp364 saved to {OUT_JSON} (n_rings={len(f57v_rings)})")
    for row in ring_dial_matrix:
        covs = " ".join(f"{k}:{v['weighted_char_coverage_pct']:5.1f}%" for k, v in row["dials"].items())
        print(f"  Ring {row['ring_idx']} ({row['line_id']}, {row['n_unique_chars']}ch): {covs}")
    print("  --- Wheel Simulation vs MS 408 vs Latin ---")
    for k, d in result["partB_wheel_simulation_vs_ms408_and_latin"].items():
        print(f"    {k:36s}: H={d['joint_H_bits']:.3f}b, indep={d['independence_ratio']:.3f}, NMI={d['mean_pairwise_nmi']:.3f}")
    return result


if __name__ == "__main__":
    run_exp364()
