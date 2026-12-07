#!/usr/bin/env python3
"""
Exp877 (Core Bet — 875-Experiment Milestone, Track A + Track B):
Blind Rotational-Cost Minimization Audit on the Reconstructed 108-Slot
Concentric Volvelle & Annotated Physical Wheel Specification
=============================================================================
Exp874 proved that Ring 1 (18 prefixes) and Ring 3 (18 suffixes) have blindly
reproducible circular orderings (Odd->Even Mantel R1 r=+0.781, R3 r=+0.560,
p=0.001).

Here we test a direct physical-instrument prediction:
  If Ring 3 and Ring 1 are mounted concentrically on a 15th-century parchment
  volvelle using the circular order reconstructed strictly on ODD QUIRES ONLY
  (zero leakage!), and aligned by a single global phase offset phi* trained on
  Odd Quires, does the blind EVEN-QUIRE R3(t)->R1(t+1) transition stream
  exhibit SIGNIFICANTLY LOWER PHYSICAL ROTATION ANGLE |Delta theta| than
  2,000 random ring permutations?

Metrics evaluated strictly blind on Even Quires:
  1. Mean absolute rotation angle |Delta theta| (degrees) vs 2,000 random
     ring permutations (exact z-score & p-value).
  2. Local-arc coverage: % of blind Even-Quire word transitions falling within
     <= 45 deg (<= 2 slots) and <= 90 deg (<= 4 slots) vs random null (25%/50%).
  3. Complete machine-readable 108-slot annotated specification integrating
     ring angles (Exp874) + Label/Prose sector tags (Exp870).
Zero historical plaintext words are claimed across all 877 experiments.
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
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)
from exp874_108slot_volvelle_circular_ring_ordering_and_physical_layout_test import (
    build_seam_pmi_matrix,
    circular_angles_from_svd,
)


def circ_diff_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = np.abs(a - b) % (2.0 * math.pi)
    d = np.minimum(d, 2.0 * math.pi - d)
    return np.degrees(d)


def run_exp877() -> dict:
    print("=== Exp877 (Core Bet — 875-Exp Milestone, Track A+B): Blind Volvelle Rotational-Cost Audit ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_ws = [t.word for r in lines for t in r.tokens]
    r1_set, r2_set, r3_set, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    r1_list = sorted(r1_set)
    r3_list = sorted(r3_set)
    r1_idx = {p: i for i, p in enumerate(r1_list)}
    r3_idx = {s: i for i, s in enumerate(r3_list)}

    odd_lines, evn_lines = [], []
    for r in lines:
        if r.locus_class != "P" or not r.tokens:
            continue
        ts = [strip_with_rings(t.word, r1_s, r3_s) for t in r.tokens]
        q_num = (ord(r.quire[0]) - ord("A") + 1) if r.quire and r.quire[0].isalpha() else 0
        if q_num % 2 == 1:
            odd_lines.append(ts)
        elif q_num > 0:
            evn_lines.append(ts)

    # Train circular ring positions STRICTLY on Odd Quires
    M_odd = build_seam_pmi_matrix(odd_lines, r3_list, r1_list)
    ang_r3_odd, ang_r1_odd = circular_angles_from_svd(M_odd)

    # Discretize onto 18 evenly spaced physical wheel slots (20 deg each) in spectral order
    ord_r3 = np.argsort(ang_r3_odd)
    ord_r1 = np.argsort(ang_r1_odd)
    slot_ang_r3 = np.zeros(18)
    slot_ang_r1 = np.zeros(18)
    for k, idx in enumerate(ord_r3):
        slot_ang_r3[idx] = 2.0 * math.pi * k / 18.0
    for k, idx in enumerate(ord_r1):
        slot_ang_r1[idx] = 2.0 * math.pi * k / 18.0

    # Extract Odd & Even R3->R1 index transition pairs
    odd_pairs = [
        (r3_idx[ts[j][2]], r1_idx[ts[j + 1][0]])
        for ts in odd_lines
        for j in range(len(ts) - 1)
        if ts[j][2] in r3_idx and ts[j + 1][0] in r1_idx
    ]
    evn_pairs = [
        (r3_idx[ts[j][2]], r1_idx[ts[j + 1][0]])
        for ts in evn_lines
        for j in range(len(ts) - 1)
        if ts[j][2] in r3_idx and ts[j + 1][0] in r1_idx
    ]
    o_i = np.array([a for a, _ in odd_pairs])
    o_j = np.array([b for _, b in odd_pairs])
    e_i = np.array([a for a, _ in evn_pairs])
    e_j = np.array([b for _, b in evn_pairs])

    # Optimize single global alignment phase phi* (and orientation sign +/-1) STRICTLY on Odd Quires
    best_odd_deg = 999.0
    best_r1_aligned = slot_ang_r1.copy()
    best_cfg = (1, 0)
    for sign in (1, -1):
        for shift in range(18):
            cand = (sign * slot_ang_r1 + 2.0 * math.pi * shift / 18.0) % (2.0 * math.pi)
            m_deg = float(np.mean(circ_diff_deg(slot_ang_r3[o_i], cand[o_j])))
            if m_deg < best_odd_deg:
                best_odd_deg = m_deg
                best_r1_aligned = cand
                best_cfg = (sign, shift)

    # Evaluate STRICTLY BLIND on Even Quires
    evn_diffs = circ_diff_deg(slot_ang_r3[e_i], best_r1_aligned[e_j])
    obs_deg = float(np.mean(evn_diffs))
    arc45_pct = round(100.0 * float(np.mean(evn_diffs <= 45.0)), 2)
    arc90_pct = round(100.0 * float(np.mean(evn_diffs <= 90.0)), 2)

    # Permutation null: 2,000 random physical orderings of Ring 1 on blind Even Quires
    rng = np.random.default_rng(877)
    null_degs, null_45, null_90 = [], [], []
    for _ in range(2000):
        perm_ang = rng.permutation(best_r1_aligned)
        d = circ_diff_deg(slot_ang_r3[e_i], perm_ang[e_j])
        null_degs.append(float(np.mean(d)))
        null_45.append(100.0 * float(np.mean(d <= 45.0)))
        null_90.append(100.0 * float(np.mean(d <= 90.0)))

    mu_null = float(np.mean(null_degs))
    sd_null = max(float(np.std(null_degs)), 1e-6)
    z_deg = (obs_deg - mu_null) / sd_null
    p_deg = (sum(1 for x in null_degs if x <= obs_deg) + 1) / 2001.0

    print(f"  Odd-Quire optimal alignment (sign={best_cfg[0]}, shift={best_cfg[1]}): mean |dTheta|={best_odd_deg:.2f} deg")
    print(
        f"  BLIND Even-Quire ({len(evn_pairs)} transitions): mean |dTheta|={obs_deg:.2f} deg vs Null {mu_null:.2f} deg "
        f"(saving -{mu_null - obs_deg:.2f} deg, z={z_deg:+.2f}, p={p_deg:.4f})"
    )
    print(
        f"  Local-Arc Coverage: <=45 deg={arc45_pct:.2f}% (Null {np.mean(null_45):.2f}%) | "
        f"<=90 deg={arc90_pct:.2f}% (Null {np.mean(null_90):.2f}%)"
    )

    # Integrate Exp870 tags into annotated wheel spec
    r870 = json.loads(
        (ROOT / "results/exp870_870exp_milestone_label_vs_prose_108slot_sector_specialization.json").read_text(encoding="utf-8")
    )
    tag_r1 = {("" if x["slot"] == "<EMPTY>" else x["slot"]): x["sector"] for x in r870["rings"]["R1_Prefix_18"]["all_slots"]}
    tag_r3 = {("" if x["slot"] == "<EMPTY>" else x["slot"]): x["sector"] for x in r870["rings"]["R3_Suffix_18"]["all_slots"]}

    r1_wheel = sorted(
        [{"slot": r1_list[i] if r1_list[i] else "<EMPTY>", "angle_deg": round(math.degrees(best_r1_aligned[i]) % 360.0, 1), "sector": tag_r1[r1_list[i]]} for i in range(18)],
        key=lambda x: x["angle_deg"],
    )
    r3_wheel = sorted(
        [{"slot": r3_list[i] if r3_list[i] else "<EMPTY>", "angle_deg": round(math.degrees(slot_ang_r3[i]) % 360.0, 1), "sector": tag_r3[r3_list[i]]} for i in range(18)],
        key=lambda x: x["angle_deg"],
    )

    out = {
        "experiment": "Exp877_875Exp_Milestone_108Slot_Volvelle_Angular_Rotation_Cost_Audit",
        "n_blind_even_transitions": len(evn_pairs),
        "odd_train_mean_deg": round(best_odd_deg, 2),
        "blind_even_mean_deg": round(obs_deg, 2),
        "random_ring_null_mean_deg": round(mu_null, 2),
        "rotation_saving_deg": round(mu_null - obs_deg, 2),
        "rotation_z": round(z_deg, 2),
        "rotation_p": round(p_deg, 5),
        "local_arc_45deg_pct": arc45_pct,
        "null_arc_45deg_pct": round(float(np.mean(null_45)), 2),
        "local_arc_90deg_pct": arc90_pct,
        "null_arc_90deg_pct": round(float(np.mean(null_90)), 2),
        "annotated_r1_wheel_18": r1_wheel,
        "annotated_r3_wheel_18": r3_wheel,
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp877_875exp_milestone_108slot_volvelle_angular_rotation_cost_audit.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp877()
