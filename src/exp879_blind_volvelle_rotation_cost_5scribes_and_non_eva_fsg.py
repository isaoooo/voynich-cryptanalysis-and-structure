#!/usr/bin/env python3
"""
Exp879 (Solid 2 — Track B): Leave-One-Scribe-Out (5/5 Scribes) & Non-EVA
FG2a-FSG Replication of Blind Concentric Volvelle Rotational-Cost Saving
=============================================================================
Exp877 proved that the Odd-Quire reconstructed concentric volvelle (R3 18 x
R1 18) saves -11.08 deg per word transition strictly blind on 15,983 Even-
Quire transitions (78.85 vs 89.93 deg null, z=-2.73, p=0.0005, 0/2,000 beat).

Here we stress-test whether this physical low-rotation-cost wheel ergonomics
is BOTH:
  1. Scribe-Invariant: strict Leave-One-Scribe-Out (LOSO) across all 5 Davis
     scribes (H1..H5) — train R3/R1 circular order + global phase offset
     strictly on the OTHER 4 scribes, evaluate blind rotation angle |dTheta|
     on the held-out scribe vs 1,000 random ring permutations!
  2. Alphabet-Invariant: strict Odd->Even folio split on the completely
     non-EVA 1940s Friedman Study Group transliteration (FG2a-n.txt)!
Zero historical plaintext words are claimed.
"""
import json
import math
import sys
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
from exp865_865exp_milestone_4transcriber_zl_it_fg_cd_volvelle_and_seam_replication import (
    load_trans_lines,
)
from exp874_108slot_volvelle_circular_ring_ordering_and_physical_layout_test import (
    build_seam_pmi_matrix,
    circular_angles_from_svd,
)
from exp877_875exp_milestone_108slot_volvelle_angular_rotation_cost_audit import (
    circ_diff_deg,
)


def fit_and_eval_rotation(
    train_lines: list[list[tuple[str, str, str]]],
    test_lines: list[list[tuple[str, str, str]]],
    r3_list: list[str],
    r1_list: list[str],
    rng: np.random.Generator,
    n_perm: int = 1000,
) -> dict:
    r1_idx = {p: i for i, p in enumerate(r1_list)}
    r3_idx = {s: i for i, s in enumerate(r3_list)}
    n1, n3 = len(r1_list), len(r3_list)

    M_tr = build_seam_pmi_matrix(train_lines, r3_list, r1_list)
    ang_r3, ang_r1 = circular_angles_from_svd(M_tr)
    ord_r3 = np.argsort(ang_r3)
    ord_r1 = np.argsort(ang_r1)
    slot_r3 = np.zeros(n3)
    slot_r1 = np.zeros(n1)
    for k, idx in enumerate(ord_r3):
        slot_r3[idx] = 2.0 * math.pi * k / n3
    for k, idx in enumerate(ord_r1):
        slot_r1[idx] = 2.0 * math.pi * k / n1

    tr_pairs = [(r3_idx[ts[j][2]], r1_idx[ts[j + 1][0]]) for ts in train_lines for j in range(len(ts) - 1) if ts[j][2] in r3_idx and ts[j + 1][0] in r1_idx]
    te_pairs = [(r3_idx[ts[j][2]], r1_idx[ts[j + 1][0]]) for ts in test_lines for j in range(len(ts) - 1) if ts[j][2] in r3_idx and ts[j + 1][0] in r1_idx]

    ti = np.array([a for a, _ in tr_pairs])
    tj = np.array([b for _, b in tr_pairs])
    ei = np.array([a for a, _ in te_pairs])
    ej = np.array([b for _, b in te_pairs])

    best_tr = 999.0
    best_r1 = slot_r1.copy()
    for sign in (1, -1):
        for sh in range(n1):
            cand = (sign * slot_r1 + 2.0 * math.pi * sh / n1) % (2.0 * math.pi)
            m = float(np.mean(circ_diff_deg(slot_r3[ti], cand[tj])))
            if m < best_tr:
                best_tr = m
                best_r1 = cand

    ev_d = circ_diff_deg(slot_r3[ei], best_r1[ej])
    obs_deg = float(np.mean(ev_d))
    arc90 = round(100.0 * float(np.mean(ev_d <= 90.0)), 2)

    nulls = []
    for _ in range(n_perm):
        p_ang = rng.permutation(best_r1)
        nulls.append(float(np.mean(circ_diff_deg(slot_r3[ei], p_ang[ej]))))
    mu = float(np.mean(nulls))
    sd = max(float(np.std(nulls)), 1e-6)
    z = (obs_deg - mu) / sd
    pv = (sum(1 for x in nulls if x <= obs_deg) + 1) / (n_perm + 1)
    return {
        "n_test_transitions": len(te_pairs),
        "blind_mean_deg": round(obs_deg, 2),
        "null_mean_deg": round(mu, 2),
        "saving_deg": round(mu - obs_deg, 2),
        "z": round(z, 2),
        "p": round(pv, 5),
        "arc90_pct": arc90,
    }


def run_exp879() -> dict:
    print("=== Exp879 (Solid 2 — Track B): 5-Scribe LOSO & Non-EVA FSG Blind Volvelle Rotation Audit ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_ws = [t.word for r in lines for t in r.tokens]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    r1_list = sorted(r1_set)
    r3_list = sorted(r3_set)

    by_hand = {str(h): [] for h in range(1, 6)}
    for r in lines:
        if r.locus_class != "P" or not r.tokens:
            continue
        h = str(r.hand)
        if h in by_hand:
            by_hand[h].append([strip_with_rings(t.word, r1_s, r3_s) for t in r.tokens])

    rng = np.random.default_rng(879)
    loso_res = {}
    n_pos_save = 0
    n_sig = 0
    for h in ["1", "2", "3", "4", "5"]:
        tr = [ts for oh in by_hand if oh != h for ts in by_hand[oh]]
        te = by_hand[h]
        res = fit_and_eval_rotation(tr, te, r3_list, r1_list, rng, n_perm=1000)
        loso_res[f"H{h}"] = res
        if res["saving_deg"] > 0:
            n_pos_save += 1
        if res["p"] < 0.05:
            n_sig += 1
        print(
            f"  [LOSO H{h}] n={res['n_test_transitions']:5d} | Blind={res['blind_mean_deg']:5.2f} deg vs Null {res['null_mean_deg']:5.2f} "
            f"(save -{res['saving_deg']:5.2f} deg, z={res['z']:+5.2f}, p={res['p']:.4f}) | <=90d={res['arc90_pct']:.1f}%"
        )

    # Non-EVA FG2a-FSG replication (strict Odd->Even folio split)
    fsg_lines = load_trans_lines(ROOT / "data/transcriptions/FG2a-n.txt")
    fsg_ws = [w for _, _, ws in fsg_lines for w in ws]
    fr1, _, fr3, _ = extract_volvelle_108(fsg_ws, 18, 72, 18)
    fr1_s = sorted([p for p in fr1 if p], key=len, reverse=True)
    fr3_s = sorted([s for s in fr3 if s], key=len, reverse=True)
    fr1_l, fr3_l = sorted(fr1), sorted(fr3)

    fols = []
    seen = set()
    for f, _, _ in fsg_lines:
        if f not in seen:
            seen.add(f)
            fols.append(f)
    fidx = {f: i for i, f in enumerate(fols)}
    fsg_odd = [[strip_with_rings(w, fr1_s, fr3_s) for w in ws] for f, _, ws in fsg_lines if fidx[f] % 2 == 0]
    fsg_evn = [[strip_with_rings(w, fr1_s, fr3_s) for w in ws] for f, _, ws in fsg_lines if fidx[f] % 2 == 1]
    fsg_res = fit_and_eval_rotation(fsg_odd, fsg_evn, fr3_l, fr1_l, rng, n_perm=1000)
    print(
        f"  [Non-EVA FG2a-FSG] n={fsg_res['n_test_transitions']:5d} | Blind={fsg_res['blind_mean_deg']:5.2f} deg vs Null {fsg_res['null_mean_deg']:5.2f} "
        f"(save -{fsg_res['saving_deg']:5.2f} deg, z={fsg_res['z']:+5.2f}, p={fsg_res['p']:.4f}) | <=90d={fsg_res['arc90_pct']:.1f}%"
    )

    out = {
        "experiment": "Exp879_Blind_Volvelle_Rotation_Cost_5Scribes_and_NonEVA_FSG",
        "loso_by_scribe": loso_res,
        "n_scribes_positive_saving": n_pos_save,
        "n_scribes_sig_p005": n_sig,
        "mean_loso_saving_deg": round(float(np.mean([v["saving_deg"] for v in loso_res.values()])), 2),
        "non_eva_fsg": fsg_res,
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp879_blind_volvelle_rotation_cost_5scribes_and_non_eva_fsg.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp879()
