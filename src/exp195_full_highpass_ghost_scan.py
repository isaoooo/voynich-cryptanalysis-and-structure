#!/usr/bin/env python3
"""
Exp195: Full 81x83 (6,642-Pair) High-Pass Ghost-Contact Scan — Testing for True
Layout-Free Rebinding Candidates Across the Entire Manuscript.
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
HP_MAT_JSON = ROOT / "data" / "ms408_full_highpass_matrix_v820.json"
OUT_JSON = ROOT / "results" / "exp195_full_highpass_ghost_scan.json"


def _global_block_test(M: np.ndarray, v_nums: np.ndarray, r_nums: np.ndarray, n_perm: int = 3000, seed: int = 42):
    Nv, Nr = M.shape
    facing = [(i, j, float(M[i, j])) for i in range(Nv) for j in range(Nr) if r_nums[j] == v_nums[i] + 1]
    nonf = [float(M[i, j]) for i in range(Nv) for j in range(Nr) if v_nums[i] != r_nums[j] and r_nums[j] != v_nums[i] + 1]
    obs_f, obs_nf = float(np.mean([x[2] for x in facing])), float(np.mean(nonf))
    obs_d = obs_f - obs_nf
    rng = np.random.default_rng(seed)
    nulls = []
    for _ in range(n_perm):
        pr = rng.permutation(Nr)
        fs = [float(M[i, pr[j]]) for i, j, _ in facing if v_nums[i] != r_nums[pr[j]]]
        nulls.append(float(np.mean(fs)) - obs_nf)
    na = np.array(nulls)
    z = (obs_d - float(na.mean())) / max(float(na.std()), 1e-9)
    p = float((np.sum(na >= obs_d) + 1) / (n_perm + 1))
    return {"mean_facing": round(obs_f, 5), "mean_nonfacing": round(obs_nf, 5), "delta": round(obs_d, 5), "block_z": round(z, 3), "block_perm_p": round(p, 5)}


def run_exp195() -> dict:
    raw = json.loads(HP_MAT_JSON.read_text(encoding="utf-8"))
    versos, rectos = raw["versos"], raw["rectos"]
    v_nums = np.array([v["num"] for v in versos])
    r_nums = np.array([r["num"] for r in rectos])
    D = np.array(raw["HP_Dark_sym"], dtype=np.float64)
    R = np.array(raw["HP_Red_sym"], dtype=np.float64)

    res_d = _global_block_test(D, v_nums, r_nums, seed=42)
    res_r = _global_block_test(R, v_nums, r_nums, seed=43)

    # Compute joint high-pass z-score across non-facing cross-quire pairs
    Nv, Nr = D.shape
    nf_mask = np.ones((Nv, Nr), dtype=bool)
    for i in range(Nv):
        for j in range(Nr):
            if v_nums[i] == r_nums[j] or r_nums[j] == v_nums[i] + 1:
                nf_mask[i, j] = False
    dz = (D - float(D[nf_mask].mean())) / max(float(D[nf_mask].std()), 1e-6)
    rz = (R - float(R[nf_mask].mean())) / max(float(R[nf_mask].std()), 1e-6)
    jz = (dz + rz) / 1.41421356

    cands = []
    for i in range(Nv):
        for j in range(Nr):
            if not nf_mask[i, j]:
                continue
            if versos[i]["quire"] != rectos[j]["quire"]:
                cands.append({
                    "verso": versos[i]["folio"], "recto": rectos[j]["folio"],
                    "quire_v": versos[i]["quire"], "quire_r": rectos[j]["quire"],
                    "hp_dark": round(float(D[i, j]), 4), "hp_red": round(float(R[i, j]), 4),
                    "joint_hp_z": round(float(jz[i, j]), 3),
                })
    cands.sort(key=lambda r: -r["joint_hp_z"])
    # Bonferroni threshold across ~6,000 cross-quire pairs is z > 4.2
    n_bonf_sig = sum(1 for c in cands if c["joint_hp_z"] > 4.2)

    # Check f58v <-> f65r rank in full 6,642-pair high-pass scan
    v_map = {v["folio"]: i for i, v in enumerate(versos)}
    r_map = {r["folio"]: j for j, r in enumerate(rectos)}
    i58, j65 = v_map["f58v"], r_map["f65r"]
    f58_pct = round(float(np.mean(jz[nf_mask] <= jz[i58, j65])) * 100.0, 2)

    out = {
        "experiment": "Exp195_Full_6642Pair_HighPass_Ghost_Contact_Scan",
        "global_facing_highpass_validation": {
            "hp_dark_facing_vs_nonfacing": res_d,
            "hp_red_facing_vs_nonfacing": res_r,
        },
        "n_cross_quire_pairs_scanned": len(cands),
        "n_pairs_surviving_bonferroni_z_gt_4_2": n_bonf_sig,
        "f58v_f65r_gap_joint_hp_z": round(float(jz[i58, j65]), 3),
        "f58v_f65r_gap_joint_hp_pct": f58_pct,
        "top10_highpass_cross_quire_candidates": cands[:10],
        "headline_metrics": {
            "hp_dark_global_z": res_d["block_z"],
            "hp_dark_global_p": res_d["block_perm_p"],
            "hp_red_global_z": res_r["block_z"],
            "hp_red_global_p": res_r["block_perm_p"],
            "n_bonferroni_ghost_pairs": n_bonf_sig,
            "top_hp_ghost_pair": f"{cands[0]['verso']}<->{cands[0]['recto']}",
            "top_hp_ghost_z": cands[0]["joint_hp_z"],
            "f58v_f65r_joint_hp_pct": f58_pct,
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Exp195 saved ->", OUT_JSON.name)
    print(json.dumps(out["headline_metrics"], indent=2))
    return out


if __name__ == "__main__":
    run_exp195()
