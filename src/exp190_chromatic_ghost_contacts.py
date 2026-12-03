#!/usr/bin/env python3
"""
Exp190: True Chromatic Ghost Contacts — Hue-Specific Pigment Mirror-Offset Transfer
(Red->Red & Green/Blue->Green/Blue) & Non-Adjacent Rebinding Anomaly Audit.

Tests whether pigment-color-matched mirror-offset transfer (eliminating grayscale shading)
is significantly elevated across MS 408's 74 facing openings vs. 6,568 non-facing pairs
(global recto-label block permutation, 3,000x), and isolates top non-adjacent cross-quire
True Chromatic Ghost Contact candidates (pairs showing simultaneous luminance AND chromatic
mirror-offset transfer).
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CHROMA_JSON = ROOT / "data" / "ms408_chromatic_ghost_v800.json"
GHOST_JSON = ROOT / "data" / "ms408_ghost_codex_network_v790.json"
OUT_JSON = ROOT / "results" / "exp190_chromatic_ghost_contacts.json"


def _block_perm_matrix(M: np.ndarray, v_nums: np.ndarray, r_nums: np.ndarray, n_perm: int = 3000, seed: int = 42):
    Nv, Nr = M.shape
    facing = [(i, j, float(M[i, j])) for i in range(Nv) for j in range(Nr) if r_nums[j] == v_nums[i] + 1]
    nonf = [float(M[i, j]) for i in range(Nv) for j in range(Nr) if v_nums[i] != r_nums[j] and r_nums[j] != v_nums[i] + 1]
    obs_f = float(np.mean([x[2] for x in facing]))
    obs_nf = float(np.mean(nonf))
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
    return {
        "n_facing": len(facing),
        "mean_facing": round(obs_f, 5),
        "mean_nonfacing": round(obs_nf, 5),
        "delta": round(obs_d, 5),
        "block_z": round(z, 3),
        "block_perm_p": round(p, 5),
    }


def run_exp190() -> dict:
    raw = json.loads(CHROMA_JSON.read_text(encoding="utf-8"))
    g_raw = json.loads(GHOST_JSON.read_text(encoding="utf-8"))
    versos = raw["versos"]
    rectos = raw["rectos"]
    v_nums = np.array([v["num"] for v in versos])
    r_nums = np.array([r["num"] for r in rectos])

    R_sym = np.array(raw["Red_sym"], dtype=np.float64)
    C_sym = np.array(raw["Cool_sym"], dtype=np.float64)
    Ch_sym = np.array(raw["Chroma_sym"], dtype=np.float64)
    Lum_sym = np.array(g_raw["C_sym"], dtype=np.float64)

    res_red = _block_perm_matrix(R_sym, v_nums, r_nums, n_perm=3000, seed=42)
    res_cool = _block_perm_matrix(C_sym, v_nums, r_nums, n_perm=3000, seed=43)
    res_ch = _block_perm_matrix(Ch_sym, v_nums, r_nums, n_perm=3000, seed=44)

    # Joint Lum + Chroma z-score to detect True Chromatic Ghost Contacts across non-adjacent cross-quire pairs
    Nv, Nr = Ch_sym.shape
    mask_nf = np.ones((Nv, Nr), dtype=bool)
    for i in range(Nv):
        for j in range(Nr):
            if v_nums[i] == r_nums[j] or r_nums[j] == v_nums[i] + 1:
                mask_nf[i, j] = False
    ch_z = (Ch_sym - float(Ch_sym[mask_nf].mean())) / max(float(Ch_sym[mask_nf].std()), 1e-6)
    lm_z = (Lum_sym - float(Lum_sym[mask_nf].mean())) / max(float(Lum_sym[mask_nf].std()), 1e-6)
    joint = ch_z + lm_z

    ghosts = []
    for i in range(Nv):
        for j in range(Nr):
            if not mask_nf[i, j]:
                continue
            if versos[i]["quire"] != rectos[j]["quire"] and Ch_sym[i, j] > 0.08 and Lum_sym[i, j] > 0.15:
                ghosts.append({
                    "verso": versos[i]["folio"], "recto": rectos[j]["folio"],
                    "quire_v": versos[i]["quire"], "quire_r": rectos[j]["quire"],
                    "sec_v": versos[i]["section"], "sec_r": rectos[j]["section"],
                    "chroma_corr": round(float(Ch_sym[i, j]), 4),
                    "red_corr": round(float(R_sym[i, j]), 4),
                    "cool_corr": round(float(C_sym[i, j]), 4),
                    "lum_corr": round(float(Lum_sym[i, j]), 4),
                    "joint_z": round(float(joint[i, j]), 3),
                })
    ghosts.sort(key=lambda r: -r["joint_z"])

    # Also check known missing-leaf gap f58v <-> f65r in chromatic channels
    v_map = {v["folio"]: i for i, v in enumerate(versos)}
    r_map = {r["folio"]: j for j, r in enumerate(rectos)}
    missing_gaps = {}
    for fv, fr, lbl in [("f11v", "f13r", "f12_missing"), ("f58v", "f65r", "f59_f64_missing"), ("f108v", "f111r", "f109_f110_missing")]:
        if fv in v_map and fr in r_map:
            i, j = v_map[fv], r_map[fr]
            missing_gaps[lbl] = {
                "chroma_corr": round(float(Ch_sym[i, j]), 4),
                "red_corr": round(float(R_sym[i, j]), 4),
                "cool_corr": round(float(C_sym[i, j]), 4),
                "joint_z": round(float(joint[i, j]), 3),
            }

    out = {
        "experiment": "Exp190_True_Chromatic_Ghost_Contacts_HueMatched_Pigment_Offset",
        "chromatic_facing_validations": {
            "red_to_red_pigment_offset": res_red,
            "cool_greenblue_to_cool_offset": res_cool,
            "combined_chromatic_pigment_offset": res_ch,
        },
        "missing_leaf_gaps_chromatic": missing_gaps,
        "top10_true_chromatic_ghost_contacts": ghosts[:10],
        "headline_metrics": {
            "red_offset_block_z": res_red["block_z"],
            "red_offset_block_p": res_red["block_perm_p"],
            "cool_offset_block_z": res_cool["block_z"],
            "cool_offset_block_p": res_cool["block_perm_p"],
            "combined_chroma_block_z": res_ch["block_z"],
            "combined_chroma_block_p": res_ch["block_perm_p"],
            "top_ghost_pair": f"{ghosts[0]['verso']}<->{ghosts[0]['recto']}" if ghosts else "none",
            "top_ghost_joint_z": ghosts[0]["joint_z"] if ghosts else 0.0,
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Exp190 saved ->", OUT_JSON.name)
    print(json.dumps(out["headline_metrics"], indent=2))
    print("Missing gaps chroma:", missing_gaps)
    print("Top 3 chromatic ghosts:", ghosts[:3])
    return out


if __name__ == "__main__":
    run_exp190()
