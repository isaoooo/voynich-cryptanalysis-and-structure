#!/usr/bin/env python3
"""
Exp191: High-Pass Spatial Forensics — Separating True Fine-Grain Pigment Mirror-Offset
from Central-Plant Layout Confounds (`f56v <-> f87r`, `f58v <-> f65r`, and 74 Openings).

Consumes `data/ms408_highpass_forensics_v810.json` (128x176, 15x15 local-mean-subtracted
high-pass residual maps, +/-3px shift tolerance) and tests:
  1. Do MS 408's 74 facing openings STILL beat 400 non-adjacent Herbal-to-Herbal pairs
     after completely removing broad central-plant layout via high-pass filtering?
  2. Do the top Exp190 rebinding candidates (`f56v <-> f87r`, `f25v <-> f56r`) and known
     missing-leaf gap (`f58v <-> f65r`) survive high-pass filtering, or were they driven
     by broad central-plant layout overlap?
"""
import json
import math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
HP_JSON = ROOT / "data" / "ms408_highpass_forensics_v810.json"
OUT_JSON = ROOT / "results" / "exp191_highpass_rebinding_forensics.json"


def _perm_diff(a: np.ndarray, b: np.ndarray, n_perm: int = 5000, seed: int = 42):
    obs = float(a.mean() - b.mean())
    pooled = np.concatenate([a, b])
    n1 = len(a)
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        rng.shuffle(pooled)
        if float(pooled[:n1].mean() - pooled[n1:].mean()) >= obs:
            ge += 1
    sd = math.sqrt(0.5 * (float(a.var()) + float(b.var())) + 1e-12)
    return {
        "mean_facing": round(float(a.mean()), 5),
        "mean_herbal_null": round(float(b.mean()), 5),
        "delta": round(obs, 5),
        "cohens_d": round(obs / sd, 4),
        "perm_p": round((ge + 1) / (n_perm + 1), 5),
    }


def run_exp191() -> dict:
    raw = json.loads(HP_JSON.read_text(encoding="utf-8"))
    facing = raw["facing_openings"]
    h_null = raw["herbal_nonadjacent_null"]
    targets = raw["targeted_forensic_candidates"]

    f_dark = np.array([x["hp_dark"] for x in facing])
    f_red = np.array([x["hp_red"] for x in facing])
    n_dark = np.array([x["hp_dark"] for x in h_null])
    n_red = np.array([x["hp_red"] for x in h_null])

    # Strictly Herbal facing openings vs Herbal non-adjacent null (100% same-section layout control!)
    hf_dark = np.array([x["hp_dark"] for x in facing if x["sec"] == "H"])
    hf_red = np.array([x["hp_red"] for x in facing if x["sec"] == "H"])

    val_all_dark = _perm_diff(f_dark, n_dark, seed=42)
    val_all_red = _perm_diff(f_red, n_red, seed=43)
    val_h_dark = _perm_diff(hf_dark, n_dark, seed=44)
    val_h_red = _perm_diff(hf_red, n_red, seed=45)

    # Evaluate each targeted candidate against the Herbal non-adjacent high-pass null
    scored_targets = {}
    for row in targets:
        dz = (row["hp_dark"] - float(n_dark.mean())) / max(float(n_dark.std()), 1e-6)
        rz = (row["hp_red"] - float(n_red.mean())) / max(float(n_red.std()), 1e-6)
        dpct = float(np.mean(n_dark <= row["hp_dark"])) * 100.0
        rpct = float(np.mean(n_red <= row["hp_red"])) * 100.0
        scored_targets[row["label"]] = {
            **row,
            "hp_dark_z_vs_herbal_null": round(dz, 3),
            "hp_red_z_vs_herbal_null": round(rz, 3),
            "hp_dark_pct": round(dpct, 1),
            "hp_red_pct": round(rpct, 1),
            "survives_highpass_gt_95pct": bool(dpct >= 95.0 or rpct >= 95.0),
        }

    out = {
        "experiment": "Exp191_HighPass_Spatial_Forensics_Rebinding_Audit",
        "highpass_facing_vs_herbal_null": {
            "all_74_facing_hp_dark": val_all_dark,
            "all_74_facing_hp_red": val_all_red,
            "herbal_only_facing_hp_dark": val_h_dark,
            "herbal_only_facing_hp_red": val_h_red,
        },
        "targeted_candidates_highpass_audit": scored_targets,
        "headline_metrics": {
            "herbal_facing_hp_dark_d": val_h_dark["cohens_d"],
            "herbal_facing_hp_dark_p": val_h_dark["perm_p"],
            "herbal_facing_hp_red_d": val_h_red["cohens_d"],
            "herbal_facing_hp_red_p": val_h_red["perm_p"],
            "f56v_f87r_hp_dark_pct": scored_targets["EarlyHerbal_End_to_LateHerbal_Start"]["hp_dark_pct"],
            "f56v_f87r_hp_red_pct": scored_targets["EarlyHerbal_End_to_LateHerbal_Start"]["hp_red_pct"],
            "f58v_f65r_hp_dark_pct": scored_targets["Gap_f59_f64_Missing"]["hp_dark_pct"],
            "f58v_f65r_hp_red_pct": scored_targets["Gap_f59_f64_Missing"]["hp_red_pct"],
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Exp191 saved ->", OUT_JSON.name)
    print(json.dumps(out["headline_metrics"], indent=2))
    return out


if __name__ == "__main__":
    run_exp191()
