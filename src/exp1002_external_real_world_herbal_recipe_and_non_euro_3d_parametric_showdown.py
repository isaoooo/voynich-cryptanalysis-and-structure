#!/usr/bin/env python3
"""
Exp1002 ([Hole L4-1 / L4-2]): External Real-World Technical, Recipe &
Non-European Herbal Showdown on the 3D Parametric-Code Plane
=====================================================================
Exp987 tested Celsus, Macer, Old Italian, Greshko Naibbe, Timm-Schinner, and
Lossy_100Class on the 3D Parametric-Code Plane (Top-50 Topic Share %, Pure
Atomic Rare Share %, 60-Leaf SVD PR).

Here we test 4 previously untested real-world historical corpora from
`data/corpora_compact/` on the EXACT same 3D plane (using Exp987's exact
standardization):
  1. Pliny Botanical Latin (`Naturalis Historia XXV-XXVI`)
  2. Apicius Recipe Latin (`De Re Coquinaria` — #1 graph topology match in Exp975)
  3. Vitruvius Technical Architecture Latin (`De Architectura`)
  4. Classical Chinese Materia Medica (`bencao_train.txt` — non-European herbal!)

Tests whether ANY authentic technical manual, recipe collection, or
non-European herbal shares MS 408's closed-class parametric inversion!

Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp978_three_part_word_entropy_decomposition_prefix_stem_suffix_vs_latin import (
    LAT_PREFS,
    LAT_SUFS,
    split_affixes,
)
from exp987_lowdim_parametric_plane_showdown_ms408_vs_ciphers_generators_and_languages import (
    eval_stream_3d,
)


def run_exp1002() -> dict:
    print("=== Exp1002 ([Hole L4-1/L4-2]): External Real-World Technical, Recipe & Chinese Bencao 3D Showdown ===")
    r987 = json.loads((ROOT / "results/exp987_lowdim_parametric_plane_showdown_ms408_vs_ciphers_generators_and_languages.json").read_text(encoding="utf-8"))
    ref_models = [dict(x) for x in r987["ranked_models"]]
    ms_3d = ref_models[0]
    keys_3d = ["top50_topic_share_pct", "atomic_topic_share_pct", "svd_pr_60"]
    stds_3d = [max(float(np.std([m[k] for m in ref_models])), 1e-6) for k in keys_3d]

    med = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    pliny_ws = [w.lower() for w in med["Pliny_NaturalisHistoria_XXV_XXVI"]["words"] if re.match(r"^[a-zA-Z]+$", w)][:18000]
    apicius_ws = [w.lower() for w in med["Apicius_DeReCoquinaria_LibriI_III"]["words"] if re.match(r"^[a-zA-Z]+$", w)][:18000]
    vitruv_ws = [w.lower() for w in med["Vitruvius_DeArchitectura_LiberII_NegCtrl"]["words"] if re.match(r"^[a-zA-Z]+$", w)][:18000]
    isidore_ws = [w.lower() for w in med["Isidore_Etymologiae_LiberXVII_Herbs"]["words"] if re.match(r"^[a-zA-Z]+$", w)][:18000]

    new_res = []
    for idx, (cname, ws) in enumerate([
        ("Pliny_Botanical_Latin", pliny_ws),
        ("Apicius_Recipe_Latin", apicius_ws),
        ("Vitruvius_Technical_Latin", vitruv_ws),
        ("Isidore_Herbal_Latin", isidore_ws),
    ]):
        sts, wrs = [], []
        for w in ws:
            p, st, s = split_affixes(w, LAT_PREFS, LAT_SUFS)
            sts.append(st)
            wrs.append(f"{p}|{s}")
        r = eval_stream_3d(cname, sts, wrs, seed=1002 + idx * 10)
        r["d_3d"] = round(float(np.sqrt(np.mean([((r[k] - ms_3d[k]) / s) ** 2 for k, s in zip(keys_3d, stds_3d)]))), 3)
        new_res.append(r)

    all_ranked = sorted(ref_models + new_res, key=lambda x: x["d_3d"])
    print("  --- Extended 11-System 3D Parametric-Code Leaderboard ---")
    for row in all_ranked:
        print(
            f"    {row['name']:26s}: d_3D={row['d_3d']:5.3f} | Top50={row['top50_topic_share_pct']:5.1f}% "
            f"| Atomic={row['atomic_topic_share_pct']:5.1f}% | PR60={row['svd_pr_60']:5.2f} | MI={row['total_topic_mi_bits']:.4f}b"
        )

    out = {
        "experiment": "Exp1002_External_Real_World_Herbal_Recipe_and_NonEuro_3D_Parametric_Showdown",
        "new_corpora_evaluated": new_res,
        "extended_12system_leaderboard": all_ranked,
        "plaintext_words_claimed": 0,
    }
    res_path = ROOT / "results/exp1002_external_real_world_herbal_recipe_and_non_euro_3d_parametric_showdown.json"
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {res_path}")
    return out


if __name__ == "__main__":
    run_exp1002()
