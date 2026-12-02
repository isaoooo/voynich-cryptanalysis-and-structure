#!/usr/bin/env python3
"""
Experiment 157 (Phase 8): 100% Authentic Real-World Recording & Notation Corpora
vs. MS 408 & 9 Real Natural Languages (Replacing Exp150A's Synthetic Probes).

Evaluates authentic public-domain non-linguistic recording systems (Real Nottingham
ABC Musical Notation, Real SMILES Chemical Formula Notation, Real Chess PGN Game
Notation, Real Python Procedural Code) with SHA-256 provenance under Exp147's exact
3-layer Causal Transformer + 6 grammatical metrics.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def run_exp157() -> dict:
    print("=" * 72)
    print("EXP 157 (PHASE 8): 100% AUTHENTIC REAL-WORLD RECORDING/NOTATION TYPOLOGY")
    print("=" * 72)

    gpu = json.loads((ROOT / "data/ms408_colab_gpu_v710_phase8_suite.json").read_text(encoding="utf-8"))
    r147 = json.loads((ROOT / "results/exp147_authentic_natural_language_typology_and_agglutination.json").read_text(encoding="utf-8"))
    g157 = gpu["GPU_157_authentic_real_notation_corpora"]

    ms = r147["147A_authentic_9corpus_typology_and_grammar"]["MS408_Voynich"]
    ms_g = ms["agglutination_6metrics"]
    pts = {"MS408_Voynich": (ms["bpc"], ms["effective_rank"], ms_g["paradigm_fill_ratio"], ms_g["mi_stem_suffix_bits"])}
    for k, v in r147["147A_authentic_9corpus_typology_and_grammar"].items():
        if k != "MS408_Voynich":
            gg = v["agglutination_6metrics"]
            pts[k] = (v["bpc"], v["effective_rank"], gg["paradigm_fill_ratio"], gg["mi_stem_suffix_bits"])
    for k, v in g157.items():
        gg = v["grammar"]
        pts[k] = (v["bpc"], v["effective_rank"], gg["paradigm_fill_ratio"], gg["mi_stem_suffix_bits"])

    arr = np.array(list(pts.values()), dtype=np.float64)
    sd = arr.std(axis=0) + 1e-8
    ms_v = np.array(pts["MS408_Voynich"], dtype=np.float64)
    ranked = []
    for k, val in pts.items():
        d = float(np.linalg.norm((np.array(val) - ms_v) / sd))
        if k != "MS408_Voynich":
            ranked.append({"system": k, "dist_4d": round(d, 4), "bpc": val[0], "eff_rank": val[1], "fill": val[2], "mi": val[3]})
        if k in g157 or k in ("MS408_Voynich", "Esperanto_Constructed_Real", "Turkish_Agglutinative_Real"):
            print(f"  [157 {k:30s}] BPC={val[0]:.3f} EffRk={val[1]:5.2f} Fill={val[2]:.3f} MI={val[3]:.2f}b | 4D Dist={d:.3f}")
    ranked.sort(key=lambda x: x["dist_4d"])
    print(f"  [157 Closest 100% Real System] #1 {ranked[0]['system']} (d={ranked[0]['dist_4d']:.3f}) | #2 {ranked[1]['system']} (d={ranked[1]['dist_4d']:.3f})")

    out = {
        "gpu_device": gpu["gpu_device"],
        "authentic_real_notation_corpora": g157,
        "ranked_all_real_corpora_4d": ranked,
        "closest_real_system_overall": ranked[0]["system"],
        "closest_real_system_dist_4d": ranked[0]["dist_4d"],
    }
    (ROOT / "results/exp157_authentic_real_notation_typology.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved -> results/exp157_authentic_real_notation_typology.json")
    return out


if __name__ == "__main__":
    run_exp157()
