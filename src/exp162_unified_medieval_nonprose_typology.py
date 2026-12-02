#!/usr/bin/env python3
"""
Experiment 162 (Final Capstone): 100% Unified-Condition (seq_len=128, steps=240)
Medieval 15c Non-Prose Recording & Real Notation Typology Map.

Eliminates Exp157's seq_len=96/steps=200 micro-difference by training ALL real
non-linguistic recording systems (Real Nottingham ABC Music, Real SMILES Chemistry,
Real Medieval Gregorian GABC Chant Neumes, Medieval Alfonsine Ephemeris Table)
at the EXACT same seq_len=128, steps=240, d=128, L=3, H=4 as Exp147's 9 real
natural languages, and ranks all 13 corpora in 4D (BPC, EffRank, Fill, MI) space.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def run_exp162() -> dict:
    print("=" * 72)
    print("EXP 162: UNIFIED (128/240) MEDIEVAL NON-PROSE & REAL NOTATION TYPOLOGY")
    print("=" * 72)

    gpu = json.loads((ROOT / "data/ms408_colab_gpu_v720_final_capstone.json").read_text(encoding="utf-8"))
    r147 = json.loads((ROOT / "results/exp147_authentic_natural_language_typology_and_agglutination.json").read_text(encoding="utf-8"))
    g162 = gpu["GPU_162_unified_128_medieval_nonprose_typology"]

    ms = r147["147A_authentic_9corpus_typology_and_grammar"]["MS408_Voynich"]
    ms_g = ms["agglutination_6metrics"]
    pts = {"MS408_Voynich": (ms["bpc"], ms["effective_rank"], ms_g["paradigm_fill_ratio"], ms_g["mi_stem_suffix_bits"])}
    for k, v in r147["147A_authentic_9corpus_typology_and_grammar"].items():
        if k != "MS408_Voynich":
            gg = v["agglutination_6metrics"]
            pts[k] = (v["bpc"], v["effective_rank"], gg["paradigm_fill_ratio"], gg["mi_stem_suffix_bits"])
    for k, v in g162.items():
        gg = v["grammar"]
        lbl = "Deterministic_Alfonsine_Style_Ephemeris_Probe" if k == "Medieval_Alfonsine_Ephemeris_Table" else k
        pts[lbl] = (v["bpc"], v["effective_rank"], gg["paradigm_fill_ratio"], gg["mi_stem_suffix_bits"])

    arr = np.array(list(pts.values()), dtype=np.float64)
    sd = arr.std(axis=0) + 1e-8
    ms_v = np.array(pts["MS408_Voynich"], dtype=np.float64)
    ranked = []
    for k, val in pts.items():
        d = float(np.linalg.norm((np.array(val) - ms_v) / sd))
        if k != "MS408_Voynich":
            is_probe = (k == "Deterministic_Alfonsine_Style_Ephemeris_Probe")
            ranked.append({
                "system": k,
                "corpus_type": "deterministic_synthetic_probe" if is_probe else "authentic_real_corpus",
                "dist_4d": round(d, 4),
                "bpc": val[0],
                "eff_rank": val[1],
                "fill": val[2],
                "mi": val[3],
            })
    ranked.sort(key=lambda x: x["dist_4d"])
    real_only = [it for it in ranked if it["corpus_type"] == "authentic_real_corpus"]

    for rk, it in enumerate(ranked[:8], 1):
        tag = "[PROBE]" if it["corpus_type"] != "authentic_real_corpus" else "[REAL] "
        print(f"  #{rk:2d} {tag} {it['system']:44s} | 4D Dist={it['dist_4d']:.3f} | BPC={it['bpc']:.3f} EffRk={it['eff_rank']:5.2f} Fill={it['fill']:.3f} MI={it['mi']:.2f}b")

    out = {
        "gpu_device": gpu["gpu_device"],
        "unified_conditions": "seq_len=128, steps=240, d=128, L=3, H=4 (100% identical to Exp147)",
        "medieval_and_real_notation_128": g162,
        "ranked_all_13_unified_corpora": ranked,
        "closest_unified_system": ranked[0]["system"],
        "closest_unified_dist_4d": ranked[0]["dist_4d"],
        "closest_100pct_real_corpus": real_only[0]["system"],
        "closest_100pct_real_dist_4d": real_only[0]["dist_4d"],
        "second_100pct_real_corpus": real_only[1]["system"],
        "second_100pct_real_dist_4d": real_only[1]["dist_4d"],
    }
    (ROOT / "results/exp162_unified_medieval_nonprose_typology.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved -> results/exp162_unified_medieval_nonprose_typology.json")
    return out


if __name__ == "__main__":
    run_exp162()
