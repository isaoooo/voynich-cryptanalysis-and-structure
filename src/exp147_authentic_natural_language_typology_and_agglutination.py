#!/usr/bin/env python3
"""
Experiment 147: Authentic Real-World Natural-Language 9-Corpus Typology Map
& 6-Metric Grammatical Agglutination Audit (Colab T4 GPU — Zero Synthetic Language Probes).

Replaces Exp140's synthetic agglutinative and regex-abjad probes with genuine
real-world natural languages:
  - Authentic Agglutinative: Turkish, Finnish, Hungarian
  - Authentic Consonantal Abjad: Unvocalized Arabic, Unvocalized Hebrew
  - Authentic Constructed Language: Esperanto
  - Authentic Medieval Latin: Macer Floridus, Apicius Recipes
  - Target: MS 408 Voynich

Compares all 9 real corpora on BOTH matched 3-layer Causal Transformer metrics
(BPC, Effective Rank, IntraLine Shuffle ΔBPC) AND 6 independent grammatical
agglutination diagnostics (paradigm fill ratio, stem-suffix MI, suffix-order
conditional entropy, cross-role stem versatility, bare-stem drop rate, and
word line-position freedom) to separate "visually suffix-stacked" from genuine
agglutinative grammar.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def run_exp147() -> dict:
    print("=" * 72)
    print("EXP 147: AUTHENTIC REAL-WORLD TYPOLOGY MAP & 6-METRIC AGGLUTINATION AUDIT")
    print("=" * 72)

    gpu = json.loads((ROOT / "data/ms408_colab_gpu_v690_suite.json").read_text(encoding="utf-8"))
    typ = gpu["GPU_147_authentic_natural_language_typology"]

    ms = typ["MS408_Voynich"]
    ms_agg = ms["agglutination_6metrics"]

    # Standardized Euclidean distance in (BPC, EffRank) space & in 6-metric grammatical agglutination space
    names = list(typ.keys())
    bpc_arr = np.array([typ[k]["bpc"] for k in names])
    rk_arr = np.array([typ[k]["effective_rank"] for k in names])
    bpc_sd = float(np.std(bpc_arr)) + 1e-8
    rk_sd = float(np.std(rk_arr)) + 1e-8

    gram_keys = ["paradigm_fill_ratio", "mi_stem_suffix_bits", "suffix_order_entropy_bits", "cross_role_versatility", "bare_stem_drop_rate", "line_pos_freedom"]
    G = np.array([[typ[k]["agglutination_6metrics"][gk] for gk in gram_keys] for k in names], dtype=np.float64)
    G_sd = G.std(axis=0) + 1e-8
    ms_idx = names.index("MS408_Voynich")

    ranked_neural = []
    ranked_gram = []
    for i, k in enumerate(names):
        v = typ[k]
        agg = v["agglutination_6metrics"]
        d_neural = float(np.hypot((v["bpc"] - ms["bpc"]) / bpc_sd, (v["effective_rank"] - ms["effective_rank"]) / rk_sd))
        d_gram = float(np.linalg.norm((G[i] - G[ms_idx]) / G_sd))
        v["dist_to_ms408_neural_2d"] = round(d_neural, 4)
        v["dist_to_ms408_grammatical_6d"] = round(d_gram, 4)
        if k != "MS408_Voynich":
            ranked_neural.append((d_neural, k))
            ranked_gram.append((d_gram, k))
        print(f"  {k:28s} | BPC={v['bpc']:.4f} EffRk={v['effective_rank']:5.2f} ShufΔ={v['intraline_shuf_delta_bpc']:+.4f} | Fill={agg['paradigm_fill_ratio']:.3f} MI={agg['mi_stem_suffix_bits']:.2f}b PosFree={agg['line_pos_freedom']:.3f} | dN={d_neural:.2f} dG={d_gram:.2f}")

    ranked_neural.sort()
    ranked_gram.sort()
    print(f"\n  Nearest real language (Neural 2D):      {ranked_neural[0][1]} (d={ranked_neural[0][0]:.3f})")
    print(f"  Nearest real language (Grammatical 6D): {ranked_gram[0][1]} (d={ranked_gram[0][0]:.3f})")

    out = {
        "gpu_device": gpu["gpu_device"],
        "147A_authentic_9corpus_typology_and_grammar": typ,
        "nearest_real_language_neural_2d": ranked_neural[0][1],
        "nearest_real_language_neural_2d_dist": round(ranked_neural[0][0], 4),
        "nearest_real_language_grammatical_6d": ranked_gram[0][1],
        "nearest_real_language_grammatical_6d_dist": round(ranked_gram[0][0], 4),
        "ms408_line_pos_freedom": ms_agg["line_pos_freedom"],
        "real_agglutinative_mean_line_pos_freedom": round(float(np.mean([
            typ[k]["agglutination_6metrics"]["line_pos_freedom"]
            for k in ("Turkish_Agglutinative_Real", "Finnish_Agglutinative_Real", "Hungarian_Agglutinative_Real")
            if k in typ
        ])), 4),
    }
    (ROOT / "results/exp147_authentic_natural_language_typology_and_agglutination.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved -> results/exp147_authentic_natural_language_typology_and_agglutination.json")
    return out


if __name__ == "__main__":
    run_exp147()
