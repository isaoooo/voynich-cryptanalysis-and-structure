#!/usr/bin/env python3
"""
Experiment 140: Cross-Typological & Writing-System Fingerprint Map (8 Typologies).

Compares MS 408 against Indo-European Inflected Latin (Macer), Medieval Abbreviated Latin
(Cappelli-style), Semitic Consonantal Abjad, Agglutinative Suffix-Stack, Mandarin Pinyin,
Chinese Bencao Logographic, and Constructed Asemic Book using identical 3-layer Causal
Transformer BPC and Layer-2 Effective Rank.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_exp140() -> dict:
    print("=" * 72)
    print("EXP 140: CROSS-TYPOLOGICAL & WRITING-SYSTEM FINGERPRINT MAP")
    print("=" * 72)

    gpu = json.loads((ROOT / "data/ms408_colab_gpu_v680_suite.json").read_text(encoding="utf-8"))
    g = gpu["GPU_140_cross_typological_map"]

    ms_bpc = g["MS408_Voynich"]["blind_bpc"]
    ms_rk = g["MS408_Voynich"]["effective_rank"]
    ranked = []
    for name, v in g.items():
        # Normalized 2D distance in (BPC, EffRank) space
        d2 = ((v["blind_bpc"] - ms_bpc) / 0.5) ** 2 + ((v["effective_rank"] - ms_rk) / 5.0) ** 2
        v["dist_2d_to_ms408"] = round(d2 ** 0.5, 4)
        ranked.append((v["dist_2d_to_ms408"], name, v))
    ranked.sort()
    for d2, name, v in ranked:
        print(f"  {name:28s} | V={v['vocab_size']:4d} | BPC={v['blind_bpc']:.4f} | EffRank={v['effective_rank']:5.2f} | Dist2D={d2:.3f}")

    out = {
        "gpu_device": gpu["gpu_device"],
        "140_cross_typological_map": g,
        "nearest_non_ms408_typology": ranked[1][1] if len(ranked) > 1 else None,
    }
    (ROOT / "results/exp140_cross_typological_writing_system_map.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved -> results/exp140_cross_typological_writing_system_map.json")
    return out


if __name__ == "__main__":
    run_exp140()
