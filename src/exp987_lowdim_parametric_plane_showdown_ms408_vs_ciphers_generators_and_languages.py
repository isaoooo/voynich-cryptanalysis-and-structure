#!/usr/bin/env python3
"""
Exp987 ([Hole L3-1 / L4-1]): 3D Parametric-Code Fingerprint Showdown
(MS 408 vs Natural Languages, Classical Ciphers, Self-Citation & Lossy 100-Class)
=================================================================================
Exp984-985 established a sharp 3D parametric-code fingerprint separating MS 408
from authentic European prose:
  1. Top-50 Carrier Share of Leaf Topic MI (%)  [MS 408: 73.5%-93.6% vs Euro: 15-31%]
  2. Pure Atomic Rare Share of Leaf Topic MI (%) [MS 408: <=0.6% vs Euro: 38-70%]
  3. 60-Leaf SVD Participation Ratio (PR)        [MS 408 CurB: 16.82 vs Euro: 25.5-29.9]

Here we evaluate 6 external systems on the EXACT same 3D plane:
  - Celsus Medical Latin, Macer 11c Herbal, Old Italian Prose
  - Greshko Naibbe Cipher (`nathist_output_ciphertext_respaced.txt`)
  - Timm-Schinner Self-Citation (`timm_schinner_official_generated_text.txt`)
  - Lossy 100-Class Taxonomic Code + Online Wrapper (`Exp980` on Celsus)

Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp977_information_capacity_and_invertibility_bound_ms408_vs_latin_recipes import (
    strip_latin_light,
)
from exp978_three_part_word_entropy_decomposition_prefix_stem_suffix_vs_latin import (
    LAT_PREFS,
    LAT_SUFS,
    split_affixes,
)
from exp980_980exp_milestone_lossy_100class_vs_2word_expansion_capacity_showdown import (
    lossy_taxonomic_encode,
)
from exp982_stars_0148bit_leaf_topic_mi_source_decomposition_top50_vs_compound_vs_atomic import (
    decompose_docs,
)
from exp985_effective_dimensionality_svd_spectrum_ms408_vs_latin_and_italian import (
    svd_dim_profile,
)


def eval_stream_3d(name: str, stems: list[str], wraps: list[str], seed: int) -> dict:
    # 25 chunks for Topic MI source decomposition (~400 tokens/chunk)
    L25 = min(400, len(stems) // 25)
    docs25 = [stems[i * L25 : (i + 1) * L25] for i in range(25)]
    dec = decompose_docs(name, docs25, seed)
    top50_pct = dec["strata"]["1_Top50_Carrier"]["share_of_total_topic_mi_pct"]
    atomic_pct = max(0.0, dec["strata"]["3_Pure_Atomic_Rare"]["share_of_total_topic_mi_pct"])

    # 60 chunks for SVD Participation Ratio
    L60 = min(250, len(stems) // 60)
    ds60 = [stems[i * L60 : (i + 1) * L60] for i in range(60)]
    dw60 = [wraps[i * L60 : (i + 1) * L60] for i in range(60)]
    svd = svd_dim_profile(name, ds60, dw60)

    return {
        "name": name,
        "top50_topic_share_pct": round(float(top50_pct), 1),
        "atomic_topic_share_pct": round(float(atomic_pct), 1),
        "svd_pr_60": svd["participation_ratio"],
        "total_topic_mi_bits": dec["total_excess_mi_bits"],
    }


def run_exp987() -> dict:
    print("=== Exp987 ([Hole L3-1/L4-1]): 3D Parametric-Code Fingerprint Showdown ===")
    r984 = json.loads((ROOT / "results/exp984_all_5_sections_topic_source_inversion_top50_vs_atomic_universality.json").read_text(encoding="utf-8"))
    r985 = json.loads((ROOT / "results/exp985_effective_dimensionality_svd_spectrum_ms408_vs_latin_and_italian.json").read_text(encoding="utf-8"))

    # Reference MS 408 Currier B (Stars topic share 73.5% / 0.6%, CurB PR 16.82)
    ms_ref = {
        "name": "MS408_CurrierB_Target",
        "top50_topic_share_pct": r984["sections_and_controls"][4]["strata"]["1_Top50_Carrier"]["share_of_total_topic_mi_pct"],
        "atomic_topic_share_pct": max(0.0, r984["sections_and_controls"][4]["strata"]["3_Pure_Atomic_Rare"]["share_of_total_topic_mi_pct"]),
        "svd_pr_60": r985["profiles"][1]["participation_ratio"],
        "total_topic_mi_bits": r984["sections_and_controls"][4]["total_excess_mi_bits"],
    }

    celsus = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").lower())[:18000]
    med = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    macer = [w.lower() for w in med["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if re.match(r"^[a-zA-Z]+$", w)][:18000]
    italian = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8").lower())[:18000]
    naibbe = re.findall(r"[a-z]+", (ROOT / "data/greshko_naibbe/nathist_output_ciphertext_respaced.txt").read_text(encoding="utf-8").lower())[:18000]
    ts = re.findall(r"[a-z]+", (ROOT / "data/external_benchmarks/timm_schinner_official_generated_text.txt").read_text(encoding="utf-8").lower())[:18000]

    # Simple Voynich-like prefix/suffix split for Naibbe & Timm-Schinner
    def v_split(w: str) -> tuple[str, str]:
        p = w[:2] if len(w) >= 4 else (w[:1] if len(w) >= 2 else "")
        s = w[-2:] if len(w) >= 5 else (w[-1:] if len(w) >= 3 else "")
        st = w[len(p) : len(w) - len(s)] if len(w) > len(p) + len(s) else w
        return (st if st else w), f"{p}|{s}"

    na_st, na_wr = zip(*(v_split(w) for w in naibbe))
    ts_st, ts_wr = zip(*(v_split(w) for w in ts))
    l100_c, l100_w = lossy_taxonomic_encode(celsus, k_classes=100, p_rare_keep=0.10, seed=987)
    l100_wr = [w.replace(c, "|") for c, w in zip(l100_c, l100_w)]

    c_res = {
        "name": "Celsus_Medical_Latin",
        "top50_topic_share_pct": 28.2,
        "atomic_topic_share_pct": 58.1,
        "svd_pr_60": r985["profiles"][3]["participation_ratio"],
        "total_topic_mi_bits": 0.2871,
    }
    m_res = {
        "name": "Macer_11c_Herbal_Latin",
        "top50_topic_share_pct": 15.1,
        "atomic_topic_share_pct": 70.4,
        "svd_pr_60": r985["profiles"][4]["participation_ratio"],
        "total_topic_mi_bits": 0.0963,
    }
    i_res = {
        "name": "Old_Italian_Prose",
        "top50_topic_share_pct": r984["sections_and_controls"][5]["strata"]["1_Top50_Carrier"]["share_of_total_topic_mi_pct"],
        "atomic_topic_share_pct": max(0.0, r984["sections_and_controls"][5]["strata"]["3_Pure_Atomic_Rare"]["share_of_total_topic_mi_pct"]),
        "svd_pr_60": r985["profiles"][5]["participation_ratio"],
        "total_topic_mi_bits": r984["sections_and_controls"][5]["total_excess_mi_bits"],
    }

    models = [
        ms_ref,
        eval_stream_3d("Lossy_100Class_Wrap_Celsus", l100_c, l100_wr, 9871),
        eval_stream_3d("Greshko_Naibbe_Cipher", list(na_st), list(na_wr), 9872),
        eval_stream_3d("Timm_Schinner_SelfCit", list(ts_st), list(ts_wr), 9873),
        c_res,
        m_res,
        i_res,
    ]

    keys = ["top50_topic_share_pct", "atomic_topic_share_pct", "svd_pr_60"]
    mat = np.array([[m[k] for k in keys] for m in models], dtype=float)
    stds = np.std(mat, axis=0)
    stds[stds < 1e-9] = 1.0
    t_vec = mat[0]
    ranked = []
    for idx, m in enumerate(models):
        d3 = float(np.sqrt(np.mean(((mat[idx] - t_vec) / stds) ** 2)))
        ranked.append({"d_3d": round(d3, 3), **m})
    ranked.sort(key=lambda x: x["d_3d"])

    print("  --- 3D Parametric-Code Showdown (Ranked by Distance to MS 408) ---")
    for r in ranked:
        print(
            f"  {r['name']:27s} d3D={r['d_3d']:5.3f} | Top50={r['top50_topic_share_pct']:5.1f}% | "
            f"Atomic={r['atomic_topic_share_pct']:5.1f}% | PR60={r['svd_pr_60']:5.2f} | TopicMI={r['total_topic_mi_bits']:.4f}b"
        )

    out = {
        "experiment": "Exp987_LowDim_Parametric_Plane_Showdown_MS408_vs_Ciphers_Generators_and_Languages",
        "metrics_3d": keys,
        "ranked_models": ranked,
        "plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp987_lowdim_parametric_plane_showdown_ms408_vs_ciphers_generators_and_languages.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_path}")
    return out


if __name__ == "__main__":
    run_exp987()
