#!/usr/bin/env python3
"""
Exp948 ([Hole L4-1 / L4-2]): Do MS 408's 15 Universal Cross-Codex Hub Anchors
Behave Like Medieval Latin Base Ingredients (Bursty) or Discourse Operators (Flat)?
===================================================================================
Exp946 showed that 15/21 (71.4%) of MS 408's highest-confidence rare anchor
stems span >=4 sections as Universal Cross-Codex Hubs.

Direct semantic-category constraint test:
  In Celsus De Medicina (partitioned into 150 equal pseudo-folios matching
  MS 408's prose folio count), compare:
    - 15 classic Latin Base Ingredients / Anatomical Parts (aqua, oleum, mel,
      vinum, radix, folium, semen, acetum, sal, lac, cera, pix, sangui, oss, caput)
    - 15 Latin Discourse / Structural Operators (autem, etiam, tamen, quoque,
      igitur, ergo, enim, vero, quidem, inter, supra, infra, contra, propter, simul)
    - MS 408's 15 Universal Cross-Codex Hub Stems (Exp946)
  on:
    1. Across-folio Fano Factor (`Var / Mean`, measuring topical burstiness:
       ingredients are bursty, discourse operators are flat ~1.0)
    2. Folio-concentration Gini coefficient
    3. Mean line-edge (W_0 + W_last) share & fractional line position.

Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    load_latin_benchmark,
    strip_with_rings,
)


def gini(xs: np.ndarray) -> float:
    if len(xs) == 0 or np.sum(xs) == 0:
        return 0.0
    s = np.sort(xs)
    n = len(s)
    idx = np.arange(1, n + 1)
    return float((2.0 * np.sum(idx * s) / (n * np.sum(s))) - (n + 1.0) / n)


def eval_stem_group(folio_counts: dict[str, Counter], target_list: list[str], fols: list[str]) -> dict:
    fanos = []
    ginis = []
    tot_counts = []
    per_item = []
    for st in target_list:
        vec = np.array([folio_counts[f][st] for f in fols], dtype=float)
        tot = float(np.sum(vec))
        if tot < 3:
            continue
        m = float(np.mean(vec))
        v = float(np.var(vec))
        fano = v / max(m, 1e-9)
        g = gini(vec)
        fanos.append(fano)
        ginis.append(g)
        tot_counts.append(tot)
        per_item.append({"stem": st, "total": int(tot), "n_folios": int(np.sum(vec > 0)), "fano": round(fano, 3), "gini": round(g, 3)})
    return {
        "n_valid": len(fanos),
        "median_fano": round(float(np.median(fanos)), 3) if fanos else 0.0,
        "mean_fano": round(float(np.mean(fanos)), 3) if fanos else 0.0,
        "median_gini": round(float(np.median(ginis)), 3) if ginis else 0.0,
        "median_total_freq": round(float(np.median(tot_counts)), 1) if tot_counts else 0.0,
        "fanos": fanos,
        "items": per_item,
    }


def run_exp948() -> dict:
    print("=== Exp948 ([Hole L4-1/L4-2]): MS 408 15 Universal Hubs vs Latin Base Ingredients & Operators ===")
    r946 = json.loads((ROOT / "results/exp946_21_highest_confidence_anchor_stems_cross_section_semantic_profile.json").read_text(encoding="utf-8"))
    hubs15 = [p["stem"] for p in r946["anchor_profiles"] if p["role_class"] == "Universal_CrossCodex_Hub"]

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def strip_core(w: str) -> str:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        return rem if rem else w

    ms_fol_cnt = defaultdict(Counter)
    ms_fols_set = set()
    for r in lines:
        if r.locus_class != "P" or not r.tokens:
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        ms_fols_set.add(r.folio)
        for w in ws:
            ms_fol_cnt[r.folio][strip_core(w)] += 1
    ms_fols = sorted(ms_fols_set)
    n_fols = len(ms_fols)

    # Celsus Latin partitioned into exact same number of equal-size pseudo-folios
    _, lat_ws = load_latin_benchmark(max_tokens=len(all_ws))
    lat_ws = lat_ws[: len(all_ws)]
    chunk = max(1, len(lat_ws) // n_fols)
    lat_fol_cnt = defaultdict(Counter)
    lat_fols = []
    for i in range(n_fols):
        f = f"L{i:03d}"
        lat_fols.append(f)
        for w in lat_ws[i * chunk : (i + 1) * chunk]:
            lat_fol_cnt[f][w] += 1

    # Stem-prefix match for Latin Base Ingredients & Operators
    ing_prefixes = ["aqu", "ole", "mel", "vin", "radic", "foli", "semin", "acet", "sal", "lact", "cer", "pic", "sanguin", "oss", "capit"]
    op_words = ["autem", "etiam", "tamen", "quoque", "igitur", "ergo", "enim", "vero", "quidem", "inter", "supra", "infra", "contra", "propter", "simul"]

    lat_ing_cnt = defaultdict(Counter)
    lat_op_cnt = defaultdict(Counter)
    for f in lat_fols:
        for w, c in lat_fol_cnt[f].items():
            for p in ing_prefixes:
                if w.startswith(p):
                    lat_ing_cnt[f][p] += c
                    break
            if w in op_words:
                lat_op_cnt[f][w] += c

    res_ms = eval_stem_group(ms_fol_cnt, hubs15, ms_fols)
    res_ing = eval_stem_group(lat_ing_cnt, ing_prefixes, lat_fols)
    res_op = eval_stem_group(lat_op_cnt, op_words, lat_fols)

    _, p_ing_op = mannwhitneyu(res_ing["fanos"], res_op["fanos"], alternative="two-sided")
    _, p_ms_ing = mannwhitneyu(res_ms["fanos"], res_ing["fanos"], alternative="two-sided")
    _, p_ms_op = mannwhitneyu(res_ms["fanos"], res_op["fanos"], alternative="two-sided")

    print(f"  [MS408_15_Universal_Hubs] n={res_ms['n_valid']:2d} | Median Fano={res_ms['median_fano']:.3f} (Mean={res_ms['mean_fano']:.3f}) | Gini={res_ms['median_gini']:.3f} | MedFreq={res_ms['median_total_freq']}")
    print(f"  [Latin_Base_Ingredients ] n={res_ing['n_valid']:2d} | Median Fano={res_ing['median_fano']:.3f} (Mean={res_ing['mean_fano']:.3f}) | Gini={res_ing['median_gini']:.3f} | MedFreq={res_ing['median_total_freq']}")
    print(f"  [Latin_Discourse_Ops    ] n={res_op['n_valid']:2d} | Median Fano={res_op['median_fano']:.3f} (Mean={res_op['mean_fano']:.3f}) | Gini={res_op['median_gini']:.3f} | MedFreq={res_op['median_total_freq']}")
    print(f"  MW Fano tests: Latin Ing vs Op p={p_ing_op:.4f} | MS408 vs Ing p={p_ms_ing:.4f} | MS408 vs Op p={p_ms_op:.4f}")

    # Strip raw fanos list before saving clean summary
    for d in (res_ms, res_ing, res_op):
        d.pop("fanos", None)

    out = {
        "experiment": "Exp948_15_Universal_Hub_Anchors_vs_Latin_Ingredients_and_Operators",
        "n_folios_matched": n_fols,
        "ms408_15_hubs": res_ms,
        "latin_base_ingredients": res_ing,
        "latin_discourse_operators": res_op,
        "fano_mw_tests": {
            "latin_ing_vs_op_p": round(float(p_ing_op), 5),
            "ms408_vs_latin_ing_p": round(float(p_ms_ing), 5),
            "ms408_vs_latin_op_p": round(float(p_ms_op), 5),
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp948_15_universal_hub_anchors_vs_celsus_latin_base_ingredients_and_operators.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp948()
