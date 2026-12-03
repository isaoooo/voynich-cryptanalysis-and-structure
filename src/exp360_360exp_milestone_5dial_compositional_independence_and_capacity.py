#!/usr/bin/env python3
"""
Exp360: 360-EXPERIMENT MILESTONE — Complete 5-Dial Compositional Independence, Redundancy
& Information-Capacity Audit Across Currier A, Currier B, Physical Labels & Authentic Latin!

Exp358-Exp359 established that MS 408 behaves as a compositional 5-slot referential code
(P, G, V, RF, S). This experiment measures the exact information-theoretic architecture of
the 5 dials:
  1. Part A — Exact Marginal Entropy H(slot), Joint Entropy H(P,G,V,RF,S), and Total
     Compositional Redundancy (`sum H_i - H_joint`) across Full MS 408, Currier A,
     Currier B, and Physical Labels (`Lz/Lp/Lb`).
  2. Part B — Complete 10-Pair Mutual Information (`I(slot_i; slot_j)`) and Normalized MI
     (`NMI = I / min(H_i, H_j)`) matrix across all 10 pairs of `(P, G, V, RF, S)` — isolating
     which dials are orthogonal vs. coupled (`V <-> S`, `P <-> G`, `RF <-> S`)!
  3. Part C — Direct Positive-Control Comparison vs. Authentic Medieval Latin (*Apicius* &
     *Macer Floridus* 5-segment positional decomposition: onset-2ch, mid-1ch, vowel, pre-end,
     end-2ch): Does MS 408 pack MORE independent compositional bits per token or MORE structured
     slot coupling than natural Latin?
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp360_360exp_milestone_5dial_compositional_independence_and_capacity.json"

SLOT_NAMES = ["P", "G", "V", "RF", "S"]


def _entropy(counts: Counter) -> float:
    n = sum(counts.values())
    if n == 0:
        return 0.0
    return float(-sum((c / n) * math.log2(c / n) for c in counts.values() if c > 0))


def _analyze_tuples(tuples: list[tuple[str, str, str, str, str]]) -> dict:
    n = len(tuples)
    marg_H = {}
    for idx, name in enumerate(SLOT_NAMES):
        marg_H[name] = round(_entropy(Counter(t[idx] for t in tuples)), 4)
    joint_H = round(_entropy(Counter(tuples)), 4)
    sum_H = round(sum(marg_H.values()), 4)
    redundancy = round(sum_H - joint_H, 4)
    indep_ratio = round(joint_H / max(sum_H, 1e-12), 4)

    # All 10 pairwise MIs & NMIs
    pairs = []
    for i in range(5):
        for j in range(i + 1, 5):
            hi = marg_H[SLOT_NAMES[i]]
            hj = marg_H[SLOT_NAMES[j]]
            hij = _entropy(Counter((t[i], t[j]) for t in tuples))
            mi = max(0.0, hi + hj - hij)
            nmi = mi / max(min(hi, hj), 1e-12)
            pairs.append({
                "pair": f"{SLOT_NAMES[i]}-{SLOT_NAMES[j]}",
                "mi_bits": round(mi, 4),
                "nmi": round(nmi, 4),
            })
    pairs.sort(key=lambda x: x["mi_bits"], reverse=True)
    return {
        "n_tokens": n,
        "n_unique_5tuples": len(set(tuples)),
        "marginal_H_bits": marg_H,
        "sum_marginal_H_bits": sum_H,
        "joint_H_5slot_bits": joint_H,
        "total_redundancy_bits": redundancy,
        "independence_ratio_joint_over_sum": indep_ratio,
        "mean_pairwise_nmi": round(float(np.mean([p["nmi"] for p in pairs])), 4),
        "pairwise_10_sorted": pairs,
    }


def _latin_5slot(w: str) -> tuple[str, str, str, str, str]:
    w = w.lower()
    p = w[:2] if len(w) >= 2 else w
    g = w[2:3] if len(w) >= 3 else "NONE"
    v = next((ch for ch in w if ch in "aeiou"), "NONE")
    rf = w[-3:-2] if len(w) >= 4 else "NONE"
    s = w[-2:] if len(w) >= 2 else w
    return (p, g, v, rf, s)


def run_exp360() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    all_t, curA_t, curB_t, lbl_t = [], [], [], []
    for ln in lines_obj:
        loc = str(ln.locus_type or "")
        lang = fmeta.get(ln.folio, {}).get("L", "?")
        for t in ln.tokens:
            tup = _extract_5slots(t.word, sub_map)
            all_t.append(tup)
            if "L" in loc:
                lbl_t.append(tup)
            elif "P" in loc:
                if lang == "A":
                    curA_t.append(tup)
                elif lang == "B":
                    curB_t.append(tup)

    # Authentic Latin controls
    lat_db = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    api_t = [_latin_5slot(w) for w in lat_db["corpora"]["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha()]
    mac_t = [_latin_5slot(w) for w in lat_db["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha()]

    result = {
        "experiment": "Exp360",
        "MS408_All": _analyze_tuples(all_t),
        "MS408_CurrierA_Prose": _analyze_tuples(curA_t),
        "MS408_CurrierB_Prose": _analyze_tuples(curB_t),
        "MS408_Physical_Labels": _analyze_tuples(lbl_t),
        "Latin_Apicius_5seg_Ctrl": _analyze_tuples(api_t),
        "Latin_Macer_5seg_Ctrl": _analyze_tuples(mac_t),
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp360 saved to {OUT_JSON}")
    for k in ("MS408_All", "MS408_CurrierA_Prose", "MS408_CurrierB_Prose", "MS408_Physical_Labels", "Latin_Apicius_5seg_Ctrl", "Latin_Macer_5seg_Ctrl"):
        d = result[k]
        top_p = d["pairwise_10_sorted"][0]
        print(f"  {k:24s}: H_joint={d['joint_H_5slot_bits']:.3f}b / sumH={d['sum_marginal_H_bits']:.3f}b (indep={d['independence_ratio_joint_over_sum']:.3f}, meanNMI={d['mean_pairwise_nmi']:.3f}, top={top_p['pair']} {top_p['mi_bits']:.3f}b)")
    return result


if __name__ == "__main__":
    run_exp360()
