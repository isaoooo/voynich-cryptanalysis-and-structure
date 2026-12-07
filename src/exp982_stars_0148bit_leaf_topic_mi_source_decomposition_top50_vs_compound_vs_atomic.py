#!/usr/bin/env python3
"""
Exp982 ([Hole L4-1]): Source Decomposition of Stars' 0.1479 bits/token
Leaf Topic Mutual Information (Top-50 Carrier vs Compound/Lev1 vs Pure Atomic)
==============================================================================
Exp979 proved that MS 408 Stars (25 leaves) carries 0.1479 bits/token of
shuffle-corrected leaf topic MI (z=+37.7), exceeding authentic 11c Macer
Floridus (0.0950b) and Old Italian (0.0672b).

Exact additive decomposition:
  I(Stem ; Leaf) = sum_{s in Strata} P(s) * I(Stem ; Leaf | Stem in s) + I(Stratum ; Leaf)
We partition all Stars tokens into 3 mutually exclusive strata (Exp926):
  1. Top-50 Carrier Stems (high-frequency core)
  2. Non-Top50 Compound / Lev<=1 Stems (near-variants & 2-part compounds of Top-100)
  3. Pure Atomic Rare Stems (Lev>=2 strictly indivisible rare stems)

Compares the exact weighted bit contribution of each stratum in MS 408 Stars
against Celsus (25 leaves) and Macer (25 leaves) so we know whether Stars'
0.1479b topic signal is driven by carrier frequency drift or genuine rare
atomic leaf-specific vocabulary! Zero historical plaintext words claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)
from exp977_information_capacity_and_invertibility_bound_ms408_vs_latin_recipes import (
    strip_latin_light,
)
from exp979_stars_25leaves_topic_mutual_information_vs_apicius_celsus_and_4comp import (
    compute_mi_leaf,
)


def lev_le_1(a: str, b: str) -> bool:
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        return sum(ca != cb for ca, cb in zip(a, b)) <= 1
    if la > lb:
        a, b = b, a
    # la + 1 == lb
    i = j = diff = 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            i += 1
            j += 1
        else:
            diff += 1
            if diff > 1:
                return False
            j += 1
    return True


def decompose_docs(name: str, docs: list[list[str]], seed: int) -> dict:
    all_w = [w for d in docs for w in d]
    n_tot = len(all_w)
    cnt = Counter(all_w)
    top50 = {w for w, _ in cnt.most_common(50)}
    top100 = {w for w, _ in cnt.most_common(100)}
    top50_list = sorted(top50)

    def classify(w: str) -> str:
        if w in top50:
            return "1_Top50_Carrier"
        # Check Lev<=1 from Top-50 OR exact 2-part compound of Top-100
        if any(lev_le_1(w, t) for t in top50_list):
            return "2_Compound_or_Lev1"
        for k in range(1, len(w)):
            if w[:k] in top100 and w[k:] in top100:
                return "2_Compound_or_Lev1"
        return "3_Pure_Atomic_Rare"

    vocab_cls = {w: classify(w) for w in cnt}
    total_res = compute_mi_leaf(docs, n_shuf=40, seed=seed)

    # Stratum-level MI: I(Stratum ; Leaf)
    strat_docs = [[vocab_cls[w] for w in d] for d in docs]
    strat_mi = compute_mi_leaf(strat_docs, n_shuf=40, seed=seed + 10)

    # Within-stratum MI weighted by P(stratum)
    strata_out = {}
    sum_weighted = strat_mi["excess_mi_bits"]
    for s_name in ("1_Top50_Carrier", "2_Compound_or_Lev1", "3_Pure_Atomic_Rare"):
        sub_docs = [[w for w in d if vocab_cls[w] == s_name] for d in docs]
        n_s = sum(len(d) for d in sub_docs)
        p_s = n_s / max(1, n_tot)
        mi_s = compute_mi_leaf(sub_docs, n_shuf=40, seed=seed + 20 + hash(s_name) % 100)
        w_bits = p_s * mi_s["excess_mi_bits"]
        sum_weighted += w_bits
        strata_out[s_name] = {
            "n_tokens": n_s,
            "token_share_pct": round(p_s * 100.0, 1),
            "within_stratum_excess_mi_bits": mi_s["excess_mi_bits"],
            "within_stratum_z": mi_s["z_score"],
            "weighted_contribution_bits": round(w_bits, 4),
            "share_of_total_topic_mi_pct": round(w_bits / max(total_res["excess_mi_bits"], 1e-6) * 100.0, 1),
        }

    print(f"  {name} (Total ExcessMI={total_res['excess_mi_bits']:.4f}b, StratumMI={strat_mi['excess_mi_bits']:.4f}b):")
    for s_name, obj in strata_out.items():
        print(
            f"    {s_name:20s}: TokShare={obj['token_share_pct']:5.1f}% | "
            f"WithinMI={obj['within_stratum_excess_mi_bits']:.4f}b (z={obj['within_stratum_z']:+5.1f}) | "
            f"Weighted={obj['weighted_contribution_bits']:.4f}b ({obj['share_of_total_topic_mi_pct']:5.1f}%)"
        )

    return {
        "corpus": name,
        "total_excess_mi_bits": total_res["excess_mi_bits"],
        "stratum_choice_excess_mi_bits": strat_mi["excess_mi_bits"],
        "strata": strata_out,
    }


def run_exp982() -> dict:
    print("=== Exp982 ([Hole L4-1]): Source Decomposition of Stars 0.148b Leaf Topic MI ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def strip_core(w: str) -> str:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        return rem if rem else w

    stars_by_fol = defaultdict(list)
    for r in lines:
        if r.locus_class == "P" and r.section == "S":
            for t in r.tokens:
                if re.match(r"^[a-z]+$", t.word):
                    stars_by_fol[r.folio].append(strip_core(t.word))
    stars_docs = [stars_by_fol[f] for f in sorted(stars_by_fol) if len(stars_by_fol[f]) >= 100][:25]
    leaf_len = int(np.mean([len(d) for d in stars_docs]))

    def chunk_lat(ws: list[str]) -> list[list[str]]:
        st = [strip_latin_light(w) for w in ws]
        step = max(leaf_len, (len(st) - leaf_len) // 24)
        return [st[i * step : i * step + leaf_len] for i in range(25) if i * step + leaf_len <= len(st)][:25]

    celsus = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").lower())
    med = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    macer = [w.lower() for w in med["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if re.match(r"^[a-zA-Z]+$", w)]

    res_stars = decompose_docs("MS408_Stars_25fols", stars_docs, 9821)
    res_celsus = decompose_docs("Celsus_Medical_25ch", chunk_lat(celsus), 9822)
    res_macer = decompose_docs("Macer_Herbal_25ch", chunk_lat(macer), 9823)

    out = {
        "experiment": "Exp982_Stars_0148Bit_Leaf_Topic_MI_Source_Decomposition",
        "corpora": [res_stars, res_celsus, res_macer],
        "plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp982_stars_0148bit_leaf_topic_mi_source_decomposition_top50_vs_compound_vs_atomic.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_path}")
    return out


if __name__ == "__main__":
    run_exp982()
