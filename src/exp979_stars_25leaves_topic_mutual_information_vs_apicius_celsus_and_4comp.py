#!/usr/bin/env python3
"""
Exp979 ([Hole L4-1]): Leaf-Level Topic Mutual Information I(Stem ; Leaf)
Across 25 Equal Leaves (MS 408 Stars / Herbal-A / Balneo vs Apicius /
Celsus / Macer / Old Italian)
========================================================================
Exp902 & Exp967 proved that MS 408 Stars folios act as leaf-locked topic
units. Here we measure the exact shuffle-corrected Excess Topic Mutual
Information `I_excess(Stem ; Leaf)` (bits per token) across 25 matched
leaves (~350 tokens/leaf) for BOTH:
  - All Stems (whole-stream topic information)
  - Rare Stems Only (excluding each corpus's Top-50 frequent stems)

This directly measures whether an MS 408 Stars leaf carries genuine
topic-carrying information comparable to authentic Latin recipes/herbals
(Apicius, Macer, Celsus), or far less. Zero historical plaintext words claimed.
"""
import json
import math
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


def compute_mi_leaf(docs: list[list[str]], n_shuf: int = 40, seed: int = 979) -> dict:
    # Flatten into (stem_id, doc_id) arrays
    all_w = [w for d in docs for w in d]
    n = len(all_w)
    if n < 50:
        return {"n_tokens": n, "obs_mi": 0.0, "null_mi": 0.0, "excess_mi": 0.0, "z_score": 0.0}
    vocab = {w: i for i, w in enumerate(set(all_w))}
    w_arr = np.array([vocab[w] for w in all_w], dtype=np.int32)
    d_arr = np.array([di for di, d in enumerate(docs) for _ in d], dtype=np.int32)
    n_docs = len(docs)
    n_v = len(vocab)

    def mi_fast(wa: np.ndarray, da: np.ndarray) -> float:
        # H(W) + H(D) - H(W, D)
        cw = np.bincount(wa, minlength=n_v)
        cd = np.bincount(da, minlength=n_docs)
        joint = wa * n_docs + da
        cj = np.bincount(joint)
        pw = cw[cw > 0] / n
        pd = cd[cd > 0] / n
        pj = cj[cj > 0] / n
        hw = -float(np.sum(pw * np.log2(pw)))
        hd = -float(np.sum(pd * np.log2(pd)))
        hj = -float(np.sum(pj * np.log2(pj)))
        return hw + hd - hj

    obs = mi_fast(w_arr, d_arr)
    rng = np.random.default_rng(seed)
    nulls = []
    for _ in range(n_shuf):
        nulls.append(mi_fast(w_arr, rng.permutation(d_arr)))
    nm = float(np.mean(nulls))
    ns = float(np.std(nulls))
    return {
        "n_tokens": n,
        "n_leaves": n_docs,
        "obs_mi_bits": round(obs, 4),
        "null_mi_bits": round(nm, 4),
        "excess_mi_bits": round(obs - nm, 4),
        "z_score": round((obs - nm) / max(ns, 1e-6), 2),
    }


def eval_corpus_leaves(name: str, docs: list[list[str]], seed: int) -> dict:
    all_res = compute_mi_leaf(docs, n_shuf=40, seed=seed)
    cnt = Counter(w for d in docs for w in d)
    top50 = {w for w, _ in cnt.most_common(50)}
    rare_docs = [[w for w in d if w not in top50] for d in docs]
    rare_res = compute_mi_leaf(rare_docs, n_shuf=40, seed=seed + 100)
    print(
        f"  {name:24s} ({len(docs):2d} leaves, N={all_res['n_tokens']:5d}): "
        f"All ExcessMI={all_res['excess_mi_bits']:.4f}b (z={all_res['z_score']:+6.1f}) | "
        f"Rare(DropTop50) ExcessMI={rare_res['excess_mi_bits']:.4f}b (z={rare_res['z_score']:+6.1f}, N={rare_res['n_tokens']})"
    )
    return {"corpus": name, "all_stems": all_res, "rare_drop_top50": rare_res}


def run_exp979() -> dict:
    print("=== Exp979 ([Hole L4-1]): 25-Leaf Topic Mutual Information I_excess(Stem ; Leaf) ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def strip_core(w: str) -> str:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        return rem if rem else w

    by_sec_fol = defaultdict(lambda: defaultdict(list))
    for r in lines:
        if r.locus_class != "P":
            continue
        sec = "H_A" if (r.section == "H" and r.language == "A") else r.section
        for t in r.tokens:
            if re.match(r"^[a-z]+$", t.word):
                by_sec_fol[sec][r.folio].append(strip_core(t.word))

    # Stars: 25 folios; match external corpora to 25 chunks of ~350 tokens (exact Stars mean!)
    stars_docs = [by_sec_fol["S"][f] for f in sorted(by_sec_fol["S"]) if len(by_sec_fol["S"][f]) >= 100][:25]
    balneo_docs = [by_sec_fol["B"][f] for f in sorted(by_sec_fol["B"]) if len(by_sec_fol["B"][f]) >= 100]
    ha_sorted = sorted(by_sec_fol["H_A"].items(), key=lambda kv: -len(kv[1]))[:25]
    ha_docs = [ws for _, ws in ha_sorted]

    leaf_len = int(np.mean([len(d) for d in stars_docs]))

    def chunk_external(ws: list[str], n_leaves: int = 25, L: int = leaf_len) -> list[list[str]]:
        st = [strip_latin_light(w) for w in ws]
        # Spread 25 equal chunks across full text
        step = max(L, (len(st) - L) // max(1, n_leaves - 1))
        docs = [st[i * step : i * step + L] for i in range(n_leaves) if i * step + L <= len(st)]
        return docs[:n_leaves]

    celsus = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").lower())
    italian = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8").lower())
    med = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    macer = [w.lower() for w in med["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if re.match(r"^[a-zA-Z]+$", w)]
    apicius = [w.lower() for w in med["Apicius_DeReCoquinaria_LibriI_III"]["words"] if re.match(r"^[a-zA-Z]+$", w)]

    rows = [
        eval_corpus_leaves("MS408_Stars_25fols", stars_docs, 9790),
        eval_corpus_leaves("MS408_Balneo_19fols", balneo_docs, 9791),
        eval_corpus_leaves("MS408_HerbalA_Top25", ha_docs, 9792),
        eval_corpus_leaves("Apicius_Recipes_25ch", chunk_external(apicius), 9793),
        eval_corpus_leaves("Celsus_Medical_25ch", chunk_external(celsus), 9794),
        eval_corpus_leaves("Macer_Herbal_25ch", chunk_external(macer), 9795),
        eval_corpus_leaves("Old_Italian_25ch", chunk_external(italian), 9796),
    ]

    by_c = {r["corpus"]: r for r in rows}
    stars_all = by_c["MS408_Stars_25fols"]["all_stems"]["excess_mi_bits"]
    stars_rare = by_c["MS408_Stars_25fols"]["rare_drop_top50"]["excess_mi_bits"]
    ap_all = by_c["Apicius_Recipes_25ch"]["all_stems"]["excess_mi_bits"]
    ap_rare = by_c["Apicius_Recipes_25ch"]["rare_drop_top50"]["excess_mi_bits"]
    ce_all = by_c["Celsus_Medical_25ch"]["all_stems"]["excess_mi_bits"]
    ce_rare = by_c["Celsus_Medical_25ch"]["rare_drop_top50"]["excess_mi_bits"]

    print(
        f"  Topic Capacity Ratio (MS408 Stars vs Latin): "
        f"All Stems = {stars_all/ap_all*100:.1f}% of Apicius / {stars_all/ce_all*100:.1f}% of Celsus | "
        f"Rare Stems = {stars_rare/ap_rare*100:.1f}% of Apicius / {stars_rare/ce_rare*100:.1f}% of Celsus"
    )

    out = {
        "experiment": "Exp979_Stars_25Leaves_Topic_Mutual_Information_vs_Apicius_Celsus_Macer",
        "matched_leaf_len_tokens": leaf_len,
        "corpora": rows,
        "stars_vs_latin_ratios_pct": {
            "all_vs_apicius_pct": round(stars_all / max(ap_all, 1e-9) * 100.0, 1),
            "all_vs_celsus_pct": round(stars_all / max(ce_all, 1e-9) * 100.0, 1),
            "rare_vs_apicius_pct": round(stars_rare / max(ap_rare, 1e-9) * 100.0, 1),
            "rare_vs_celsus_pct": round(stars_rare / max(ce_rare, 1e-9) * 100.0, 1),
        },
        "plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp979_stars_25leaves_topic_mutual_information_vs_apicius_celsus_and_4comp.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_path}")
    return out


if __name__ == "__main__":
    run_exp979()
