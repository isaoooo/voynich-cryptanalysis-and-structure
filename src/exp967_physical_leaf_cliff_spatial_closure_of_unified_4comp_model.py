#!/usr/bin/env python3
"""
Exp967 ([Hole L3-1 / L4-1]): Physical Leaf-Cliff Spatial Closure Test of the
Unified 4-Component Model on Stars (Same-Page d1/d3+, Same-Leaf R/V, Facing
Spread Cliff)
=============================================================================
Exp902 discovered that rare-stem sharing in Stars (f103r-f116r) does NOT
decay within a page (d>=3 = 1.47x), continues across the Recto/Verso flip of
the same physical leaf (R/V = 1.29x), and drops off a cliff across facing
spreads (0.95x).

Here we test whether modifying Exp953's Unified 4-Component Model by assigning
Layer-3 topic stems per PHYSICAL LEAF (`leaf = folio[:-1]`) instead of per
folio side reproduces all 4 spatial zones simultaneously against Real MS 408
Stars (`ZL3b-n.txt`), closing the spatial + horizontal + vertical architecture.

Zero historical plaintext words are claimed.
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
from exp939_slot_conditioned_pure_local_order_vs_1d_marginal_slot_null import (
    slot_bin,
)


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def eval_leaf_cliff(stars_paras: dict[str, list[set[str]]], fol_order: list[str]) -> dict:
    # Baseline: all cross-folio pairs from different leaves
    diff_leaf_vals = []
    same_d1 = []
    same_d3p = []
    same_rv = []
    facing = []

    leaf_of = {f: f[:-1] for f in fol_order}
    for f in fol_order:
        ps = stars_paras[f]
        for i in range(len(ps)):
            for j in range(i + 1, len(ps)):
                v = jaccard(ps[i], ps[j])
                if j - i == 1:
                    same_d1.append(v)
                elif j - i >= 3:
                    same_d3p.append(v)

    for idx_a in range(len(fol_order)):
        fa = fol_order[idx_a]
        for idx_b in range(idx_a + 1, len(fol_order)):
            fb = fol_order[idx_b]
            vals = [jaccard(pa, pb) for pa in stars_paras[fa] for pb in stars_paras[fb]]
            if not vals:
                continue
            if leaf_of[fa] == leaf_of[fb]:
                same_rv.extend(vals)
            else:
                diff_leaf_vals.extend(vals)
                if idx_b == idx_a + 1 and fa.endswith("v") and fb.endswith("r"):
                    facing.extend(vals)

    base = float(np.mean(diff_leaf_vals)) if diff_leaf_vals else 1e-9
    return {
        "baseline_diff_leaf_jaccard": round(base, 5),
        "same_page_d1_ratio": round(float(np.mean(same_d1)) / base, 3),
        "same_page_d3plus_ratio": round(float(np.mean(same_d3p)) / base, 3),
        "same_leaf_rv_ratio": round(float(np.mean(same_rv)) / base, 3),
        "facing_spread_ratio": round(float(np.mean(facing)) / base, 3),
    }


def run_exp967() -> dict:
    print("=== Exp967 ([Hole L3-1/L4-1]): Physical Leaf-Cliff Spatial Closure of Unified 4-Comp Model ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def strip_core(w: str) -> str:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        return rem if rem else w

    stars_cnt = Counter()
    real_stars_raw = defaultdict(list)
    stars_meta = []
    fol_order = []
    cur_f = None
    cur_p_stems = []
    cur_p_ll = []

    for r in lines:
        if r.section != "S" or r.locus_class != "P" or not r.tokens:
            if cur_p_stems:
                real_stars_raw[cur_f].append(cur_p_stems)
                stars_meta.append((cur_f, cur_p_ll))
                cur_p_stems = []
                cur_p_ll = []
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        stems = [strip_core(w) for w in ws]
        for s in stems:
            stars_cnt[s] += 1
        if r.folio not in fol_order:
            fol_order.append(r.folio)
        if cur_f is None or r.folio != cur_f or r.is_para_start_line:
            if cur_p_stems:
                real_stars_raw[cur_f].append(cur_p_stems)
                stars_meta.append((cur_f, cur_p_ll))
            cur_f = r.folio
            cur_p_stems = list(stems)
            cur_p_ll = [len(ws)]
        else:
            cur_p_stems.extend(stems)
            cur_p_ll.append(len(ws))
    if cur_p_stems:
        real_stars_raw[cur_f].append(cur_p_stems)
        stars_meta.append((cur_f, cur_p_ll))

    top50_real = {s for s, _ in stars_cnt.most_common(50)}
    real_sets = {f: [set(s for s in p if s not in top50_real) for p in ps] for f, ps in real_stars_raw.items()}
    res_real = eval_leaf_cliff(real_sets, fol_order)

    # Simulate Leaf-Locked Unified 4-Component Model on exact Stars layout
    rng = np.random.default_rng(967)
    carriers = [f"k{a}{b}" for a in "aeo" for b in "lrcdtnkshpfmvyqwxz"][:50]
    ranks = np.arange(1, 51, dtype=float)
    base_p = 1.0 / (ranks ** 1.42)
    base_p /= base_p.sum()
    slot_centers = np.linspace(0.2, 3.8, 50)
    rng.shuffle(slot_centers)
    slot_probs = {sb: (base_p * np.exp(-0.20 * ((slot_centers - sb) ** 2))) for sb in range(5)}
    for sb in slot_probs:
        slot_probs[sb] /= slot_probs[sb].sum()
    succ_map = {carriers[i]: carriers[(i + 1) % 50] for i in range(50)}
    rare_pool = [f"r{i:04d}" for i in range(3600)]
    rr = np.arange(1, 3601, dtype=float)
    rare_p = 1.0 / (rr ** 1.05)
    rare_p /= rare_p.sum()
    header_pool = [f"h{i:04d}" for i in range(800)]

    # Leaf-level topic bank (shared across Recto & Verso of the same physical leaf) + side-specific sub-topic
    leaves = sorted({f[:-1] for f in fol_order})
    leaf_topics = {lf: [rare_pool[int(idx)] for idx in rng.choice(3600, size=7, replace=False, p=rare_p)] for lf in leaves}
    side_topics = {f: [rare_pool[int(idx)] for idx in rng.choice(3600, size=4, replace=False, p=rare_p)] for f in fol_order}

    gen_stars_raw = defaultdict(list)
    gen_cnt = Counter()
    for fol, ll_list in stars_meta:
        ltop = leaf_topics[fol[:-1]]
        stop = side_topics[fol]
        p_stems = []
        prev_body = []
        for li, nw in enumerate(ll_list):
            ls = []
            prev_car = None
            for wi in range(nw):
                sb = slot_bin(wi, nw)
                if li == 0 and rng.random() < 0.16:
                    st = header_pool[int(rng.integers(0, len(header_pool)))]
                    prev_car = None
                elif li >= 2 and prev_body and rng.random() < 0.055:
                    st = prev_body[int(rng.integers(0, len(prev_body)))]
                    prev_car = st if st in succ_map else None
                else:
                    rare_prob = 0.38 if (li == 0 or wi == 0 or wi == nw - 1) else 0.26
                    if rng.random() < rare_prob:
                        u = rng.random()
                        if u < 0.055:
                            st = ltop[int(rng.integers(0, len(ltop)))]
                        elif u < 0.105:
                            st = stop[int(rng.integers(0, len(stop)))]
                        else:
                            st = rare_pool[int(rng.choice(3600, p=rare_p))]
                        prev_car = None
                    else:
                        if prev_car is not None and rng.random() < 0.13:
                            st = succ_map[prev_car]
                        else:
                            st = carriers[int(rng.choice(50, p=slot_probs[sb]))]
                        prev_car = st
                ls.append(st)
                p_stems.append(st)
                gen_cnt[st] += 1
            if li >= 1:
                prev_body = ls
        gen_stars_raw[fol].append(p_stems)

    top50_gen = {s for s, _ in gen_cnt.most_common(50)}
    gen_sets = {f: [set(s for s in p if s not in top50_gen) for p in ps] for f, ps in gen_stars_raw.items()}
    res_gen = eval_leaf_cliff(gen_sets, fol_order)

    print(
        f"  [Real MS 408 Stars] d1={res_real['same_page_d1_ratio']:.3f}x | d>=3={res_real['same_page_d3plus_ratio']:.3f}x | "
        f"SameLeaf R/V={res_real['same_leaf_rv_ratio']:.3f}x | FacingSpread={res_real['facing_spread_ratio']:.3f}x"
    )
    print(
        f"  [Leaf-Locked 4Comp] d1={res_gen['same_page_d1_ratio']:.3f}x | d>=3={res_gen['same_page_d3plus_ratio']:.3f}x | "
        f"SameLeaf R/V={res_gen['same_leaf_rv_ratio']:.3f}x | FacingSpread={res_gen['facing_spread_ratio']:.3f}x"
    )

    out = {
        "experiment": "Exp967_Physical_Leaf_Cliff_Spatial_Closure_of_Unified_4Comp_Model",
        "real_ms408_stars": res_real,
        "leaf_locked_4comp_model": res_gen,
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp967_physical_leaf_cliff_spatial_closure_of_unified_4comp_model.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp967()
