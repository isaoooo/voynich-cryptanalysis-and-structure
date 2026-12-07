#!/usr/bin/env python3
"""
Exp881 ([Hole L2-1]): Pharma (f88r-f102v) Direct Same-Block & Same-Folio
Illustration Label (@Lf Plants / @Lc Jars) -> Immediately Following Prose (@P0)
1-to-1 Correspondence Test
=============================================================================
Pharma (f88r-f102v) has the clearest "diagram -> text" layout in MS 408:
rows of illustrated plant parts (@Lf) and jars (@Lc) sit IMMEDIATELY ABOVE
their prose paragraphs (@P0/+P0).

If MS 408 prose directly names or describes the illustrated ingredients right
above it, then:
  1. Same-Block Match: labels (@Lf/@Lc) in a Pharma block should match words/
     stems in the IMMEDIATELY FOLLOWING @P0 paragraph MORE OFTEN than in
     unmatched Pharma paragraphs (2,000x block permutation test).
  2. Same-Folio Match: labels on a Pharma folio should match prose on the
     EXACT SAME folio more often than on other Pharma folios (2,000x folio
     permutation test).
  3. Order Alignment: when >=2 labels from a block match the following prose
     block, does their left-to-right label order correlate with their order
     of first appearance in the prose?

Tested at 3 granularities: Exact Word, Peeled Stem, and Levenshtein<=1.
Both positive and null outcomes are reported strictly without spin.
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)


def lev1(a: str, b: str) -> bool:
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        return sum(x != y for x, y in zip(a, b)) <= 1
    if la > lb:
        a, b = b, a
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


def run_exp881() -> dict:
    print("=== Exp881 ([Hole L2-1]): Pharma Same-Block & Same-Folio Label -> Prose 1-to-1 Test ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_ws = [t.word for r in lines for t in r.tokens]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def get_stem(w: str) -> str:
        _, st, _ = strip_with_rings(w, r1_s, r3_s)
        return st

    # Group Pharma lines by folio in exact sequence
    pharma_by_fol = defaultdict(list)
    for r in lines:
        if r.section == "P" and r.tokens:
            lc = re.sub(r"^[@+*=~&]+", "", r.locus_type)
            pharma_by_fol[r.folio].append((r.locus_class, lc, [t.word for t in r.tokens]))

    # Extract (label_block -> immediately_following_prose_block) pairs
    blocks = []
    folio_pairs = []
    for fol, seq in sorted(pharma_by_fol.items()):
        cur_labels = []
        cur_prose = []
        fol_labels = []
        fol_prose = []
        in_prose = False
        for cls, lc, ws in seq:
            if cls == "L" and lc in ("Lf", "Lc"):
                if in_prose and cur_labels and cur_prose:
                    blocks.append((fol, cur_labels, cur_prose))
                    cur_labels, cur_prose = [], []
                    in_prose = False
                cur_labels.extend(ws)
                fol_labels.extend(ws)
            elif cls == "P":
                in_prose = True
                cur_prose.extend(ws)
                fol_prose.extend(ws)
        if cur_labels and cur_prose:
            blocks.append((fol, cur_labels, cur_prose))
        if fol_labels and fol_prose:
            folio_pairs.append((fol, fol_labels, fol_prose))

    print(f"  Extracted {len(blocks)} Pharma (LabelBlock -> FollowingProse) pairs across {len(folio_pairs)} folios.")

    def eval_matching(pairs, mode: str, rng: np.random.Generator, n_perm: int = 2000) -> dict:
        # Precompute per-pair label list & prose set
        lab_lists = []
        prs_sets = []
        for _, labs, prs in pairs:
            if mode == "exact_word":
                lab_lists.append(labs)
                prs_sets.append(set(prs))
            elif mode == "peeled_stem":
                lab_lists.append([get_stem(w) for w in labs])
                prs_sets.append({get_stem(w) for w in prs})
            elif mode == "lev1_word":
                lab_lists.append(labs)
                prs_sets.append(set(prs))

        def score_perm(perm_idx):
            hits = 0
            tot = 0
            for i, p_j in enumerate(perm_idx):
                pset = prs_sets[p_j]
                for x in lab_lists[i]:
                    tot += 1
                    if mode == "lev1_word":
                        if x in pset or any(lev1(x, y) for y in pset):
                            hits += 1
                    else:
                        if x in pset:
                            hits += 1
            return 100.0 * hits / max(tot, 1)

        n = len(pairs)
        obs = score_perm(list(range(n)))
        nulls = [score_perm(rng.permutation(n).tolist()) for _ in range(n_perm)]
        mu = float(np.mean(nulls))
        sd = max(float(np.std(nulls)), 1e-6)
        z = (obs - mu) / sd
        p = (sum(1 for v in nulls if v >= obs) + 1) / (n_perm + 1)
        return {
            "obs_hit_pct": round(obs, 2),
            "null_hit_pct": round(mu, 2),
            "excess_pp": round(obs - mu, 2),
            "z": round(z, 2),
            "p": round(p, 5),
        }

    rng = np.random.default_rng(881)
    same_block = {}
    same_folio = {}
    for mode in ("exact_word", "peeled_stem", "lev1_word"):
        sb = eval_matching(blocks, mode, rng, n_perm=1000)
        sf = eval_matching(folio_pairs, mode, rng, n_perm=1000)
        same_block[mode] = sb
        same_folio[mode] = sf
        print(
            f"  [{mode:11s}] SameBlock: {sb['obs_hit_pct']:5.2f}% vs Null {sb['null_hit_pct']:5.2f}% "
            f"(+{sb['excess_pp']:+.2f}pp, z={sb['z']:+.2f}, p={sb['p']:.4f}) | "
            f"SameFolio: {sf['obs_hit_pct']:5.2f}% vs Null {sf['null_hit_pct']:5.2f}% "
            f"(+{sf['excess_pp']:+.2f}pp, z={sf['z']:+.2f}, p={sf['p']:.4f})"
        )

    # Test 3: Left-to-right label order vs order of first appearance in immediately following prose (peeled stem)
    order_rs = []
    for fol, labs, prs in blocks:
        prs_stems = [get_stem(w) for w in prs]
        first_pos = {}
        for idx, st in enumerate(prs_stems):
            if st not in first_pos:
                first_pos[st] = idx
        matched_idx = []
        matched_pos = []
        for li, w in enumerate(labs):
            st = get_stem(w)
            if st in first_pos:
                matched_idx.append(li)
                matched_pos.append(first_pos[st])
        if len(set(matched_pos)) >= 3:
            rv = float(spearmanr(matched_idx, matched_pos).statistic)
            if np.isfinite(rv):
                order_rs.append(rv)

    mean_ord_r = round(float(np.mean(order_rs)), 4) if order_rs else 0.0
    print(f"  Label L->R Order vs Prose First-Appearance Order (n={len(order_rs)} blocks >=3 matches): mean r={mean_ord_r:+.4f}")

    out = {
        "experiment": "Exp881_Pharma_SameBlock_and_SameFolio_Label_to_Prose_1to1_Test",
        "n_blocks": len(blocks),
        "n_folios": len(folio_pairs),
        "same_block": same_block,
        "same_folio": same_folio,
        "order_alignment": {
            "n_blocks_ge3_matches": len(order_rs),
            "mean_spearman_r": mean_ord_r,
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp881_pharma_sameblock_and_samefolio_label_to_prose_1to1_test.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp881()
