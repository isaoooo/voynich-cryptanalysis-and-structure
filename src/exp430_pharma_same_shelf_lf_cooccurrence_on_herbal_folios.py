#!/usr/bin/env python3
"""
Exp430: Pharma Same-Folio & Same-Shelf Lf Co-Occurrence Network vs. Herbal Folios & Q20 Recipes.

Tests whether Pharma plant-part labels (Lf) that appear together on the SAME Pharma folio
(or SAME Pharma shelf row) on f88r-f102v co-occur significantly more often on:
  1. The SAME Scribe-1 Currier-A Herbal folios (n=87, controlling scribe & dialect), AND
  2. The SAME Quire-20 recipe paragraphs (f103r-f116r)
compared to 1,000x Pharma-folio label-assignment permutations (preserving exact folio sizes
and exact word frequencies)!
"""
import json
import random
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff

OUT_JSON = ROOT / "results" / "exp430_pharma_same_shelf_lf_cooccurrence_on_herbal_folios.json"


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _mean_pair_jaccard(pair_list: list[tuple[str, str]], doc_sets: dict[str, set[str]]) -> float:
    vals = []
    for a, b in pair_list:
        sa, sb = doc_sets.get(a, set()), doc_sets.get(b, set())
        u = len(sa | sb)
        if u > 0:
            vals.append(len(sa & sb) / u)
    return float(np.mean(vals)) if vals else 0.0


def run_exp430() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    pharma_folio_lf = defaultdict(set)
    pharma_shelf_lf = []
    herbal_s1_docs = defaultdict(set)
    q20_para_docs = defaultdict(set)
    cur_p_idx = -1

    for ln in lines_obj:
        fn = _fnum(ln.folio)
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        if 88 <= fn <= 102 and "Lf" in lt:
            pharma_folio_lf[ln.folio].update(ws)
            if len(set(ws)) >= 2:
                pharma_shelf_lf.append(sorted(set(ws)))
        elif ln.section == "H" and "P" in lt and str(ln.language) == "A" and str(ln.hand) == "1":
            for w in set(ws):
                herbal_s1_docs[w].add(ln.folio)
        elif 103 <= fn <= 116 and "P" in lt:
            if ln.is_para_start_line or cur_p_idx < 0:
                cur_p_idx += 1
            pid = f"p{cur_p_idx}"
            for w in set(ws):
                q20_para_docs[w].add(pid)

    # Filter to Lf words that appear at least once in Herbal S1-A (for Test 1) or Q20 (for Test 2)
    all_lf = sorted(set().union(*pharma_folio_lf.values()))
    lf_herbal = [w for w in all_lf if len(herbal_s1_docs[w]) >= 1]
    lf_q20 = [w for w in all_lf if len(q20_para_docs[w]) >= 1]

    def _run_group_test(groups: list[list[str]], eligible: set[str], doc_sets: dict[str, set[str]], seed: int) -> dict:
        filt_groups = [sorted(w for w in g if w in eligible) for g in groups]
        filt_groups = [g for g in filt_groups if len(g) >= 2]
        same_pairs = set()
        for g in filt_groups:
            for a, b in combinations(g, 2):
                same_pairs.add((a, b))
        elig_list = sorted(eligible)
        diff_pairs = [(a, b) for a, b in combinations(elig_list, 2) if (a, b) not in same_pairs]
        same_list = sorted(same_pairs)

        obs_same = _mean_pair_jaccard(same_list, doc_sets)
        obs_diff = _mean_pair_jaccard(diff_pairs, doc_sets)

        # 1,000x permutation: reassign the eligible word pool randomly across group slots (preserving exact group sizes!)
        rng = random.Random(seed)
        sizes = [len(g) for g in filt_groups]
        pool = [w for g in filt_groups for w in g]
        null_same = []
        for _ in range(1000):
            p_shuf = list(pool)
            rng.shuffle(p_shuf)
            sp = set()
            idx = 0
            for sz in sizes:
                g2 = sorted(set(p_shuf[idx:idx + sz]))
                idx += sz
                for a, b in combinations(g2, 2):
                    sp.add((a, b))
            null_same.append(_mean_pair_jaccard(list(sp), doc_sets))

        perm_p = (1 + sum(x >= obs_same - 1e-12 for x in null_same)) / 1001.0
        return {
            "n_groups": len(filt_groups),
            "n_same_pairs": len(same_list),
            "n_diff_pairs": len(diff_pairs),
            "obs_same_jaccard": round(obs_same, 5),
            "obs_diff_jaccard": round(obs_diff, 5),
            "null_same_jaccard": round(float(np.mean(null_same)), 5),
            "ratio_same_over_diff": round(obs_same / max(obs_diff, 1e-9), 3),
            "perm_p_gt": round(float(perm_p), 4),
        }

    folio_groups = [sorted(s) for s in pharma_folio_lf.values()]
    res_folio_herbal = _run_group_test(folio_groups, set(lf_herbal), herbal_s1_docs, seed=4301)
    res_shelf_herbal = _run_group_test(pharma_shelf_lf, set(lf_herbal), herbal_s1_docs, seed=4302)
    res_folio_q20 = _run_group_test(folio_groups, set(lf_q20), q20_para_docs, seed=4303)
    res_shelf_q20 = _run_group_test(pharma_shelf_lf, set(lf_q20), q20_para_docs, seed=4304)

    result = {
        "experiment": "Exp430",
        "n_pharma_Lf_unique": len(all_lf),
        "n_Lf_in_herbal_s1A": len(lf_herbal),
        "n_Lf_in_q20": len(lf_q20),
        "same_pharma_folio_on_herbal_s1A": res_folio_herbal,
        "same_pharma_shelf_on_herbal_s1A": res_shelf_herbal,
        "same_pharma_folio_on_q20_paras": res_folio_q20,
        "same_pharma_shelf_on_q20_paras": res_shelf_q20,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp430 (Pharma Same-Folio/Shelf Lf Co-Occurrence on Herbal & Q20) saved to {OUT_JSON}")
    print(f"  Same-Pharma-Folio -> Herbal S1-A: Jaccard={res_folio_herbal['obs_same_jaccard']:.4f} vs diff {res_folio_herbal['obs_diff_jaccard']:.4f} ({res_folio_herbal['ratio_same_over_diff']}x, perm p={res_folio_herbal['perm_p_gt']:.4f})")
    print(f"  Same-Pharma-Shelf -> Herbal S1-A: Jaccard={res_shelf_herbal['obs_same_jaccard']:.4f} vs diff {res_shelf_herbal['obs_diff_jaccard']:.4f} ({res_shelf_herbal['ratio_same_over_diff']}x, perm p={res_shelf_herbal['perm_p_gt']:.4f})")
    print(f"  Same-Pharma-Folio -> Q20 Paras  : Jaccard={res_folio_q20['obs_same_jaccard']:.4f} vs diff {res_folio_q20['obs_diff_jaccard']:.4f} ({res_folio_q20['ratio_same_over_diff']}x, perm p={res_folio_q20['perm_p_gt']:.4f})")
    print(f"  Same-Pharma-Shelf -> Q20 Paras  : Jaccard={res_shelf_q20['obs_same_jaccard']:.4f} vs diff {res_shelf_q20['obs_diff_jaccard']:.4f} ({res_shelf_q20['ratio_same_over_diff']}x, perm p={res_shelf_q20['perm_p_gt']:.4f})")
    return result


if __name__ == "__main__":
    run_exp430()
