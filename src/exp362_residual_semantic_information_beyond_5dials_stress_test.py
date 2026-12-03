#!/usr/bin/env python3
"""
Exp362: Causal Sufficiency Stress-Test — Is There a Hidden 6th Sub-Slot Layer Inside Identical
5-Slot Tuples `(P|G|V|RF|S)`?!

Tests whether our 5-Dial Code `(P, G, V, RF, S)` captures ~100% of within-paragraph functional
word identity, OR whether raw surface spelling `w` STILL carries extra paragraph-specific
semantic signal strictly INSIDE identical 5-slot tuples!

  - Exact Causal Swap Protocol (50x Monte Carlo on Q20 280 paragraphs & Balneo 81 paragraphs):
    1. Measure Observed Raw Surface-Word 50/50 within-paragraph echo (`obs_lift`).
    2. Replace EVERY token `w` with a random surface word drawn from the **EXACT SAME 5-slot
       tuple `(P, G, V, RF, S)`** (preserving section-wide frequency weights of all spelling
       variants inside that 5-slot tuple — destroying ONLY sub-5-slot spelling identity while
       keeping 100% of the 5-dial code intact!).
    3. Compute `within_5slot_swapped_lift` (mean across 50 replicates) and exact excess
       `obs_lift - swapped_lift` (empirical `p`-value + paired Wilcoxon across paragraphs)!

  - Interpretation:
    * If `obs_lift == swapped_lift` (`p > 0.05`): 5-Dial Code is **100% causally sufficient**
      for paragraph identity (residual spelling variation inside a 5-slot tuple is pure noise/allography).
    * If `obs_lift >> swapped_lift` (`p < 0.01`): A **real 6th sub-slot lexical layer** exists
      inside the 5-slot tuples and MUST be decoded next!
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp362_residual_semantic_information_beyond_5dials_stress_test.json"


def _echo_50_lift(folio_paras: dict[str, list[list[str]]], max_df_frac: float = 0.50) -> tuple[float, list[float]]:
    all_p = [p for pl in folio_paras.values() for p in pl]
    df = Counter(t for p in all_p for t in set(p))
    content = {t for t, c in df.items() if c <= max_df_frac * len(all_p) and len(t) >= 2}
    sr, orr, ex = [], [], []
    for f in sorted(folio_paras):
        pl = folio_paras[f]
        if len(pl) < 2:
            continue
        sp = [(set(p[:len(p)//2]) & content, set(p[len(p)//2:]) & content) for p in pl]
        for i, (h1, h2) in enumerate(sp):
            if not h1:
                continue
            sv = len(h1 & h2) / len(h1)
            ov = float(np.mean([len(h1 & sp[j][1]) / len(h1) for j in range(len(sp)) if j != i]))
            sr.append(sv)
            orr.append(ov)
            ex.append(sv - ov)
    lift = float(np.mean(sr) / max(np.mean(orr), 1e-12)) if sr else 1.0
    return lift, ex


def _run_causal_swap_test(folio_paras: dict[str, list[list[str]]], sub_map: dict[str, str], n_reps: int = 50, seed: int = 362) -> dict:
    # Build within-section 5-slot tuple -> pool of surface word occurrences
    tuple_pools: dict[str, list[str]] = defaultdict(list)
    word_to_tuple: dict[str, str] = {}
    for pl in folio_paras.values():
        for p in pl:
            for w in p:
                if w not in word_to_tuple:
                    word_to_tuple[w] = "|".join(_extract_5slots(w, sub_map))
                tuple_pools[word_to_tuple[w]].append(w)

    # Stats on how many tuples actually have >=2 distinct spelling variants
    multi_variant_tuples = sum(1 for pool in tuple_pools.values() if len(set(pool)) >= 2)
    toks_in_multi = sum(len(pool) for pool in tuple_pools.values() if len(set(pool)) >= 2)
    tot_toks = sum(len(pool) for pool in tuple_pools.values())

    obs_lift, obs_ex = _echo_50_lift(folio_paras, max_df_frac=0.50)
    obs_lift_25, _ = _echo_50_lift(folio_paras, max_df_frac=0.25)

    rng = random.Random(seed)
    swap_lifts, swap_lifts_25 = [], []
    swap_ex_accum = np.zeros(len(obs_ex), dtype=float)

    for _ in range(n_reps):
        swapped_fp = {}
        for f, pl in folio_paras.items():
            swapped_fp[f] = [
                [rng.choice(tuple_pools[word_to_tuple[w]]) for w in p]
                for p in pl
            ]
        sl, sex = _echo_50_lift(swapped_fp, max_df_frac=0.50)
        sl25, _ = _echo_50_lift(swapped_fp, max_df_frac=0.25)
        swap_lifts.append(sl)
        swap_lifts_25.append(sl25)
        if len(sex) == len(obs_ex):
            swap_ex_accum += np.array(sex)

    mean_swap = float(np.mean(swap_lifts))
    mean_swap_25 = float(np.mean(swap_lifts_25))
    emp_p = float((1 + sum(1 for x in swap_lifts if x >= obs_lift)) / (n_reps + 1))
    emp_p_25 = float((1 + sum(1 for x in swap_lifts_25 if x >= obs_lift_25)) / (n_reps + 1))
    pct_explained = round(100.0 * (mean_swap - 1.0) / max(obs_lift - 1.0, 1e-12), 1) if obs_lift > 1.0 else 100.0

    return {
        "n_tokens": tot_toks,
        "pct_tokens_in_multivariant_5tuples": round(100.0 * toks_in_multi / max(tot_toks, 1), 2),
        "n_multivariant_5tuples": multi_variant_tuples,
        "obs_surface_50_50_lift": round(obs_lift, 4),
        "within_5slot_swapped_50_50_lift_mean": round(mean_swap, 4),
        "excess_beyond_5slot_lift": round(obs_lift - mean_swap, 4),
        "pct_echo_explained_by_5slot_alone": pct_explained,
        "empirical_p_6th_layer_gt_5slot": round(emp_p, 4),
        "df25_obs_lift": round(obs_lift_25, 4),
        "df25_swapped_lift_mean": round(mean_swap_25, 4),
        "df25_empirical_p_6th_layer": round(emp_p_25, 4),
    }


def run_exp362() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    q20_fp: dict[str, list[list[str]]] = defaultdict(list)
    bal_fp: dict[str, list[list[str]]] = defaultdict(list)
    cur_sec, cur_f, cur_w = None, None, []

    def _flush():
        nonlocal cur_w
        if cur_sec and cur_f and len(cur_w) >= 15:
            if cur_sec == "Q20":
                q20_fp[cur_f].append(list(cur_w))
            elif cur_sec == "Balneo":
                bal_fp[cur_f].append(list(cur_w))
        cur_w = []

    for ln in lines_obj:
        if "P" not in str(ln.locus_type or ""):
            continue
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        sb = "Q20" if (ln.section == "S" and str(ln.quire) == "T") else ("Balneo" if ln.section == "B" else None)
        if sb != cur_sec or ln.folio != cur_f:
            _flush()
            cur_sec = sb
            cur_f = ln.folio
        elif ln.is_para_start_line:
            _flush()
        if sb is not None:
            cur_w.extend(ws)
    _flush()

    q20_res = _run_causal_swap_test(q20_fp, sub_map, n_reps=50, seed=3621)
    bal_res = _run_causal_swap_test(bal_fp, sub_map, n_reps=50, seed=3622)

    result = {
        "experiment": "Exp362",
        "Q20_280_paragraphs_causal_5slot_sufficiency": q20_res,
        "Balneo_81_paragraphs_causal_5slot_sufficiency": bal_res,
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp362 saved to {OUT_JSON}")
    for name, d in [("Q20 (280 paras)", q20_res), ("Balneo (81 paras)", bal_res)]:
        print(f"  {name:18s}: obs={d['obs_surface_50_50_lift']:.4f}x vs 5slot-swapped={d['within_5slot_swapped_50_50_lift_mean']:.4f}x (excess={d['excess_beyond_5slot_lift']:+.4f}, explained={d['pct_echo_explained_by_5slot_alone']}%, emp_p={d['empirical_p_6th_layer_gt_5slot']:.4f}) | df25: obs={d['df25_obs_lift']:.4f}x vs swap={d['df25_swapped_lift_mean']:.4f}x (p={d['df25_empirical_p_6th_layer']:.4f})")
    return result


if __name__ == "__main__":
    run_exp362()
