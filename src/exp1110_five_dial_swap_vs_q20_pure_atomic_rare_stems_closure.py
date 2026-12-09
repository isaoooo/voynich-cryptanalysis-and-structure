#!/usr/bin/env python3
"""
Exp1110: Resolving the Core Contradiction Between Exp362/363 ("No Hidden 6th Layer Beneath
5-Dial (P|G|V|RF|S)") and Exp905/926/929 ("Stars Q20 Pure Atomic Rare Stems Share 2.60x–4.59x
Across Paragraphs on the Same Leaf").

Protocol on Stars Q20 (all 23 folios, 285 paragraphs):
  Part 1: Direct 5-Dial Swap Torture Test (200 Monte Carlo replicates):
    - Compute observed within-leaf cross-paragraph Jaccard sharing ratio (SameLeaf / CrossLeaf)
      for 3 exact Exp905/926 rare stem strata:
        (a) Rare_Lev2plus (min_lev to Top-50 >= 2)
        (b) Rare_Lev3plus (min_lev to Top-50 >= 3)
        (c) Pure_Atomic_Rare (Lev>=2 & indivisible into 2 Top-100 stems)
    - Apply Exp362/363's exact within-5-dial `(P|G|V|RF|S)` random surface-word swap across
      all Q20 tokens (200 replicates, preserving Q20 frequency weights inside each 5-dial cell),
      re-strip stems, and re-measure SameLeaf/CrossLeaf sharing ratios!
    - Also run a STRICT multi-word 5-dial cell (`cell_size >= 2`) only swap test so singleton
      5-dial cells cannot artificially inflate swap survival!
  Part 2: 5-Dial Cell Anatomy of Leaf-Shared Rare Stems:
    - For every rare stem shared across >=2 distinct paragraphs on the same Q20 leaf:
      (1) How many distinct 5-dial `(P|G|V|RF|S)` cells does it span within that leaf?
          (`>=2` cells = true cross-5-dial stem inflection vs `1` cell = locked to a single 5-dial cell)
      (2) What fraction of shared rare tokens sit inside singleton 5-dial cells (`cell_size == 1`)
          vs multi-word 5-dial cells (`cell_size >= 2`)?
    - Compare with Exp362's global 50/50 paragraph echo (`all_content`) vs rare-only (`Lev>=2`, `Atomic`)
      to show mathematically WHY Exp362/363 and Exp905/926 gave opposite-looking headlines.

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
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings
from exp924_bimodal_core_top50_carrier_vs_rare_tail_slot_and_morphology_anatomy import min_lev_to_set
from exp926_rare_lev2plus_compound_decomposition_and_stars_cohesion_survival import is_2part_compound

OUT_JSON = ROOT / "results" / "exp1110_five_dial_swap_vs_q20_pure_atomic_rare_stems_closure.json"


def _jaccard_ratio(folio_paras_stems: dict[str, list[set[str]]], rng: np.random.Generator) -> dict:
    f_sets = {}
    for fol, ps in folio_paras_stems.items():
        non_empty = [s for s in ps if len(s) >= 1]
        if len(non_empty) >= 2:
            f_sets[fol] = non_empty
    fols = sorted(f_sets.keys())
    if len(fols) < 2:
        return {"n_folios": len(fols), "same": 0.0, "cross": 0.0, "ratio": 1.0}

    same_vals = []
    for fol in fols:
        sets = f_sets[fol]
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                u = len(sets[i] | sets[j])
                same_vals.append(len(sets[i] & sets[j]) / u if u else 0.0)

    # Exact all-pairs cross-folio average (deterministic, zero Monte Carlo noise!)
    cross_sum = 0.0
    cross_n = 0
    for i in range(len(fols)):
        s_i = f_sets[fols[i]]
        for j in range(i + 1, len(fols)):
            s_j = f_sets[fols[j]]
            for a in s_i:
                for b in s_j:
                    u = len(a | b)
                    cross_sum += (len(a & b) / u) if u else 0.0
                    cross_n += 1

    same_m = float(np.mean(same_vals)) if same_vals else 0.0
    cross_m = float(cross_sum / max(cross_n, 1))
    return {
        "n_folios": len(fols),
        "n_same_pairs": len(same_vals),
        "same": round(same_m, 6),
        "cross": round(cross_m, 6),
        "ratio": round(same_m / max(cross_m, 1e-9), 4),
    }


def run_exp1110() -> dict:
    print("=== Exp1110: 5-Dial (P|G|V|RF|S) Swap vs Stars Q20 Pure Atomic Rare Stem Leaf Sharing ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]

    all_ws = []
    stars_paras_words: dict[str, list[list[str]]] = defaultdict(list)
    cur_fol = None
    cur_p: list[str] = []
    for r in lines:
        if r.locus_class != "P" or not r.tokens:
            if cur_p and cur_fol:
                stars_paras_words[cur_fol].append(cur_p)
                cur_p = []
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        all_ws.extend(ws)
        if r.section == "S":
            if r.folio != cur_fol or r.is_para_start_line:
                if cur_p and cur_fol:
                    stars_paras_words[cur_fol].append(cur_p)
                cur_p = list(ws)
                cur_fol = r.folio
            else:
                cur_p.extend(ws)
        else:
            if cur_p and cur_fol:
                stars_paras_words[cur_fol].append(cur_p)
                cur_p = []
                cur_fol = None
    if cur_p and cur_fol:
        stars_paras_words[cur_fol].append(cur_p)

    n_folios = len(stars_paras_words)
    n_paras = sum(len(ps) for ps in stars_paras_words.values())
    q20_all_words = [w for ps in stars_paras_words.values() for p in ps for w in p]
    print(f"  Q20 Stars: {n_folios} folios, {n_paras} paragraphs, {len(q20_all_words)} tokens")

    # 1. Exact Exp905/926 ring stripping & rare stem classes
    r1_set, _, r3_set, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    stem_cache: dict[str, str] = {}
    def strip_core(w: str) -> str:
        if w not in stem_cache:
            _, rem, _ = strip_with_rings(w, r1_s, r3_s)
            stem_cache[w] = rem if rem else w
        return stem_cache[w]

    cores_all = [strip_core(w) for w in all_ws]
    cnt_all = Counter(cores_all)
    top50 = [s for s, _ in cnt_all.most_common(50)]
    top50_set = set(top50)
    top100_ge2 = {s for s, _ in cnt_all.most_common(100) if len(s) >= 2}

    # Compute min_lev for all Q20 stems (plus full vocab stems used in Q20)
    q20_stems = {strip_core(w) for w in q20_all_words}
    lev_map = {s: (0 if s in top50_set else min_lev_to_set(s, top50)) for s in q20_stems}

    rare_l2 = {s for s, d in lev_map.items() if d >= 2}
    rare_l3 = {s for s, d in lev_map.items() if d >= 3}
    comp100_br1 = {s for s in rare_l2 if is_2part_compound(s, top100_ge2, allow_bridge1=True)}
    pure_atomic = rare_l2 - comp100_br1

    # 2. Exact Exp362/363 5-dial tuple (P, G, V, RF, S) for every Q20 word
    dial_cache: dict[str, tuple] = {}
    def get_5dial(w: str) -> tuple:
        if w not in dial_cache:
            dial_cache[w] = _extract_5slots(w, sub_map)
        return dial_cache[w]

    q20_word_counts = Counter(q20_all_words)
    cell_to_words: dict[tuple, list[str]] = defaultdict(list)
    cell_to_probs: dict[tuple, np.ndarray] = {}
    for w, c in q20_word_counts.items():
        cell_to_words[get_5dial(w)].append(w)
    for cell, ws_list in cell_to_words.items():
        counts = np.array([q20_word_counts[w] for w in ws_list], dtype=float)
        cell_to_probs[cell] = counts / counts.sum()

    # Cell size diagnostics
    cell_sizes = {c: len(ws_list) for c, ws_list in cell_to_words.items()}
    multi_word_tokens_q20 = sum(c for w, c in q20_word_counts.items() if cell_sizes[get_5dial(w)] >= 2)
    multi_word_frac_q20 = multi_word_tokens_q20 / max(len(q20_all_words), 1)

    # Identify strictly multi-word-cell tokens for each rare stratum
    strata = {
        "Rare_Lev2plus": rare_l2,
        "Rare_Lev3plus": rare_l3,
        "Pure_Atomic_Rare": pure_atomic,
    }

    rng = np.random.default_rng(1110)

    def eval_strata_on_paras(paras_dict: dict[str, list[list[str]]], multi_cell_only: bool = False) -> dict:
        out = {}
        for name, allowed in strata.items():
            f_stems = {}
            for fol, ps in paras_dict.items():
                f_stems[fol] = [
                    {
                        strip_core(w) for w in p
                        if strip_core(w) in allowed
                        and (not multi_cell_only or cell_sizes[get_5dial(w)] >= 2)
                    }
                    for p in ps
                ]
            out[name] = _jaccard_ratio(f_stems, rng)
        return out

    obs_all = eval_strata_on_paras(stars_paras_words, multi_cell_only=False)
    obs_multi = eval_strata_on_paras(stars_paras_words, multi_cell_only=True)

    # 3. 200x Exact Within-5-Dial Random Surface-Word Swap (Exp362/363 protocol)
    n_rep = 200
    swap_ratios_all = {k: [] for k in strata}
    swap_ratios_multi = {k: [] for k in strata}
    swap_same_all = {k: [] for k in strata}
    swap_same_multi = {k: [] for k in strata}

    # Pre-flatten Q20 positions for fast vectorized sampling by 5-dial cell
    pos_cells = [get_5dial(w) for w in q20_all_words]
    cell_positions: dict[tuple, list[int]] = defaultdict(list)
    for idx, c in enumerate(pos_cells):
        cell_positions[c].append(idx)

    # Map flat index back to (fol, p_idx)
    fol_order = sorted(stars_paras_words.keys())
    para_slices = []
    cur = 0
    for fol in fol_order:
        for p in stars_paras_words[fol]:
            para_slices.append((fol, cur, cur + len(p)))
            cur += len(p)

    for rep in range(n_rep):
        swapped = list(q20_all_words)
        for cell, idxs in cell_positions.items():
            ws_list = cell_to_words[cell]
            if len(ws_list) == 1:
                continue
            drawn = rng.choice(ws_list, size=len(idxs), p=cell_to_probs[cell])
            for pos_i, nw in zip(idxs, drawn):
                swapped[pos_i] = str(nw)

        sw_paras: dict[str, list[list[str]]] = defaultdict(list)
        for fol, s_i, e_i in para_slices:
            sw_paras[fol].append(swapped[s_i:e_i])

        res_a = eval_strata_on_paras(sw_paras, multi_cell_only=False)
        res_m = eval_strata_on_paras(sw_paras, multi_cell_only=True)
        for k in strata:
            swap_ratios_all[k].append(res_a[k]["ratio"])
            swap_same_all[k].append(res_a[k]["same"])
            swap_ratios_multi[k].append(res_m[k]["ratio"])
            swap_same_multi[k].append(res_m[k]["same"])

    part1_all = {}
    part1_multi = {}
    for k in strata:
        arr_r = np.array(swap_ratios_all[k])
        obs_r = obs_all[k]["ratio"]
        p_emp = float((1 + np.sum(arr_r >= obs_r - 1e-12)) / (n_rep + 1))
        z_emp = float((obs_r - arr_r.mean()) / max(arr_r.std(), 1e-9))
        ret_pct = float((arr_r.mean() - 1.0) / max(obs_r - 1.0, 1e-9) * 100.0)
        part1_all[k] = {
            "n_rare_types_in_q20": len(strata[k]),
            "obs": obs_all[k],
            "swap_200x_ratio_mean": round(float(arr_r.mean()), 4),
            "swap_200x_ratio_std": round(float(arr_r.std()), 4),
            "swap_200x_same_mean": round(float(np.mean(swap_same_all[k])), 6),
            "excess_ratio_obs_minus_swap": round(float(obs_r - arr_r.mean()), 4),
            "excess_retention_by_5dial_pct": round(ret_pct, 2),
            "z_obs_vs_swap": round(z_emp, 2),
            "p_emp_obs_gt_swap": round(p_emp, 5),
        }

        arr_rm = np.array(swap_ratios_multi[k])
        obs_rm = obs_multi[k]["ratio"]
        p_empm = float((1 + np.sum(arr_rm >= obs_rm - 1e-12)) / (n_rep + 1))
        z_empm = float((obs_rm - arr_rm.mean()) / max(arr_rm.std(), 1e-9))
        ret_pctm = float((arr_rm.mean() - 1.0) / max(obs_rm - 1.0, 1e-9) * 100.0)
        part1_multi[k] = {
            "obs": obs_multi[k],
            "swap_200x_ratio_mean": round(float(arr_rm.mean()), 4),
            "swap_200x_ratio_std": round(float(arr_rm.std()), 4),
            "swap_200x_same_mean": round(float(np.mean(swap_same_multi[k])), 6),
            "excess_ratio_obs_minus_swap": round(float(obs_rm - arr_rm.mean()), 4),
            "excess_retention_by_5dial_pct": round(ret_pctm, 2),
            "z_obs_vs_swap": round(z_empm, 2),
            "p_emp_obs_gt_swap": round(p_empm, 5),
        }

    # 4. Part 2: 5-Dial Cell Anatomy of Every Leaf-Shared Rare Stem
    part2_anatomy = {}
    for name, allowed in strata.items():
        shared_events = []  # (folio, stem, n_paras_on_leaf, n_tokens, n_distinct_words, n_distinct_5dial_cells, n_multi_cell_toks)
        shared_stems_unique = set()
        for fol, ps in sorted(stars_paras_words.items()):
            stem_para_occ: dict[str, list[tuple[int, str, tuple]]] = defaultdict(list)
            for pi, p in enumerate(ps):
                for w in p:
                    st = strip_core(w)
                    if st in allowed:
                        stem_para_occ[st].append((pi, w, get_5dial(w)))
            for st, occs in stem_para_occ.items():
                n_p = len({o[0] for o in occs})
                if n_p >= 2:
                    shared_stems_unique.add(st)
                    ws_u = {o[1] for o in occs}
                    cells_u = {o[2] for o in occs}
                    n_mc = sum(1 for o in occs if cell_sizes[o[2]] >= 2)
                    n_sc = len(occs) - n_mc
                    shared_events.append({
                        "folio": fol,
                        "stem": st,
                        "n_paras": n_p,
                        "n_tokens": len(occs),
                        "n_distinct_surface_words": len(ws_u),
                        "n_distinct_5dial_cells": len(cells_u),
                        "n_multi_word_cell_tokens": n_mc,
                        "n_singleton_cell_tokens": n_sc,
                        "surface_words": sorted(ws_u),
                        "dial_cells": ["|".join(map(str, c)) for c in sorted(cells_u)],
                    })

        n_ev = len(shared_events)
        n_ge2_cells = sum(1 for e in shared_events if e["n_distinct_5dial_cells"] >= 2)
        n_ge2_words = sum(1 for e in shared_events if e["n_distinct_surface_words"] >= 2)
        tot_tok = sum(e["n_tokens"] for e in shared_events)
        tot_mc = sum(e["n_multi_word_cell_tokens"] for e in shared_events)
        tot_sc = sum(e["n_singleton_cell_tokens"] for e in shared_events)
        part2_anatomy[name] = {
            "n_leaf_shared_events": n_ev,
            "n_unique_shared_stems": len(shared_stems_unique),
            "events_spanning_ge2_5dial_cells": n_ge2_cells,
            "events_spanning_ge2_5dial_cells_pct": round(100.0 * n_ge2_cells / max(n_ev, 1), 2),
            "events_locked_to_1_5dial_cell": n_ev - n_ge2_cells,
            "events_with_ge2_surface_words": n_ge2_words,
            "events_with_ge2_surface_words_pct": round(100.0 * n_ge2_words / max(n_ev, 1), 2),
            "total_shared_tokens": tot_tok,
            "multi_word_cell_tokens": tot_mc,
            "multi_word_cell_tokens_pct": round(100.0 * tot_mc / max(tot_tok, 1), 2),
            "singleton_cell_tokens": tot_sc,
            "singleton_cell_tokens_pct": round(100.0 * tot_sc / max(tot_tok, 1), 2),
            "sample_events": shared_events[:12],
        }

    # 5. Part 3: Reconcile directly with Exp362's global all-word 50/50 echo
    # Compute token share of Rare_Lev2plus and Pure_Atomic_Rare inside Q20
    q20_rare_l2_toks = sum(1 for w in q20_all_words if strip_core(w) in rare_l2)
    q20_atomic_toks = sum(1 for w in q20_all_words if strip_core(w) in pure_atomic)
    q20_top50_toks = sum(1 for w in q20_all_words if strip_core(w) in top50_set)

    reconciliation = {
        "q20_total_tokens": len(q20_all_words),
        "q20_multi_word_5dial_cell_token_pct": round(100.0 * multi_word_frac_q20, 2),
        "q20_top50_token_pct": round(100.0 * q20_top50_toks / len(q20_all_words), 2),
        "q20_rare_lev2plus_token_pct": round(100.0 * q20_rare_l2_toks / len(q20_all_words), 2),
        "q20_pure_atomic_rare_token_pct": round(100.0 * q20_atomic_toks / len(q20_all_words), 2),
    }

    res = {
        "experiment": "Exp1110",
        "title": "Resolving Exp362/363 (No Hidden 6th Layer) vs Exp905/926/929 (Q20 Pure Atomic Rare Stem Leaf Sharing) via Direct 200x 5-Dial Swap & Cell Anatomy",
        "reconciliation_context": reconciliation,
        "part1a_all_tokens_5dial_swap_200x": part1_all,
        "part1b_strict_multiword_cell_only_5dial_swap_200x": part1_multi,
        "part2_leaf_shared_stem_5dial_cell_anatomy": part2_anatomy,
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n--- PART 1A (ALL TOKENS, 200x 5-DIAL SWAP) ---")
    for k, v in part1_all.items():
        print(f"  {k:18s}: obs={v['obs']['ratio']:.3f}x -> swap={v['swap_200x_ratio_mean']:.3f}x±{v['swap_200x_ratio_std']:.3f} (5dial_ret={v['excess_retention_by_5dial_pct']:.1f}%, z={v['z_obs_vs_swap']:+.2f}, p={v['p_emp_obs_gt_swap']:.5f})")
    print("\n--- PART 1B (STRICT MULTI-WORD 5-DIAL CELLS ONLY, cell_size>=2) ---")
    for k, v in part1_multi.items():
        print(f"  {k:18s}: obs={v['obs']['ratio']:.3f}x -> swap={v['swap_200x_ratio_mean']:.3f}x±{v['swap_200x_ratio_std']:.3f} (5dial_ret={v['excess_retention_by_5dial_pct']:.1f}%, z={v['z_obs_vs_swap']:+.2f}, p={v['p_emp_obs_gt_swap']:.5f})")
    print("\n--- PART 2 (5-DIAL CELL ANATOMY OF LEAF-SHARED RARE STEMS) ---")
    for k, v in part2_anatomy.items():
        print(f"  {k:18s}: events={v['n_leaf_shared_events']} (unique={v['n_unique_shared_stems']}) | >=2 5-dial cells: {v['events_spanning_ge2_5dial_cells']}/{v['n_leaf_shared_events']} ({v['events_spanning_ge2_5dial_cells_pct']:.1f}%) | multi-word cell toks: {v['multi_word_cell_tokens']}/{v['total_shared_tokens']} ({v['multi_word_cell_tokens_pct']:.1f}%)")
    print(f"Saved -> {OUT_JSON.relative_to(ROOT)}")
    return res


if __name__ == "__main__":
    run_exp1110()
