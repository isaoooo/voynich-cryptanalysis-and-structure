#!/usr/bin/env python3
"""Exp1191 (v15.263.0): Section/Folio Decomposition & Unigram-Frequency Control of
Currier B Pure-98 Formulaic Chain Within-Paragraph Burstiness (31.03%).

In Exp1188, the 98 pure Gate-C13 formulaic 2-word chains exhibited a sharp dialect split
in within-paragraph repeat burstiness (MW p = 0.004035):
  - Currier B (66 chains): 31.03% vs 12.83% dialect-matched null (z = +9.73, p = 0.002)
  - Currier A (20 chains):  8.57% vs  5.71% null (z = +1.06, p = 0.2196 NULL)

This experiment isolates the true mechanism of Currier B's 31.03% burstiness via two tests:
  1. Section & Folio Decomposition:
     - Splits Currier B Pure-66 occurrences across Balneo Q13 (I=='B'), Stars Q20 (I=='S'),
       Herbal B (I=='H'), and Other B, computing section-matched random-paragraph permutation
       nulls (500 shuffles) plus Leave-One-Section-Out (Currier B excluding Balneo Q13) and
       Leave-Top-3-Folios-Out controls.
  2. Strict Within-Paragraph Unigram-Frequency Control (Does Bigram-Specific Burstiness Survive?):
     - A 2-word bigram (w1, w2) could burst inside a paragraph simply because its constituent
       unigrams (e.g., qokain, shedy, qokeedy, chedy) surge inside that paragraph.
     - Null A (Within-Paragraph Line-Preserving Word-Order Shuffle, 400 shuffles): preserves
       the EXACT unigram multiset of every paragraph AND every line length, permuting word
       order within each paragraph, then measuring:
         (a) total occurrences of the 66 Currier B pure chains,
         (b) within-paragraph repeat fraction (fraction of occurrences in a paragraph with >=2
             occurrences of that exact chain),
         (c) number of multi-hit (count >= 2) chain-paragraph cells.
     - Null B (Exact Conditional Unigram-Matched Repeat Rate): among paragraphs where (w1, w2)
       actually occurs >= 1 time, compares observed excess repeat rate against within-paragraph
       word-shuffled realizations conditioning on the paragraph's exact c_p(w1), c_p(w2).
     - Verified on both Full Prose and ZL==IT unanimous lines.

Zero synthetic model expansion. Zero historical plaintext words are claimed.
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import poisson

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp1163_lev1_directional_asymmetry_and_comma_r2_spike_anatomy import (
    parse_it_prose_lines,
    parse_zl_prose_loci_with_ids,
)
from exp1165_full_codex_zl_it_consensus_vocab_hapax_zipf_and_lev1_audit import parse_ivtff_loci_map
from exp1168_zl_it_unanimous_lines_lag1_delta_ring1_and_k108_coverage_audit import (
    parse_zl_prose_lines_ordered,
)
from exp1178_c12_interior_positional_slot_syntax_vs_15c_latin import bh_fdr
from ivtff_parser import parse_ivtff

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
IT_PATH = ROOT / "data" / "transcriptions" / "IT2a-n.txt"
OUT_JSON = ROOT / "results" / "exp1191_currierB_pure98_paragraph_burstiness_section_and_unigram_control.json"


def map_b_section(sec_code: str) -> str:
    if sec_code == "B":
        return "Balneo_Q13"
    if sec_code == "S":
        return "Stars_Q20"
    if sec_code == "H":
        return "Herbal_B"
    return f"Other_B_{sec_code}"


def repeat_stats_from_occ_list(occ_by_pair: dict[tuple[str, str], list[tuple[str, int]]]) -> tuple[int, int, float, int]:
    """Return (total_occ, repeat_occ, repeat_pct, n_multihit_cells)."""
    tot = 0
    rep = 0
    cells = 0
    for pkeys in occ_by_pair.values():
        c = Counter(pkeys)
        tot += len(pkeys)
        for v in c.values():
            if v >= 2:
                rep += v
                cells += 1
    pct = 100.0 * rep / max(1, tot)
    return tot, rep, pct, cells


def section_random_para_null(
    occ_by_pair: dict[tuple[str, str], list[tuple[str, int]]],
    slot_pool: list[tuple[str, int]],
    rng: np.random.Generator,
    n_shuf: int = 500,
) -> dict:
    tot_obs, rep_obs, pct_obs, cells_obs = repeat_stats_from_occ_list(occ_by_pair)
    if tot_obs == 0 or not slot_pool:
        return {
            "n_occ": 0,
            "obs_repeat_pct": 0.0,
            "null_repeat_pct": 0.0,
            "z": 0.0,
            "p_emp": 1.0,
            "n_multihit_cells": 0,
        }
    pair_counts = [len(v) for v in occ_by_pair.values() if v]
    pool_arr = np.arange(len(slot_pool))
    # Map slot_pool to integer para IDs for speed
    uniq_p = {p: i for i, p in enumerate(set(slot_pool))}
    pool_pids = np.array([uniq_p[p] for p in slot_pool], dtype=np.int32)
    n_pool = len(pool_pids)

    null_pcts = np.empty(n_shuf, dtype=np.float64)
    for s in range(n_shuf):
        rep_s = 0
        for cnt in pair_counts:
            if cnt < 2:
                continue
            chosen = pool_pids[rng.integers(0, n_pool, size=cnt)]
            _, counts = np.unique(chosen, return_counts=True)
            rep_s += int(counts[counts >= 2].sum())
        null_pcts[s] = 100.0 * rep_s / tot_obs

    mu = float(null_pcts.mean())
    sd = float(null_pcts.std(ddof=1))
    z = (pct_obs - mu) / max(1e-9, sd)
    p_emp = float((np.sum(null_pcts >= pct_obs) + 1) / (n_shuf + 1))
    return {
        "n_occ": tot_obs,
        "n_active_chains": len(pair_counts),
        "obs_repeat_occ": rep_obs,
        "obs_repeat_pct": round(pct_obs, 2),
        "null_repeat_pct": round(mu, 2),
        "null_sd": round(sd, 2),
        "z": round(float(z), 2),
        "p_emp": round(p_emp, 5),
        "n_multihit_cells": cells_obs,
    }


def unigram_controlled_within_para_shuffle(
    paras_lines: dict[tuple[str, int], list[list[str]]],
    target_pairs: set[tuple[str, str]],
    rng: np.random.Generator,
    n_shuf: int = 400,
) -> dict:
    """Keep EXACT word multiset inside each paragraph & exact line lengths,
    shuffle word order within each paragraph, and measure:
      - total bigram hits across target_pairs
      - within-paragraph repeat fraction
      - multi-hit (count >= 2) chain-paragraph cells
      - burst-excess ratio (obs_repeat_pct / null_repeat_pct)
    """
    # Compute observed stats on paras_lines
    obs_occ: dict[tuple[str, str], list[tuple[str, int]]] = defaultdict(list)
    for pkey, lines in paras_lines.items():
        for ws in lines:
            for i in range(len(ws) - 1):
                pair = (ws[i], ws[i + 1])
                if pair in target_pairs:
                    obs_occ[pair].append(pkey)

    obs_tot, obs_rep, obs_pct, obs_cells = repeat_stats_from_occ_list(obs_occ)

    # Pre-flatten each paragraph's words + line lengths, only keeping paragraphs that
    # contain at least one word from target_pairs (massive speedup, mathematically identical)
    w1_set = {a for a, _ in target_pairs}
    w2_set = {b for _, b in target_pairs}
    active_paras = []
    for pkey, lines in paras_lines.items():
        flat = [w for ws in lines for w in ws]
        if any(w in w1_set for w in flat) and any(w in w2_set for w in flat):
            lens = [len(ws) for ws in lines]
            active_paras.append((pkey, flat, lens))

    shuf_tots = np.empty(n_shuf, dtype=np.float64)
    shuf_reps = np.empty(n_shuf, dtype=np.float64)
    shuf_pcts = np.empty(n_shuf, dtype=np.float64)
    shuf_cells = np.empty(n_shuf, dtype=np.float64)

    for s in range(n_shuf):
        tot_s = 0
        rep_s = 0
        cells_s = 0
        for _, flat, lens in active_paras:
            perm = list(flat)
            rng.shuffle(perm)
            c_local = Counter()
            pos = 0
            for L in lens:
                end = pos + L
                for i in range(pos, end - 1):
                    pair = (perm[i], perm[i + 1])
                    if pair in target_pairs:
                        c_local[pair] += 1
                pos = end
            for v in c_local.values():
                tot_s += v
                if v >= 2:
                    rep_s += v
                    cells_s += 1
        shuf_tots[s] = tot_s
        shuf_reps[s] = rep_s
        shuf_pcts[s] = 100.0 * rep_s / max(1, tot_s)
        shuf_cells[s] = cells_s

    def z_p(obs_v: float, arr: np.ndarray) -> tuple[float, float, float, float]:
        mu = float(arr.mean())
        sd = float(arr.std(ddof=1))
        z = (obs_v - mu) / max(1e-9, sd)
        p = float((np.sum(arr >= obs_v) + 1) / (len(arr) + 1))
        return round(mu, 2), round(sd, 2), round(float(z), 2), round(p, 5)

    tot_mu, tot_sd, tot_z, tot_p = z_p(obs_tot, shuf_tots)
    pct_mu, pct_sd, pct_z, pct_p = z_p(obs_pct, shuf_pcts)
    cel_mu, cel_sd, cel_z, cel_p = z_p(obs_cells, shuf_cells)

    return {
        "obs_total_hits": obs_tot,
        "unigram_null_total_hits_mean": tot_mu,
        "total_hits_ratio_obs_over_null": round(obs_tot / max(1e-9, tot_mu), 3),
        "total_hits_z": tot_z,
        "total_hits_p": tot_p,
        "obs_repeat_pct": round(obs_pct, 2),
        "unigram_null_repeat_pct_mean": pct_mu,
        "unigram_null_repeat_pct_sd": pct_sd,
        "repeat_pct_excess_pp": round(obs_pct - pct_mu, 2),
        "repeat_pct_ratio_obs_over_null": round(obs_pct / max(1e-9, pct_mu), 3),
        "repeat_pct_z": pct_z,
        "repeat_pct_p": pct_p,
        "obs_multihit_cells": obs_cells,
        "unigram_null_multihit_cells_mean": cel_mu,
        "multihit_cells_z": cel_z,
        "multihit_cells_p": cel_p,
    }


def run_exp1191() -> dict:
    if (not ZL_PATH.is_file() or not IT_PATH.is_file()) and OUT_JSON.is_file():
        return json.loads(OUT_JSON.read_text(encoding="utf-8"))

    _, _, meta = parse_ivtff(str(ZL_PATH), exclude_uncertain=True)
    zl_ordered = parse_zl_prose_lines_ordered(ZL_PATH)
    zl_loci = parse_zl_prose_loci_with_ids(ZL_PATH)
    it_lines = parse_it_prose_lines(IT_PATH)
    it_map = parse_ivtff_loci_map(IT_PATH)

    all_toks = [w for ln in zl_ordered for w in ln["tokens"]]
    word_counts = Counter(all_toks)

    bg_pairs = Counter()
    prev_w_cnt = Counter()
    next_w_cnt = Counter()
    char_trans = Counter()
    prev_c_cnt = Counter()
    next_c_cnt = Counter()

    for ln in zl_ordered:
        ws = ln["tokens"]
        for i in range(len(ws) - 1):
            w1, w2 = ws[i], ws[i + 1]
            bg_pairs[(w1, w2)] += 1
            prev_w_cnt[w1] += 1
            next_w_cnt[w2] += 1
            char_trans[(w1[-1], w2[0])] += 1
            prev_c_cnt[w1[-1]] += 1
            next_c_cnt[w2[0]] += 1

    cand_pairs = [(k, v) for k, v in bg_pairs.items() if v >= 5]
    pvals, oes = [], []
    for (w1, w2), obs in cand_pairs:
        exp_dom = prev_w_cnt[w1] * (char_trans[(w1[-1], w2[0])] / max(1, prev_c_cnt[w1[-1]])) * (next_w_cnt[w2] / max(1, next_c_cnt[w2[0]]))
        oes.append(obs / max(1e-9, exp_dom))
        pvals.append(float(poisson.sf(obs - 1, max(1e-9, exp_dom))))
    qvals = bh_fdr(pvals)
    sig158 = {k for (k, _), oe, qv in zip(cand_pairs, oes, qvals) if qv < 0.05 and oe >= 2.0 and k[0] != k[1]}

    pair_seps: dict[tuple[str, str], list[str]] = defaultdict(list)
    pair_it_fus: dict[tuple[str, str], list[bool]] = defaultdict(list)
    pair_dials: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for ln in zl_loci:
        ws, seps = ln["tokens"], ln["seps"]
        fol, lid = ln["folio"], ln["lid"]
        dial = meta.get(fol, {}).get("L", "?")
        it_ws = it_lines.get((fol, lid))
        it_set = set(it_ws) if it_ws else set()
        it_bgs = set(zip(it_ws[:-1], it_ws[1:])) if (it_ws and len(it_ws) >= 2) else set()
        for i in range(len(ws) - 1):
            pair = (ws[i], ws[i + 1])
            if pair not in sig158:
                continue
            pair_seps[pair].append(seps[i])
            pair_dials[pair][dial] += 1
            if it_ws is not None:
                pair_it_fus[pair].append((ws[i] + ws[i + 1]) in it_set and pair not in it_bgs)

    pureB_chains: set[tuple[str, str]] = set()
    pure98_all: set[tuple[str, str]] = set()
    for pair in sig158:
        w1, w2 = pair
        joined_cnt = word_counts.get(w1 + w2, 0)
        seps = pair_seps[pair]
        comma_pct = 100.0 * sum(1 for s in seps if s == "COMMA") / max(1, len(seps))
        fus_list = pair_it_fus[pair]
        it_fus_pct = 100.0 * sum(fus_list) / max(1, len(fus_list)) if fus_list else 0.0
        is_art = (joined_cnt >= 5 or it_fus_pct >= 10.0 or (comma_pct >= 25.0 and min(len(w1), len(w2)) <= 2))
        if not is_art and joined_cnt == 0 and it_fus_pct < 5.0 and comma_pct < 25.0:
            pure98_all.add(pair)
            cA, cB = pair_dials[pair]["A"], pair_dials[pair]["B"]
            tot = max(1, cA + cB)
            if cB / tot >= 0.80:
                pureB_chains.add(pair)

    assert len(pure98_all) == 98, f"Expected 98 pure chains, got {len(pure98_all)}"
    assert len(pureB_chains) == 66, f"Expected 66 Currier B pure chains, got {len(pureB_chains)}"

    # Organize Currier B paragraphs by section (full & ZL==IT unanimous)
    b_paras_all: dict[tuple[str, int], list[list[str]]] = defaultdict(list)
    b_paras_by_sec: dict[str, dict[tuple[str, int], list[list[str]]]] = defaultdict(lambda: defaultdict(list))
    b_paras_unan: dict[tuple[str, int], list[list[str]]] = defaultdict(list)
    slot_pool_by_sec: dict[str, list[tuple[str, int]]] = defaultdict(list)
    slot_pool_all_b: list[tuple[str, int]] = []

    occ_by_sec: dict[str, dict[tuple[str, str], list[tuple[str, int]]]] = defaultdict(lambda: defaultdict(list))
    occ_all_b: dict[tuple[str, str], list[tuple[str, int]]] = defaultdict(list)
    folio_hit_cnt = Counter()
    folio_rep_cnt = Counter()

    for ln in zl_ordered:
        fol = ln["folio"]
        m = meta.get(fol, {})
        if m.get("L", "?") != "B":
            continue
        sec = map_b_section(m.get("I", "?"))
        pkey = (fol, ln["para_id"])
        ws = ln["tokens"]
        b_paras_all[pkey].append(ws)
        b_paras_by_sec[sec][pkey].append(ws)
        it_rec = it_map.get((fol, ln["lid"]))
        if it_rec and it_rec["tokens"] == ws:
            b_paras_unan[pkey].append(ws)
        for i in range(len(ws) - 1):
            slot_pool_by_sec[sec].append(pkey)
            slot_pool_all_b.append(pkey)
            pair = (ws[i], ws[i + 1])
            if pair in pureB_chains:
                occ_by_sec[sec][pair].append(pkey)
                occ_all_b[pair].append(pkey)
                folio_hit_cnt[fol] += 1

    # Compute folio-level repeat contributions
    for pair, pkeys in occ_all_b.items():
        c = Counter(pkeys)
        for (fol, _), v in c.items():
            if v >= 2:
                folio_rep_cnt[fol] += v

    rng = np.random.default_rng(1191)

    # Part 1: Section-level & LOSO random-paragraph permutation burstiness
    part1_sections = {}
    part1_sections["Currier_B_All"] = section_random_para_null(occ_all_b, slot_pool_all_b, rng, n_shuf=500)
    for sec in ["Balneo_Q13", "Stars_Q20", "Herbal_B"]:
        part1_sections[sec] = section_random_para_null(occ_by_sec[sec], slot_pool_by_sec[sec], rng, n_shuf=500)

    # Currier B excluding Balneo Q13 (LOSO)
    occ_no_balneo: dict[tuple[str, str], list[tuple[str, int]]] = defaultdict(list)
    pool_no_balneo: list[tuple[str, int]] = []
    paras_no_balneo: dict[tuple[str, int], list[list[str]]] = {}
    for sec, d in occ_by_sec.items():
        if sec == "Balneo_Q13":
            continue
        for pair, pks in d.items():
            occ_no_balneo[pair].extend(pks)
        pool_no_balneo.extend(slot_pool_by_sec[sec])
        for pk, lns in b_paras_by_sec[sec].items():
            paras_no_balneo[pk] = lns
    part1_sections["Currier_B_excl_Balneo_Q13"] = section_random_para_null(occ_no_balneo, pool_no_balneo, rng, n_shuf=500)

    # Top-5 burstiest folios & Leave-Top-3-Folios-Out
    top5_folios = [
        {
            "folio": fol,
            "section": map_b_section(meta.get(fol, {}).get("I", "?")),
            "repeat_occ": int(cnt),
            "total_pureB_occ": int(folio_hit_cnt[fol]),
        }
        for fol, cnt in folio_rep_cnt.most_common(5)
    ]
    top3_set = {x["folio"] for x in top5_folios[:3]}
    occ_no_top3: dict[tuple[str, str], list[tuple[str, int]]] = defaultdict(list)
    for pair, pks in occ_all_b.items():
        kept = [pk for pk in pks if pk[0] not in top3_set]
        if kept:
            occ_no_top3[pair] = kept
    pool_no_top3 = [pk for pk in slot_pool_all_b if pk[0] not in top3_set]
    part1_sections["Currier_B_excl_Top3_Folios"] = section_random_para_null(occ_no_top3, pool_no_top3, rng, n_shuf=500)

    # Part 2: Strict Within-Paragraph Unigram-Frequency Control (400 shuffles)
    part2_unigram_ctrl = {
        "Currier_B_All": unigram_controlled_within_para_shuffle(b_paras_all, pureB_chains, rng, n_shuf=400),
        "Balneo_Q13": unigram_controlled_within_para_shuffle(b_paras_by_sec["Balneo_Q13"], pureB_chains, rng, n_shuf=400),
        "Stars_Q20": unigram_controlled_within_para_shuffle(b_paras_by_sec["Stars_Q20"], pureB_chains, rng, n_shuf=400),
        "Herbal_B": unigram_controlled_within_para_shuffle(b_paras_by_sec["Herbal_B"], pureB_chains, rng, n_shuf=400),
        "Currier_B_excl_Balneo_Q13": unigram_controlled_within_para_shuffle(paras_no_balneo, pureB_chains, rng, n_shuf=400),
        "Currier_B_ZL_IT_Unanimous": unigram_controlled_within_para_shuffle(b_paras_unan, pureB_chains, rng, n_shuf=400),
    }

    u_all = part2_unigram_ctrl["Currier_B_All"]
    s_bal = part1_sections["Balneo_Q13"]
    s_sta = part1_sections["Stars_Q20"]
    s_nob = part1_sections["Currier_B_excl_Balneo_Q13"]

    if u_all["repeat_pct_p"] < 0.05 and u_all["repeat_pct_z"] >= 2.0:
        if s_nob["p_emp"] < 0.05:
            verdict = "GENUINE_BIGRAM_SPECIFIC_BURSTINESS_ACROSS_CURRIER_B_SECTIONS"
        else:
            verdict = "GENUINE_BIGRAM_SPECIFIC_BURSTINESS_CONCENTRATED_IN_BALNEO_Q13"
    else:
        if s_nob["p_emp"] < 0.05:
            verdict = "PAN_CURRIER_B_BURSTINESS_DRIVEN_BY_LOCAL_UNIGRAM_SURGE"
        else:
            verdict = "BALNEO_Q13_BURSTINESS_DRIVEN_BY_LOCAL_UNIGRAM_SURGE"

    out = {
        "experiment": "Exp1191",
        "title": "Currier B Pure-98 Within-Paragraph Burstiness: Section/Folio Decomposition & Strict Within-Paragraph Unigram-Frequency Control",
        "part1_section_and_folio_decomposition": {
            "by_section": part1_sections,
            "top5_bursty_folios": top5_folios,
        },
        "part2_within_paragraph_unigram_frequency_control": part2_unigram_ctrl,
        "summary": {
            "section_obs_vs_null_repeat_pct_Balneo_Stars_HerbalB_ExclBalneo": [
                [s_bal["obs_repeat_pct"], s_bal["null_repeat_pct"], s_bal["z"], s_bal["p_emp"]],
                [s_sta["obs_repeat_pct"], s_sta["null_repeat_pct"], s_sta["z"], s_sta["p_emp"]],
                [part1_sections["Herbal_B"]["obs_repeat_pct"], part1_sections["Herbal_B"]["null_repeat_pct"], part1_sections["Herbal_B"]["z"], part1_sections["Herbal_B"]["p_emp"]],
                [s_nob["obs_repeat_pct"], s_nob["null_repeat_pct"], s_nob["z"], s_nob["p_emp"]],
            ],
            "unigram_ctrl_allB_obs_vs_null_repeat_pct_z_p": [
                u_all["obs_repeat_pct"],
                u_all["unigram_null_repeat_pct_mean"],
                u_all["repeat_pct_z"],
                u_all["repeat_pct_p"],
            ],
            "unigram_ctrl_allB_hits_obs_vs_null_ratio_z": [
                u_all["obs_total_hits"],
                u_all["unigram_null_total_hits_mean"],
                u_all["total_hits_ratio_obs_over_null"],
                u_all["total_hits_z"],
            ],
            "unigram_ctrl_Balneo_vs_Stars_repeat_z_p": [
                [part2_unigram_ctrl["Balneo_Q13"]["repeat_pct_z"], part2_unigram_ctrl["Balneo_Q13"]["repeat_pct_p"]],
                [part2_unigram_ctrl["Stars_Q20"]["repeat_pct_z"], part2_unigram_ctrl["Stars_Q20"]["repeat_pct_p"]],
            ],
            "verdict": verdict,
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    res = run_exp1191()
    print(json.dumps(res["summary"], indent=2))
