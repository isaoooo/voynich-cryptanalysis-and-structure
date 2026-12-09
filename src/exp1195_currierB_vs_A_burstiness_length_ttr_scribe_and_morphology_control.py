#!/usr/bin/env python3
"""Exp1195 (v15.264.0): Why Does Currier B Exhibit Bigram-Specific Paragraph Burstiness While
Currier A Is Null? — Paragraph-Length Control, Lexical-Diversity (TTR) Control, Scribe H2 vs H3
Split & Bursty vs Non-Bursty Chain Morphology Contrast.

In Exp1188 & Exp1191, Currier B Pure-66 chains showed strong bigram-specific within-paragraph
burstiness (31.62% vs 14.06% unigram-controlled null, z = +4.60, p = 0.00249), whereas Currier A
Pure-20 chains were completely NULL (8.57% vs 5.71%, z = +1.06, p = 0.2196).

This experiment isolates the cause of that Currier B vs A dissociation via 4 direct controls:
  1. Paragraph-Length (Word-Count) Matched Control:
     - Compares paragraph word-count & line-count distributions of Currier A vs Currier B.
     - Restricts BOTH dialects to the overlapping length band (20 <= words <= 80) AND runs
       exact within-paragraph word-multiset shuffle (400 shuffles) inside that matched band.
  2. Lexical-Diversity (TTR) Matched Control:
     - Compares paragraph TTR (unique/total words) of Currier A vs Currier B.
     - Splits Currier B paragraphs into Low-TTR (repetitive) vs High-TTR (Currier-A-like TTR)
       halves and tests whether bigram-specific burstiness survives in High-TTR Currier B!
  3. Scribe H2 vs Scribe H3 Comparison Inside Currier B:
     - Tests exact unigram-controlled bigram burstiness separately for Scribe H2 and Scribe H3.
  4. Bursty vs Non-Bursty Currier B Pure-66 Chain Morphology Contrast:
     - Compares Bursty (repeat_pct > 0, n_bursty) vs Non-Bursty (repeat_pct == 0) Pure-66
       chains across super-frame membership, frequency, word length, k/t/e content, and
       reverse B-A co-occurrence rate.

Zero synthetic model expansion. Zero historical plaintext words are claimed.
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu, poisson

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp1163_lev1_directional_asymmetry_and_comma_r2_spike_anatomy import (
    parse_it_prose_lines,
    parse_zl_prose_loci_with_ids,
)
from exp1168_zl_it_unanimous_lines_lag1_delta_ring1_and_k108_coverage_audit import (
    parse_zl_prose_lines_ordered,
)
from exp1178_c12_interior_positional_slot_syntax_vs_15c_latin import bh_fdr
from exp1191_currierB_pure98_paragraph_burstiness_section_and_unigram_control import (
    unigram_controlled_within_para_shuffle,
)
from ivtff_parser import parse_ivtff

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
IT_PATH = ROOT / "data" / "transcriptions" / "IT2a-n.txt"
OUT_JSON = ROOT / "results" / "exp1195_currierB_vs_A_burstiness_length_ttr_scribe_and_morphology_control.json"


def is_b_superframe(w1: str, w2: str) -> bool:
    left_ok = (w1.startswith(("sh", "ch")) and w1.endswith(("edy", "ey", "dy")))
    right_ok = w2.startswith(("qo", "ok", "ot"))
    return left_ok and right_ok


def run_exp1195() -> dict:
    if (not ZL_PATH.is_file() or not IT_PATH.is_file()) and OUT_JSON.is_file():
        return json.loads(OUT_JSON.read_text(encoding="utf-8"))

    _, _, meta = parse_ivtff(str(ZL_PATH), exclude_uncertain=True)
    zl_ordered = parse_zl_prose_lines_ordered(ZL_PATH)
    zl_loci = parse_zl_prose_loci_with_ids(ZL_PATH)
    it_lines = parse_it_prose_lines(IT_PATH)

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

    pureA: set[tuple[str, str]] = set()
    pureB: set[tuple[str, str]] = set()
    for pair in sig158:
        w1, w2 = pair
        joined_cnt = word_counts.get(w1 + w2, 0)
        seps = pair_seps[pair]
        comma_pct = 100.0 * sum(1 for s in seps if s == "COMMA") / max(1, len(seps))
        fus_list = pair_it_fus[pair]
        it_fus_pct = 100.0 * sum(fus_list) / max(1, len(fus_list)) if fus_list else 0.0
        is_art = (joined_cnt >= 5 or it_fus_pct >= 10.0 or (comma_pct >= 25.0 and min(len(w1), len(w2)) <= 2))
        if not is_art and joined_cnt == 0 and it_fus_pct < 5.0 and comma_pct < 25.0:
            cA, cB = pair_dials[pair]["A"], pair_dials[pair]["B"]
            tot = max(1, cA + cB)
            if cA / tot >= 0.80:
                pureA.add(pair)
            elif cB / tot >= 0.80:
                pureB.add(pair)

    # Group paragraphs by dialect & scribe
    paras_A: dict[tuple[str, int], list[list[str]]] = defaultdict(list)
    paras_B: dict[tuple[str, int], list[list[str]]] = defaultdict(list)
    paras_B_H2: dict[tuple[str, int], list[list[str]]] = defaultdict(list)
    paras_B_H3: dict[tuple[str, int], list[list[str]]] = defaultdict(list)

    for ln in zl_ordered:
        fol = ln["folio"]
        m = meta.get(fol, {})
        dial = m.get("L", "?")
        hand = m.get("H", "?")
        pkey = (fol, ln["para_id"])
        ws = ln["tokens"]
        if dial == "A":
            paras_A[pkey].append(ws)
        elif dial == "B":
            paras_B[pkey].append(ws)
            if hand == "2":
                paras_B_H2[pkey].append(ws)
            elif hand == "3":
                paras_B_H3[pkey].append(ws)

    def para_stats(pd: dict[tuple[str, int], list[list[str]]]) -> dict:
        w_lens = [sum(len(l) for l in lns) for lns in pd.values()]
        l_lens = [len(lns) for lns in pd.values()]
        ttrs = [len(set(w for l in lns for w in l)) / max(1, sum(len(l) for l in lns)) for lns in pd.values()]
        return {
            "n_paras": len(pd),
            "mean_words": round(float(np.mean(w_lens)), 2),
            "median_words": round(float(np.median(w_lens)), 1),
            "mean_lines": round(float(np.mean(l_lens)), 2),
            "mean_ttr": round(float(np.mean(ttrs)), 4),
            "median_ttr": round(float(np.median(ttrs)), 4),
        }

    st_A = para_stats(paras_A)
    st_B = para_stats(paras_B)
    w_A_arr = [sum(len(l) for l in lns) for lns in paras_A.values()]
    w_B_arr = [sum(len(l) for l in lns) for lns in paras_B.values()]
    ttr_A_arr = [len(set(w for l in lns for w in l)) / max(1, sum(len(l) for l in lns)) for lns in paras_A.values()]
    ttr_B_arr = [len(set(w for l in lns for w in l)) / max(1, sum(len(l) for l in lns)) for lns in paras_B.values()]
    p_len_ab = float(mannwhitneyu(w_A_arr, w_B_arr).pvalue)
    p_ttr_ab = float(mannwhitneyu(ttr_A_arr, ttr_B_arr).pvalue)

    rng = np.random.default_rng(1195)

    # Part 1: Paragraph-Length Matched Band (20 <= words <= 80) + Long Currier B (> 80 words)
    paras_A_band = {k: v for k, v in paras_A.items() if 20 <= sum(len(l) for l in v) <= 80}
    paras_B_band = {k: v for k, v in paras_B.items() if 20 <= sum(len(l) for l in v) <= 80}
    paras_B_long = {k: v for k, v in paras_B.items() if sum(len(l) for l in v) > 80}

    part1_len = {
        "Currier_A_All_ParaStats": st_A,
        "Currier_B_All_ParaStats": st_B,
        "A_vs_B_len_mw_p": p_len_ab,
        "A_vs_B_ttr_mw_p": p_ttr_ab,
        "Currier_A_All_UnigramCtrl": unigram_controlled_within_para_shuffle(paras_A, pureA, rng, n_shuf=400),
        "Currier_A_Len20_80_UnigramCtrl": unigram_controlled_within_para_shuffle(paras_A_band, pureA, rng, n_shuf=400),
        "Currier_B_Len20_80_UnigramCtrl": unigram_controlled_within_para_shuffle(paras_B_band, pureB, rng, n_shuf=400),
        "Currier_B_Len_gt80_UnigramCtrl": unigram_controlled_within_para_shuffle(paras_B_long, pureB, rng, n_shuf=400),
    }

    # Part 2: Lexical-Diversity (TTR) Split inside Currier B (Low-TTR vs High-TTR)
    med_ttr_B = float(np.median(ttr_B_arr))
    paras_B_low_ttr = {
        k: v for k, v in paras_B.items()
        if (len(set(w for l in v for w in l)) / max(1, sum(len(l) for l in v))) < med_ttr_B
    }
    paras_B_high_ttr = {
        k: v for k, v in paras_B.items()
        if (len(set(w for l in v for w in l)) / max(1, sum(len(l) for l in v))) >= med_ttr_B
    }
    part2_ttr = {
        "Currier_B_median_TTR": round(med_ttr_B, 4),
        "Currier_B_Low_TTR_Repetitive": unigram_controlled_within_para_shuffle(paras_B_low_ttr, pureB, rng, n_shuf=400),
        "Currier_B_High_TTR_Diverse": unigram_controlled_within_para_shuffle(paras_B_high_ttr, pureB, rng, n_shuf=400),
    }

    # Part 3: Scribe H2 vs H3 inside Currier B
    part3_scribes = {
        "Currier_B_H2_n_paras": len(paras_B_H2),
        "Currier_B_H2_UnigramCtrl": unigram_controlled_within_para_shuffle(paras_B_H2, pureB, rng, n_shuf=400),
        "Currier_B_H3_n_paras": len(paras_B_H3),
        "Currier_B_H3_UnigramCtrl": unigram_controlled_within_para_shuffle(paras_B_H3, pureB, rng, n_shuf=400),
    }

    # Part 4: Bursty vs Non-Bursty Currier B Pure-66 Chain Morphology Contrast
    occ_B_paras: dict[tuple[str, str], list[tuple[str, int]]] = defaultdict(list)
    rev_B_paras: dict[tuple[str, str], list[tuple[str, int]]] = defaultdict(list)
    pureB_revs = {(b, a) for a, b in pureB}
    for pkey, lns in paras_B.items():
        for ws in lns:
            for i in range(len(ws) - 1):
                pr = (ws[i], ws[i + 1])
                if pr in pureB:
                    occ_B_paras[pr].append(pkey)
                if pr in pureB_revs:
                    rev_B_paras[pr].append(pkey)

    bursty_rows, nonbursty_rows = [], []
    for w1, w2 in sorted(pureB):
        pks = occ_B_paras[(w1, w2)]
        c = Counter(pks)
        rep = sum(v for v in c.values() if v >= 2)
        rep_pct = 100.0 * rep / max(1, len(pks))
        f_set = set(pks)
        r_pks = rev_B_paras[(w2, w1)]
        rev_co = sum(1 for pk in r_pks if pk in f_set)
        row = {
            "pair": f"{w1} {w2}",
            "n_occ_B": len(pks),
            "repeat_pct": round(rep_pct, 2),
            "superframe": is_b_superframe(w1, w2),
            "mean_word_len": round(0.5 * (len(w1) + len(w2)), 2),
            "has_k": ("k" in w1 or "k" in w2),
            "has_t": ("t" in w1 or "t" in w2),
            "rev_n": len(r_pks),
            "rev_co_para": rev_co,
        }
        if rep > 0:
            bursty_rows.append(row)
        else:
            nonbursty_rows.append(row)

    def grp_summary(rows: list[dict]) -> dict:
        n = max(1, len(rows))
        return {
            "n_chains": len(rows),
            "mean_occ_B": round(float(np.mean([r["n_occ_B"] for r in rows])), 2),
            "superframe_pct": round(100.0 * sum(1 for r in rows if r["superframe"]) / n, 2),
            "mean_word_len": round(float(np.mean([r["mean_word_len"] for r in rows])), 2),
            "has_k_pct": round(100.0 * sum(1 for r in rows if r["has_k"]) / n, 2),
            "has_t_pct": round(100.0 * sum(1 for r in rows if r["has_t"]) / n, 2),
            "has_rev_co_para_pct": round(100.0 * sum(1 for r in rows if r["rev_co_para"] > 0) / n, 2),
        }

    b_sf = sum(1 for r in bursty_rows if r["superframe"])
    nb_sf = sum(1 for r in nonbursty_rows if r["superframe"])
    _, sf_p = fisher_exact([[b_sf, len(bursty_rows) - b_sf], [nb_sf, len(nonbursty_rows) - nb_sf]])
    occ_p = float(mannwhitneyu([r["n_occ_B"] for r in bursty_rows], [r["n_occ_B"] for r in nonbursty_rows]).pvalue)
    b_rc = sum(1 for r in bursty_rows if r["rev_co_para"] > 0)
    nb_rc = sum(1 for r in nonbursty_rows if r["rev_co_para"] > 0)
    _, rc_p = fisher_exact([[b_rc, len(bursty_rows) - b_rc], [nb_rc, len(nonbursty_rows) - nb_rc]])

    part4_morph = {
        "Bursty_Chains_ge1_repeat": grp_summary(bursty_rows),
        "NonBursty_Chains_0_repeat": grp_summary(nonbursty_rows),
        "tests": {
            "superframe_fisher_p": float(sf_p),
            "occ_freq_mw_p": occ_p,
            "rev_co_para_fisher_p": float(rc_p),
        },
    }

    b_band = part1_len["Currier_B_Len20_80_UnigramCtrl"]
    b_hi = part2_ttr["Currier_B_High_TTR_Diverse"]
    h2_u = part3_scribes["Currier_B_H2_UnigramCtrl"]
    h3_u = part3_scribes["Currier_B_H3_UnigramCtrl"]

    if b_band["repeat_pct_p"] < 0.05 and h2_u["repeat_pct_p"] < 0.05 and h3_u["repeat_pct_p"] < 0.05:
        verdict = "INTRINSIC_CURRIER_B_BIGRAM_BURSTINESS_SURVIVING_LENGTH_AND_SCRIBE_CONTROLS"
    elif b_band["repeat_pct_p"] >= 0.05 and part1_len["Currier_B_Len_gt80_UnigramCtrl"]["repeat_pct_p"] < 0.05:
        verdict = "LONG_PARAGRAPH_REGIME_DRIVEN_CURRIER_B_BURSTINESS"
    else:
        verdict = "MULTI_FACTOR_CURRIER_B_BURSTINESS_WITH_PARAGRAPH_AND_SUPERFRAME_COUPLING"

    out = {
        "experiment": "Exp1195",
        "title": "Currier B vs Currier A Bigram Burstiness Dissociation: Paragraph-Length Control, TTR Control, Scribe H2 vs H3 Split & Bursty-Chain Morphology",
        "part1_paragraph_length_control": part1_len,
        "part2_ttr_control": part2_ttr,
        "part3_scribe_H2_vs_H3": part3_scribes,
        "part4_bursty_vs_nonbursty_morphology": part4_morph,
        "summary": {
            "para_mean_words_and_ttr_A_vs_B": [[st_A["mean_words"], st_A["mean_ttr"]], [st_B["mean_words"], st_B["mean_ttr"]]],
            "len20_80_unigram_ctrl_A_vs_B_obs_null_z_p": [
                [part1_len["Currier_A_Len20_80_UnigramCtrl"]["obs_repeat_pct"], part1_len["Currier_A_Len20_80_UnigramCtrl"]["unigram_null_repeat_pct_mean"], part1_len["Currier_A_Len20_80_UnigramCtrl"]["repeat_pct_z"], part1_len["Currier_A_Len20_80_UnigramCtrl"]["repeat_pct_p"]],
                [b_band["obs_repeat_pct"], b_band["unigram_null_repeat_pct_mean"], b_band["repeat_pct_z"], b_band["repeat_pct_p"]],
            ],
            "len_gt80_B_obs_null_z_p": [
                part1_len["Currier_B_Len_gt80_UnigramCtrl"]["obs_repeat_pct"],
                part1_len["Currier_B_Len_gt80_UnigramCtrl"]["unigram_null_repeat_pct_mean"],
                part1_len["Currier_B_Len_gt80_UnigramCtrl"]["repeat_pct_z"],
                part1_len["Currier_B_Len_gt80_UnigramCtrl"]["repeat_pct_p"],
            ],
            "ttr_low_vs_high_B_obs_null_z_p": [
                [part2_ttr["Currier_B_Low_TTR_Repetitive"]["obs_repeat_pct"], part2_ttr["Currier_B_Low_TTR_Repetitive"]["unigram_null_repeat_pct_mean"], part2_ttr["Currier_B_Low_TTR_Repetitive"]["repeat_pct_z"], part2_ttr["Currier_B_Low_TTR_Repetitive"]["repeat_pct_p"]],
                [b_hi["obs_repeat_pct"], b_hi["unigram_null_repeat_pct_mean"], b_hi["repeat_pct_z"], b_hi["repeat_pct_p"]],
            ],
            "scribe_H2_vs_H3_obs_null_z_p": [
                [h2_u["obs_repeat_pct"], h2_u["unigram_null_repeat_pct_mean"], h2_u["repeat_pct_z"], h2_u["repeat_pct_p"]],
                [h3_u["obs_repeat_pct"], h3_u["unigram_null_repeat_pct_mean"], h3_u["repeat_pct_z"], h3_u["repeat_pct_p"]],
            ],
            "bursty_vs_nonbursty_superframe_and_rev_co_p": [
                part4_morph["Bursty_Chains_ge1_repeat"]["superframe_pct"],
                part4_morph["NonBursty_Chains_0_repeat"]["superframe_pct"],
                round(float(sf_p), 5),
                round(float(rc_p), 5),
            ],
            "verdict": verdict,
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    res = run_exp1195()
    print(json.dumps(res["summary"], indent=2))
