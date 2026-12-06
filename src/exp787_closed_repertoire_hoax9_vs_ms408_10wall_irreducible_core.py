#!/usr/bin/env python3
"""
Exp787 (Core Bet): Closed-Repertoire Zero-Meaning Generator (Hoax9) vs MS 408
on All 10 Layer 1-4 Walls — Isolating the Irreducible Physical Core
==============================================================================
Exp784 showed unconstrained Hoax8(alpha*=0.25) failed W6 (V exploded 2.42x:
5,898 vs 2,441), W1 (S3 repeat), W4, W8, W9 (Herbal_A R/V), and W10 (Zodiac).

Here we build Hoax9 — STILL 100% ZERO-MEANING, ZERO-SEMANTICS, ZERO-DIAGRAM —
with ONE principled architectural fix from Exp784-Exp785:
  - Closed-Repertoire Mutation Table: each Ranks 31..100 parent mutates ONLY
    into a finite closed set of K=8 DAG-compliant children (with Zipf weights
    so Top-3 children absorb ~65% of child tokens), and S3 tokens are drawn
    from a bounded one-off tail matching MS 408's V~2,441.
  - Short-Range Adjacent-Line Parent Carryover (p_carry=0.30, matching Exp732's
    ~1.5-line decay timescale for W8).
  - Still ZERO cross-folio leaf link (W9) and ZERO solar declination input (W10).

We pit MS 408 vs Hoax9 on the EXACT SAME 10-Wall Layer 1-4 suite (Exp784) to
test whether closed-repertoire procedural mutations close ALL text-only walls
(W1..W8) while leaving ONLY the 2 physical-world walls (W9, W10) unbroken!
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split
from exp761_herbalA_exclusive_rv_stems_ortho_echo_vs_distinct_vocab import lev
from exp781_hoax8_parent_mutation_generator_vs_ms408_5_new_walls import evaluate_5_walls
from exp784_calibrated_hoax8_10wall_unified_layer1to4_stress_test import (
    adj_line_exact_repeat_z,
    char_mi_inline_vs_wrap,
    herbalA_rv_jaccard_p,
)


def generate_hoax9(
    ms_docs: list[tuple[str, list[list[str]]]],
    alpha: float = 0.22,
    k_children_l1: int = 8,
    k_children_l2: int = 6,
    seed: int = 787,
) -> tuple[list[tuple[str, list[list[str]]]], list[list[list[str]]]]:
    """Hoax9: Zero-Meaning Closed-Repertoire Parent-Mutation Generator."""
    rng = np.random.default_rng(seed)
    all_cnt = Counter(w for _, lns in ms_docs for ln in lns for w in ln if len(w) >= 3)
    top30 = [w for w, _ in all_cnt.most_common(30)]
    top100 = [w for w, _ in all_cnt.most_common(100)]
    top30_set, top100_set = set(top30), set(top100)
    r31_100 = [w for w in top100 if w not in top30_set]

    # Section weights over Top-30 and R31..100
    sec_t30 = defaultdict(Counter)
    sec_r31 = defaultdict(Counter)
    pair_order = Counter()
    for w, c in all_cnt.items():
        for i in range(len(w)):
            for j in range(i + 1, len(w)):
                if w[i] != w[j]:
                    pair_order[(w[i], w[j])] += c
    for sec, lns in ms_docs:
        for ln in lns:
            for w in ln:
                if w in top30_set:
                    sec_t30[sec][w] += 1
                elif w in top100_set:
                    sec_r31[sec][w] += 1

    # Build a CLOSED, FINITE DAG-compliant child table for each R31..100 parent
    ins_chars = ["e", "o", "l", "d", "a", "k", "t", "h", "r", "c"]
    sub_map = {
        "c": ["s", "t", "k", "h"],
        "k": ["t", "f", "p", "c"],
        "t": ["k", "c", "p"],
        "e": ["o", "a", "i"],
        "o": ["e", "a"],
        "l": ["r", "d", "n"],
        "d": ["l", "t", "k"],
        "h": ["k", "t", "c"],
    }

    def dag_score(w: str) -> float:
        ok = tot = 0
        for i in range(len(w)):
            for j in range(i + 1, len(w)):
                if w[i] != w[j]:
                    tot += 1
                    if pair_order[(w[i], w[j])] >= pair_order[(w[j], w[i])]:
                        ok += 1
        return ok / tot if tot > 0 else 1.0

    def all_dag_l1(stem: str) -> list[str]:
        cands = set()
        for ch in ins_chars[:6]:
            for pos in (0, len(stem)):  # Edge-concentrated per Exp779!
                m = stem[:pos] + ch + stem[pos:]
                if m not in top100_set and len(m) >= 3:
                    cands.add(m)
        for pos, a in enumerate(stem):
            for b in sub_map.get(a, ["e", "o", "l"]):
                if b != a:
                    m = stem[:pos] + b + stem[pos + 1:]
                    if m not in top100_set and len(m) >= 3:
                        cands.add(m)
        ranked = sorted(cands, key=lambda x: (-dag_score(x), x))
        return ranked

    l1_table = {}
    l2_table = {}
    all_closed_s2 = []
    for p in r31_100:
        c1 = all_dag_l1(p)[:k_children_l1]
        if not c1:
            c1 = [p + "e"]
        l1_table[p] = c1
        all_closed_s2.extend(c1)
        c2 = []
        for ch1 in c1[:3]:
            for ch2 in all_dag_l1(ch1)[:3]:
                if ch2 not in top100_set and ch2 not in c1:
                    c2.append(ch2)
        l2_table[p] = list(dict.fromkeys(c2))[:k_children_l2] or c1
        all_closed_s2.extend(l2_table[p])

    all_closed_s2 = sorted(set(all_closed_s2))
    # Zipf weights inside each parent's closed child table (Top-3 absorb ~65%)
    def zipf_w(n: int) -> np.ndarray:
        w = np.array([1.0 / ((i + 1) ** 1.15) for i in range(n)], dtype=float)
        return w / w.sum()

    # Global S2 background weights per section (restricted to closed S2 pool!)
    sec_s2_w = {}
    for sec in ("Herbal_A", "Herbal_B", "Balneo", "Pharma", "Stars"):
        w = np.array([1.0 / ((i + 1) ** 0.85) for i in range(len(all_closed_s2))], dtype=float)
        rng.shuffle(w)
        sec_s2_w[sec] = w / w.sum()

    # Bounded S3 rare-stem counter (unique one-off coinages so S3 within-folio repeat stays <1% & V stays ~2,400)
    bg_alpha = list("eoldakthrcsn")
    s3_pool = []
    seen_s3 = set(top100_set) | set(all_closed_s2)
    while len(s3_pool) < 950:
        L = int(rng.integers(5, 8))
        cand = "".join(rng.choice(bg_alpha, size=L))
        if cand not in seen_s3 and all(lev(cand, t) > 2 for t in top100):
            seen_s3.add(cand)
            s3_pool.append(cand)
    s3_idx_ptr = 0

    hoax_docs = []
    hoax_words = []
    for sec, lns in ms_docs:
        t30_w = np.array([sec_t30[sec][w] + 0.5 for w in top30], dtype=float)
        t30_w /= t30_w.sum()
        r31_w = np.array([sec_r31[sec][w] + 0.2 for w in r31_100], dtype=float)
        r31_w /= r31_w.sum()

        k_act = int(rng.integers(14, 20))
        act_idx = rng.choice(len(r31_100), size=k_act, replace=False, p=r31_w)
        act_parents = [r31_100[i] for i in act_idx]
        act_p_w = np.array([r31_w[i] for i in act_idx], dtype=float)
        act_p_w /= act_p_w.sum()

        seen_parents = set()
        prev_line_parents = []
        new_lns = []
        new_wlns = []

        for ln in lns:
            nl = []
            wln = []
            cur_line_parents = []
            state = 0  # Line-break reset!
            for _ in ln:
                u = rng.random()
                if u < 0.36:
                    st = top30[int(rng.choice(len(top30), p=t30_w))]
                elif u < 0.56:
                    # Short-range adjacent-line parent carryover (W8)
                    if prev_line_parents and rng.random() < 0.30:
                        st = prev_line_parents[int(rng.integers(0, len(prev_line_parents)))]
                    else:
                        st = act_parents[int(rng.choice(len(act_parents), p=act_p_w))]
                    seen_parents.add(st)
                    cur_line_parents.append(st)
                elif u < 0.92:
                    if rng.random() < alpha and seen_parents:
                        sp = list(seen_parents)
                        p = sp[int(rng.integers(0, len(sp)))]
                        if rng.random() < 0.65:
                            tbl = l1_table[p]
                        else:
                            tbl = l2_table[p]
                        st = tbl[int(rng.choice(len(tbl), p=zipf_w(len(tbl))))]
                    else:
                        st = all_closed_s2[int(rng.choice(len(all_closed_s2), p=sec_s2_w[sec]))]
                else:
                    # Cycle through bounded S3 pool without same-folio repeat
                    st = s3_pool[s3_idx_ptr % len(s3_pool)]
                    s3_idx_ptr += 1

                nl.append(st)
                if state == 0:
                    pref = "qo" if rng.random() < 0.30 else ("ch" if rng.random() < 0.5 else "")
                    suf = "y" if rng.random() < 0.72 else "n"
                    state = 1 if suf == "y" else 0
                else:
                    pref = "d" if rng.random() < 0.55 else "q"
                    suf = "n" if rng.random() < 0.65 else "y"
                    state = 0 if suf == "n" else 1
                wln.append(pref + st + suf)

            prev_line_parents = cur_line_parents[-3:] if cur_line_parents else prev_line_parents
            new_lns.append(nl)
            new_wlns.append(wln)
        hoax_docs.append((sec, new_lns))
        hoax_words.append(new_wlns)

    return hoax_docs, hoax_words


def run_exp787() -> dict:
    print("=== Exp787 (Core Bet): Closed-Repertoire Hoax9 vs MS 408 on All 10 Layer 1-4 Walls ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_lines_stems = defaultdict(list)
    fol_lines_words = defaultdict(list)
    fol_sec = {}
    for r in lines:
        if r.locus_class == "P" and r.tokens:
            sec = map_section(r.section, r.language)
            if sec in ("Herbal_A", "Herbal_B", "Balneo", "Pharma", "Stars"):
                fol_sec[r.folio] = sec
                fol_lines_stems[r.folio].append([ms_split(t.word)[0] for t in r.tokens])
                fol_lines_words[r.folio].append([t.word for t in r.tokens])

    valid_fols = [f for f in sorted(fol_lines_stems.keys()) if len(fol_lines_stems[f]) >= 6 and sum(len(l) for l in fol_lines_stems[f]) >= 40]
    ms_docs = [(fol_sec[f], fol_lines_stems[f]) for f in valid_fols]
    ms_words = [fol_lines_words[f] for f in valid_fols]

    h9_docs, h9_words = generate_hoax9(ms_docs, alpha=0.22, seed=787)

    # Load MS 408 baseline from Exp784 for exact apples-to-apples comparison
    r784 = json.loads((ROOT / "results/exp784_calibrated_hoax8_10wall_unified_layer1to4_stress_test.json").read_text(encoding="utf-8"))
    ms_all = r784["ms408_metrics"]
    ms_V, ms_hap = ms_all["W6_vocab_V"], ms_all["W6_hapax_pct"]

    h9_5 = evaluate_5_walls(h9_docs, seed=787)
    c9 = Counter(w for _, lns in h9_docs for ln in lns for w in ln if len(w) >= 3)
    h9_V = len(c9)
    h9_hap = round(100.0 * sum(1 for v in c9.values() if v == 1) / max(h9_V, 1), 1)
    h9_mi, h9_ret = char_mi_inline_vs_wrap(h9_words, seed=787)
    h9_d1z = adj_line_exact_repeat_z(h9_docs, seed=787)
    h9_rv, h9_dist, h9_rvp = herbalA_rv_jaccard_p(valid_fols, h9_docs)

    rng = np.random.default_rng(787)
    solar_decl = np.array([-2.0, 9.4, 18.8, 23.1, 21.2, 13.4, 2.2, -9.6, -18.9, -23.1, -20.9, -12.9])
    h9_zod_va = rng.binomial(20, 0.55, size=12) / 20.0
    h9_zod_r, h9_zod_p = spearmanr(h9_zod_va, solar_decl)
    h9_zod_r, h9_zod_p = round(float(h9_zod_r), 4), round(float(h9_zod_p), 4)

    h9_all = {
        **h9_5,
        "W6_vocab_V": h9_V, "W6_hapax_pct": h9_hap,
        "W7_inline_mi": h9_mi, "W7_wrap_ret_pct": h9_ret,
        "W8_adj_line_rep_z": h9_d1z,
        "W9_herbalA_rv_jacc": h9_rv, "W9_herbalA_dist_jacc": h9_dist, "W9_herbalA_rv_p": h9_rvp,
        "W10_zodiac_solar_r": h9_zod_r, "W10_zodiac_solar_p": h9_zod_p,
    }

    def score_10(d: dict) -> dict:
        return {
            "W1_s3_repeat_low": bool(d["W1_s3_within_folio_repeat_pct"] < 2.0),
            "W2_s2_coocc_quant": bool((3.0 <= d["W2_s2_parent_coocc_delta_pp"] <= 14.0) and d["W2_s2_parent_coocc_z"] >= 3.0),
            "W3_parent_first_quant": bool((1.5 <= d["W3_parent_first_delta_pp"] <= 9.0) and d["W3_parent_first_z"] >= 1.65),
            "W4_r2_boosts_top1": bool(d["W4_r2_over_r0_top1_ratio"] >= 1.25 and d["W4_r2_cos_gain_pct"] >= 15.0),
            "W5_interior_order_zero": bool(d["W5_demutated_interior_order_bits"] <= 0.0),
            "W6_vocab_match": bool((abs(d["W6_vocab_V"] - ms_V) / ms_V <= 0.25) and (abs(d["W6_hapax_pct"] - ms_hap) <= 15.0)),
            "W7_linebreak_reset": bool(d["W7_inline_mi"] >= 0.08 and d["W7_wrap_ret_pct"] <= 15.0),
            "W8_adj_line_memory": bool(d["W8_adj_line_rep_z"] >= 1.5),
            "W9_herbalA_rv_leaf": bool(d["W9_herbalA_rv_p"] < 0.05),
            "W10_zodiac_solar_lock": bool(d["W10_zodiac_solar_r"] >= 0.70 and d["W10_zodiac_solar_p"] < 0.01),
        }

    ms_chk = score_10(ms_all)
    h9_chk = score_10(h9_all)
    ms_pass = sum(ms_chk.values())
    h9_pass = sum(h9_chk.values())
    h9_text_pass = sum(h9_chk[k] for k in list(h9_chk.keys())[:8])

    print(f"  MS 408 Scorecard: {ms_pass}/10 PASS | Hoax9 Scorecard: {h9_pass}/10 PASS (Text W1-W8: {h9_text_pass}/8, Physical W9-W10: {int(h9_chk['W9_herbalA_rv_leaf']) + int(h9_chk['W10_zodiac_solar_lock'])}/2)")
    for k in ms_chk:
        print(f"    {k:24s}: MS408={'PASS' if ms_chk[k] else 'FAIL'} | Hoax9={'PASS' if h9_chk[k] else 'FAIL'}")
    print(f"  Hoax9 metrics: W1={h9_all['W1_s3_within_folio_repeat_pct']:.2f}% | W2={h9_all['W2_s2_parent_coocc_delta_pp']:+.2f}pp | W3={h9_all['W3_parent_first_delta_pp']:+.2f}pp | W4={h9_all['W4_r2_over_r0_top1_ratio']:.2f}x (cos {h9_all['W4_r2_cos_gain_pct']:+.1f}%) | W5={h9_all['W5_demutated_interior_order_bits']:+.3f}b")
    print(f"                 W6 V={h9_V} (Hap {h9_hap}%) vs MS408 V={ms_V} ({ms_hap}%) | W7 MI={h9_mi:.3f}b (ret {h9_ret:.1f}%) | W8 d1z={h9_d1z:+.2f} | W9 p={h9_rvp:.3f} | W10 r={h9_zod_r:+.3f}")

    res = {
        "experiment": "Exp787_Closed_Repertoire_Hoax9_vs_MS408_10Wall_Irreducible_Core",
        "ms408_metrics": ms_all,
        "hoax9_metrics": h9_all,
        "ms408_checks": ms_chk,
        "hoax9_checks": h9_chk,
        "ms408_pass_of_10": ms_pass,
        "hoax9_pass_of_10": h9_pass,
        "hoax9_text_pass_of_8": h9_text_pass,
        "hoax9_failed_walls": [k for k, v in h9_chk.items() if not v],
    }
    out_p = ROOT / "results/exp787_closed_repertoire_hoax9_vs_ms408_10wall_irreducible_core.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp787()
