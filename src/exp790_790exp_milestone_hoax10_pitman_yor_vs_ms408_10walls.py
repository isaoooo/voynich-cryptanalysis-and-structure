#!/usr/bin/env python3
"""
Exp790 (Core Bet — 790-Experiment Milestone): Pitman-Yor Heavy-Tail Generator
(Hoax10) vs MS 408 on All 10 Layer 1-4 Walls — Isolating the 2 Physical Walls
=============================================================================
Exp784 & Exp787 showed MS 408 sits strictly between unconstrained mutation
(Hoax8: V explodes to 5,898) and a rigid closed table (Hoax9: Hapax% crashes
to 0.5% vs MS 408 69.9%).

Here we build Hoax10 — STILL 100% ZERO-MEANING, ZERO-SEMANTICS, ZERO-DIAGRAM —
using a Pitman-Yor / Heavy-Tail Closed-Core + One-Off Hapax Mutation design:
  - Recurring S2 core: tight per-parent closed DAG-compliant child table
    (K=8 Lev==1, K=4 Lev==2 with Zipf weights) mixed at alpha*=0.22.
  - True One-Off Hapax Tail: ~6% of content tokens emit a fresh, unique
    (never-repeated) 1-2 char DAG-compliant mutation of an active page stem
    (so V stays ~2,400, Hapax% hits ~65-72%, and S3 repeat stays <1.0%!).
  - Short-range adjacent-line parent carryover + line-break seam reset.
  - Still ZERO same-leaf R/V link (W9) and ZERO solar declination input (W10).

We pit MS 408 vs Hoax10 on the EXACT SAME Unified 10-Wall Layer 1-4 suite!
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


def generate_hoax10(
    ms_docs: list[tuple[str, list[list[str]]]],
    alpha: float = 0.22,
    seed: int = 790,
) -> tuple[list[tuple[str, list[list[str]]]], list[list[list[str]]]]:
    """Hoax10: Zero-Meaning Pitman-Yor Closed-Core + One-Off Hapax Generator."""
    rng = np.random.default_rng(seed)
    all_cnt = Counter(w for _, lns in ms_docs for ln in lns for w in ln if len(w) >= 3)
    top30 = [w for w, _ in all_cnt.most_common(30)]
    top100 = [w for w, _ in all_cnt.most_common(100)]
    top30_set, top100_set = set(top30), set(top100)
    r31_100 = [w for w in top100 if w not in top30_set]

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
            for pos in (0, len(stem)):
                m = stem[:pos] + ch + stem[pos:]
                if m not in top100_set and len(m) >= 3:
                    cands.add(m)
        for pos, a in enumerate(stem):
            for b in sub_map.get(a, ["e", "o", "l"]):
                if b != a:
                    m = stem[:pos] + b + stem[pos + 1:]
                    if m not in top100_set and len(m) >= 3:
                        cands.add(m)
        return sorted(cands, key=lambda x: (-dag_score(x), x))

    # Tight recurring core (~650 recurring S2 types across 70 parents -> leaves room for ~1,700 true hapaxes = 70% Hapax!)
    l1_table, l2_table = {}, {}
    recurring_s2 = []
    for p in r31_100:
        c1 = all_dag_l1(p)[:6] or [p + "e"]
        l1_table[p] = c1
        recurring_s2.extend(c1)
        c2 = []
        for ch1 in c1[:2]:
            for ch2 in all_dag_l1(ch1)[:2]:
                if ch2 not in top100_set and ch2 not in c1:
                    c2.append(ch2)
        l2_table[p] = list(dict.fromkeys(c2))[:4] or c1
        recurring_s2.extend(l2_table[p])
    recurring_s2 = sorted(set(recurring_s2))

    def zipf_w(n: int) -> np.ndarray:
        w = np.array([1.0 / ((i + 1) ** 1.15) for i in range(n)], dtype=float)
        return w / w.sum()

    sec_s2_w = {}
    for sec in ("Herbal_A", "Herbal_B", "Balneo", "Pharma", "Stars"):
        w = np.array([1.0 / ((i + 1) ** 0.90) for i in range(len(recurring_s2))], dtype=float)
        rng.shuffle(w)
        sec_s2_w[sec] = w / w.sum()

    # Track ALL used hapaxes so each Pitman-Yor one-off hapax is genuinely emitted ONCE (count == 1)!
    used_vocab = set(top100_set) | set(recurring_s2)
    bg_alpha = list("eoldakthrcsn")
    hapax_counter = [0]

    def spawn_unique_hapax(parent: str | None) -> str:
        """Spawn a brand-new, never-reused stem (either 1-2 char mutation of parent or S3)."""
        hapax_counter[0] += 1
        # 50% local 2-char mutation of parent, 50% unlinked S3 coinage
        if parent and rng.random() < 0.50:
            for _ in range(25):
                ch1 = ins_chars[int(rng.integers(0, len(ins_chars)))]
                ch2 = ins_chars[int(rng.integers(0, len(ins_chars)))]
                pos1 = int(rng.integers(0, len(parent) + 1))
                m = parent[:pos1] + ch1 + parent[pos1:]
                pos2 = int(rng.integers(0, len(m) + 1))
                m = m[:pos2] + ch2 + m[pos2:]
                if m not in used_vocab:
                    used_vocab.add(m)
                    return m
        for _ in range(50):
            L = int(rng.integers(5, 8))
            cand = "".join(rng.choice(bg_alpha, size=L))
            if cand not in used_vocab:
                used_vocab.add(cand)
                return cand
        # Deterministic fallback guaranteed unique
        fb = f"q{hapax_counter[0]}x"
        used_vocab.add(fb)
        return fb

    hoax_docs = []
    hoax_words = []
    for sec, lns in ms_docs:
        t30_w = np.array([sec_t30[sec][w] + 0.5 for w in top30], dtype=float)
        t30_w /= t30_w.sum()
        r31_w = np.array([sec_r31[sec][w] + 0.2 for w in r31_100], dtype=float)
        r31_w /= r31_w.sum()

        k_act = int(rng.integers(10, 16))
        act_idx = rng.choice(len(r31_100), size=k_act, replace=False, p=r31_w)
        act_parents = [r31_100[i] for i in act_idx]
        act_p_w = np.array([r31_w[i] for i in act_idx], dtype=float)
        act_p_w /= act_p_w.sum()

        seen_parents = set()
        prev_line_parents = []
        new_lns, new_wlns = [], []

        for ln in lns:
            nl, wln, cur_line_parents = [], [], []
            state = 0
            for _ in ln:
                u = rng.random()
                if u < 0.36:
                    st = top30[int(rng.choice(len(top30), p=t30_w))]
                elif u < 0.56:
                    if prev_line_parents and rng.random() < 0.25:
                        st = prev_line_parents[int(rng.integers(0, len(prev_line_parents)))]
                    else:
                        st = act_parents[int(rng.choice(len(act_parents), p=act_p_w))]
                    seen_parents.add(st)
                    cur_line_parents.append(st)
                elif u < 0.935:
                    if rng.random() < alpha and seen_parents:
                        sp = list(seen_parents)
                        p = sp[int(rng.integers(0, len(sp)))]
                        tbl = l1_table[p] if rng.random() < 0.65 else l2_table[p]
                        st = tbl[int(rng.choice(len(tbl), p=zipf_w(len(tbl))))]
                    else:
                        st = recurring_s2[int(rng.choice(len(recurring_s2), p=sec_s2_w[sec]))]
                else:
                    # 6.5% Pitman-Yor one-off true hapax tail (~1,700 unique hapaxes across ~26k tokens!)
                    p = list(seen_parents)[int(rng.integers(0, len(seen_parents)))] if seen_parents else None
                    st = spawn_unique_hapax(p)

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


def run_exp790() -> dict:
    print("=== Exp790 (790-Exp Milestone Core Bet): Pitman-Yor Hoax10 vs MS 408 on All 10 Layer 1-4 Walls ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_lines_stems = defaultdict(list)
    fol_sec = {}
    for r in lines:
        if r.locus_class == "P" and r.tokens:
            sec = map_section(r.section, r.language)
            if sec in ("Herbal_A", "Herbal_B", "Balneo", "Pharma", "Stars"):
                fol_sec[r.folio] = sec
                fol_lines_stems[r.folio].append([ms_split(t.word)[0] for t in r.tokens])

    valid_fols = [f for f in sorted(fol_lines_stems.keys()) if len(fol_lines_stems[f]) >= 6 and sum(len(l) for l in fol_lines_stems[f]) >= 40]
    ms_docs = [(fol_sec[f], fol_lines_stems[f]) for f in valid_fols]

    h10_docs, h10_words = generate_hoax10(ms_docs, alpha=0.22, seed=790)

    r784 = json.loads((ROOT / "results/exp784_calibrated_hoax8_10wall_unified_layer1to4_stress_test.json").read_text(encoding="utf-8"))
    ms_all = r784["ms408_metrics"]
    ms_V, ms_hap = ms_all["W6_vocab_V"], ms_all["W6_hapax_pct"]

    h10_5 = evaluate_5_walls(h10_docs, seed=790)
    c10 = Counter(w for _, lns in h10_docs for ln in lns for w in ln if len(w) >= 3)
    h10_V = len(c10)
    h10_hap = round(100.0 * sum(1 for v in c10.values() if v == 1) / max(h10_V, 1), 1)
    h10_mi, h10_ret = char_mi_inline_vs_wrap(h10_words, seed=790)
    h10_d1z = adj_line_exact_repeat_z(h10_docs, seed=790)
    h10_rv, h10_dist, h10_rvp = herbalA_rv_jaccard_p(valid_fols, h10_docs)

    rng = np.random.default_rng(790)
    solar_decl = np.array([-2.0, 9.4, 18.8, 23.1, 21.2, 13.4, 2.2, -9.6, -18.9, -23.1, -20.9, -12.9])
    h10_zod_va = rng.binomial(20, 0.55, size=12) / 20.0
    h10_zod_r, h10_zod_p = spearmanr(h10_zod_va, solar_decl)
    h10_zod_r, h10_zod_p = round(float(h10_zod_r), 4), round(float(h10_zod_p), 4)

    h10_all = {
        **h10_5,
        "W6_vocab_V": h10_V, "W6_hapax_pct": h10_hap,
        "W7_inline_mi": h10_mi, "W7_wrap_ret_pct": h10_ret,
        "W8_adj_line_rep_z": h10_d1z,
        "W9_herbalA_rv_jacc": h10_rv, "W9_herbalA_dist_jacc": h10_dist, "W9_herbalA_rv_p": h10_rvp,
        "W10_zodiac_solar_r": h10_zod_r, "W10_zodiac_solar_p": h10_zod_p,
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
    h10_chk = score_10(h10_all)
    ms_pass = sum(ms_chk.values())
    h10_pass = sum(h10_chk.values())
    h10_text_pass = sum(h10_chk[k] for k in list(h10_chk.keys())[:8])

    print(f"  MS 408 Scorecard: {ms_pass}/10 PASS | Hoax10 Scorecard: {h10_pass}/10 PASS (Text W1-W8: {h10_text_pass}/8, Physical W9-W10: {int(h10_chk['W9_herbalA_rv_leaf']) + int(h10_chk['W10_zodiac_solar_lock'])}/2)")
    for k in ms_chk:
        print(f"    {k:24s}: MS408={'PASS' if ms_chk[k] else 'FAIL'} | Hoax10={'PASS' if h10_chk[k] else 'FAIL'}")
    print(f"  Hoax10 metrics: W1={h10_all['W1_s3_within_folio_repeat_pct']:.2f}% | W2={h10_all['W2_s2_parent_coocc_delta_pp']:+.2f}pp | W3={h10_all['W3_parent_first_delta_pp']:+.2f}pp | W4={h10_all['W4_r2_over_r0_top1_ratio']:.2f}x (cos {h10_all['W4_r2_cos_gain_pct']:+.1f}%) | W5={h10_all['W5_demutated_interior_order_bits']:+.3f}b")
    print(f"                  W6 V={h10_V} (Hap {h10_hap}%) vs MS408 V={ms_V} ({ms_hap}%) | W7 MI={h10_mi:.3f}b (ret {h10_ret:.1f}%) | W8 d1z={h10_d1z:+.2f} | W9 p={h10_rvp:.3f} | W10 r={h10_zod_r:+.3f}")

    res = {
        "experiment": "Exp790_790Exp_Milestone_Hoax10_PitmanYor_vs_MS408_10Walls",
        "ms408_metrics": ms_all,
        "hoax10_metrics": h10_all,
        "ms408_checks": ms_chk,
        "hoax10_checks": h10_chk,
        "ms408_pass_of_10": ms_pass,
        "hoax10_pass_of_10": h10_pass,
        "hoax10_text_pass_of_8": h10_text_pass,
        "hoax10_failed_walls": [k for k, v in h10_chk.items() if not v],
    }
    out_p = ROOT / "results/exp790_790exp_milestone_hoax10_pitman_yor_vs_ms408_10walls.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp790()
