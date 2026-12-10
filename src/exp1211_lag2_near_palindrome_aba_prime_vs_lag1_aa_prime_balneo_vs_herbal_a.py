#!/usr/bin/env python3
"""
Exp1211 — Direct Dissection of Lag=2 Near-Palindromes (A-B-A', Lev(A,A')==1)
vs Lag=1 Adjacent Near-Repeats (A-A') Across Balneo_Q13 and Herbal_A.

Prior-Experiment Content Verification Gate (Delta vs Exp1158/1160/1163/1208/1210):
  - Exp1158/1160/1163 analyzed lag=1 adjacent Lev=1 pairs only; Exp1208 analyzed exact
    A-B-A palindromes only; Exp1210 discovered the dialect/section split where Herbal_A
    bursts at lag=1 (z=+5.78) while Balneo_Q13 suppresses lag=1 (z=-1.65) and peaks at
    lag=2 (z=+2.95).
  - Exp1211 newly dissects lag=2 near-palindromes A-B-A' (Lev(A,A')==1, A!=A', A!=B, A'!=B):
    1. Part 1: Full-codex, ZL==IT, Currier A/B, Balneo_Q13, Herbal_A, Stars_Q20 counts,
       rates, and 300x within-line shuffle z-scores for A-B-A' vs A-A'.
    2. Part 2: Direct structural comparison of Balneo_Q13 A-B-A' vs exact A-B-A vs
       Herbal_A A-A' across intervening word B slot symmetry, R1/R2/R3/boundary edit-slot
       profiles, left-to-right length/suffix directionality, and paragraph co-occurrence.

Zero historical plaintext words are claimed.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import chi2_contingency, fisher_exact, mannwhitneyu, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp1157_clean31_prose_independent_labels_volvelle_dfa_and_reuse_audit import strip_with_rings
from exp1165_full_codex_zl_it_consensus_vocab_hapax_zipf_and_lev1_audit import parse_ivtff_loci_map
from exp1168_zl_it_unanimous_lines_lag1_delta_ring1_and_k108_coverage_audit import parse_zl_prose_lines_ordered
from exp1202_stars_q20_h3_folio_y_qot_ot_drop_recto_verso_and_cross_section import classify_section_full
from ivtff_parser import parse_ivtff

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
IT_PATH = ROOT / "data" / "transcriptions" / "IT2a-n.txt"
OUT_PATH = ROOT / "results" / "exp1211_lag2_near_palindrome_aba_prime_vs_lag1_aa_prime_balneo_vs_herbal_a.json"


def is_lev1(a: str, b: str) -> bool:
    la, lb = len(a), len(b)
    if abs(la - lb) > 1 or a == b:
        return False
    if la == lb:
        diffs = 0
        for ca, cb in zip(a, b):
            if ca != cb:
                diffs += 1
                if diffs > 1:
                    return False
        return diffs == 1
    if la > lb:
        a, b = b, a
        la, lb = lb, la
    i = j = diffs = 0
    while i < la and j < lb:
        if a[i] == b[j]:
            i += 1
            j += 1
        else:
            diffs += 1
            if diffs > 1:
                return False
            j += 1
    return True


def classify_edit_slot(w1: str, w2: str, split_cache: dict, p_set, s_set) -> str:
    if w1 not in split_cache:
        split_cache[w1] = strip_with_rings(w1, p_set, s_set)
    if w2 not in split_cache:
        split_cache[w2] = strip_with_rings(w2, p_set, s_set)
    p1, r1, s1 = split_cache[w1]
    p2, r2, s2 = split_cache[w2]
    dp = p1 != p2
    dr = r1 != r2
    ds = s1 != s2
    if dp and not dr and not ds:
        return "R1_prefix_only"
    if ds and not dp and not dr:
        return "R3_suffix_only"
    if dr and not dp and not ds:
        return "R2_root_only"
    return "boundary_or_multi"


def r1_pos_map(lines: list[dict], split_cache: dict, p_set, s_set) -> dict[str, float]:
    pos_by_r1 = defaultdict(list)
    for ln in lines:
        toks = ln["tokens"]
        L = len(toks)
        if L < 3:
            continue
        for i in range(1, L - 1):
            w = toks[i]
            if w not in split_cache:
                split_cache[w] = strip_with_rings(w, p_set, s_set)
            r1 = split_cache[w][0] or "NONE"
            pos_by_r1[r1].append(i / (L - 1))
    return {k: float(np.mean(v)) for k, v in pos_by_r1.items() if len(v) >= 20}


def eval_group_patterns(lines: list[dict], rng: np.random.Generator, n_shuf: int = 300) -> dict:
    obs_aba_p = 0
    obs_aa_p = 0
    obs_aba_ex = 0
    n_lag1 = 0
    n_lag2 = 0
    for ln in lines:
        toks = ln["tokens"]
        L = len(toks)
        for i in range(L - 1):
            n_lag1 += 1
            if is_lev1(toks[i], toks[i + 1]):
                obs_aa_p += 1
        for i in range(L - 2):
            n_lag2 += 1
            a, b, c = toks[i], toks[i + 1], toks[i + 2]
            if a == c and a != b:
                obs_aba_ex += 1
            elif a != b and c != b and is_lev1(a, c):
                obs_aba_p += 1

    null_aba_p = np.zeros(n_shuf, dtype=float)
    null_aa_p = np.zeros(n_shuf, dtype=float)
    tok_lists = [ln["tokens"] for ln in lines if len(ln["tokens"]) >= 2]
    for s in range(n_shuf):
        c1 = 0
        c2 = 0
        for toks in tok_lists:
            arr = list(toks)
            rng.shuffle(arr)
            L = len(arr)
            for i in range(L - 1):
                if is_lev1(arr[i], arr[i + 1]):
                    c1 += 1
            for i in range(L - 2):
                a, b, c = arr[i], arr[i + 1], arr[i + 2]
                if a != b and c != b and is_lev1(a, c):
                    c2 += 1
        null_aa_p[s] = c1
        null_aba_p[s] = c2

    def stat_block(obs, null_arr, denom):
        m = float(np.mean(null_arr))
        sd = float(np.std(null_arr, ddof=1)) if np.std(null_arr) > 0 else 1e-9
        z = (obs - m) / sd
        oe = obs / m if m > 0 else 0.0
        rate = 1000.0 * obs / denom if denom > 0 else 0.0
        return {
            "obs": int(obs),
            "denom": int(denom),
            "rate_per_1k": round(rate, 3),
            "null_mean": round(m, 2),
            "oe": round(oe, 4),
            "z": round(float(z), 3),
        }

    return {
        "n_lines": len(lines),
        "lag1_AA_prime": stat_block(obs_aa_p, null_aa_p, n_lag1),
        "lag2_ABA_prime": stat_block(obs_aba_p, null_aba_p, n_lag2),
        "lag2_exact_ABA_obs": int(obs_aba_ex),
    }


def dissect_subset(lines: list[dict], split_cache: dict, p_set, s_set, r1_pos: dict[str, float]) -> dict:
    aba_prime_recs = []
    aa_prime_recs = []
    exact_aba_paras = set()
    aba_prime_paras = set()
    aa_prime_paras = set()
    all_paras = set()

    for ln in lines:
        toks = ln["tokens"]
        L = len(toks)
        pid = (ln["folio"], ln["para_id"])
        all_paras.add(pid)
        for i in range(L - 1):
            a, b = toks[i], toks[i + 1]
            if is_lev1(a, b):
                aa_prime_paras.add(pid)
                slot = classify_edit_slot(a, b, split_cache, p_set, s_set)
                aa_prime_recs.append((a, b, slot, len(b) - len(a)))
        for i in range(L - 2):
            a, b, c = toks[i], toks[i + 1], toks[i + 2]
            if a == c and a != b:
                exact_aba_paras.add(pid)
            elif a != b and c != b and is_lev1(a, c):
                aba_prime_paras.add(pid)
                slot = classify_edit_slot(a, c, split_cache, p_set, s_set)
                r1a = split_cache[a][0] or "NONE"
                r1b = split_cache[b][0] or "NONE"
                r1c = split_cache[c][0] or "NONE"
                aba_prime_recs.append((a, b, c, slot, len(c) - len(a), r1a, r1b, r1c))

    slot_cats = ["R1_prefix_only", "R3_suffix_only", "R2_root_only", "boundary_or_multi"]
    aba_slots = Counter(r[3] for r in aba_prime_recs)
    aa_slots = Counter(r[2] for r in aa_prime_recs)

    # Intervening B role in A-B-A'
    front_A_back_B = 0
    back_A_front_B = 0
    same_r1_AB = 0
    len_A_list, len_B_list, len_Ap_list, dlen_list = [], [], [], []
    r1_triples = Counter()
    word_pairs = Counter()
    for a, b, c, slot, dlen, r1a, r1b, r1c in aba_prime_recs:
        len_A_list.append(len(a))
        len_B_list.append(len(b))
        len_Ap_list.append(len(c))
        dlen_list.append(dlen)
        if r1a == r1b:
            same_r1_AB += 1
        pa = r1_pos.get(r1a, 0.5)
        pb = r1_pos.get(r1b, 0.5)
        if pa < pb - 0.02:
            front_A_back_B += 1
        elif pa > pb + 0.02:
            back_A_front_B += 1
        r1_triples[f"{r1a}->{r1b}->{r1c}"] += 1
        word_pairs[f"{a} -> {c}"] += 1

    # Directionality test: len(A') - len(A)
    nz_dlen = [d for d in dlen_list if d != 0]
    n_longer = sum(1 for d in nz_dlen if d > 0)
    n_shorter = sum(1 for d in nz_dlen if d < 0)
    if len(nz_dlen) >= 6:
        _, dir_p = wilcoxon(nz_dlen)
    else:
        dir_p = 1.0

    # Length diff len(B) - mean(len(A), len(A'))
    if aba_prime_recs:
        outer_lens = [0.5 * (la + lc) for la, lc in zip(len_A_list, len_Ap_list)]
        _, len_B_vs_outer_p = mannwhitneyu(len_B_list, outer_lens, alternative="two-sided")
    else:
        len_B_vs_outer_p = 1.0

    # Paragraph co-occurrence: A-B-A' vs exact A-B-A
    both = len(aba_prime_paras & exact_aba_paras)
    only_abap = len(aba_prime_paras - exact_aba_paras)
    only_ex = len(exact_aba_paras - aba_prime_paras)
    neither = len(all_paras - (aba_prime_paras | exact_aba_paras))
    or_ex, p_ex = fisher_exact([[both, only_abap], [only_ex, neither]])

    # Paragraph co-occurrence: A-B-A' vs A-A'
    both_aa = len(aba_prime_paras & aa_prime_paras)
    only_abap2 = len(aba_prime_paras - aa_prime_paras)
    only_aa = len(aa_prime_paras - aba_prime_paras)
    neither2 = len(all_paras - (aba_prime_paras | aa_prime_paras))
    or_aa, p_aa = fisher_exact([[both_aa, only_abap2], [only_aa, neither2]])

    n_abap = len(aba_prime_recs)
    n_aap = len(aa_prime_recs)
    return {
        "n_aba_prime": n_abap,
        "n_aa_prime": n_aap,
        "aba_prime_slot_counts": {k: int(aba_slots[k]) for k in slot_cats},
        "aba_prime_slot_pct": {k: round(100.0 * aba_slots[k] / n_abap, 2) if n_abap else 0.0 for k in slot_cats},
        "aa_prime_slot_counts": {k: int(aa_slots[k]) for k in slot_cats},
        "aa_prime_slot_pct": {k: round(100.0 * aa_slots[k] / n_aap, 2) if n_aap else 0.0 for k in slot_cats},
        "intervening_B_symmetry": {
            "front_A_back_B": int(front_A_back_B),
            "back_A_front_B": int(back_A_front_B),
            "same_r1_AB_pct": round(100.0 * same_r1_AB / n_abap, 2) if n_abap else 0.0,
            "mean_len_A": round(float(np.mean(len_A_list)), 3) if n_abap else 0.0,
            "mean_len_B": round(float(np.mean(len_B_list)), 3) if n_abap else 0.0,
            "mean_len_Ap": round(float(np.mean(len_Ap_list)), 3) if n_abap else 0.0,
            "len_B_vs_outer_mw_p": float(len_B_vs_outer_p),
        },
        "directionality_A_to_Ap": {
            "mean_dlen_Ap_minus_A": round(float(np.mean(dlen_list)), 4) if n_abap else 0.0,
            "n_longer_vs_shorter": [int(n_longer), int(n_shorter)],
            "longer_pct_of_len_changing": round(100.0 * n_longer / len(nz_dlen), 2) if nz_dlen else 50.0,
            "wilcoxon_p": float(dir_p),
        },
        "para_cooccurrence_with_exact_ABA": {
            "n_paras": len(all_paras),
            "table_both_abap_ex_neither": [int(both), int(only_abap), int(only_ex), int(neither)],
            "or": round(float(or_ex), 4) if np.isfinite(or_ex) else None,
            "fisher_p": float(p_ex),
        },
        "para_cooccurrence_with_AA_prime": {
            "table_both_abap_aa_neither": [int(both_aa), int(only_abap2), int(only_aa), int(neither2)],
            "or": round(float(or_aa), 4) if np.isfinite(or_aa) else None,
            "fisher_p": float(p_aa),
        },
        "top8_r1_triples": r1_triples.most_common(8),
        "top8_A_to_Ap_pairs": word_pairs.most_common(8),
    }


def run_exp1211() -> dict:
    _, _, zl_meta = parse_ivtff(str(ZL_PATH), exclude_uncertain=True)
    lines = parse_zl_prose_lines_ordered(ZL_PATH)
    it_map = parse_ivtff_loci_map(IT_PATH)

    unanimous_lines = []
    for ln in lines:
        key = (ln["folio"], ln["lid"])
        if key in it_map and it_map[key]["tokens"] == ln["tokens"]:
            unanimous_lines.append(ln)

    all_toks = [w for ln in lines for w in ln["tokens"]]
    r1_raw, _, r3_raw, _ = extract_volvelle_108(all_toks, 18, 72, 18)
    p_set = sorted(r1_raw, key=len, reverse=True)
    s_set = sorted(r3_raw, key=len, reverse=True)
    split_cache = {}
    r1_pos = r1_pos_map(lines, split_cache, p_set, s_set)

    groups = {
        "MS408_Full_Prose": lines,
        "ZL_IT_Unanimous": unanimous_lines,
        "Currier_A": [ln for ln in lines if zl_meta.get(ln["folio"], {}).get("L") == "A"],
        "Currier_B": [ln for ln in lines if zl_meta.get(ln["folio"], {}).get("L") == "B"],
        "Balneo_Q13": [ln for ln in lines if classify_section_full(zl_meta.get(ln["folio"], {}).get("L", "?"), zl_meta.get(ln["folio"], {}).get("I", "?")) == "Balneo_Q13"],
        "Herbal_A": [ln for ln in lines if classify_section_full(zl_meta.get(ln["folio"], {}).get("L", "?"), zl_meta.get(ln["folio"], {}).get("I", "?")) == "Herbal_A"],
        "Stars_Q20": [ln for ln in lines if classify_section_full(zl_meta.get(ln["folio"], {}).get("L", "?"), zl_meta.get(ln["folio"], {}).get("I", "?")) == "Stars_Q20"],
    }

    rng = np.random.default_rng(1211)
    part1 = {}
    for gname, glines in groups.items():
        part1[gname] = eval_group_patterns(glines, rng, n_shuf=300)

    part2 = {}
    for gname in ["MS408_Full_Prose", "ZL_IT_Unanimous", "Balneo_Q13", "Herbal_A", "Stars_Q20"]:
        part2[gname] = dissect_subset(groups[gname], split_cache, p_set, s_set, r1_pos)

    # Direct statistical comparison: Balneo_Q13 A-B-A' edit-slot distribution vs Herbal_A A-A' edit-slot distribution
    slot_cats = ["R1_prefix_only", "R3_suffix_only", "R2_root_only", "boundary_or_multi"]
    bal_abap = [part2["Balneo_Q13"]["aba_prime_slot_counts"][k] for k in slot_cats]
    her_aap = [part2["Herbal_A"]["aa_prime_slot_counts"][k] for k in slot_cats]
    chi2_val, chi2_p, _, _ = chi2_contingency([bal_abap, her_aap])

    # R3_suffix_only share in Balneo A-B-A' vs Herbal_A A-A'
    bal_r3 = part2["Balneo_Q13"]["aba_prime_slot_counts"]["R3_suffix_only"]
    bal_non_r3 = part2["Balneo_Q13"]["n_aba_prime"] - bal_r3
    her_r3 = part2["Herbal_A"]["aa_prime_slot_counts"]["R3_suffix_only"]
    her_non_r3 = part2["Herbal_A"]["n_aa_prime"] - her_r3
    r3_or, r3_p = fisher_exact([[bal_r3, bal_non_r3], [her_r3, her_non_r3]])

    res = {
        "experiment": "Exp1211",
        "title": "Direct Dissection of Lag=2 Near-Palindromes (A-B-A', Lev(A,A')==1) vs Lag=1 Adjacent Near-Repeats (A-A') Across Balneo_Q13 and Herbal_A",
        "delta_vs_prior_exp1158_1160_1163_1208_1210": (
            "Exp1158/1160/1163 studied lag=1 adjacent Lev=1 only and Exp1208 studied exact A-B-A only; "
            "Exp1211 newly dissects lag=2 near-palindromes A-B-A' (intervening B, R1/R2/R3 edit slots, "
            "length/suffix directionality, and paragraph co-occurrence) against Herbal_A lag=1 A-A'."
        ),
        "part1_lag1_aa_prime_vs_lag2_aba_prime_rates": part1,
        "part2_structural_dissection": part2,
        "part3_balneo_abap_vs_herbal_aap_slot_test": {
            "slot_categories": slot_cats,
            "balneo_q13_aba_prime_counts": bal_abap,
            "herbal_a_aa_prime_counts": her_aap,
            "chi2_stat_p": [round(float(chi2_val), 4), float(chi2_p)],
            "r3_suffix_only_balneo_abap_pct_vs_herbal_aap_pct": [
                part2["Balneo_Q13"]["aba_prime_slot_pct"]["R3_suffix_only"],
                part2["Herbal_A"]["aa_prime_slot_pct"]["R3_suffix_only"],
            ],
            "r3_suffix_only_fisher_or_p": [round(float(r3_or), 4), float(r3_p)],
        },
        "summary": {
            "balneo_q13_lag2_abap_rate_and_z": [
                part1["Balneo_Q13"]["lag2_ABA_prime"]["rate_per_1k"],
                part1["Balneo_Q13"]["lag2_ABA_prime"]["z"],
            ],
            "balneo_q13_lag1_aap_rate_and_z": [
                part1["Balneo_Q13"]["lag1_AA_prime"]["rate_per_1k"],
                part1["Balneo_Q13"]["lag1_AA_prime"]["z"],
            ],
            "herbal_a_lag1_aap_rate_and_z": [
                part1["Herbal_A"]["lag1_AA_prime"]["rate_per_1k"],
                part1["Herbal_A"]["lag1_AA_prime"]["z"],
            ],
            "herbal_a_lag2_abap_rate_and_z": [
                part1["Herbal_A"]["lag2_ABA_prime"]["rate_per_1k"],
                part1["Herbal_A"]["lag2_ABA_prime"]["z"],
            ],
            "balneo_abap_vs_herbal_aap_slot_chi2_p": [round(float(chi2_val), 4), float(chi2_p)],
            "balneo_abap_r3_pct_vs_herbal_aap_r3_pct_p": [
                part2["Balneo_Q13"]["aba_prime_slot_pct"]["R3_suffix_only"],
                part2["Herbal_A"]["aa_prime_slot_pct"]["R3_suffix_only"],
                float(r3_p),
            ],
            "balneo_abap_front_vs_back_B": [
                part2["Balneo_Q13"]["intervening_B_symmetry"]["front_A_back_B"],
                part2["Balneo_Q13"]["intervening_B_symmetry"]["back_A_front_B"],
            ],
            "ms408_abap_directionality_longer_pct_p": [
                part2["MS408_Full_Prose"]["directionality_A_to_Ap"]["longer_pct_of_len_changing"],
                part2["MS408_Full_Prose"]["directionality_A_to_Ap"]["wilcoxon_p"],
            ],
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_PATH.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
    return res


if __name__ == "__main__":
    out = run_exp1211()
    print(json.dumps(out["summary"], indent=2, ensure_ascii=False))
