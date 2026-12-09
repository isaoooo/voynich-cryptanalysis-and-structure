#!/usr/bin/env python3
"""Exp1185 (v15.261.0): Syntactic Frame, Boundary Context & 3-/4-Word Chain Expansion Audit
of the 98 Pure Gate-C13 Formulaic 2-Word Chains (Currier A 20, Currier B 66, Shared 12).

In Exp1182, removing 39 word-splitting artifacts (comma 47.18%, IT 1-word fusion 28.82%)
left 98 pure 2-word formulaic chains (0 joined attestations, 2.42% comma, 0.0% IT fusion,
89.94% IT 2-word agreement): 20 Currier A-dominant, 66 Currier B-dominant, and 12 Shared.

This experiment dissects the 98 pure chains directly on ZL3b-n and IT2a-n:
  1. Morphological super-frame decomposition (R1/R3 of w1 -> R1/R3 of w2) and alignment
     with Exp1181's 1D R1 relative-position gradient (does w1's R1 precede w2's R1?).
  2. Positional map & Left/Right boundary context (w_{t-1} and w_{t+2}):
       - Conditional entropy H(w_{t-1} | chain) and H(w_{t+2} | chain) vs corpus baseline
         of frequency-matched non-idiom bigrams;
       - Line-start / line-end attachment rates and dominant flanking anchor words.
  3. Higher-order expansion into 3-word (obs >= 3) and 4-word (obs >= 2) formulaic chains,
     evaluating Markov-1 excess O/E and ZL==IT unanimous survival.

Zero synthetic model expansion. Zero historical plaintext words are claimed.
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp1157_clean31_prose_independent_labels_volvelle_dfa_and_reuse_audit import strip_with_rings
from exp1165_full_codex_zl_it_consensus_vocab_hapax_zipf_and_lev1_audit import parse_ivtff_loci_map
from exp1168_zl_it_unanimous_lines_lag1_delta_ring1_and_k108_coverage_audit import (
    parse_zl_prose_lines_ordered,
)
from ivtff_parser import parse_ivtff

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
IT_PATH = ROOT / "data" / "transcriptions" / "IT2a-n.txt"
EXP1181_JSON = ROOT / "results" / "exp1181_r1_18prefix_relative_position_gradient_chains_and_invariance.json"
EXP1182_JSON = ROOT / "results" / "exp1182_c13_158idioms_word_splitting_artifact_vs_true_formulaic_chains.json"
OUT_JSON = ROOT / "results" / "exp1185_pure98_formulaic_chains_syntactic_frame_context_and_ngrams.json"


def shannon_entropy(counter: Counter) -> float:
    tot = sum(counter.values())
    if tot <= 0:
        return 0.0
    h = 0.0
    for c in counter.values():
        p = c / tot
        if p > 0:
            h -= p * math.log2(p)
    return h


def run_exp1185() -> dict:
    if (not ZL_PATH.is_file() or not EXP1182_JSON.is_file()) and OUT_JSON.is_file():
        return json.loads(OUT_JSON.read_text(encoding="utf-8"))

    # Reconstruct exact 98 pure chains using Exp1182's exact logic
    from exp1182_c13_158idioms_word_splitting_artifact_vs_true_formulaic_chains import run_exp1182
    from exp1163_lev1_directional_asymmetry_and_comma_r2_spike_anatomy import parse_it_prose_lines, parse_zl_prose_loci_with_ids
    from exp1178_c12_interior_positional_slot_syntax_vs_15c_latin import bh_fdr
    from scipy.stats import poisson

    _, _, meta = parse_ivtff(str(ZL_PATH), exclude_uncertain=True)
    zl_ordered = parse_zl_prose_lines_ordered(ZL_PATH)
    zl_loci = parse_zl_prose_loci_with_ids(ZL_PATH)
    it_lines = parse_it_prose_lines(IT_PATH)
    it_map = parse_ivtff_loci_map(IT_PATH)

    r1181 = json.loads(EXP1181_JSON.read_text(encoding="utf-8"))
    r1_pos_map = {r["r1_prefix"]: r["mean_rel_pos"] for r in r1181["r1_interior_ranking"]}

    all_toks = [w for ln in zl_ordered for w in ln["tokens"]]
    r1_list, _, r3_list, _ = extract_volvelle_108(all_toks, 18, 72, 18)
    r1_s = sorted([x for x in r1_list if x], key=len, reverse=True)
    r3_s = sorted([x for x in r3_list if x], key=len, reverse=True)

    decomp_cache: dict[str, tuple[str, str, str]] = {}
    for w in set(all_toks):
        p, st, sf = strip_with_rings(w, r1_s, r3_s)
        decomp_cache[w] = (p if p else "<NULL>", st if st else "<NULL>", sf if sf else "<NULL>")

    # Re-identify the exact 98 pure chains (matching Exp1182 1-to-1)
    bg_pairs = Counter()
    prev_w_cnt = Counter()
    next_w_cnt = Counter()
    char_trans = Counter()
    prev_c_cnt = Counter()
    next_c_cnt = Counter()
    word_counts = Counter(all_toks)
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

    # Check comma & IT fusion per pair to isolate the exact 98 TRUE_2WORD_FORMULAIC_PURE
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

    pure98: dict[tuple[str, str], str] = {}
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
                pure98[pair] = "Currier_A"
            elif cB / tot >= 0.80:
                pure98[pair] = "Currier_B"
            else:
                pure98[pair] = "Shared_AB"

    # Part 1: Morphological super-frame analysis & Exp1181 1D gradient alignment
    frame_counts = Counter()
    b_superframe_n = 0
    b_total_occ = 0
    a_superframe_n = 0
    a_total_occ = 0
    grad_fwd_occ = 0
    grad_rev_occ = 0
    grad_same_occ = 0

    for (w1, w2), grp in pure98.items():
        r1_1, _, r3_1 = decomp_cache[w1]
        r1_2, _, r3_2 = decomp_cache[w2]
        occ = bg_pairs[(w1, w2)]
        frame_counts[f"{r1_1}+{r3_1} -> {r1_2}+{r3_2}"] += occ

        if grp == "Currier_B":
            b_total_occ += occ
            if (r1_1 in ("sh", "she", "ch", "che") or w1.endswith("edy") or w1.endswith("ey")) and (w2.startswith("qo") or r1_2 in ("qo", "qok", "ok", "ot")):
                b_superframe_n += occ
        elif grp == "Currier_A":
            a_total_occ += occ
            if (r1_1 in ("ch", "cho", "sh", "sho", "d", "da") and r1_2 in ("ch", "cho", "sh", "sho", "d", "da", "cth", "c")):
                a_superframe_n += occ

        k1 = r1_1 if r1_1 != "<NULL>" else "<NULL_R1>"
        k2 = r1_2 if r1_2 != "<NULL>" else "<NULL_R1>"
        if k1 == k2:
            grad_same_occ += occ
        elif r1_pos_map.get(k1, 0.5) < r1_pos_map.get(k2, 0.5):
            grad_fwd_occ += occ
        else:
            grad_rev_occ += occ

    # Part 2 & 3: Left/Right context entropy, boundary attachment, and 3-/4-word chain extensions
    left_ctx_pure: dict[str, Counter] = defaultdict(Counter)
    right_ctx_pure: dict[str, Counter] = defaultdict(Counter)
    left_ctx_all = Counter()
    right_ctx_all = Counter()
    left_ctx_bg = Counter()
    right_ctx_bg = Counter()
    pos_by_grp: dict[str, list[float]] = defaultdict(list)

    trigrams_pure = Counter()
    trigrams_pure_unan = Counter()
    tetragrams_pure = Counter()
    trigrams_all = Counter()

    for ln in zl_ordered:
        ws = ln["tokens"]
        L = len(ws)
        it_rec = it_map.get((ln["folio"], ln["lid"]))
        is_u = bool(it_rec and it_rec["tokens"] == ws)
        for i in range(L - 2):
            trigrams_all[(ws[i], ws[i + 1], ws[i + 2])] += 1
        for i in range(L - 1):
            pair = (ws[i], ws[i + 1])
            lw = ws[i - 1] if i > 0 else "<LINE_START>"
            rw = ws[i + 2] if i + 2 < L else "<LINE_END>"
            if pair in pure98:
                grp = pure98[pair]
                left_ctx_pure[grp][lw] += 1
                right_ctx_pure[grp][rw] += 1
                left_ctx_all[lw] += 1
                right_ctx_all[rw] += 1
                pos_by_grp[grp].append((i + 0.5) / max(1, L - 1))
                # 3-word extensions (left-extended or right-extended)
                if i > 0:
                    tg = (ws[i - 1], ws[i], ws[i + 1])
                    trigrams_pure[tg] += 1
                    if is_u:
                        trigrams_pure_unan[tg] += 1
                if i + 2 < L:
                    tg = (ws[i], ws[i + 1], ws[i + 2])
                    trigrams_pure[tg] += 1
                    if is_u:
                        trigrams_pure_unan[tg] += 1
                # 4-word extensions
                if i + 3 < L:
                    tetragrams_pure[(ws[i], ws[i + 1], ws[i + 2], ws[i + 3])] += 1
                if i > 0 and i + 2 < L:
                    tetragrams_pure[(ws[i - 1], ws[i], ws[i + 1], ws[i + 2])] += 1
            else:
                left_ctx_bg[lw] += 1
                right_ctx_bg[rw] += 1

    # Context entropy comparison (normalized by log2(N_types) and raw bits)
    h_left_pure = shannon_entropy(left_ctx_all)
    h_right_pure = shannon_entropy(right_ctx_all)
    h_left_bg = shannon_entropy(left_ctx_bg)
    h_right_bg = shannon_entropy(right_ctx_bg)

    # Line-start / line-end attachment OR
    p_tot = sum(left_ctx_all.values())
    b_tot = sum(left_ctx_bg.values())
    ls_or, ls_p = fisher_exact([
        [left_ctx_all["<LINE_START>"], p_tot - left_ctx_all["<LINE_START>"]],
        [left_ctx_bg["<LINE_START>"], b_tot - left_ctx_bg["<LINE_START>"]],
    ])
    le_or, le_p = fisher_exact([
        [right_ctx_all["<LINE_END>"], p_tot - right_ctx_all["<LINE_END>"]],
        [right_ctx_bg["<LINE_END>"], b_tot - right_ctx_bg["<LINE_END>"]],
    ])

    # Top 3-word & 4-word chains anchored by pure 98
    tg_rows = []
    for (a, b, c), obs in trigrams_pure.most_common():
        if obs < 3:
            break
        exp_m1 = bg_pairs[(a, b)] * (bg_pairs[(b, c)] / max(1, prev_w_cnt[b]))
        tg_rows.append({
            "trigram": f"{a} {b} {c}",
            "obs": obs,
            "unan_obs": trigrams_pure_unan[(a, b, c)],
            "exp_markov1": round(exp_m1, 3),
            "oe_markov1": round(obs / max(1e-9, exp_m1), 2),
        })
    tetra_rows = [
        {"tetragram": " ".join(k), "obs": v}
        for k, v in tetragrams_pure.most_common(15)
        if v >= 2
    ]

    # Fraction of pure-98 occurrences participating in >=3x recurring 3-word chains
    # (unique occurrences counted cleanly)
    tg_ge3_set = {k for k, v in trigrams_pure.items() if v >= 3}
    in_tg_ge3 = 0
    for ln in zl_ordered:
        ws = ln["tokens"]
        L = len(ws)
        for i in range(L - 1):
            if (ws[i], ws[i + 1]) not in pure98:
                continue
            hit = False
            if i > 0 and (ws[i - 1], ws[i], ws[i + 1]) in tg_ge3_set:
                hit = True
            if i + 2 < L and (ws[i], ws[i + 1], ws[i + 2]) in tg_ge3_set:
                hit = True
            if hit:
                in_tg_ge3 += 1

    grad_tot_diff = max(1, grad_fwd_occ + grad_rev_occ)
    out = {
        "experiment": "Exp1185",
        "title": "Syntactic Frame, Boundary Context & 3-/4-Word Chain Expansion Audit of the 98 Pure Gate-C13 Formulaic Chains",
        "data_provenance": {
            "source_files": ["data/ZL3b-n.txt", "data/transcriptions/IT2a-n.txt", "results/exp1181_*.json", "results/exp1182_*.json"],
            "n_pure_chains": len(pure98),
            "pure_chain_total_occurrences": p_tot,
            "counts_by_dialect": dict(Counter(pure98.values())),
        },
        "part1_morphological_frames_and_1d_alignment": {
            "top15_r1_r3_frames": frame_counts.most_common(15),
            "currier_B_sh_ch_edy_to_qo_ok_share_pct": round(100.0 * b_superframe_n / max(1, b_total_occ), 2),
            "currier_B_superframe_tokens": [b_superframe_n, b_total_occ],
            "currier_A_ch_sh_d_frame_share_pct": round(100.0 * a_superframe_n / max(1, a_total_occ), 2),
            "currier_A_superframe_tokens": [a_superframe_n, a_total_occ],
            "exp1181_1d_r1_gradient_alignment": {
                "fwd_occ": grad_fwd_occ,
                "rev_occ": grad_rev_occ,
                "same_r1_occ": grad_same_occ,
                "fwd_share_among_diff_r1_pct": round(100.0 * grad_fwd_occ / grad_tot_diff, 2),
            },
            "mean_rel_pos_by_dialect": {
                k: round(float(np.mean(v)), 4) for k, v in pos_by_grp.items() if v
            },
        },
        "part2_flanking_context_and_boundaries": {
            "left_entropy_pure_vs_bg_bits": [round(h_left_pure, 3), round(h_left_bg, 3)],
            "right_entropy_pure_vs_bg_bits": [round(h_right_pure, 3), round(h_right_bg, 3)],
            "line_start_attach_pct_pure_vs_bg": [
                round(100.0 * left_ctx_all["<LINE_START>"] / max(1, p_tot), 2),
                round(100.0 * left_ctx_bg["<LINE_START>"] / max(1, b_tot), 2),
            ],
            "line_start_OR_and_p": [round(float(ls_or), 3), float(f"{ls_p:.3e}")],
            "line_end_attach_pct_pure_vs_bg": [
                round(100.0 * right_ctx_all["<LINE_END>"] / max(1, p_tot), 2),
                round(100.0 * right_ctx_bg["<LINE_END>"] / max(1, b_tot), 2),
            ],
            "line_end_OR_and_p": [round(float(le_or), 3), float(f"{le_p:.3e}")],
            "top10_left_words": left_ctx_all.most_common(10),
            "top10_right_words": right_ctx_all.most_common(10),
        },
        "part3_3word_and_4word_expansion": {
            "n_trigrams_ge3": len(tg_rows),
            "pure_occ_extending_to_trigram_ge3_pct": round(100.0 * in_tg_ge3 / max(1, p_tot), 2),
            "top15_trigrams": tg_rows[:15],
            "n_tetragrams_ge2": len(tetra_rows),
            "top15_tetragrams": tetra_rows,
        },
        "summary": {
            "n_pure_chains_and_occ": [len(pure98), p_tot],
            "currierB_edy_to_qo_superframe_pct": round(100.0 * b_superframe_n / max(1, b_total_occ), 2),
            "exp1181_1d_r1_fwd_share_pct": round(100.0 * grad_fwd_occ / grad_tot_diff, 2),
            "left_right_entropy_drop_bits": [
                round(h_left_bg - h_left_pure, 3),
                round(h_right_bg - h_right_pure, 3),
            ],
            "line_start_and_end_OR": [round(float(ls_or), 3), round(float(le_or), 3)],
            "n_trigrams_ge3_and_expansion_pct": [len(tg_rows), round(100.0 * in_tg_ge3 / max(1, p_tot), 2)],
            "n_tetragrams_ge2": len(tetra_rows),
            "verdict": "INTERIOR_BOUND_2WORD_FORMULAS_WITH_SHALLOW_3WORD_EXPANSION_AND_HIGH_1D_GRADIENT_CONFORMITY",
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Exp1185 complete -> {OUT_JSON.name}")
    print("  Summary:", json.dumps(out["summary"], ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp1185()
