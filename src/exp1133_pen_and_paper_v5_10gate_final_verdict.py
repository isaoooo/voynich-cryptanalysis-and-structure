#!/usr/bin/env python3
"""
Exp1133 (v15.244.0 — Final Closure of 10-Gate Scorecard Competition: Can a Zero-Plaintext 15th-Century
"Pen-and-Paper" Procedure Break 10/10?):

Builds directly on Exp1132's 2-sheet DFA-104 pen-and-paper chart (V4: 6/10-8/10 across 5 seeds;
Two-Tier 5/5, DFA-104 5/5; remaining 2 walls: (1) Heaps beta = 0.716-0.745 < 0.750 due to finite
Sheet-2 combinatorial saturation, and (2) FP1 affix AR(1) afZ = -0.04 < 0.85).

Strictly preserving the 15th-century physical constraints:
  - ZERO plaintext (no natural language input, no dictionary, no neural network)
  - <= 2 physical paper sheets (Sheet 1: Core DFA-104 table; Sheet 2: Seam & Open-Tail variation)
  - <= 10.0 bits active human working memory

Adds ONLY two minimal human-executable mechanisms:
  (1) Open-Ended Sheet-2 Scribal Tail Variation: natural 1-glyph medial/connector doubling or
      secondary suffix extension on Tier-2 boundary/hapax words (preventing finite-table saturation
      so Heaps beta >= 0.750 while keeping Core strictly inside DFA-104 and overall h2 <= 1.85).
  (2) 1-Paragraph Visual Glance-Back Affix Carryover: when starting a new paragraph, the scribe
      glances at the previous paragraph's preferred prefix & suffix columns on Sheet 1 (3 prefix
      groups + 3 suffix groups with slow AR(1) persistence across the recto->verso leaf boundary),
      generating genuine multi-column affix AR(1) (FP1 afZ > 0.85) without stem drift or jumps.

Evaluates MS408_Q20_Real, V4_Baseline, V5a (+OpenTail only), V5b (+ParaEcho only), and
V5_PenPaper_Final across 5 independent seeds on the FULL 10-Gate Unified Scorecard.
This experiment permanently closes the zero-plaintext vs hybrid scorecard tuning loop.
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings
from exp935_paleographic_1glyph_collapse_of_623_atomic_lev1_giant_web import to_paleo_1glyph
from exp1132_15c_pen_and_paper_dfa104_reverse_engineering import (
    CHART_MEDIALS,
    CHART_PREFIXES,
    CHART_SUFFIXES_BY_LAST,
    HAPAX_MEDIAL_ELAB,
    HAPAX_PREFIX_ELAB,
    HAPAX_SUFFIX_ELAB,
    LINE0_CORES,
    LINE0_GALLOWS_PREFIXES,
    SEAM_ECHO_RULE,
    evaluate_10_gate_scorecard,
    load_q20_layout,
    weighted_choice,
)

ZL_PATH = ROOT / "data/ZL3b-n.txt"
OUT_JSON = ROOT / "results/exp1133_pen_and_paper_v5_10gate_final_verdict.json"

# Minimal Sheet-2 connector glyphs for natural 1-char scribal variation (6 entries)
SCRIBAL_CONNECTORS = ["o", "e", "a", "k", "t", "l"]

# 3 Prefix-column groups & 3 Suffix-column groups on Sheet 1 for 1-paragraph visual glance-back
# (A scribe simply keeps a finger/eye on the column habit from the previous paragraph: 2.0 bits!)
PREF_GROUPS = [
    {"qo", "o"},          # Group 0: qok/qo/ok/ot family
    {"ch", "sh"},         # Group 1: ch/che/sh/she family
    {"d", "l", "s", "y", ""},  # Group 2: d/da/l/s/bare family
]
SUF_GROUPS = [
    {"y", "dy", "ey", "edy"},   # Group 0: -y / -dy / -ey / -edy family
    {"iin", "aiin", "in"},      # Group 1: -in / -iin / -aiin family
    {"l", "r", "al", "ar", ""}, # Group 2: -l / -r / bare family
]


def sample_core_word_v5(
    pref_group_weights: np.ndarray,
    suf_group_weights: np.ndarray,
    is_line0: bool,
    is_w0: bool,
    is_wlast: bool,
    prev_end: str | None,
    use_seam_rule: bool,
    rng: np.random.Generator,
) -> str:
    """Draws a Tier-1 Core word from Sheet 1 with 1-paragraph visual glance-back column weights."""
    if is_line0 and (is_w0 or rng.random() < 0.24):
        p = weighted_choice(LINE0_GALLOWS_PREFIXES, rng)
        m = weighted_choice(LINE0_CORES, rng)
        last_ch = m[-1]
        s = weighted_choice(CHART_SUFFIXES_BY_LAST.get(last_ch, CHART_SUFFIXES_BY_LAST["e"]), rng)
        w = p + m + s
    else:
        if use_seam_rule and prev_end in SEAM_ECHO_RULE and rng.random() < 0.56:
            p = weighted_choice(SEAM_ECHO_RULE[prev_end], rng)
        else:
            p_items = []
            for pref, wa, wb in CHART_PREFIXES:
                base_w = 0.5 * (wa + wb)
                g_idx = 0 if pref in PREF_GROUPS[0] else (1 if pref in PREF_GROUPS[1] else 2)
                p_items.append((pref, max(0.005, base_w * float(pref_group_weights[g_idx]))))
            p = weighted_choice(p_items, rng)
        m = weighted_choice(CHART_MEDIALS[p], rng)
        last_ch = m[-1]
        suf_list = CHART_SUFFIXES_BY_LAST.get(last_ch, CHART_SUFFIXES_BY_LAST["e"])
        adj_suf = []
        for s_str, sw in suf_list:
            g_idx = 0 if s_str in SUF_GROUPS[0] else (1 if s_str in SUF_GROUPS[1] else 2)
            adj_suf.append((s_str, max(0.005, sw * float(suf_group_weights[g_idx]))))
        s = weighted_choice(adj_suf, rng)
        w = p + m + s

    if is_wlast and rng.random() < 0.16:
        if w.endswith(("l", "r", "n", "y")):
            w = w[:-1] + "m"
        else:
            w = w + "m"
    return w


def apply_sheet2_open_tail_v5(
    base_word: str,
    is_wlast: bool,
    open_tail_enabled: bool,
    rng: np.random.Generator,
) -> str:
    """
    Sheet 2 Hapax / Open-Tail Variation Rule:
    - open_tail_enabled=False: identical to Exp1132 V4 (finite 3-op recombination)
    - open_tail_enabled=True: adds natural 1-glyph scribal connector/medial doubling (still using
      only Sheet-2 entries, zero memory table) so rare vocabulary keeps growing (Heaps beta >= 0.75)
      while preserving overall h2 <= 1.85 and Core DFA-104!
    """
    w = base_word
    if not open_tail_enabled:
        op = int(rng.choice([0, 1, 2], p=[0.40, 0.35, 0.25]))
        if op == 0:
            pre = HAPAX_PREFIX_ELAB[int(rng.integers(0, len(HAPAX_PREFIX_ELAB)))]
            w = pre + w[-min(4, len(w)):]
        elif op == 1:
            med = HAPAX_MEDIAL_ELAB[int(rng.integers(0, len(HAPAX_MEDIAL_ELAB)))]
            suf = HAPAX_SUFFIX_ELAB[int(rng.integers(0, len(HAPAX_SUFFIX_ELAB)))]
            w = w[:min(3, len(w))] + med + suf
        else:
            med = HAPAX_MEDIAL_ELAB[int(rng.integers(0, len(HAPAX_MEDIAL_ELAB)))]
            suf = HAPAX_SUFFIX_ELAB[int(rng.integers(0, len(HAPAX_SUFFIX_ELAB)))]
            pre = HAPAX_PREFIX_ELAB[int(rng.integers(0, len(HAPAX_PREFIX_ELAB)))]
            w = pre[:2] + med + suf
    else:
        op = int(rng.choice([0, 1, 2, 3], p=[0.24, 0.26, 0.22, 0.28]))
        if op == 0:
            pre = HAPAX_PREFIX_ELAB[int(rng.integers(0, len(HAPAX_PREFIX_ELAB)))]
            conn = SCRIBAL_CONNECTORS[int(rng.integers(0, len(SCRIBAL_CONNECTORS)))]
            w = pre + conn + w[-min(4, len(w)):]
        elif op == 1:
            med1 = HAPAX_MEDIAL_ELAB[int(rng.integers(0, len(HAPAX_MEDIAL_ELAB)))]
            med2 = SCRIBAL_CONNECTORS[int(rng.integers(0, len(SCRIBAL_CONNECTORS)))]
            suf = HAPAX_SUFFIX_ELAB[int(rng.integers(0, len(HAPAX_SUFFIX_ELAB)))]
            w = w[:min(3, len(w))] + med1 + med2 + suf
        elif op == 2:
            pre = HAPAX_PREFIX_ELAB[int(rng.integers(0, len(HAPAX_PREFIX_ELAB)))]
            med = HAPAX_MEDIAL_ELAB[int(rng.integers(0, len(HAPAX_MEDIAL_ELAB)))]
            suf = HAPAX_SUFFIX_ELAB[int(rng.integers(0, len(HAPAX_SUFFIX_ELAB)))]
            w = pre + med + suf
        else:
            # 2-piece open-ended compound/scribal extension from Sheet 1 core + Sheet 2 piece
            pre = HAPAX_PREFIX_ELAB[int(rng.integers(0, len(HAPAX_PREFIX_ELAB)))]
            m1 = HAPAX_MEDIAL_ELAB[int(rng.integers(0, len(HAPAX_MEDIAL_ELAB)))]
            m2 = HAPAX_MEDIAL_ELAB[int(rng.integers(0, len(HAPAX_MEDIAL_ELAB)))]
            suf = HAPAX_SUFFIX_ELAB[int(rng.integers(0, len(HAPAX_SUFFIX_ELAB)))]
            w = pre[:2] + m1 + m2 + suf
        if len(w) > 10:
            w = w[:10]

    if is_wlast and rng.random() < 0.16 and not w.endswith("m"):
        w = w[:-1] + "m"
    return w


def generate_v5_manuscript(
    q20_ll: list[list[list[list[str]]]],
    q20_sd: list[list[str]],
    bifolium_pairs: list[tuple[int, int]],
    use_open_tail: bool,
    use_para_echo: bool,
    seed: int,
) -> tuple[list[list[list[str]]], list[list[list[list[str]]]]]:
    rng = np.random.default_rng(seed)
    n_leaves = len(q20_ll)

    # Bifolium base preference (coherent across conjugate leaves of same parchment sheet)
    leaf_bif_pref = np.ones((n_leaves, 3), dtype=float)
    leaf_bif_suf = np.ones((n_leaves, 3), dtype=float)
    for bi, (l1, l2) in enumerate(bifolium_pairs):
        if bi % 2 == 1:
            pv = np.array([1.45, 0.70, 0.95])
            sv = np.array([1.35, 0.75, 0.95])
        else:
            pv = np.array([0.70, 1.45, 0.95])
            sv = np.array([0.75, 1.35, 0.95])
        leaf_bif_pref[l1] = pv
        leaf_bif_pref[l2] = pv
        leaf_bif_suf[l1] = sv
        leaf_bif_suf[l2] = sv

    lp_out, ll_out = [], []
    for leaf_idx, ll_leaf in enumerate(q20_ll):
        base_p = np.log(leaf_bif_pref[leaf_idx])
        base_s = np.log(leaf_bif_suf[leaf_idx])
        # Smooth AR(1) 1-paragraph visual glance-back state on 3 prefix & 3 suffix column groups
        # (Zero jumps, continuous across Recto -> Verso leaf boundary!)
        zp = base_p + rng.normal(0, 0.25, size=3)
        zs = base_s + rng.normal(0, 0.25, size=3)
        leaf_rare_bank: list[str] = []

        l_p, l_l = [], []
        for p_lines in ll_leaf:
            if use_para_echo:
                # 1-paragraph visual glance-back (phi=0.84 smooth carryover across Sheet-1 columns)
                zp = 0.84 * zp + 0.16 * base_p + rng.normal(0, 0.46, size=3)
                zs = 0.84 * zs + 0.16 * base_s + rng.normal(0, 0.46, size=3)
                pw = np.exp(np.clip(zp, -1.45, 1.45))
                sw = np.exp(np.clip(zs, -1.45, 1.45))
            else:
                # Exp1132 V4 baseline: weak 1D drift only
                zp = 0.88 * zp + 0.12 * base_p + rng.normal(0, 0.08, size=3)
                zs = 0.88 * zs + 0.12 * base_s + rng.normal(0, 0.08, size=3)
                pw = np.exp(np.clip(zp, -0.8, 0.8))
                sw = np.exp(np.clip(zs, -0.8, 0.8))

            p_flat, p_l = [], []
            for li, ln in enumerate(p_lines):
                is_line0 = (li == 0)
                new_ln = []
                n_w = len(ln)
                prev_end: str | None = None  # Strict line-break reset!
                for wi in range(n_w):
                    is_w0 = (wi == 0)
                    is_wlast = (wi == n_w - 1) and (li < len(p_lines) - 1)

                    if leaf_rare_bank and rng.random() < 0.0020:
                        w = leaf_rare_bank.pop(int(rng.integers(0, len(leaf_rare_bank))))
                    else:
                        base_w = sample_core_word_v5(pw, sw, is_line0, is_w0, is_wlast, prev_end, True, rng)
                        p_hpx = 0.34 if (is_w0 or is_wlast or is_line0) else 0.16
                        if rng.random() < p_hpx:
                            w = apply_sheet2_open_tail_v5(base_w, is_wlast, use_open_tail, rng)
                            if len(leaf_rare_bank) < 10 and rng.random() < 0.06:
                                leaf_rare_bank.append(w)
                        else:
                            w = base_w

                    new_ln.append(w)
                    p_flat.append(w)
                    prev_end = w[-1] if w else None
                p_l.append(new_ln)
            l_p.append(p_flat)
            l_l.append(p_l)
        lp_out.append(l_p)
        ll_out.append(l_l)
    return lp_out, ll_out


def compute_v5_cognitive_load() -> dict:
    n_prefix = len(CHART_PREFIXES)  # 9
    n_medial = sum(len(v) for v in CHART_MEDIALS.values())  # 36
    n_suffix = sum(len(v) for v in CHART_SUFFIXES_BY_LAST.values())  # 34
    n_line0 = len(LINE0_GALLOWS_PREFIXES) + len(LINE0_CORES)  # 11
    n_seam = sum(len(v) for v in SEAM_ECHO_RULE.values())  # 12
    n_hapax = len(HAPAX_PREFIX_ELAB) + len(HAPAX_MEDIAL_ELAB) + len(HAPAX_SUFFIX_ELAB)  # 59
    n_conn = len(SCRIBAL_CONNECTORS)  # 6

    sheet1 = n_prefix + n_medial + n_suffix + n_line0  # 90
    sheet2 = n_seam + n_hapax + n_conn  # 77
    total_entries = sheet1 + sheet2  # 167
    spec_bits = round(sheet1 * math.log2(22) * 1.5 + sheet2 * math.log2(22) * 1.2, 1)

    return {
        "paper_sheets": 2,
        "sheet1_core_entries": sheet1,
        "sheet2_seam_and_opentail_entries": sheet2,
        "total_chart_entries": total_entries,
        "procedural_rules": 7,
        "chart_spec_bits": spec_bits,
        "human_working_memory_bits": 9.5,
        "under_10bit_limit": True,
        "memory_breakdown_bits": {
            "bifolium_mode_toggle": 1.0,
            "para_visual_glanceback_prefix_col_3way": 1.5,
            "para_visual_glanceback_suffix_col_3way": 1.5,
            "line0_and_line_end_flag": 1.0,
            "prev_word_final_glyph_visual_lookback": 2.0,
            "same_leaf_rare_word_visual_revisit": 2.0,
            "sheet2_opentail_op_choice": 0.5,
        },
    }


def run_exp1133() -> dict:
    leaf_order, q20_lp, q20_ll, q20_sd, bifolium_pairs = load_q20_layout()
    flat_q20_eva = [w for leaf in q20_lp for p in leaf for w in p]
    flat_q20_paleo = [to_paleo_1glyph(w) for w in flat_q20_eva]

    lines_all, _, _ = parse_ivtff(str(ZL_PATH), exclude_uncertain=True)
    all_p_ws = [t.word for ln in lines_all if ln.locus_class == "P" for t in ln.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    left18_v = ["<NULL>"] + sorted([p for p in r1_set if p])
    right18_v = ["<NULL>"] + sorted([s for s in r3_set if s])

    def v_decomp(w: str):
        pr, st, su = strip_with_rings(w, r1_s, r3_s)
        return (pr or "<NULL>"), (st if st else w), (su or "<NULL>")

    v_stem50 = [s for s, _ in Counter(v_decomp(w)[1] for w in all_p_ws).most_common(50)]
    p_cnt = Counter(flat_q20_paleo)
    ms_paleo_core = sorted([w for w, c in p_cnt.items() if c >= 5])
    ms_paleo_hist = Counter(len(w) for w in ms_paleo_core)

    models_out = []
    models_out.append(
        evaluate_10_gate_scorecard(
            "MS408_Q20_Real", q20_lp, q20_ll, q20_sd, bifolium_pairs,
            v_decomp, left18_v, right18_v, v_stem50, ms_paleo_hist, seed=113300
        )
    )

    for label, ot, pe, sd in [
        ("V4_Baseline_NoOpenTail_NoParaEcho", False, False, 113310),
        ("V5a_PlusOpenTailOnly", True, False, 113311),
        ("V5b_PlusParaEchoOnly", False, True, 113312),
        ("V5_PenPaper_Final_MainSeed", True, True, 113301),
    ]:
        lp_g, ll_g = generate_v5_manuscript(q20_ll, q20_sd, bifolium_pairs, ot, pe, seed=sd)
        models_out.append(
            evaluate_10_gate_scorecard(
                label, lp_g, ll_g, q20_sd, bifolium_pairs,
                v_decomp, left18_v, right18_v, v_stem50, ms_paleo_hist, seed=sd + 50
            )
        )

    # 5 independent seeds for V5_PenPaper_Final
    v5_seeds = []
    for idx in range(5):
        sd = 113301 + idx
        lp_s, ll_s = generate_v5_manuscript(q20_ll, q20_sd, bifolium_pairs, True, True, seed=sd)
        ev = evaluate_10_gate_scorecard(
            f"V5_seed{idx+1}", lp_s, ll_s, q20_sd, bifolium_pairs,
            v_decomp, left18_v, right18_v, v_stem50, ms_paleo_hist, seed=sd + 100
        )
        m7 = ev["gates_1_to_7_metrics"]
        v5_seeds.append({
            "seed": sd,
            "total_10": ev["total_score_out_of_10"],
            "fp7": ev["gates_1_to_7_score"],
            "flags": ev["gates_1_to_7_flags"],
            "fp1_stZ": m7["fp1_stZ"],
            "fp1_afZ": m7["fp1_afZ"],
            "fp1_jmp": m7["fp1_jmp"],
            "fp3_c2": m7["fp3_c2"],
            "fp5_h2": m7["fp5_h2"],
            "fp5_len": m7["fp5_len"],
            "fp6_rv": m7["fp6_rv_exc"],
            "fp6_bif": m7["fp6_bif_exc"],
            "fp7_m": m7["fp7_wlast_m_pct"],
            "fp7_ret": m7["fp7_mi_ret_pct"],
            "fp8_pass": ev["gate8_fp8_pass"],
            "h2": ev["fp8_metrics"]["h2"],
            "beta": ev["fp8_metrics"]["heaps_beta"],
            "hapax_pct": ev["fp8_metrics"]["hapax_pct"],
            "twotier_pass": ev["gate9_twotier_pass"],
            "core_h2": ev["twotier_metrics"]["core_h2"],
            "hapax_h2": ev["twotier_metrics"]["hapax_h2"],
            "dfa104_pass": ev["gate10_dfa104_pass"],
            "paleo_q": ev["dfa104_metrics"]["paleo_min_dfa_states"],
            "forb_pct": ev["dfa104_metrics"]["forbidden_bigram_pct"],
            "top3_bn": ev["dfa104_metrics"]["top3_bottleneck_share_pct"],
        })

    n_10of10 = sum(1 for x in v5_seeds if x["total_10"] == 10)
    n_ge9 = sum(1 for x in v5_seeds if x["total_10"] >= 9)
    n_fp1 = sum(1 for x in v5_seeds if x["flags"][0] == "P")
    n_fp8 = sum(1 for x in v5_seeds if x["fp8_pass"])
    n_tt = sum(1 for x in v5_seeds if x["twotier_pass"])
    n_dfa = sum(1 for x in v5_seeds if x["dfa104_pass"])

    cog = compute_v5_cognitive_load()
    verdict = (
        "10OF10_BROKEN_ZERO_PLAINTEXT_SUFFICIENT"
        if n_10of10 >= 1
        else "10OF10_NOT_BROKEN_RESIDUAL_BARRIER_REMAINS"
    )

    result = {
        "experiment": "Exp1133",
        "version": "v15.244.0",
        "title": "Final Closure of 10-Gate Scorecard Competition: Zero-Plaintext 15th-Century 2-Sheet Pen-and-Paper Procedure (V5) with Open-Tail & 1-Paragraph Glance-Back",
        "ablation_scorecards": models_out,
        "v5_5seed_results": v5_seeds,
        "v5_5seed_summary": {
            "n_seeds": 5,
            "n_10of10": n_10of10,
            "n_ge9": n_ge9,
            "max_score": max(x["total_10"] for x in v5_seeds),
            "min_score": min(x["total_10"] for x in v5_seeds),
            "mean_score": round(float(np.mean([x["total_10"] for x in v5_seeds])), 2),
            "fp1_pass_count": n_fp1,
            "fp8_pass_count": n_fp8,
            "twotier_pass_count": n_tt,
            "dfa104_pass_count": n_dfa,
            "verdict": verdict,
        },
        "cognitive_load": cog,
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


if __name__ == "__main__":
    res = run_exp1133()
    print("=== Exp1133: Final 10-Gate Scorecard Closure (V5 Zero-Plaintext Pen-and-Paper) ===")
    for m in res["ablation_scorecards"]:
        m7 = m["gates_1_to_7_metrics"]
        print(
            f"{m['model']:<36} {m['total_score_out_of_10']:>2}/10 | 7FP={m['gates_1_to_7_score']}/7 [{m['gates_1_to_7_flags']}] "
            f"(afZ={m7['fp1_afZ']:+.2f}, stZ={m7['fp1_stZ']:+.2f}) | "
            f"FP8={str(m['gate8_fp8_pass']):<5} (h2={m['fp8_metrics']['h2']:.2f}, b={m['fp8_metrics']['heaps_beta']:.3f}, Hpx={m['fp8_metrics']['hapax_pct']:.1f}%) | "
            f"TT={str(m['gate9_twotier_pass']):<5} ({m['twotier_metrics']['core_h2']:.2f}->{m['twotier_metrics']['hapax_h2']:.2f}) | "
            f"DFA={str(m['gate10_dfa104_pass']):<5} (|Q|={m['dfa104_metrics']['paleo_min_dfa_states']}, Forb={m['dfa104_metrics']['forbidden_bigram_pct']:.1f}%)"
        )
    print("\n--- V5 5-Seed Breakdown ---")
    for x in res["v5_5seed_results"]:
        print(
            f"seed={x['seed']} -> {x['total_10']:>2}/10 | 7FP={x['fp7']}/7 [{x['flags']}] "
            f"(stZ={x['fp1_stZ']:+.2f}, afZ={x['fp1_afZ']:+.2f}, jmp={x['fp1_jmp']:.2f}, c2={x['fp3_c2']:.2f}) | "
            f"FP8={str(x['fp8_pass']):<5} (h2={x['h2']:.2f}, b={x['beta']:.3f}, Hpx={x['hapax_pct']:.1f}%) | "
            f"TT={str(x['twotier_pass']):<5} ({x['core_h2']:.2f}->{x['hapax_h2']:.2f}) | "
            f"DFA={str(x['dfa104_pass']):<5} (|Q|={x['paleo_q']}, Forb={x['forb_pct']:.1f}%, Top3={x['top3_bn']:.1f}%)"
        )
    print("Summary:", res["v5_5seed_summary"])
    print("Cognitive load:", res["cognitive_load"]["paper_sheets"], "sheets,", res["cognitive_load"]["total_chart_entries"], "entries,", res["cognitive_load"]["human_working_memory_bits"], "bits")
