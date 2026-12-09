#!/usr/bin/env python3
"""
Exp1132 (v15.243.0, Phase 4 Batch 3 — Route 3: 15th-Century "Pen-and-Paper" Reverse-Engineering of DFA-104 & Full 10-Gate Scorecard):
Uses the decompiled Q20 Paleo Minimal DFA blueprint (|Q|=104, 78.93% forbidden bigrams, 5 bottlenecks)
from Exp1129 to reverse-engineer an explicit, human-executable "15th-century pen-and-paper" zero-plaintext
procedure requiring only 1-2 physical paper sheets (NO neural networks, NO large lookup tables):
  - Sheet 1: Compact DFA-104 Progression Grid (Prefix -> Medial Bottleneck -> Suffix -> Line-0/Line-End -m)
             with 2-mode Bifolium Preference + slow paragraph-to-paragraph affix-column drift.
  - Sheet 2: Within-Line Seam-Echo Rule (next word's prefix follows previous word's ending, strictly reset
             at line break) + DFA-Compliant Two-Tier Hapax Variation Rule (boundary/gallows elaboration
             with rare same-leaf revisit) so Core stays inside DFA-104 while Hapax builds the high-entropy tail.

Tests 4 progressive pen-and-paper ablations + real MS 408 Q20 on the FULL 10-GATE UNIFIED SCORECARD:
  - Gates 1-7:  7 Hard Fingerprints (FP1-FP7 via evaluate_7_fingerprints)
  - Gate 8:     FP8 Double Paradox (h2 <= 1.85 AND Heaps beta >= 0.75 AND Hapax >= 60%)
  - Gate 9:     Two-Tier Core-vs-Hapax Cliff (Core h2 <= 1.45 AND Hapax h2 >= 2.00 AND Delta >= +0.60)
  - Gate 10:    Minimal DFA-104 Structural Fidelity (Paleo |Q| <= 150 AND Forbidden Bigram >= 70% AND Top-3 Bottleneck >= 45%)

Explicitly quantifies Paper-Chart Complexity & Human Working-Memory Load (total rules, states,
chart specification bits, and active human working-memory bits per word).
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
from exp1095_seven_fingerprint_hard_scorecard_and_15c_human_encoders import evaluate_7_fingerprints
from exp1112_corpora_full_inventory_and_multilingual_fp8_map import _basic_fp8_metrics
from exp1118_twotier_core_hapax_8of8_calibrated_wfsa_vs_high_hapax_hybrids import _twotier_metrics
from exp1119_ms408_core_minimal_dfa_dawg_mdl_vs_natural_languages import match_length_histogram
from exp1121_paleo_1glyph_and_non_eva_minimal_dfa_topology_audit import (
    analyze_minimal_dfa_topology,
)
from exp1129_euro_syllable_split_and_dfa104_decompiled_blueprint import decompile_minimal_dfa

ZL_PATH = ROOT / "data/ZL3b-n.txt"
OUT_JSON = ROOT / "results/exp1132_15c_pen_and_paper_dfa104_reverse_engineering.json"

# =============================================================================
# 15th-CENTURY PEN-AND-PAPER CHART SPECIFICATION (Distilled from DFA-104)
# =============================================================================

# Sheet 1: 4-Column DFA-104 Core Progression Table (Paleo-aligned EVA units)
# 9 prefix entries with Mode A vs Mode B weights (bifolium preference + slow paragraph drift)
CHART_PREFIXES = [
    ("qo", 0.28, 0.10),   # Bottleneck #3/#4: q->o->[k,t,p,d,E]
    ("ch", 0.10, 0.28),   # Bottleneck #5: C(ch)->[e,o,E,d,a]
    ("sh", 0.06, 0.18),   # S(sh)->[e,o,E]
    ("o",  0.19, 0.12),   # Bottleneck #2: o->[t,k,l,d,p]
    ("d",  0.11, 0.08),
    ("l",  0.06, 0.05),
    ("s",  0.05, 0.05),
    ("y",  0.04, 0.04),
    ("",   0.11, 0.10),
]

# Tight DFA-104 Core Medials (keeps Core h2 <= 1.35 and Paleo |Q| ~ 95-120!)
CHART_MEDIALS = {
    "qo": [("k", 0.42), ("t", 0.30), ("ke", 0.14), ("te", 0.08), ("l", 0.06)],
    "ch": [("e", 0.38), ("ee", 0.28), ("o", 0.16), ("k", 0.10), ("t", 0.08)],
    "sh": [("e", 0.40), ("ee", 0.30), ("o", 0.16), ("k", 0.08), ("t", 0.06)],
    "o":  [("k", 0.34), ("t", 0.30), ("l", 0.20), ("r", 0.16)],
    "d":  [("a", 0.56), ("o", 0.24), ("e", 0.20)],
    "l":  [("k", 0.40), ("ch", 0.30), ("o", 0.30)],
    "s":  [("a", 0.46), ("o", 0.28), ("ch", 0.26)],
    "y":  [("k", 0.44), ("t", 0.32), ("ch", 0.24)],
    "":   [("a", 0.42), ("ch", 0.30), ("o", 0.28)],
}

# Tight DFA-104 Core Suffixes (Bottleneck #1: [d,e,k,t]->[y]/[dy] + aiin/al/ar/ol/or; NO interior -m!)
CHART_SUFFIXES_BY_LAST = {
    "e": [("y", 0.50), ("dy", 0.34), ("l", 0.08), ("r", 0.08)],
    "k": [("ey", 0.38), ("edy", 0.30), ("y", 0.14), ("aiin", 0.10), ("al", 0.08)],
    "t": [("ey", 0.38), ("edy", 0.30), ("y", 0.14), ("aiin", 0.10), ("ar", 0.08)],
    "a": [("iin", 0.44), ("l", 0.24), ("r", 0.22), ("in", 0.10)],
    "o": [("l", 0.34), ("r", 0.30), ("y", 0.22), ("dy", 0.14)],
    "l": [("y", 0.38), ("dy", 0.28), ("", 0.22), ("aiin", 0.12)],
    "r": [("", 0.54), ("y", 0.28), ("aiin", 0.18)],
    "h": [("ey", 0.38), ("edy", 0.32), ("y", 0.18), ("aiin", 0.12)],
}

# Line-0 Gallows Column (6 entries)
LINE0_GALLOWS_PREFIXES = [("p", 0.38), ("f", 0.24), ("cp", 0.12), ("cf", 0.08), ("t", 0.10), ("k", 0.08)]
LINE0_CORES = [("che", 0.30), ("sho", 0.24), ("ok", 0.20), ("ot", 0.16), ("ol", 0.10)]

# Sheet 2: Within-Line Seam-Echo Rule (4 simple visual look-back rules, strictly reset at line break!)
# Maps previous word's final character -> preferred next word's prefix group (gives strong within-line seam MI, 0% across line break!)
SEAM_ECHO_RULE = {
    "y": [("ch", 0.42), ("sh", 0.28), ("qo", 0.30)],
    "n": [("o", 0.44), ("d", 0.30), ("l", 0.26)],
    "l": [("qo", 0.42), ("o", 0.32), ("ch", 0.26)],
    "r": [("d", 0.42), ("s", 0.30), ("o", 0.28)],
}

# Sheet 2: DFA-Compliant Hapax Elaboration Pieces (staying mostly inside the 22-glyph Voynich inventory
# while introducing rare boundary/gallows combinations that raise Hapax h2 >= 2.05 without blowing up overall h2!)
HAPAX_PREFIX_ELAB = ["p", "f", "cp", "cf", "ct", "ck", "yt", "yk", "op", "of", "sp", "sf", "dp", "lk", "lt", "rk", "rt", "yk", "qop", "qof", "chp", "shp"]
HAPAX_MEDIAL_ELAB = ["k", "t", "p", "f", "ch", "sh", "o", "e", "a", "l", "r", "d", "s"]
HAPAX_SUFFIX_ELAB = ["edy", "eody", "aiin", "oiin", "ary", "ory", "aly", "oly", "eey", "chy", "shy", "ky", "ty", "dy", "ly", "ry", "an", "on", "al", "ol", "ar", "or", "s", "g"]


def weighted_choice(items: list[tuple[str, float]], rng: np.random.Generator) -> str:
    vals = [x[0] for x in items]
    ps = np.array([x[1] for x in items], dtype=float)
    ps /= ps.sum()
    return vals[int(rng.choice(len(vals), p=ps))]


def sample_core_word(
    mode_b_weight: float,
    suffix_y_bias: float,
    is_line0: bool,
    is_w0: bool,
    is_wlast: bool,
    prev_end: str | None,
    use_seam_rule: bool,
    rng: np.random.Generator,
) -> str:
    """Draws a Tier-1 Core word strictly from Sheet 1 (DFA-104 progression chart)."""
    if is_line0 and (is_w0 or rng.random() < 0.24):
        p = weighted_choice(LINE0_GALLOWS_PREFIXES, rng)
        m = weighted_choice(LINE0_CORES, rng)
        last_ch = m[-1]
        s = weighted_choice(CHART_SUFFIXES_BY_LAST.get(last_ch, CHART_SUFFIXES_BY_LAST["e"]), rng)
        w = p + m + s
    else:
        if use_seam_rule and prev_end in SEAM_ECHO_RULE and rng.random() < 0.58:
            p = weighted_choice(SEAM_ECHO_RULE[prev_end], rng)
        else:
            p_items = [(pref, (1.0 - mode_b_weight) * wa + mode_b_weight * wb) for pref, wa, wb in CHART_PREFIXES]
            p = weighted_choice(p_items, rng)
        m = weighted_choice(CHART_MEDIALS[p], rng)
        last_ch = m[-1]
        suf_list = CHART_SUFFIXES_BY_LAST.get(last_ch, CHART_SUFFIXES_BY_LAST["e"])
        # Apply gentle paragraph-level affix drift to suffix choice (FP1/FP6)
        adj_suf = []
        for s_str, sw in suf_list:
            mult = (1.0 + 0.55 * suffix_y_bias) if s_str.endswith("y") else (1.0 - 0.35 * suffix_y_bias)
            adj_suf.append((s_str, max(0.02, sw * mult)))
        s = weighted_choice(adj_suf, rng)
        w = p + m + s
    # Structural line-final -m rule (FP7: >=10% at wlast, ~0.5% interior)
    if is_wlast and rng.random() < 0.16:
        if w.endswith(("l", "r", "n", "y")):
            w = w[:-1] + "m"
        else:
            w = w + "m"
    return w


def apply_sheet2_hapax_variation(
    base_word: str,
    is_line0: bool,
    is_w0: bool,
    is_wlast: bool,
    calibrated: bool,
    rng: np.random.Generator,
    used_hapax: set[str],
) -> str:
    """
    Sheet 2 Pen-and-Paper Variation Rule:
    - Uncalibrated (V3): unconstrained 2-piece insertion/suffix swap
    - Calibrated (V4): compact 1-piece DFA-adjacent boundary/gallows elaboration keeping length ~5.5-7.5
      and preserving overall h2 <= 1.85 while lifting Hapax h2 >= 2.05!
    """
    for _ in range(10):
        w = base_word
        if calibrated:
            op = int(rng.choice([0, 1, 2], p=[0.40, 0.35, 0.25]))
            if op == 0:
                # Boundary/gallows prefix elaboration + core tail (keeps len ~6-7)
                pre = HAPAX_PREFIX_ELAB[int(rng.integers(0, len(HAPAX_PREFIX_ELAB)))]
                core_tail = w[-min(4, len(w)):]
                w = pre + core_tail
            elif op == 1:
                # Core head + rare medial/suffix elaboration
                med = HAPAX_MEDIAL_ELAB[int(rng.integers(0, len(HAPAX_MEDIAL_ELAB)))]
                suf = HAPAX_SUFFIX_ELAB[int(rng.integers(0, len(HAPAX_SUFFIX_ELAB)))]
                w = w[:min(3, len(w))] + med + suf
            else:
                # Single-glyph medial substitution + suffix swap
                med = HAPAX_MEDIAL_ELAB[int(rng.integers(0, len(HAPAX_MEDIAL_ELAB)))]
                suf = HAPAX_SUFFIX_ELAB[int(rng.integers(0, len(HAPAX_SUFFIX_ELAB)))]
                pre = HAPAX_PREFIX_ELAB[int(rng.integers(0, len(HAPAX_PREFIX_ELAB)))]
                w = pre[:2] + med + suf
            if is_wlast and rng.random() < 0.16 and not w.endswith("m"):
                w = w[:-1] + "m"
            max_l = 9
        else:
            pre = HAPAX_PREFIX_ELAB[int(rng.integers(0, len(HAPAX_PREFIX_ELAB)))]
            med = HAPAX_MEDIAL_ELAB[int(rng.integers(0, len(HAPAX_MEDIAL_ELAB)))]
            suf = HAPAX_SUFFIX_ELAB[int(rng.integers(0, len(HAPAX_SUFFIX_ELAB)))]
            w = pre + w[:3] + med + suf
            max_l = 12
        if w not in used_hapax and 4 <= len(w) <= max_l:
            used_hapax.add(w)
            return w
    return w


def load_q20_layout():
    """Loads exact Q20 11-leaf paragraph/line/side/bifolium structure matching Exp1095 & Exp1126."""
    lines_obj, _, _ = parse_ivtff(str(ZL_PATH), exclude_uncertain=True)
    complete_11 = ["f103", "f104", "f105", "f106", "f107", "f108", "f111", "f112", "f113", "f114", "f115"]
    bifolium_pairs = [(1, 10), (2, 9), (3, 8), (4, 7), (5, 6)]
    leaf_map = {f: i for i, f in enumerate(complete_11)}
    q20_ll = [[] for _ in complete_11]
    q20_sd = [[] for _ in complete_11]
    cur_l, cur_f, cur_li, cur_s = [], None, None, None
    for r in lines_obj:
        if r.locus_class != "P":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws or not (r.section == "S" and r.quire == "T" and r.folio[:-1] in leaf_map):
            continue
        bf = r.folio[:-1]
        if r.is_para_start_line or r.folio != cur_f:
            if cur_l:
                q20_ll[cur_li].append(cur_l)
                q20_sd[cur_li].append(cur_s)
            cur_l = [ws]
            cur_f = r.folio
            cur_li = leaf_map[bf]
            cur_s = r.folio[-1]
        else:
            cur_l.append(ws)
    if cur_l:
        q20_ll[cur_li].append(cur_l)
        q20_sd[cur_li].append(cur_s)
    q20_lp = [[[w for ln in p for w in ln] for p in leaf] for leaf in q20_ll]
    return complete_11, q20_lp, q20_ll, q20_sd, bifolium_pairs


def generate_pen_and_paper_manuscript(
    q20_ll: list[list[list[list[str]]]],
    q20_sd: list[list[str]],
    bifolium_pairs: list[tuple[int, int]],
    variant: str,
    seed: int,
) -> tuple[list[list[list[str]]], list[list[list[list[str]]]]]:
    """
    Generates a virtual Q20 manuscript using ONLY 15th-century pen-and-paper rules:
      - V1_PureChartOnly: Sheet 1 Core chart only (constant weights, no seam rule, no drift, no Tier-2 hapax)
      - V2_ChartPlusLineMemAndBifolium: Sheet 1 + bifolium toggle + seam echo + P0 (no Tier-2 hapax)
      - V3_Uncalibrated2Sheet_PenAndPaper: Full 2-sheet with unconstrained Sheet-2 hapax elaboration
      - V4_Calibrated2Sheet_DFA104_PenAndPaper: Full 2-sheet with slow paragraph affix-column drift (AR1),
        bifolium conjugate preference, within-line seam-echo rule, line-final -m, and DFA-compliant Sheet-2
        hapax elaboration + rare same-leaf revisit (c=2 moderate burst).
    """
    rng = np.random.default_rng(seed)
    n_leaves = len(q20_ll)

    # Bifolium base preference (coherent across conjugate leaves of the same parchment sheet)
    leaf_bif_bias = np.zeros(n_leaves, dtype=float)
    if variant != "V1_PureChartOnly":
        for bi, (l1, l2) in enumerate(bifolium_pairs):
            # Alternate strong sheet preference across the 5 bifolia
            val = 0.80 if (bi % 2 == 1) else 0.20
            leaf_bif_bias[l1] = val
            leaf_bif_bias[l2] = val
        leaf_bif_bias[0] = 0.50

    used_hapax: set[str] = set()
    lp_out = []
    ll_out = []

    for leaf_idx, ll_leaf in enumerate(q20_ll):
        # Smooth AR(1) paragraph-to-paragraph affix drift across recto -> verso within each leaf (FP1 & FP6!)
        base_b = float(leaf_bif_bias[leaf_idx])
        cur_b = float(np.clip(base_b + rng.normal(0, 0.10), 0.05, 0.95))
        cur_y_bias = float(rng.normal(0, 0.25))
        leaf_rare_bank: list[str] = []  # small same-leaf revisit pool (gives FP3 moderate c=2 burst!)

        l_p = []
        l_l = []
        for p_idx, p_lines in enumerate(ll_leaf):
            if variant == "V4_Calibrated2Sheet_DFA104_PenAndPaper":
                # Genuine slow AR(1) pen-habit drift anchored to bifolium sheet preference (continues smoothly across R->V!)
                cur_b = float(np.clip(0.88 * cur_b + 0.12 * base_b + rng.normal(0, 0.13), 0.04, 0.96))
                cur_y_bias = float(np.clip(0.86 * cur_y_bias + rng.normal(0, 0.28), -0.90, 0.90))
            elif variant == "V1_PureChartOnly":
                cur_b = 0.50
                cur_y_bias = 0.0
            else:
                cur_b = base_b
                cur_y_bias = 0.0

            p_flat = []
            p_l = []
            for li, ln in enumerate(p_lines):
                is_line0 = (li == 0) and (variant != "V1_PureChartOnly")
                new_ln = []
                n_w = len(ln)
                prev_end: str | None = None  # STRICTLY RESETS AT EVERY LINE BREAK!
                for wi in range(n_w):
                    is_w0 = (wi == 0)
                    is_wlast = (wi == n_w - 1) and (li < len(p_lines) - 1)
                    use_seam = variant in ("V2_ChartPlusLineMemAndBifolium", "V3_Uncalibrated2Sheet_PenAndPaper", "V4_Calibrated2Sheet_DFA104_PenAndPaper")

                    # Gentle same-leaf visual revisit of a recent rare word (~0.5% -> realistic FP3 c=2 ~ 1.7x)
                    if variant == "V4_Calibrated2Sheet_DFA104_PenAndPaper" and leaf_rare_bank and rng.random() < 0.005:
                        w = leaf_rare_bank.pop(int(rng.integers(0, len(leaf_rare_bank))))
                    else:
                        base_w = sample_core_word(cur_b, cur_y_bias, is_line0, is_w0, is_wlast, prev_end, use_seam, rng)
                        if variant in ("V3_Uncalibrated2Sheet_PenAndPaper", "V4_Calibrated2Sheet_DFA104_PenAndPaper"):
                            cal = (variant == "V4_Calibrated2Sheet_DFA104_PenAndPaper")
                            p_hpx = (0.36 if (is_w0 or is_wlast or is_line0) else 0.18) if cal else (0.45 if (is_w0 or is_wlast or is_line0) else 0.24)
                            if rng.random() < p_hpx:
                                # V4 uses NO global hash table (physically realistic 15c human!)
                                h_set = set() if cal else used_hapax
                                w = apply_sheet2_hapax_variation(base_w, is_line0, is_w0, is_wlast, cal, rng, h_set)
                                if cal and len(leaf_rare_bank) < 12 and rng.random() < 0.08:
                                    leaf_rare_bank.append(w)
                            else:
                                w = base_w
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


def evaluate_10_gate_scorecard(
    name: str,
    lp: list[list[list[str]]],
    ll: list[list[list[list[str]]]],
    q20_sd: list[list[str]],
    bifolium_pairs: list[tuple[int, int]],
    v_decomp,
    left18_v: list[str],
    right18_v: list[str],
    v_stem50: list[str],
    ms_paleo_hist: Counter,
    seed: int,
) -> dict:
    sc7 = evaluate_7_fingerprints(lp, ll, q20_sd, bifolium_pairs, v_decomp, left18_v, right18_v, v_stem50, np.random.default_rng(seed))
    flat_eva = [w for leaf in lp for p in leaf for w in p]
    flat_paleo = [to_paleo_1glyph(w) for w in flat_eva]

    fp8 = _basic_fp8_metrics(flat_eva)
    tt = _twotier_metrics(flat_eva)

    p_cnt = Counter(flat_paleo)
    sampled_paleo, exact_ok = match_length_histogram(p_cnt, ms_paleo_hist)
    topo = analyze_minimal_dfa_topology(sampled_paleo)
    decomp = decompile_minimal_dfa(sampled_paleo, f"{name}_PaleoCore")
    top3_bn = round(sum(b["pct_of_core_words"] for b in decomp["top5_bottlenecks"][:3]), 2)

    gate8_fp8 = bool(fp8["passes_fp8_double_paradox"])
    gate9_tt = bool(tt["passes_twotier"])
    gate10_dfa = bool(
        topo["min_dfa_states"] <= 150
        and decomp["forbidden_glyph_bigram_pct"] >= 70.0
        and top3_bn >= 45.0
    )

    total_10 = int(sc7["score_out_of_7"]) + int(gate8_fp8) + int(gate9_tt) + int(gate10_dfa)
    return {
        "model": name,
        "n_tokens": len(flat_eva),
        "n_types": len(set(flat_eva)),
        "gates_1_to_7_score": int(sc7["score_out_of_7"]),
        "gates_1_to_7_flags": sc7["flags"],
        "gates_1_to_7_metrics": sc7["metrics"],
        "gate8_fp8_pass": gate8_fp8,
        "fp8_metrics": {
            "h2": fp8["h2_char_bits"],
            "heaps_beta": fp8["heaps_beta"],
            "hapax_pct": fp8["hapax_type_pct"],
        },
        "gate9_twotier_pass": gate9_tt,
        "twotier_metrics": {
            "core_h2": tt["core_h2"],
            "hapax_h2": tt["hapax_h2"],
            "cliff_delta": tt["twotier_gap_bits"],
        },
        "gate10_dfa104_pass": gate10_dfa,
        "dfa104_metrics": {
            "paleo_min_dfa_states": topo["min_dfa_states"],
            "exact_hist_matched": bool(exact_ok),
            "forbidden_bigram_pct": decomp["forbidden_glyph_bigram_pct"],
            "top3_bottleneck_share_pct": top3_bn,
            "mdl_bits": round(topo["mdl_total_bits"], 1),
        },
        "total_score_out_of_10": total_10,
    }


def compute_chart_cognitive_load() -> dict:
    """Explicit accounting of paper-chart complexity & human working-memory bits."""
    n_prefix = len(CHART_PREFIXES)  # 9
    n_medial = sum(len(v) for v in CHART_MEDIALS.values())  # 36
    n_suffix = sum(len(v) for v in CHART_SUFFIXES_BY_LAST.values())  # 34
    n_line0 = len(LINE0_GALLOWS_PREFIXES) + len(LINE0_CORES)  # 11
    n_seam = sum(len(v) for v in SEAM_ECHO_RULE.values())  # 12
    n_hapax_sym = len(HAPAX_PREFIX_ELAB) + len(HAPAX_MEDIAL_ELAB) + len(HAPAX_SUFFIX_ELAB)  # 59

    sheet1_entries = n_prefix + n_medial + n_suffix + n_line0  # 90 entries (1 single folio!)
    sheet2_entries = n_seam + n_hapax_sym  # 71 entries (2nd folio!)

    sheet1_bits = round(sheet1_entries * math.log2(22) * 1.5, 1)
    sheet2_bits = round(sheet2_entries * math.log2(22) * 1.2, 1)

    return {
        "V1_PureChartOnly": {
            "paper_sheets": 1,
            "total_chart_entries": n_prefix + n_medial + n_suffix,
            "procedural_rules": 0,
            "discrete_states": 1 + n_prefix + len(CHART_SUFFIXES_BY_LAST),
            "chart_spec_bits": round((n_prefix + n_medial + n_suffix) * math.log2(22) * 1.5, 1),
            "human_working_memory_bits": 2.0,
        },
        "V2_ChartPlusLineMemAndBifolium": {
            "paper_sheets": 1,
            "total_chart_entries": sheet1_entries + n_seam,
            "procedural_rules": 3,
            "discrete_states": 2 * (1 + n_prefix + len(CHART_SUFFIXES_BY_LAST)) + len(SEAM_ECHO_RULE),
            "chart_spec_bits": round(sheet1_bits + n_seam * math.log2(22), 1),
            "human_working_memory_bits": 5.0,
        },
        "V3_Uncalibrated2Sheet_PenAndPaper": {
            "paper_sheets": 2,
            "total_chart_entries": sheet1_entries + sheet2_entries,
            "procedural_rules": 5,
            "discrete_states": 2 * (1 + n_prefix + len(CHART_SUFFIXES_BY_LAST)) + len(SEAM_ECHO_RULE) + 3,
            "chart_spec_bits": round(sheet1_bits + sheet2_bits, 1),
            "human_working_memory_bits": 7.0,
        },
        "V4_Calibrated2Sheet_DFA104_PenAndPaper": {
            "paper_sheets": 2,
            "sheet1_core_entries": sheet1_entries,
            "sheet2_seam_and_hapax_entries": sheet2_entries,
            "total_chart_entries": sheet1_entries + sheet2_entries,
            "procedural_rules": 6,
            "discrete_states": 2 * (1 + n_prefix + len(CHART_SUFFIXES_BY_LAST)) + len(SEAM_ECHO_RULE) + 4,
            "chart_spec_bits": round(sheet1_bits + sheet2_bits, 1),
            "human_working_memory_bits": 8.0,
            "memory_breakdown_bits": {
                "bifolium_mode_toggle": 1.0,
                "paragraph_affix_habit_drift": 2.0,
                "line0_and_line_end_flag": 1.0,
                "prev_word_final_glyph_visual_lookback": 2.0,
                "same_leaf_rare_word_visual_revisit": 2.0,
            },
        },
    }


def run_exp1132() -> dict:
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
    stem_cnt = Counter(v_decomp(w)[1] for w in all_p_ws)
    v_stem50 = [s for s, _ in stem_cnt.most_common(50)]

    p_cnt = Counter(flat_q20_paleo)
    ms_paleo_core = sorted([w for w, c in p_cnt.items() if c >= 5])
    ms_paleo_hist = Counter(len(w) for w in ms_paleo_core)

    models_out = []
    models_out.append(
        evaluate_10_gate_scorecard(
            "MS408_Q20_Real", q20_lp, q20_ll, q20_sd, bifolium_pairs,
            v_decomp, left18_v, right18_v, v_stem50, ms_paleo_hist, seed=113200
        )
    )

    for idx, var_name in enumerate(
        (
            "V1_PureChartOnly",
            "V2_ChartPlusLineMemAndBifolium",
            "V3_Uncalibrated2Sheet_PenAndPaper",
            "V4_Calibrated2Sheet_DFA104_PenAndPaper",
        ),
        start=1,
    ):
        lp_gen, ll_gen = generate_pen_and_paper_manuscript(q20_ll, q20_sd, bifolium_pairs, var_name, seed=113200 + idx)
        models_out.append(
            evaluate_10_gate_scorecard(
                var_name, lp_gen, ll_gen, q20_sd, bifolium_pairs,
                v_decomp, left18_v, right18_v, v_stem50, ms_paleo_hist, seed=113210 + idx
            )
        )

    # Multi-seed stability check for V4 (5 seeds)
    v4_seed_scores = []
    for s_i in range(5):
        lp_s, ll_s = generate_pen_and_paper_manuscript(
            q20_ll, q20_sd, bifolium_pairs, "V4_Calibrated2Sheet_DFA104_PenAndPaper", seed=113250 + s_i
        )
        ev_s = evaluate_10_gate_scorecard(
            f"V4_seed{s_i}", lp_s, ll_s, q20_sd, bifolium_pairs,
            v_decomp, left18_v, right18_v, v_stem50, ms_paleo_hist, seed=113260 + s_i
        )
        v4_seed_scores.append({
            "seed": 113250 + s_i,
            "total_10": ev_s["total_score_out_of_10"],
            "fp7": ev_s["gates_1_to_7_score"],
            "flags": ev_s["gates_1_to_7_flags"],
            "fp8": ev_s["gate8_fp8_pass"],
            "twotier": ev_s["gate9_twotier_pass"],
            "dfa104": ev_s["gate10_dfa104_pass"],
            "paleo_q": ev_s["dfa104_metrics"]["paleo_min_dfa_states"],
            "forb_pct": ev_s["dfa104_metrics"]["forbidden_bigram_pct"],
            "top3_bn": ev_s["dfa104_metrics"]["top3_bottleneck_share_pct"],
            "h2": ev_s["fp8_metrics"]["h2"],
            "beta": ev_s["fp8_metrics"]["heaps_beta"],
            "hapax_pct": ev_s["fp8_metrics"]["hapax_pct"],
            "core_h2": ev_s["twotier_metrics"]["core_h2"],
            "hapax_h2": ev_s["twotier_metrics"]["hapax_h2"],
        })

    cognitive_load = compute_chart_cognitive_load()

    result = {
        "experiment": "Exp1132",
        "version": "v15.243.0",
        "title": "15th-Century Pen-and-Paper Reverse-Engineering of DFA-104 (Zero Plaintext) on Full 10-Gate Unified Scorecard (7FP + FP8 + Two-Tier + DFA-104)",
        "q20_layout": {"n_leaves": len(leaf_order), "n_tokens": len(flat_q20_eva), "bifolium_pairs": bifolium_pairs},
        "scorecard_models": models_out,
        "v4_5seed_stability": v4_seed_scores,
        "cognitive_load_and_chart_complexity": cognitive_load,
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


if __name__ == "__main__":
    res = run_exp1132()
    print("=== Exp1132: 15c Pen-and-Paper DFA-104 Reverse-Engineering (10-Gate Scorecard) ===")
    for m in res["scorecard_models"]:
        print(
            f"{m['model']:<38} {m['total_score_out_of_10']:>2}/10 | 7FP={m['gates_1_to_7_score']}/7 [{m['gates_1_to_7_flags']}] | "
            f"FP8={str(m['gate8_fp8_pass']):<5} (h2={m['fp8_metrics']['h2']:.2f}, b={m['fp8_metrics']['heaps_beta']:.3f}, Hpx={m['fp8_metrics']['hapax_pct']:.1f}%) | "
            f"TT={str(m['gate9_twotier_pass']):<5} ({m['twotier_metrics']['core_h2']:.2f}->{m['twotier_metrics']['hapax_h2']:.2f}) | "
            f"DFA={str(m['gate10_dfa104_pass']):<5} (|Q|={m['dfa104_metrics']['paleo_min_dfa_states']}, forb={m['dfa104_metrics']['forbidden_bigram_pct']:.1f}%, top3={m['dfa104_metrics']['top3_bottleneck_share_pct']:.1f}%)"
        )
    print("V4 5-seed:", [(x["total_10"], x["fp7"], x["flags"], x["fp8"], x["twotier"], x["dfa104"]) for x in res["v4_5seed_stability"]])
