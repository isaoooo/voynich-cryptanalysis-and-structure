#!/usr/bin/env python3
"""
Exp1130 (v15.243.0, Phase 4 Batch 3 — Route 1: Positional/Additive Numeral & Medieval Apothecary Code Showdown):
Tests whether MS 408's unidirectional Minimal DFA (|Q|=104, 78.93% forbidden glyph bigrams,
top-3 bottleneck concentration ~62%) + FP8 (h2<=1.85, Heaps beta>=0.75, Hapax>=60%) + Two-Tier
Core-vs-Hapax h2 cliff matches non-linguistic positional/additive numeral & measurement codes:
  (A) Classical & Medieval Roman Numerals (1..3,999 under Zipf, Uniform, and Apothecary/Alfonsine empirical dists)
  (B) 15th-Century Medieval Apothecary Weight/Measure Code (libra/uncia/drachma/scrupulus/granum strict DAG)
  (C) Base-60 & Base-12 Multi-Digit Positional Slot-Distinct Code (disjoint glyph alphabet per digit slot)
  (D) Hybrid "Upper Positional Core + Lower Free-Digit Tail" Numerical Table (Zipf & Alfonsine-seeded)

All systems are evaluated under the EXACT same Exp1121/1129 protocol:
  1. Exact length-histogram-matched Minimal DFA (|Q|, ratio vs MS 408, MDL bits, forbidden bigram %,
     top-3 bottleneck share %, Suf/Pref confluence ratio) — plus own-core audit when lengths differ.
  2. W=10,291 stream FP8 & Two-Tier cliff (h2, Core h2, Hapax h2, Cliff delta, Heaps beta, Hapax%).
Gracefully handles absence of local_data/external_15c/ for CI independence.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp935_paleographic_1glyph_collapse_of_623_atomic_lev1_giant_web import to_paleo_1glyph
from exp1119_ms408_core_minimal_dfa_dawg_mdl_vs_natural_languages import match_length_histogram
from exp1121_paleo_1glyph_and_non_eva_minimal_dfa_topology_audit import (
    analyze_minimal_dfa_topology,
)
from exp1124_cremma_medieval_latin_diplomatic_vs_ms408_dfa_and_fp8 import (
    eval_window_cliff_and_fp8,
    load_q20_eva_tokens,
)
from exp1129_euro_syllable_split_and_dfa104_decompiled_blueprint import (
    build_minimal_dfa,
    decompile_minimal_dfa,
)

ALFONSINE_CSV = ROOT / "local_data/external_15c/Days_for_day_(id_n°193).csv"
OUT_JSON = ROOT / "results/exp1130_positional_numeral_and_apothecary_code_dfa_fp8.json"
W_SIZE = 10291


def int_to_roman(n: int, medieval_additive: bool = False) -> str:
    if n <= 0:
        return "n"
    if medieval_additive:
        pairs = [
            (1000, "m"), (500, "d"), (100, "c"), (50, "l"),
            (10, "x"), (5, "v"), (1, "i"),
        ]
    else:
        pairs = [
            (1000, "m"), (900, "cm"), (500, "d"), (400, "cd"),
            (100, "c"), (90, "xc"), (50, "l"), (40, "xl"),
            (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i"),
        ]
    out = []
    rem = n
    for val, sym in pairs:
        while rem >= val:
            out.append(sym)
            rem -= val
    return "".join(out)


def load_alfonsine_values() -> tuple[list[int], bool]:
    """Load real sexagesimal integer cells from DISHAS 15c Alfonsine table if present."""
    if not ALFONSINE_CSV.exists():
        # Deterministic fallback sexagesimal values (0..59) for CI-only runs
        rng = np.random.default_rng(113099)
        return [int(x) for x in rng.integers(0, 60, size=611)], False
    vals = []
    with ALFONSINE_CSV.open("r", encoding="utf-8", errors="ignore") as fh:
        reader = csv.reader(fh)
        for row_i, row in enumerate(reader):
            if row_i == 0:
                continue
            for cell in row:
                c = cell.strip()
                if c.isdigit():
                    vals.append(int(c))
    return vals, True


def generate_roman_streams(alf_vals: list[int]) -> dict[str, list[str]]:
    streams: dict[str, list[str]] = {}
    # (A1) Zipf over 1..3999 (classical subtractive)
    rng = np.random.default_rng(113001)
    ranks = np.arange(1, 4000, dtype=float)
    probs = (1.0 / (ranks ** 1.15))
    probs /= probs.sum()
    nums_zipf = rng.choice(np.arange(1, 4000), size=W_SIZE, p=probs)
    streams["A1_Roman_Zipf_1_3999"] = [int_to_roman(int(x), medieval_additive=False) for x in nums_zipf]

    # (A2) Medieval additive Roman (1..3999, Zipf s=1.05 — strictly unidirectional M->D->C->L->X->V->I)
    rng = np.random.default_rng(113002)
    probs_m = 1.0 / (ranks ** 1.05)
    probs_m /= probs_m.sum()
    nums_med = rng.choice(np.arange(1, 4000), size=W_SIZE, p=probs_m)
    streams["A2_Roman_MedievalAdditive_Zipf"] = [int_to_roman(int(x), medieval_additive=True) for x in nums_med]

    # (A3) Uniform over 1..3999
    rng = np.random.default_rng(113003)
    nums_uni = rng.integers(1, 4000, size=W_SIZE)
    streams["A3_Roman_Uniform_1_3999"] = [int_to_roman(int(x), medieval_additive=False) for x in nums_uni]

    # (A4) Empirical Alfonsine + Apothecary mixed integer distribution
    rng = np.random.default_rng(113004)
    alf_arr = np.array([max(1, v) for v in alf_vals], dtype=int)
    mix_nums = []
    for _ in range(W_SIZE):
        u = rng.random()
        if u < 0.50:
            # 2-cell sexagesimal composite (deg*60 + min) -> 1..3599
            a = int(rng.choice(alf_arr))
            b = int(rng.choice(alf_arr))
            v = max(1, min(3999, a * 60 + b))
        elif u < 0.85:
            # small apothecary count 1..60 from Alfonsine empirical marginal
            v = int(rng.choice(alf_arr))
        else:
            # larger index 61..1500
            v = int(rng.integers(61, 1501))
        mix_nums.append(v)
    streams["A4_Roman_AlfonsineAstro_Emp"] = [int_to_roman(v, medieval_additive=True) for v in mix_nums]
    return streams


def encode_apothecary_weight(libra: int, uncia: int, drachma: int, scrupulus: int, granum: int) -> str:
    """
    15th-century apothecary weight notation in strict descending unit DAG:
      L (libra) -> U (uncia) -> D (drachma) -> S (scrupulus) -> G (granum)
    with single-char quantity symbols (i, ii, iii, iv, v, vi, vii, viii, ix, x, s[semis]).
    """
    qty_map = {
        1: "i", 2: "ii", 3: "iii", 4: "iv", 5: "v", 6: "vi",
        7: "vii", 8: "viii", 9: "ix", 10: "x", 11: "xi", 12: "s",
    }
    parts = []
    for unit, val in (("L", libra), ("U", uncia), ("D", drachma), ("S", scrupulus), ("G", granum)):
        if val > 0:
            parts.append(unit + qty_map.get(val, int_to_roman(val, True)))
    return "".join(parts) if parts else "Gi"


def generate_apothecary_streams() -> dict[str, list[str]]:
    streams: dict[str, list[str]] = {}
    # (B1) Zipfian / realistic 15c prescription weight distribution (mostly 1-3 units, occasional 4-5 unit compounds)
    rng = np.random.default_rng(113011)
    # Build realistic candidate pool weighted by prescription simplicity
    b1_toks = []
    for _ in range(W_SIZE):
        # Realistic pharmacy: usually U/D/S, rarer L and G
        lib = int(rng.choice([0, 1, 2, 3, 4], p=[0.80, 0.12, 0.04, 0.025, 0.015]))
        unc = int(rng.choice([0, 1, 2, 3, 4, 6, 8, 12], p=[0.30, 0.25, 0.16, 0.10, 0.08, 0.05, 0.03, 0.03]))
        dra = int(rng.choice([0, 1, 2, 3, 4, 5, 6, 7], p=[0.35, 0.22, 0.16, 0.10, 0.07, 0.04, 0.03, 0.03]))
        scr = int(rng.choice([0, 1, 2, 3], p=[0.55, 0.24, 0.14, 0.07]))
        gra = int(rng.choice([0, 1, 2, 3, 4, 5, 6, 8, 10, 12], p=[0.60, 0.10, 0.08, 0.06, 0.04, 0.03, 0.03, 0.02, 0.02, 0.02]))
        if lib == unc == dra == scr == gra == 0:
            dra = 1
        b1_toks.append(encode_apothecary_weight(lib, unc, dra, scr, gra))
    streams["B1_Apothecary_15c_RealisticDist"] = b1_toks

    # (B2) Broad compound Apothecary weights (higher diversity across all 5 slots)
    rng = np.random.default_rng(113012)
    b2_toks = []
    for _ in range(W_SIZE):
        lib = int(rng.integers(0, 6)) if rng.random() < 0.45 else 0
        unc = int(rng.integers(0, 12)) if rng.random() < 0.70 else 0
        dra = int(rng.integers(0, 8)) if rng.random() < 0.75 else 0
        scr = int(rng.integers(0, 4)) if rng.random() < 0.65 else 0
        gra = int(rng.integers(0, 13)) if rng.random() < 0.60 else 0
        if lib == unc == dra == scr == gra == 0:
            unc = 1
        b2_toks.append(encode_apothecary_weight(lib, unc, dra, scr, gra))
    streams["B2_Apothecary_15c_BroadCompound"] = b2_toks
    return streams


def generate_positional_slot_streams(alf_vals: list[int]) -> dict[str, list[str]]:
    """
    (C) Strict positional slot-distinct numeral systems:
    Each digit position uses its own disjoint glyph alphabet (strictly prohibiting backward transitions,
    structurally mirroring MS 408's 22-glyph slot-specialized DAG).
    """
    streams: dict[str, list[str]] = {}
    # 5 slots × 4-5 disjoint glyphs = 22 total glyphs (exact MS 408 Paleo alphabet size = 22!)
    # Base-60 factored as (0..5 tens) × (0..9 units) across 2-3 sexagesimal places using slot-distinct alphabets:
    # Slot 0 (coarse 0..3): a b c d
    # Slot 1 (mid-hi 0..4): e f g h i
    # Slot 2 (mid 0..3):    j k l m
    # Slot 3 (mid-lo 0..4): n o p q r
    # Slot 4 (fine 0..3):   s t u v
    slots = [
        list("abcd"),   # 4
        list("efghi"),  # 5
        list("jklm"),   # 4
        list("nopqr"),  # 5
        list("stuv"),   # 4
    ]  # Total = 22 disjoint glyphs! Product = 4*5*4*5*4 = 1,600 states; with optional 1-2 extra slots -> up to 3600+

    def encode_base60_slots(val: int, n_slots: int = 5) -> str:
        # Represent integer in mixed-radix [4, 5, 4, 5, 4] (1600) or base-60 sub-digits
        radices = [len(s) for s in slots[:n_slots]]
        digits = []
        rem = val
        for r in reversed(radices):
            digits.append(rem % r)
            rem //= r
        digits.reverse()
        # Omit leading zero slots only if val < product/4 to produce realistic variable word lengths (3..5 chars)
        out = []
        for idx, d in enumerate(digits):
            out.append(slots[idx][d])
        return "".join(out)

    # Extended 6-slot (lengths 3..7, 22 glyphs reused only at slot 5/6? No, keep 22 strictly disjoint across 6 slots: 4,4,4,4,3,3)
    slots6 = [list("abcd"), list("efgh"), list("ijkl"), list("mnop"), list("qrs"), list("tuv")]  # 22 glyphs, 4*4*4*4*3*3 = 2,304

    def encode_variable_slot_code(val: int, slots_spec: list[list[str]]) -> str:
        # Variable length 2..6 by choosing active suffix/prefix slots based on magnitude
        radices = [len(s) for s in slots_spec]
        digits = []
        rem = val
        for r in reversed(radices):
            digits.append(rem % r)
            rem //= r
        digits.reverse()
        # Trim leading zeros while keeping length >= 2
        first_nz = 0
        while first_nz < len(digits) - 2 and digits[first_nz] == 0:
            first_nz += 1
        return "".join(slots_spec[i][digits[i]] for i in range(first_nz, len(digits)))

    # (C1) Base-60 Slot-Distinct Zipf (3600 values = 60×60 encoded in 6 disjoint-glyph slots)
    rng = np.random.default_rng(113021)
    ranks = np.arange(1, 3601, dtype=float)
    p60 = (1.0 / (ranks ** 1.10))
    p60 /= p60.sum()
    vals60 = rng.choice(np.arange(0, 3600), size=W_SIZE, p=p60)
    # Encode 60×60 via 6 slots [3,4,5,3,4,5]? Use 22 glyphs: 60 = 4×5×3 -> 2 places = 6 slots (4,5,3, 4,3,3 -> 180*36)
    # Use exact 22 glyphs across 6 slots: [4,4,4,4,3,3]
    streams["C1_Base60_SlotDistinct_Zipf"] = [encode_variable_slot_code(int(v), slots6) for v in vals60]

    # (C2) Base-60 Slot-Distinct Alfonsine Empirical (2-cell sexagesimal pairs from real DISHAS table)
    rng = np.random.default_rng(113022)
    alf_arr = np.array(alf_vals, dtype=int)
    c2_toks = []
    for _ in range(W_SIZE):
        a = int(rng.choice(alf_arr)) % 60
        b = int(rng.choice(alf_arr)) % 60
        c2_toks.append(encode_variable_slot_code(a * 60 + b, slots6))
    streams["C2_Base60_SlotDistinct_Alfonsine"] = c2_toks

    # (C3) Base-12 Multi-Digit Slot-Distinct Zipf (12^4 = 20,736 capacity -> 4-digit duodecimal with slot-distinct 2-char or 1-char encoding)
    # Use 12 = 3 × 4 per duodecimal place across 3 places (6 slots: [3,4, 3,4, 4,4] = 22 glyphs! Capacity = 12*12*16 = 2,304; with optional 7th precision bit -> 4,608)
    slots12 = [list("abc"), list("defg"), list("hij"), list("klmn"), list("opqr"), list("stuv")]  # 22 glyphs!
    rng = np.random.default_rng(113023)
    ranks12 = np.arange(1, 4609, dtype=float)
    p12 = 1.0 / (ranks12 ** 1.05)
    p12 /= p12.sum()
    vals12 = rng.choice(np.arange(0, 4608), size=W_SIZE, p=p12)
    streams["C3_Base12_SlotDistinct_Zipf"] = [encode_variable_slot_code(int(v), slots12) for v in vals12]
    return streams


def generate_hybrid_core_freetail_streams(alf_vals: list[int]) -> dict[str, list[str]]:
    """
    (D) Hybrid "Upper Positional Core + Lower Free-Digit Tail" Numerical Table:
    Upper 3 slots form a tight, high-frequency positional classification/coarse-value code
    (low entropy, tiny Core DFA), while lower 2-4 digits branch freely to encode exact
    measurements / catalog sub-indices (high Hapax%, high Heaps beta, higher Hapax h2).
    """
    streams: dict[str, list[str]] = {}
    # Upper positional core (slots 0..2, 12 glyphs): 4 × 4 × 4 = 64 core prefixes (Zipf-skewed)
    u0 = list("abcd")
    u1 = list("efgh")
    u2 = list("ijkl")
    # Lower free precision tail (10 glyphs: m..v, free digits 0..9, length 0..4)
    tail_digits = list("mnopqrstuv")

    # (D1) Hybrid Upper Positional Core + Lower Free-Digit Tail (Zipf)
    rng = np.random.default_rng(113031)
    core_codes = [a + b + c for a in u0 for b in u1 for c in u2]
    # Add short 2-char core codes (16) -> 80 total core heads
    core_codes += [a + b for a in u0 for b in u1]
    ranks_c = np.arange(1, len(core_codes) + 1, dtype=float)
    p_core = 1.0 / (ranks_c ** 1.25)
    p_core /= p_core.sum()

    d1_toks = []
    for _ in range(W_SIZE):
        head = str(rng.choice(core_codes, p=p_core))
        # 58% bare or 1-digit standard measurement (Core), 42% multi-digit exact tail (Hapax)
        r = rng.random()
        if r < 0.35:
            tok = head
        elif r < 0.62:
            tok = head + tail_digits[int(rng.choice(10, p=[0.28, 0.22, 0.16, 0.12, 0.08, 0.05, 0.03, 0.02, 0.02, 0.02]))]
        else:
            t_len = int(rng.choice([2, 3, 4], p=[0.45, 0.38, 0.17]))
            tok = head + "".join(tail_digits[int(d)] for d in rng.integers(0, 10, size=t_len))
        d1_toks.append(tok)
    streams["D1_Hybrid_PosCore_FreeTail_Zipf"] = d1_toks

    # (D2) Hybrid Upper Positional Core + Alfonsine Sexagesimal Lower Tail (real DISHAS values)
    rng = np.random.default_rng(113032)
    alf_arr = np.array(alf_vals, dtype=int)
    d2_toks = []
    for _ in range(W_SIZE):
        head = str(rng.choice(core_codes, p=p_core))
        r = rng.random()
        if r < 0.35:
            tok = head
        elif r < 0.60:
            v = int(rng.choice(alf_arr)) % 10
            tok = head + tail_digits[v]
        else:
            # 2-to-4 decimal digits derived from real Alfonsine sexagesimal cells
            v1 = int(rng.choice(alf_arr))
            v2 = int(rng.choice(alf_arr))
            s_digits = f"{v1:02d}{v2:02d}"
            t_len = int(rng.choice([2, 3, 4], p=[0.40, 0.35, 0.25]))
            tok = head + "".join(tail_digits[int(ch)] for ch in s_digits[:t_len])
        d2_toks.append(tok)
    streams["D2_Hybrid_PosCore_FreeTail_Alfonsine"] = d2_toks
    return streams


def eval_system(
    name: str,
    family: str,
    tokens: list[str],
    ms_paleo_hist: Counter,
    ms_paleo_q: int,
) -> dict:
    w_res = eval_window_cliff_and_fp8(tokens, W_SIZE, family)
    cnt = Counter(tokens[:W_SIZE])

    # 1. Exact Paleo length-histogram-matched Minimal DFA (n=332)
    sampled_match, exact_ok = match_length_histogram(cnt, ms_paleo_hist)
    topo_match = analyze_minimal_dfa_topology(sampled_match)
    decomp_match = decompile_minimal_dfa(sampled_match, f"{name}_Matched332")

    # 2. Natural own Core (f>=5) Minimal DFA (handles cases where numeral lengths differ from MS 408)
    own_core = sorted([w for w, c in cnt.items() if c >= 5])
    if len(own_core) < 10:
        own_core = [w for w, _ in cnt.most_common(min(332, len(cnt)))]
    topo_own = analyze_minimal_dfa_topology(own_core)
    decomp_own = decompile_minimal_dfa(own_core, f"{name}_OwnCore")

    top3_match = round(sum(b["pct_of_core_words"] for b in decomp_match["top5_bottlenecks"][:3]), 2)
    top3_own = round(sum(b["pct_of_core_words"] for b in decomp_own["top5_bottlenecks"][:3]), 2)

    return {
        "system": name,
        "family": family,
        "n_tokens": len(tokens[:W_SIZE]),
        "n_types": len(cnt),
        "mean_word_len": round(float(np.mean([len(w) for w in tokens[:W_SIZE]])), 3),
        "alphabet_size_core": decomp_match["alphabet_size"],
        # Matched-histogram (n=332) DFA metrics
        "matched_n_types": len(sampled_match),
        "matched_exact_hist": bool(exact_ok),
        "min_dfa_states": topo_match["min_dfa_states"],
        "ratio_vs_ms408_paleo": round(topo_match["min_dfa_states"] / ms_paleo_q, 3),
        "mdl_bits": round(topo_match["mdl_total_bits"], 1),
        "suf_pref_confluence": round(topo_match["suffix_to_prefix_merge_ratio"], 3),
        "forbidden_bigram_pct": decomp_match["forbidden_glyph_bigram_pct"],
        "top3_bottleneck_share_pct": top3_match,
        # Own-core (f>=5) DFA metrics
        "own_core_n_types": len(own_core),
        "own_core_dfa_states": topo_own["min_dfa_states"],
        "own_core_forbidden_bigram_pct": decomp_own["forbidden_glyph_bigram_pct"],
        "own_core_top3_bottleneck_pct": top3_own,
        # W=10,291 FP8 & Two-Tier metrics
        "h2_overall": w_res["h2_all"],
        "core_h2_matched": w_res["lm_h2_core"],
        "hapax_h2_matched": w_res["lm_h2_hapax"],
        "cliff_delta": w_res["lm_gap"],
        "heaps_beta": w_res["heaps_beta"],
        "hapax_pct": w_res["hapax_type_pct"],
        "passes_fp8": bool(w_res["passes_fp8"]),
        "passes_twotier": bool(
            w_res["lm_h2_core"] <= 1.45
            and w_res["lm_h2_hapax"] >= 2.00
            and w_res["lm_gap"] >= 0.60
        ),
        # Combined structural match against MS 408
        "passes_ms408_dfa_and_fp8": bool(
            w_res["passes_fp8"]
            and topo_match["min_dfa_states"] <= 150
            and decomp_match["forbidden_glyph_bigram_pct"] >= 70.0
        ),
    }


def run_exp1130() -> dict:
    q20_eva = load_q20_eva_tokens()
    q20_paleo = [to_paleo_1glyph(w) for w in q20_eva]

    paleo_cnt = Counter(q20_paleo[:W_SIZE])
    ms_paleo_core = sorted([w for w, c in paleo_cnt.items() if c >= 5])
    ms_paleo_hist = Counter(len(w) for w in ms_paleo_core)
    ms_paleo_topo = analyze_minimal_dfa_topology(ms_paleo_core)
    ms_paleo_q = ms_paleo_topo["min_dfa_states"]  # 104

    alf_vals, alf_real = load_alfonsine_values()

    rows = []
    # Baselines: MS 408 Q20 Paleo & EVA
    rows.append(eval_system("MS408_Q20_Paleo1G", "MS408_Reference", q20_paleo, ms_paleo_hist, ms_paleo_q))
    rows.append(eval_system("MS408_Q20_RawEVA", "MS408_Reference", q20_eva, ms_paleo_hist, ms_paleo_q))

    # Family A: Roman numerals
    for name, toks in generate_roman_streams(alf_vals).items():
        rows.append(eval_system(name, "A_Roman_Numerals", toks, ms_paleo_hist, ms_paleo_q))

    # Family B: 15c Apothecary weights
    for name, toks in generate_apothecary_streams().items():
        rows.append(eval_system(name, "B_Apothecary_Weights", toks, ms_paleo_hist, ms_paleo_q))

    # Family C: Base-60 / Base-12 positional slot-distinct
    for name, toks in generate_positional_slot_streams(alf_vals).items():
        rows.append(eval_system(name, "C_Positional_SlotDistinct", toks, ms_paleo_hist, ms_paleo_q))

    # Family D: Hybrid Upper Positional Core + Lower Free-Digit Tail
    for name, toks in generate_hybrid_core_freetail_streams(alf_vals).items():
        rows.append(eval_system(name, "D_Hybrid_PosCore_FreeTail", toks, ms_paleo_hist, ms_paleo_q))

    non_ms = [r for r in rows if r["family"] != "MS408_Reference"]
    n_fp8_pass = sum(1 for r in non_ms if r["passes_fp8"])
    n_tt_pass = sum(1 for r in non_ms if r["passes_twotier"])
    n_dfa_compact = sum(1 for r in non_ms if r["min_dfa_states"] <= 150)
    n_forb_70 = sum(1 for r in non_ms if r["forbidden_bigram_pct"] >= 70.0)
    n_joint_pass = sum(1 for r in non_ms if r["passes_ms408_dfa_and_fp8"])

    # Summarize per family
    fam_summary = {}
    for fam in ("A_Roman_Numerals", "B_Apothecary_Weights", "C_Positional_SlotDistinct", "D_Hybrid_PosCore_FreeTail"):
        sub = [r for r in non_ms if r["family"] == fam]
        fam_summary[fam] = {
            "n_variants": len(sub),
            "dfa_q_range": [min(r["min_dfa_states"] for r in sub), max(r["min_dfa_states"] for r in sub)],
            "forbidden_bigram_pct_range": [min(r["forbidden_bigram_pct"] for r in sub), max(r["forbidden_bigram_pct"] for r in sub)],
            "h2_range": [min(r["h2_overall"] for r in sub), max(r["h2_overall"] for r in sub)],
            "heaps_beta_range": [min(r["heaps_beta"] for r in sub), max(r["heaps_beta"] for r in sub)],
            "hapax_pct_range": [min(r["hapax_pct"] for r in sub), max(r["hapax_pct"] for r in sub)],
            "fp8_passers": sum(1 for r in sub if r["passes_fp8"]),
            "twotier_passers": sum(1 for r in sub if r["passes_twotier"]),
            "joint_dfa_fp8_passers": sum(1 for r in sub if r["passes_ms408_dfa_and_fp8"]),
        }

    result = {
        "experiment": "Exp1130",
        "version": "v15.243.0",
        "title": "Positional/Additive Numeral Systems & 15c Medieval Apothecary Weight Codes vs MS 408 on Minimal DFA, Forbidden Bigrams & FP8/Two-Tier",
        "alfonsine_real_csv_loaded": alf_real,
        "alfonsine_n_cells": len(alf_vals),
        "ms408_paleo_reference": {
            "n_core_types": len(ms_paleo_core),
            "min_dfa_states": ms_paleo_q,
            "forbidden_bigram_pct": rows[0]["forbidden_bigram_pct"],
            "top3_bottleneck_share_pct": rows[0]["top3_bottleneck_share_pct"],
            "h2_overall": rows[0]["h2_overall"],
            "core_h2_matched": rows[0]["core_h2_matched"],
            "hapax_h2_matched": rows[0]["hapax_h2_matched"],
            "cliff_delta": rows[0]["cliff_delta"],
            "heaps_beta": rows[0]["heaps_beta"],
            "hapax_pct": rows[0]["hapax_pct"],
        },
        "summary_counts": {
            "total_non_ms408_systems": len(non_ms),
            "dfa_compact_le_150": n_dfa_compact,
            "forbidden_bigram_ge_70pct": n_forb_70,
            "fp8_passers": n_fp8_pass,
            "twotier_passers": n_tt_pass,
            "joint_dfa_and_fp8_passers": n_joint_pass,
        },
        "family_summary": fam_summary,
        "systems": rows,
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


if __name__ == "__main__":
    res = run_exp1130()
    print("=== Exp1130: Positional/Additive Numerals & Apothecary Codes vs MS 408 ===")
    print(f"Alfonsine real CSV loaded: {res['alfonsine_real_csv_loaded']} (N={res['alfonsine_n_cells']})")
    print(f"{'System':<36} {'|Q|':>5} {'Ratio':>6} {'Forb%':>6} {'Top3%':>6} {'h2':>5} {'Core':>5} {'Hpx':>5} {'beta':>6} {'Hpx%':>6} {'FP8':>5} {'TT':>4}")
    for r in res["systems"]:
        print(
            f"{r['system']:<36} {r['min_dfa_states']:>5} {r['ratio_vs_ms408_paleo']:>5.2f}x "
            f"{r['forbidden_bigram_pct']:>5.1f}% {r['top3_bottleneck_share_pct']:>5.1f}% "
            f"{r['h2_overall']:>5.2f} {r['core_h2_matched']:>5.2f} {r['hapax_h2_matched']:>5.2f} "
            f"{r['heaps_beta']:>6.3f} {r['hapax_pct']:>5.1f}% {str(r['passes_fp8']):>5} {str(r['passes_twotier']):>4}"
        )
    print("Summary:", res["summary_counts"])
