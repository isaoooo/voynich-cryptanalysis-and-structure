#!/usr/bin/env python3
"""
Exp712 (710-Experiment Milestone — Core Paradox Showdown):
Which Origin Mechanism Simultaneously Produces:
  (1) Zero Interior Stem Order (<= +0.10b),
  (2) Positive Interior Affix Order (>= +0.06b),
  (3) Line-Break Reset (wrap_ret <= 20%),
  (4) Positive Slot-Demeaned Lag-1 Word-Length Coupling (sdL1_z >= +4.0),
  (5) Lag-2 Null (sdL2_z <= +2.5), AND
  (6) Folio-Level Topic Burstiness (Fano >= 1.10)?
================================================================================
Exp709 exposed a sharp paradox: Timm-Schinner & Greshko Naibbe matched MS 408's
near-zero interior stem order, yet BOTH fail wrap-reset & adj_len_r; meanwhile
all natural languages & word-level Latin ciphers fail zero interior stem order.

This experiment tests 4 competing generative mechanisms head-to-head on ALL 6 gates:
  - Target: MS408_All_SelFused
  - Baseline: Real_Latin_Macer_1Line
  - Mech1_Homophonic_Rechunk_Latin   (re-chunks & homophonically splits real Latin across word boundaries)
  - Mech2_SelfCitation_LineReset     (Timm-Schinner-style local copying with line-break reset)
  - Mech3_TopicBag_StatefulSeamAffix (unordered folio topic stem pool + line-edge markers + stateful seam affixes)
  - Mech4_OrderedLatin_StatefulAffix (real ordered Latin stems + strong stateful seam affixes)
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp695_comma_fusion_and_it2a_adj_len_r_survival_test import parse_zl_with_seps
from exp700_700exp_milestone_dual_debiased_mechanism_showdown import evaluate_7metrics
from exp702_selective_attested_comma_fusion_sensitivity import selective_fuse
from exp706_order_free_stem_set_vs_ordered_affix_information_test import euro_split, ms_split
from exp707_ms408_stem_order_edge_vs_interior_decomposition import decompose_edge_vs_interior


def gen_mech1_homophonic_rechunk_latin(latin_lines: list[list[str]], seed: int = 7121) -> list[list[str]]:
    """Naibbe-style homophonic bigram re-chunking of real Latin (destroys word boundaries)."""
    rng = np.random.default_rng(seed)
    # Continuous char stream per line (reset at line breaks), split into 2-char chunks -> 3 homophones each
    sylls = ["ch", "sh", "qo", "ok", "ot", "da", "ol", "or", "al", "ar", "dy", "ey", "in", "an", "ai", "ee", "ck", "ct", "ke", "te"]
    table = {}
    out = []
    for ln in latin_lines:
        s = "".join(ln)
        chunks = [s[i:i + 2] for i in range(0, len(s) - 1, 2)]
        ws = []
        buf = ""
        for ch in chunks:
            if ch not in table:
                table[ch] = ["".join(rng.choice(sylls, size=int(rng.choice([1, 2])))) for _ in range(3)]
            tok = table[ch][int(rng.integers(0, 3))]
            buf += tok
            if len(buf) >= int(rng.choice([4, 5, 6])):
                ws.append(buf)
                buf = ""
        if buf:
            ws.append(buf)
        if len(ws) >= 5:
            out.append(ws)
    return out


def gen_mech2_selfcitation_linereset(ms_lines: list[list[str]], n_lines: int = 2200, seed: int = 7122) -> list[list[str]]:
    """Timm-Schinner-style self-citation with forced line-break reset & 1-char mutation."""
    rng = np.random.default_rng(seed)
    vocab = sorted({w for ln in ms_lines for w in ln if 3 <= len(w) <= 8})
    alpha = list("acdehiklmnopqrsty")
    lines = []
    # Maintain a sliding window of recent lines on the current "folio" (20 lines)
    recent = list(rng.choice(vocab, size=40, replace=False))
    for i in range(n_lines):
        if i % 20 == 0:
            recent = list(rng.choice(vocab, size=35, replace=False))
        L = int(rng.choice([6, 7, 8, 9]))
        ln = []
        for j in range(L):
            w = str(rng.choice(recent))
            if rng.random() < 0.30 and len(w) >= 3:
                pos = int(rng.integers(0, len(w)))
                w = w[:pos] + str(rng.choice(alpha)) + w[pos + 1:]
            ln.append(w)
            recent.append(w)
            if len(recent) > 60:
                recent.pop(0)
        lines.append(ln)
    return lines


def gen_mech3_topicbag_stateful_seam(latin_words: list[str], n_lines: int = 2200, seed: int = 7123) -> list[list[str]]:
    """
    Mechanism 3: Unordered folio-topic stem bag + line-edge framing + stateful seam affixes.
    - Each folio (20 lines) draws from a localized topic bag of 30 stems (no interior stem syntax!).
    - Line-start w_0 and line-end w_{L-1} have dedicated edge stem subsets.
    - Affixes follow a 2-state Markov seam rule (bare/short vs prefixed/long) that RESETS at every line break.
    """
    rng = np.random.default_rng(seed)
    stems = sorted({w[:-2] if len(w) > 4 else w for w in latin_words if 2 <= len(w) <= 6})[:500]
    w0_stems = stems[:30]
    wl_stems = stems[30:60]
    body_stems = stems[60:]

    short_prefs = ["", "", "o", "d"]
    short_sufs = ["", "", "r", "l", "n"]
    long_prefs = ["qo", "qok", "ch", "sh", "ot"]
    long_sufs = ["edy", "ey", "aiin", "dy", "ain"]

    lines = []
    for i in range(n_lines):
        if i % 20 == 0:
            active = list(rng.choice(body_stems, size=28, replace=False))
            wts = 1.0 / np.arange(1, 29)
            wts /= wts.sum()
        L = int(rng.choice([6, 7, 8, 9]))
        state = 0  # Reset at every line break!
        ln = []
        for j in range(L):
            if j == 0:
                st = str(rng.choice(w0_stems))
            elif j == L - 1:
                st = str(rng.choice(wl_stems))
            else:
                st = str(rng.choice(active, p=wts))
            # Stateful seam affix choice (p_stay = 0.72 -> positive lag-1, null lag-2!)
            if state == 0:
                pr = str(rng.choice(short_prefs))
                sf = str(rng.choice(short_sufs))
                next_state = 1 if rng.random() < 0.28 else 0
            else:
                pr = str(rng.choice(long_prefs))
                sf = str(rng.choice(long_sufs))
                next_state = 0 if rng.random() < 0.28 else 1
            if j == L - 1:
                sf = "m" if rng.random() < 0.35 else "y"
            ln.append(f"{pr}|{st}|{sf}")
            state = next_state
        lines.append(ln)
    return lines


def gen_mech4_ordered_latin_stateful_seam(latin_lines: list[list[str]], seed: int = 7124) -> list[list[str]]:
    """Mechanism 4: Authentic ORDERED Latin stems + the exact same stateful seam affixes as Mech3."""
    rng = np.random.default_rng(seed)
    short_prefs = ["", "", "o", "d"]
    short_sufs = ["", "", "r", "l", "n"]
    long_prefs = ["qo", "qok", "ch", "sh", "ot"]
    long_sufs = ["edy", "ey", "aiin", "dy", "ain"]
    lines = []
    for ln in latin_lines:
        if len(ln) < 5:
            continue
        state = 0
        out_ln = []
        for j, w in enumerate(ln):
            st = w[:-2] if len(w) > 4 else w
            if state == 0:
                pr = str(rng.choice(short_prefs))
                sf = str(rng.choice(short_sufs))
                next_state = 1 if rng.random() < 0.28 else 0
            else:
                pr = str(rng.choice(long_prefs))
                sf = str(rng.choice(long_sufs))
                next_state = 0 if rng.random() < 0.28 else 1
            if j == len(ln) - 1:
                sf = "m" if rng.random() < 0.35 else "y"
            out_ln.append(f"{pr}|{st}|{sf}")
            state = next_state
        lines.append(out_ln)
    return lines


def pipe_split(w: str) -> tuple[str, str]:
    p, st, s = w.split("|")
    return st, f"{p or '_'}+{s or '_'}"


def eval_paradox_6gates(name: str, lines: list[list[str]], splitter, is_piped: bool = False, seed: int = 7120) -> dict:
    plain_lines = [[w.replace("|", "") for w in ln] for ln in lines] if is_piped else lines
    ev7 = evaluate_7metrics(name, plain_lines, n_shuf=60, seed=seed)
    ei = decompose_edge_vs_interior(name, lines, splitter, n_shuf=10, seed=seed + 100)

    gates = {
        "G1_ZeroInteriorStem_le_010b": ei["stem_interior_only_bits"] <= 0.10,
        "G2_PosInteriorAffix_ge_006b": ei["affix_interior_only_bits"] >= 0.06,
        "G3_WrapReset_le_20pct": (ev7["inline_mi_bits"] >= 0.04) and (ev7["wrap_ret_pct"] <= 20.0),
        "G4_SlotDemeanedLag1_z_ge_4": ev7["slot_demeaned_lag1_z"] >= 4.0,
        "G5_Lag2Null_le_25": ev7["slot_demeaned_lag2_z"] <= 2.5,
        "G6_TopicFano_ge_110": ev7["fano_burstiness"] >= 1.10,
    }
    return {
        "name": name,
        "stem_interior_bits": ei["stem_interior_only_bits"],
        "affix_interior_bits": ei["affix_interior_only_bits"],
        "wrap_ret_pct": ev7["wrap_ret_pct"],
        "inline_mi_bits": ev7["inline_mi_bits"],
        "sdL1_z": ev7["slot_demeaned_lag1_z"],
        "sdL2_z": ev7["slot_demeaned_lag2_z"],
        "fano": ev7["fano_burstiness"],
        "gates": gates,
        "n_gates_passed": sum(1 for v in gates.values() if v),
    }


def run_exp712() -> dict:
    print("=== Exp712 (710-Exp Milestone Core Paradox Showdown): 6 Joint Gates ===")
    zl_raw = parse_zl_with_seps(ROOT / "data/ZL3b-n.txt")
    clear_zl = {w for _, toks, seps in zl_raw for i, w in enumerate(toks) if not (i > 0 and seps[i - 1] == ",") and not (i < len(seps) and seps[i] == ",")}
    ms_lines = [selective_fuse(toks, seps, clear_zl, fuse_all=False)[0] for _, toks, seps in zl_raw]
    ms_lines = [ln for ln in ms_lines if len(ln) >= 5]

    med = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    macer_raw = med["Macer_Floridus_DeViribusHerbarum_11c"]["authentic_hexameter_lines"]
    macer_lines = [[w.lower() for w in ln if w.isalpha()] if isinstance(ln, list) else [w.lower() for w in re.findall(r"[A-Za-z]+", ln)] for ln in macer_raw]
    macer_lines = [ln for ln in macer_lines if len(ln) >= 5]
    apic_ws = [w.lower() for w in med["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha()]

    m1 = gen_mech1_homophonic_rechunk_latin(macer_lines, seed=7121)
    m2 = gen_mech2_selfcitation_linereset(ms_lines, n_lines=2200, seed=7122)
    m3 = gen_mech3_topicbag_stateful_seam(apic_ws, n_lines=2200, seed=7123)
    m4 = gen_mech4_ordered_latin_stateful_seam(macer_lines, seed=7124)

    specs = [
        ("MS408_All_SelFused", ms_lines, ms_split, False),
        ("Real_Latin_Macer_1Line", macer_lines, euro_split, False),
        ("Mech1_Homophonic_Rechunk_Latin", m1, ms_split, False),
        ("Mech2_SelfCitation_LineReset", m2, ms_split, False),
        ("Mech3_TopicBag_StatefulSeam", m3, pipe_split, True),
        ("Mech4_OrderedLatin_StatefulSeam", m4, pipe_split, True),
    ]

    rows = []
    for idx, (nm, lns, sp, piped) in enumerate(specs):
        r = eval_paradox_6gates(nm, lns, sp, is_piped=piped, seed=71200 + idx * 10)
        rows.append(r)
        print(
            f"  {nm:32s}: StInt={r['stem_interior_bits']:+.3f}b AfInt={r['affix_interior_bits']:+.3f}b "
            f"Wrap={r['wrap_ret_pct']:5.1f}% sdL1={r['sdL1_z']:+6.2f} sdL2={r['sdL2_z']:+5.2f} "
            f"Fano={r['fano']:.2f} | {r['n_gates_passed']}/6"
        )

    by_nm = {r["name"]: r for r in rows}
    out = {
        "experiment": "Exp712_710Exp_Milestone_ZeroInteriorOrder_vs_TopicReset_Paradox",
        "milestone": "710-Experiment Milestone",
        "systems": rows,
        "summary": {
            "ms408_gates_of_6": by_nm["MS408_All_SelFused"]["n_gates_passed"],
            "macer_gates_of_6": by_nm["Real_Latin_Macer_1Line"]["n_gates_passed"],
            "mech1_homophonic_rechunk_gates_of_6": by_nm["Mech1_Homophonic_Rechunk_Latin"]["n_gates_passed"],
            "mech2_selfcitation_gates_of_6": by_nm["Mech2_SelfCitation_LineReset"]["n_gates_passed"],
            "mech3_topicbag_stateful_gates_of_6": by_nm["Mech3_TopicBag_StatefulSeam"]["n_gates_passed"],
            "mech4_orderedlatin_stateful_gates_of_6": by_nm["Mech4_OrderedLatin_StatefulSeam"]["n_gates_passed"],
        },
        "historical_plaintext_words_claimed": 0,
    }
    (ROOT / "results/exp712_710exp_milestone_zero_interior_order_vs_topic_reset_paradox.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp712()
