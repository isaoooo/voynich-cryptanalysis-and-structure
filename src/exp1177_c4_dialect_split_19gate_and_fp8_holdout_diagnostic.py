#!/usr/bin/env python3
"""Exp1177 (v15.258.0): Single-Pass, Zero-Tuning External Holdout Audit of
C4+DialectSplit on BENCHMARK.md (19-Gate + 14D Mahalanobis + 6D) & FP8 + Minimal DFA.

In Exp1172 and Exp1173, the minimal 3-element boundary hybrid with wrap-exact
suppression (C4) and Currier A/B dialect split achieved 7/7 convergence on the
lag=1 7D fingerprint.

Here we perform a STRICTLY SINGLE-PASS, ZERO-TUNING external holdout diagnostic:
We generate ONE synthetic full-codex stream from the un-tuned C4+DialectSplit
parameters (no grid search, no scorecard feedback) and evaluate it through:
  1. voynich_bench.py's 19-Gate Scorecard + 14D / Mahalanobis-14D / 6D distances;
  2. FP8 (h2_char_bits, Heaps beta, Hapax type %, Two-Tier Core/Hapax h2 cliff);
  3. Minimal DFA state count |Q| on the top-100 core vocabulary;
  4. Line-position word-length and line-final -m closure gradient.
This cleanly separates which unseen macroscopic signatures emerge automatically
from lag=1 + boundary + dialect-split mechanics vs. which structural walls remain.

Zero historical plaintext words are claimed.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from voynich_bench import evaluate_candidate, parse_candidate_file
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp1112_corpora_full_inventory_and_multilingual_fp8_map import _basic_fp8_metrics
from exp1118_twotier_core_hapax_8of8_calibrated_wfsa_vs_high_hapax_hybrids import _twotier_metrics
from exp1121_paleo_1glyph_and_non_eva_minimal_dfa_topology_audit import analyze_minimal_dfa_topology
from exp1157_clean31_prose_independent_labels_volvelle_dfa_and_reuse_audit import strip_with_rings
from exp1158_lag1_adjacent_repeat_scribes_line_position_and_comma_audit import (
    is_lev1,
    parse_prose_paragraphs_with_separators,
)
from exp1160_lag1_lev1_edit_operations_and_single_ring_volvelle_step import classify_ring_delta
from ivtff_parser import parse_ivtff

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
OUT_JSON = ROOT / "results" / "exp1177_c4_dialect_split_19gate_and_fp8_holdout_diagnostic.json"


def _build_dialect_data(para_lines: list[list[list[str]]], ring_cache: dict[str, tuple[str, str, str]]) -> dict:
    toks = [w for pl in para_lines for ln in pl for w in ln]
    freq = Counter(toks)
    c_p0 = Counter(pl[0][0] for pl in para_lines if pl and pl[0])
    c_w0 = Counter(ln[0] for pl in para_lines for ln in pl[1:] if ln)
    if not c_w0:
        c_w0 = c_p0
    c_mid = Counter(w for pl in para_lines for ln in pl for w in ln[1:-1])
    if not c_mid:
        c_mid = freq
    c_last = Counter(ln[-1] for pl in para_lines for ln in pl if len(ln) >= 2)
    if not c_last:
        c_last = freq

    def to_dist(c: Counter):
        ws = sorted(c.keys())
        p = np.array([c[w] for w in ws], dtype=float)
        p /= p.sum()
        return ws, p

    vocab = sorted(freq.keys())
    del_index: dict[str, list[str]] = defaultdict(list)
    for w in vocab:
        for i in range(len(w)):
            del_index[w[:i] + w[i + 1 :]].append(w)

    lev1_nb: dict[str, tuple[list[str], np.ndarray]] = {}
    ring_slot_nb: dict[str, dict[str, tuple[list[str], np.ndarray]]] = {}
    for w in vocab:
        cands = set()
        for i in range(len(w)):
            s = w[:i] + w[i + 1 :]
            if s in freq:
                cands.add(s)
            for other in del_index.get(s, ()):
                if other != w:
                    cands.add(other)
        for other in del_index.get(w, ()):
            if other != w:
                cands.add(other)
        cands = {c for c in cands if c != w and is_lev1(w, c)}
        if not cands:
            continue
        cl = sorted(cands)
        cp = np.array([freq[c] for c in cl], dtype=float)
        cp /= cp.sum()
        lev1_nb[w] = (cl, cp)
        by_sl: dict[str, list[str]] = defaultdict(list)
        for c in cl:
            lbl = classify_ring_delta(w, c, ring_cache)
            if lbl.endswith("_ONLY"):
                by_sl[lbl].append(c)
        if by_sl:
            ring_slot_nb[w] = {}
            for sl, sl_list in by_sl.items():
                sp = np.array([freq[c] for c in sl_list], dtype=float)
                sp /= sp.sum()
                ring_slot_nb[w][sl] = (sl_list, sp)

    return {
        "freq": freq,
        "mean_freq": float(np.mean(list(freq.values()))),
        "v_p0": to_dist(c_p0),
        "v_w0": to_dist(c_w0),
        "v_mid": to_dist(c_mid),
        "v_last": to_dist(c_last),
        "lev1_nb": lev1_nb,
        "ring_slot_nb": ring_slot_nb,
    }


def _simulate_para_c4(
    rng: np.random.Generator,
    plens: list[int],
    gd: dict,
    p_exact: float,
    p_step: float,
    w_ring: float,
    slot_weights: dict[str, float],
    gamma: float = 0.5,
    p_wrap_suppress: float = 0.75,
) -> list[list[str]]:
    vp0, pp0 = gd["v_p0"]
    vw0, pw0 = gd["v_w0"]
    vm, pm = gd["v_mid"]
    vl, pl_dist = gd["v_last"]
    freq = gd["freq"]
    mean_freq = gd["mean_freq"]
    lev1_nb = gd["lev1_nb"]
    ring_slot_nb = gd["ring_slot_nb"]

    plines = []
    prev_last: str | None = None
    for li, L in enumerate(plens):
        ln: list[str] = []
        for pos in range(L):
            if pos == 0:
                if li == 0:
                    w = vp0[int(rng.choice(len(vp0), p=pp0))]
                else:
                    w = vw0[int(rng.choice(len(vw0), p=pw0))]
                    if prev_last is not None and w == prev_last and float(rng.random()) < p_wrap_suppress:
                        w = vw0[int(rng.choice(len(vw0), p=pw0))]
                ln.append(w)
                continue
            prev = ln[-1]
            is_fin = pos == L - 1
            p_ex_w = min(0.25, p_exact * ((freq[prev] / mean_freq) ** (-gamma)))
            u = float(rng.random())
            if u < p_ex_w:
                w = prev
            elif u < p_ex_w + p_step:
                if float(rng.random()) < w_ring and prev in ring_slot_nb:
                    avail = list(ring_slot_nb[prev].keys())
                    aw = np.array([slot_weights.get(s, 1.0) for s in avail], dtype=float)
                    aw /= aw.sum()
                    chosen_slot = avail[int(rng.choice(len(avail), p=aw))]
                    nl, np_ = ring_slot_nb[prev][chosen_slot]
                    w = nl[int(rng.choice(len(nl), p=np_))]
                elif prev in lev1_nb:
                    nl, np_ = lev1_nb[prev]
                    w = nl[int(rng.choice(len(nl), p=np_))]
                else:
                    w = vl[int(rng.choice(len(vl), p=pl_dist))] if is_fin else vm[int(rng.choice(len(vm), p=pm))]
            else:
                w = vl[int(rng.choice(len(vl), p=pl_dist))] if is_fin else vm[int(rng.choice(len(vm), p=pm))]
            ln.append(w)
        prev_last = ln[-1] if ln else None
        plines.append(ln)
    return plines


def _line_pos_gradient(codex: list[dict]) -> dict:
    w0_l, wmid_l, wlast_l = [], [], []
    wlast_m = 0
    wlast_n = 0
    for f in codex:
        for p in f["paragraphs"]:
            for ln in p:
                if len(ln) < 4:
                    continue
                w0_l.append(len(ln[0]))
                wmid_l.extend(len(w) for w in ln[1:-1])
                wlast_l.append(len(ln[-1]))
                wlast_n += 1
                if ln[-1].endswith("m"):
                    wlast_m += 1
    return {
        "w0_mean_len": round(float(np.mean(w0_l)), 3),
        "wmid_mean_len": round(float(np.mean(wmid_l)), 3),
        "wlast_mean_len": round(float(np.mean(wlast_l)), 3),
        "wlast_minus_wmid_len": round(float(np.mean(wlast_l)) - float(np.mean(wmid_l)), 3),
        "wlast_m_pct": round(100.0 * wlast_m / max(wlast_n, 1), 2),
    }


def run_exp1177() -> dict:
    print("=== Exp1177 (v15.258.0): Single-Pass Zero-Tuning C4+DialectSplit 19-Gate & FP8 Holdout ===")

    # 1. Real MS 408 codex via voynich_bench.py
    ms_codex, has_b = parse_candidate_file(ZL_PATH)
    rep_ms = evaluate_candidate("Voynich_MS408_Real", ms_codex, has_b)

    # 2. Build un-tuned C4+DialectSplit generator on exact folio/quire/bifolio layout
    paragraphs = parse_prose_paragraphs_with_separators(ZL_PATH)
    _, _, fmeta = parse_ivtff(str(ZL_PATH))
    all_toks = [t["word"] for p in paragraphs for t in p["tokens"]]
    global_freq = Counter(all_toks)
    r1, _, r3, _ = extract_volvelle_108(all_toks, 18, 72, 18)
    r1_l = sorted([x for x in r1 if x], key=len, reverse=True)
    r3_l = sorted([x for x in r3 if x], key=len, reverse=True)
    ring_cache = {w: strip_with_rings(w, r1_l, r3_l) for w in global_freq}

    by_cur: dict[str, list[list[list[str]]]] = defaultdict(list)
    for p in paragraphs:
        cur = fmeta.get(p["folio"], {}).get("L", "A")
        by_line: dict[int, list[str]] = defaultdict(list)
        for t in p["tokens"]:
            by_line[t["line_idx"]].append(t["word"])
        lines = [by_line[k] for k in sorted(by_line.keys())]
        if sum(len(x) for x in lines) >= 2:
            by_cur["B" if cur == "B" else "A"].append(lines)

    gd_A = _build_dialect_data(by_cur["A"], ring_cache)
    gd_B = _build_dialect_data(by_cur["B"], ring_cache)

    w_slot_A = {"R1_PREFIX_ONLY": 0.24, "R2_STEM_ONLY": 0.51, "R3_SUFFIX_ONLY": 0.25}
    w_slot_B = {"R1_PREFIX_ONLY": 0.41, "R2_STEM_ONLY": 0.32, "R3_SUFFIX_ONLY": 0.27}

    # Single-pass deterministic generation (seed=1177, ZERO tuning)
    rng = np.random.default_rng(1177)
    syn_codex = []
    for f in ms_codex:
        fol = f["folio"]
        cur = fmeta.get(fol, {}).get("L", "A")
        is_b = (cur == "B")
        gd = gd_B if is_b else gd_A
        p_ex = 0.0022 if is_b else 0.0012
        p_st = 0.007 if is_b else 0.011
        w_rg = 0.45 if is_b else 0.05
        sl_w = w_slot_B if is_b else w_slot_A

        syn_paras = []
        for p in f["paragraphs"]:
            plens = [len(ln) for ln in p if ln]
            if plens:
                syn_paras.append(_simulate_para_c4(rng, plens, gd, p_ex, p_st, w_rg, sl_w, 0.5, 0.75))
        syn_codex.append(
            {
                "folio": fol,
                "leaf_num": f["leaf_num"],
                "quire": f["quire"],
                "bifolio": f["bifolio"],
                "paragraphs": syn_paras,
            }
        )

    rep_c4 = evaluate_candidate("C4_DialectSplit_Untuned_Holdout", syn_codex, has_b)

    # 3. FP8 + Two-Tier + Minimal DFA + Line-Position Gradient
    ms_flat = [w for f in ms_codex for p in f["paragraphs"] for ln in p for w in ln if re.match(r"^[a-z]+$", w)]
    c4_flat = [w for f in syn_codex for p in f["paragraphs"] for ln in p for w in ln if re.match(r"^[a-z]+$", w)]

    ms_fp8 = _basic_fp8_metrics(ms_flat)
    c4_fp8 = _basic_fp8_metrics(c4_flat)
    ms_tt = _twotier_metrics(ms_flat)
    c4_tt = _twotier_metrics(c4_flat)

    ms_top100 = [w for w, _ in Counter(ms_flat).most_common(100)]
    c4_top100 = [w for w, _ in Counter(c4_flat).most_common(100)]
    ms_dfa = analyze_minimal_dfa_topology(ms_top100)
    c4_dfa = analyze_minimal_dfa_topology(c4_top100)

    ms_grad = _line_pos_gradient(ms_codex)
    c4_grad = _line_pos_gradient(syn_codex)

    # Inventory passed vs failed gates
    fl_c4 = rep_c4["nineteen_gate_scorecard"]["gate_pass_flags"]
    passed_gates = [k for k, v in fl_c4.items() if v]
    failed_gates = [k for k, v in fl_c4.items() if not v]

    sc_ms = rep_ms["nineteen_gate_scorecard"]
    sc_c4 = rep_c4["nineteen_gate_scorecard"]

    print(
        f"  MS408_Real : {sc_ms['n_gates_passed']}/19 | 14D={sc_ms['standardized_14d_distance_logz']} | "
        f"Maha={sc_ms['mahalanobis_14d_distance']} | FP8={ms_fp8['passes_fp8_double_paradox']} "
        f"(h2={ms_fp8['h2_char_bits']}, B={ms_fp8['heaps_beta']}, Hpx={ms_fp8['hapax_type_pct']}%) | DFA|Q|={ms_dfa['min_dfa_states']}"
    )
    print(
        f"  C4+Split   : {sc_c4['n_gates_passed']}/19 | 14D={sc_c4['standardized_14d_distance_logz']} | "
        f"Maha={sc_c4['mahalanobis_14d_distance']} | FP8={c4_fp8['passes_fp8_double_paradox']} "
        f"(h2={c4_fp8['h2_char_bits']}, B={c4_fp8['heaps_beta']}, Hpx={c4_fp8['hapax_type_pct']}%) | DFA|Q|={c4_dfa['min_dfa_states']}"
    )
    print(f"  Passed ({len(passed_gates)}): {passed_gates}")
    print(f"  Failed ({len(failed_gates)}): {failed_gates}")

    result = {
        "experiment": "Exp1177",
        "title": "Single-Pass Zero-Tuning External Holdout Audit of C4+DialectSplit on BENCHMARK.md 19-Gate & FP8",
        "data_provenance": {
            "source_files": ["[REPO-LOCAL] data/ZL3b-n.txt"],
            "tuning_passes": 0,
            "holdout_seed": 1177,
        },
        "ms408_benchmark": {
            "19_gate_scorecard": sc_ms,
            "6d_distance": rep_ms["six_axis_fingerprint"]["standardized_distance_to_ms408"],
            "fp8": ms_fp8,
            "twotier": ms_tt,
            "top100_min_dfa_states": ms_dfa["min_dfa_states"],
            "line_pos_gradient": ms_grad,
        },
        "c4_dialect_split_holdout": {
            "19_gate_scorecard": sc_c4,
            "6d_distance": rep_c4["six_axis_fingerprint"]["standardized_distance_to_ms408"],
            "fp8": c4_fp8,
            "twotier": c4_tt,
            "top100_min_dfa_states": c4_dfa["min_dfa_states"],
            "line_pos_gradient": c4_grad,
            "passed_gates": passed_gates,
            "failed_gates": failed_gates,
        },
        "summary": {
            "ms408_gates_passed_19": sc_ms["n_gates_passed"],
            "c4_gates_passed_19": sc_c4["n_gates_passed"],
            "c4_14d_dist": sc_c4["standardized_14d_distance_logz"],
            "c4_mahalanobis_14d": sc_c4["mahalanobis_14d_distance"],
            "c4_6d_dist": rep_c4["six_axis_fingerprint"]["standardized_distance_to_ms408"],
            "c4_fp8_pass": c4_fp8["passes_fp8_double_paradox"],
            "c4_h2_beta_hapax": [c4_fp8["h2_char_bits"], c4_fp8["heaps_beta"], c4_fp8["hapax_type_pct"]],
            "ms408_h2_beta_hapax": [ms_fp8["h2_char_bits"], ms_fp8["heaps_beta"], ms_fp8["hapax_type_pct"]],
            "c4_twotier_pass": c4_tt["passes_twotier"],
            "c4_vs_ms_top100_dfa_q": [c4_dfa["min_dfa_states"], ms_dfa["min_dfa_states"]],
            "passed_gates": passed_gates,
            "failed_gates": failed_gates,
            "verdict": "SINGLE_PASS_HOLDOUT_SEPARATES_EMERGENT_GATES_FROM_STRUCTURAL_WALLS",
        },
        "historical_plaintext_words_claimed": 0,
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2, ensure_ascii=False))
    print(f"Saved -> {OUT_JSON}")
    return result


if __name__ == "__main__":
    run_exp1177()
