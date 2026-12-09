#!/usr/bin/env python3
"""Exp1171 (v15.256.0): Currier A (H1) vs Currier B (H2/H3) Divergence on ZL==IT
Unanimous Consensus Lines — delta_ring=1 Excess, R1/R2/R3 Ring-Slot Decomposition
& Dialect-Specific Mixing Ratio w_ring*(A) vs w_ring*(B) Estimation.

In Exp1168, noise-free ZL==IT unanimous lines (1,614 lines, 12,229 tokens) revealed
a sharp divergence between Currier A (all_lev1_ratio=1.644, delta_ring=1 excess=50.62%)
and Currier B (mid_exact_ratio=2.321, delta_ring=1 raw=67.53%, K*=108 token cov=84.10%).

Here we directly dissect Currier A vs Currier B (and Davis Scribes H1 vs H2 vs H3) on
both ZL==IT unanimous lines and full ZL prose:
  1. Exact delta_ring=1 raw & excess shares, plus R1 (prefix) / R2 (stem) / R3 (suffix)
     single-ring slot proportions among within-line Lev=1 pairs (Fisher / Chi-square).
  2. Dialect-specific K*=108 3-ring dictionary vs global K*=108 dictionary sensitivity
     check (testing whether Currier A's lower delta_ring=1 share is merely an artifact
     of fitting K*=108 on B-heavy global prose).
  3. Separate calibration of the boundary-aware hybrid mixing ratio w_ring*(A) vs
     w_ring*(B) via 5-seed sweeps across w_ring in {0.0, 0.25, 0.50, 0.75, 1.0}.

Zero historical plaintext words are claimed.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import chi2_contingency, fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp1157_clean31_prose_independent_labels_volvelle_dfa_and_reuse_audit import strip_with_rings
from exp1158_lag1_adjacent_repeat_scribes_line_position_and_comma_audit import is_lev1
from exp1160_lag1_lev1_edit_operations_and_single_ring_volvelle_step import classify_ring_delta
from exp1163_lev1_directional_asymmetry_and_comma_r2_spike_anatomy import (
    parse_it_prose_lines,
    parse_zl_prose_loci_with_ids,
)
from ivtff_parser import parse_ivtff

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
IT_PATH = ROOT / "data" / "transcriptions" / "IT2a-n.txt"
OUT_JSON = ROOT / "results" / "exp1171_unanimous_currier_ab_delta_ring1_and_wring_divergence.json"


def classify_slot_change(t1: tuple[str, str, str], t2: tuple[str, str, str]) -> str:
    d1 = t1[0] != t2[0]
    d2 = t1[1] != t2[1]
    d3 = t1[2] != t2[2]
    n_diff = int(d1) + int(d2) + int(d3)
    if n_diff == 1:
        if d1:
            return "R1_prefix_only"
        if d2:
            return "R2_stem_only"
        return "R3_suffix_only"
    if n_diff == 2:
        return "multi_ring_2"
    if n_diff == 3:
        return "multi_ring_3"
    return "same_rings"


def audit_cohort_ring_slots(
    lines: list[list[str]],
    ring_cache: dict[str, tuple[str, str, str]],
    n_shuf: int = 30,
    seed: int = 1171,
) -> dict:
    """Measure within-line Lev=1 delta_ring=1 raw/excess & R1/R2/R3 slot breakdown."""
    obs_lev1 = 0
    obs_d1 = 0
    obs_slots = Counter()
    all_toks = [w for ln in lines for w in ln]

    for ln in lines:
        for i in range(len(ln) - 1):
            w1, w2 = ln[i], ln[i + 1]
            if w1 == w2 or not is_lev1(w1, w2):
                continue
            obs_lev1 += 1
            t1, t2 = ring_cache[w1], ring_cache[w2]
            if classify_ring_delta(w1, w2, ring_cache).endswith("_ONLY"):
                obs_d1 += 1
            obs_slots[classify_slot_change(t1, t2)] += 1

    # Shuffle null preserving line lengths
    rng = np.random.default_rng(seed)
    null_lev1_list = []
    null_d1_list = []
    null_slots_acc = Counter()
    lens = [len(ln) for ln in lines]
    arr = list(all_toks)
    for _ in range(n_shuf):
        rng.shuffle(arr)
        nl1 = nd1 = 0
        idx = 0
        for L in lens:
            sub = arr[idx : idx + L]
            idx += L
            for i in range(L - 1):
                w1, w2 = sub[i], sub[i + 1]
                if w1 == w2 or not is_lev1(w1, w2):
                    continue
                nl1 += 1
                t1, t2 = ring_cache[w1], ring_cache[w2]
                if classify_ring_delta(w1, w2, ring_cache).endswith("_ONLY"):
                    nd1 += 1
                null_slots_acc[classify_slot_change(t1, t2)] += 1
        null_lev1_list.append(nl1)
        null_d1_list.append(nd1)

    null_l1_mu = float(np.mean(null_lev1_list))
    null_d1_mu = float(np.mean(null_d1_list))
    null_d1_sd = float(np.std(null_d1_list, ddof=1)) if n_shuf > 1 else 1.0
    excess_l1 = max(obs_lev1 - null_l1_mu, 1e-6)
    excess_d1 = obs_d1 - null_d1_mu
    d1_excess_pct = 100.0 * excess_d1 / excess_l1 if obs_lev1 > null_l1_mu + 1.0 else float("nan")

    slot_pct = {
        k: round(100.0 * obs_slots[k] / max(obs_lev1, 1), 2)
        for k in ("R1_prefix_only", "R2_stem_only", "R3_suffix_only", "multi_ring_2", "multi_ring_3")
    }
    d1_slot_share = {
        k: round(100.0 * obs_slots[k] / max(obs_d1, 1), 2)
        for k in ("R1_prefix_only", "R2_stem_only", "R3_suffix_only")
    }
    null_slot_pct = {
        k: round(100.0 * (null_slots_acc[k] / n_shuf) / max(null_l1_mu, 1.0), 2)
        for k in ("R1_prefix_only", "R2_stem_only", "R3_suffix_only", "multi_ring_2", "multi_ring_3")
    }

    return {
        "n_lines": len(lines),
        "n_tokens": len(all_toks),
        "obs_lev1_n": obs_lev1,
        "null_lev1_mean": round(null_l1_mu, 2),
        "lev1_ratio": round(obs_lev1 / max(null_l1_mu, 1e-6), 3),
        "obs_d1_n": obs_d1,
        "null_d1_mean": round(null_d1_mu, 2),
        "d1_raw_share_pct": round(100.0 * obs_d1 / max(obs_lev1, 1), 2),
        "null_d1_raw_share_pct": round(100.0 * null_d1_mu / max(null_l1_mu, 1e-6), 2),
        "d1_excess_share_pct": round(d1_excess_pct, 2) if not np.isnan(d1_excess_pct) else None,
        "d1_z": round((obs_d1 - null_d1_mu) / max(null_d1_sd, 1e-6), 2),
        "slot_counts": {k: obs_slots[k] for k in ("R1_prefix_only", "R2_stem_only", "R3_suffix_only", "multi_ring_2", "multi_ring_3")},
        "slot_share_of_all_lev1_pct": slot_pct,
        "slot_share_of_d1_pct": d1_slot_share,
        "null_slot_share_of_all_lev1_pct": null_slot_pct,
    }


def estimate_dialect_w_ring(
    lines: list[list[str]],
    ring_cache: dict[str, tuple[str, str, str]],
    target_d1_raw: float,
    target_d1_excess: float | None,
    seed_base: int,
) -> dict:
    """Sweep w_ring in {0.0, 0.25, 0.50, 0.75, 1.0} (5 seeds each) on dialect's own vocab & layout."""
    all_toks = [w for ln in lines for w in ln]
    freq = Counter(all_toks)
    vocab = sorted(freq.keys())
    c_init = Counter(ln[0] for ln in lines if ln)
    c_final = Counter(ln[-1] for ln in lines if len(ln) >= 2)
    c_mid = Counter(w for ln in lines for w in ln[1:-1])
    if not c_mid:
        c_mid = freq

    def to_dist(c: Counter):
        ws = sorted(c.keys())
        p = np.array([c[w] for w in ws], dtype=float)
        p /= p.sum()
        return ws, p

    v_init, p_init = to_dist(c_init)
    v_mid, p_mid = to_dist(c_mid)
    v_final, p_final = to_dist(c_final)

    del_index: dict[str, list[str]] = defaultdict(list)
    for w in vocab:
        for i in range(len(w)):
            del_index[w[:i] + w[i + 1 :]].append(w)

    lev1_nb: dict[str, tuple[list[str], np.ndarray]] = {}
    ring_nb: dict[str, tuple[list[str], np.ndarray]] = {}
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
        if cands:
            cl = sorted(cands)
            cp = np.array([freq[c] for c in cl], dtype=float)
            cp /= cp.sum()
            lev1_nb[w] = (cl, cp)
            rl = [c for c in cl if classify_ring_delta(w, c, ring_cache).endswith("_ONLY")]
            if rl:
                rp = np.array([freq[c] for c in rl], dtype=float)
                rp /= rp.sum()
                ring_nb[w] = (rl, rp)

    # Calibrate p_step empirically from dialect's own excess Lev=1 rate
    obs_pairs = sum(max(0, len(ln) - 1) for ln in lines)
    obs_info = audit_cohort_ring_slots(lines, ring_cache, n_shuf=10, seed=seed_base)
    p_step_emp = float(np.clip((obs_info["obs_lev1_n"] - obs_info["null_lev1_mean"]) / max(obs_pairs, 1), 0.004, 0.03))

    sweep = []
    lens = [len(ln) for ln in lines]
    for wi, w_ring in enumerate([0.0, 0.25, 0.50, 0.75, 1.0]):
        raw_vals = []
        exc_vals = []
        for s in range(5):
            rng = np.random.default_rng(seed_base + wi * 100 + s)
            syn_lines = []
            for L in lens:
                ln = [v_init[int(rng.choice(len(v_init), p=p_init))]]
                for pos in range(1, L):
                    prev = ln[-1]
                    is_fin = pos == L - 1
                    if float(rng.random()) < p_step_emp:
                        use_r = float(rng.random()) < w_ring
                        if use_r and prev in ring_nb:
                            nl, np_ = ring_nb[prev]
                            w = nl[int(rng.choice(len(nl), p=np_))]
                        elif prev in lev1_nb:
                            nl, np_ = lev1_nb[prev]
                            w = nl[int(rng.choice(len(nl), p=np_))]
                        else:
                            w = (
                                v_final[int(rng.choice(len(v_final), p=p_final))]
                                if is_fin
                                else v_mid[int(rng.choice(len(v_mid), p=p_mid))]
                            )
                    else:
                        w = (
                            v_final[int(rng.choice(len(v_final), p=p_final))]
                            if is_fin
                            else v_mid[int(rng.choice(len(v_mid), p=p_mid))]
                        )
                    ln.append(w)
                syn_lines.append(ln)
            res = audit_cohort_ring_slots(syn_lines, ring_cache, n_shuf=5, seed=seed_base + wi * 100 + s)
            raw_vals.append(res["d1_raw_share_pct"])
            if res["d1_excess_share_pct"] is not None:
                exc_vals.append(res["d1_excess_share_pct"])
        sweep.append(
            {
                "w_ring": w_ring,
                "d1_raw_share_mean": round(float(np.mean(raw_vals)), 2),
                "d1_raw_share_sd": round(float(np.std(raw_vals, ddof=1)), 2),
                "d1_excess_share_mean": round(float(np.mean(exc_vals)), 2) if exc_vals else None,
            }
        )

    # Interpolate w_ring_mle from raw share (stable even on smaller Currier A) and excess share
    r0, r1 = sweep[0]["d1_raw_share_mean"], sweep[-1]["d1_raw_share_mean"]
    w_mle_raw = float(np.clip((target_d1_raw - r0) / max(r1 - r0, 1e-6), 0.0, 1.0))
    w_mle_exc = None
    if target_d1_excess is not None and sweep[0]["d1_excess_share_mean"] is not None and sweep[-1]["d1_excess_share_mean"] is not None:
        e0, e1 = sweep[0]["d1_excess_share_mean"], sweep[-1]["d1_excess_share_mean"]
        w_mle_exc = round(float(np.clip((target_d1_excess - e0) / max(e1 - e0, 1e-6), 0.0, 1.0)), 3)

    return {
        "calibrated_p_step_emp": round(p_step_emp, 5),
        "target_d1_raw_share_pct": target_d1_raw,
        "target_d1_excess_share_pct": target_d1_excess,
        "w_ring_mle_from_raw_share": round(w_mle_raw, 3),
        "w_ring_mle_from_excess_share": w_mle_exc,
        "sweep_5seed": sweep,
    }


def run_exp1171() -> dict:
    print("=== Exp1171 (v15.256.0): Currier A (H1) vs Currier B (H2/H3) delta_ring=1 & w_ring* Divergence ===")

    _, _, fmeta = parse_ivtff(str(ZL_PATH))
    zl_loci = parse_zl_prose_loci_with_ids(ZL_PATH)
    it_lines = parse_it_prose_lines(IT_PATH)

    # Partition into full ZL and ZL==IT unanimous lines by Currier A/B and Davis H1/H2/H3
    full_all = []
    full_by_cur: dict[str, list[list[str]]] = defaultdict(list)
    unan_by_cur: dict[str, list[list[str]]] = defaultdict(list)
    unan_by_scr: dict[str, list[list[str]]] = defaultdict(list)
    full_by_scr: dict[str, list[list[str]]] = defaultdict(list)

    for ln in zl_loci:
        ws = ln["tokens"]
        if not ws:
            continue
        fol = ln["folio"]
        cur = fmeta.get(fol, {}).get("L", "?")
        scr = fmeta.get(fol, {}).get("H", "?")
        full_all.append(ws)
        if cur in ("A", "B"):
            full_by_cur[cur].append(ws)
        if scr in ("1", "2", "3"):
            full_by_scr[f"H{scr}"].append(ws)
        it_ws = it_lines.get((fol, ln["lid"]))
        if it_ws and it_ws == ws:
            if cur in ("A", "B"):
                unan_by_cur[cur].append(ws)
            if scr in ("1", "2", "3"):
                unan_by_scr[f"H{scr}"].append(ws)

    # Build Global K*=108 and Dialect-Specific K*=108 ring caches
    def make_ring_cache(train_lines: list[list[str]], vocab_words: set[str]) -> dict[str, tuple[str, str, str]]:
        toks = [w for ln in train_lines for w in ln]
        r1, _, r3, _ = extract_volvelle_108(toks, 18, 72, 18)
        r1_l = sorted([x for x in r1 if x], key=len, reverse=True)
        r3_l = sorted([x for x in r3 if x], key=len, reverse=True)
        return {w: strip_with_rings(w, r1_l, r3_l) for w in vocab_words}

    all_vocab = {w for ln in full_all for w in ln}
    rc_global = make_ring_cache(full_all, all_vocab)
    rc_curA = make_ring_cache(full_by_cur["A"], all_vocab)
    rc_curB = make_ring_cache(full_by_cur["B"], all_vocab)

    # 1. Unanimous lines audit (Global K*=108 + Dialect-Local K*=108)
    unan_A_glob = audit_cohort_ring_slots(unan_by_cur["A"], rc_global, n_shuf=30, seed=11711)
    unan_B_glob = audit_cohort_ring_slots(unan_by_cur["B"], rc_global, n_shuf=30, seed=11712)
    unan_A_loc = audit_cohort_ring_slots(unan_by_cur["A"], rc_curA, n_shuf=30, seed=11713)
    unan_B_loc = audit_cohort_ring_slots(unan_by_cur["B"], rc_curB, n_shuf=30, seed=11714)

    # 2. Full ZL prose cross-check (higher statistical power)
    full_A_glob = audit_cohort_ring_slots(full_by_cur["A"], rc_global, n_shuf=30, seed=11715)
    full_B_glob = audit_cohort_ring_slots(full_by_cur["B"], rc_global, n_shuf=30, seed=11716)
    full_A_loc = audit_cohort_ring_slots(full_by_cur["A"], rc_curA, n_shuf=30, seed=11717)
    full_B_loc = audit_cohort_ring_slots(full_by_cur["B"], rc_curB, n_shuf=30, seed=11718)

    # 3. Davis Scribes H1, H2, H3 on Unanimous & Full ZL (Global K*=108)
    unan_scribes = {
        sc: audit_cohort_ring_slots(unan_by_scr[sc], rc_global, n_shuf=30, seed=11720 + i)
        for i, sc in enumerate(("H1", "H2", "H3"))
    }
    full_scribes = {
        sc: audit_cohort_ring_slots(full_by_scr[sc], rc_global, n_shuf=30, seed=11730 + i)
        for i, sc in enumerate(("H1", "H2", "H3"))
    }

    # 4. Direct A vs B statistical tests on delta_ring=1 raw share and R1/R2/R3 slot distribution
    def compare_ab(a: dict, b: dict) -> dict:
        _, p_d1 = fisher_exact(
            [[a["obs_d1_n"], a["obs_lev1_n"] - a["obs_d1_n"]], [b["obs_d1_n"], b["obs_lev1_n"] - b["obs_d1_n"]]]
        )
        mat = [
            [a["slot_counts"]["R1_prefix_only"], a["slot_counts"]["R2_stem_only"], a["slot_counts"]["R3_suffix_only"]],
            [b["slot_counts"]["R1_prefix_only"], b["slot_counts"]["R2_stem_only"], b["slot_counts"]["R3_suffix_only"]],
        ]
        chi2, p_slots, _, _ = chi2_contingency(mat)
        return {
            "d1_raw_share_A_vs_B_pct": [a["d1_raw_share_pct"], b["d1_raw_share_pct"]],
            "d1_raw_share_fisher_p": round(float(p_d1), 6),
            "r1_r2_r3_slot_A_vs_B_chi2": round(float(chi2), 3),
            "r1_r2_r3_slot_A_vs_B_p": round(float(p_slots), 6),
            "r1_share_of_d1_A_vs_B_pct": [a["slot_share_of_d1_pct"]["R1_prefix_only"], b["slot_share_of_d1_pct"]["R1_prefix_only"]],
            "r2_share_of_d1_A_vs_B_pct": [a["slot_share_of_d1_pct"]["R2_stem_only"], b["slot_share_of_d1_pct"]["R2_stem_only"]],
            "r3_share_of_d1_A_vs_B_pct": [a["slot_share_of_d1_pct"]["R3_suffix_only"], b["slot_share_of_d1_pct"]["R3_suffix_only"]],
        }

    ab_tests = {
        "unanimous_global_k108": compare_ab(unan_A_glob, unan_B_glob),
        "unanimous_dialect_local_k108": compare_ab(unan_A_loc, unan_B_loc),
        "full_zl_global_k108": compare_ab(full_A_glob, full_B_glob),
        "full_zl_dialect_local_k108": compare_ab(full_A_loc, full_B_loc),
    }

    # 5. Estimate dialect-specific mixing ratios w_ring*(A) vs w_ring*(B)
    w_est_unan_A = estimate_dialect_w_ring(
        unan_by_cur["A"], rc_global, unan_A_glob["d1_raw_share_pct"], unan_A_glob["d1_excess_share_pct"], seed_base=117500
    )
    w_est_unan_B = estimate_dialect_w_ring(
        unan_by_cur["B"], rc_global, unan_B_glob["d1_raw_share_pct"], unan_B_glob["d1_excess_share_pct"], seed_base=117600
    )
    w_est_full_A = estimate_dialect_w_ring(
        full_by_cur["A"], rc_global, full_A_glob["d1_raw_share_pct"], full_A_glob["d1_excess_share_pct"], seed_base=117700
    )
    w_est_full_B = estimate_dialect_w_ring(
        full_by_cur["B"], rc_global, full_B_glob["d1_raw_share_pct"], full_B_glob["d1_excess_share_pct"], seed_base=117800
    )

    p_d1_unan = ab_tests["unanimous_global_k108"]["d1_raw_share_fisher_p"]
    p_d1_full = ab_tests["full_zl_global_k108"]["d1_raw_share_fisher_p"]
    p_slot_full = ab_tests["full_zl_global_k108"]["r1_r2_r3_slot_A_vs_B_p"]

    if p_d1_full < 0.01 and p_slot_full < 0.01:
        verdict = "GENUINE_CURRIER_AB_DIVERGENCE_IN_BOTH_DELTA_RING1_AND_R1R2R3_SLOT_WEIGHTS"
    elif p_d1_full < 0.05 or p_d1_unan < 0.05:
        verdict = "CURRIER_B_STRONGER_SINGLE_RING_CONCENTRATION_THAN_CURRIER_A"
    else:
        verdict = "CURRIER_AB_SHARE_SIMILAR_RING_STEP_MECHANISM_WITH_VOCAB_BASELINE_SHIFT"

    result = {
        "experiment": "Exp1171",
        "title": "Currier A (H1) vs Currier B (H2/H3) Divergence on ZL==IT Unanimous Lines: delta_ring=1 Excess, R1/R2/R3 Slot Decomposition & Dialect Mixing Ratios w_ring*(A) vs w_ring*(B)",
        "data_provenance": {
            "source_files": ["[REPO-LOCAL] data/ZL3b-n.txt", "[REPO-LOCAL] data/transcriptions/IT2a-n.txt"],
            "unanimous_lines_A_vs_B": [len(unan_by_cur["A"]), len(unan_by_cur["B"])],
            "full_zl_lines_A_vs_B": [len(full_by_cur["A"]), len(full_by_cur["B"])],
        },
        "unanimous_currier_ab": {
            "Currier_A_global_k108": unan_A_glob,
            "Currier_B_global_k108": unan_B_glob,
            "Currier_A_dialect_local_k108": unan_A_loc,
            "Currier_B_dialect_local_k108": unan_B_loc,
        },
        "full_zl_currier_ab": {
            "Currier_A_global_k108": full_A_glob,
            "Currier_B_global_k108": full_B_glob,
            "Currier_A_dialect_local_k108": full_A_loc,
            "Currier_B_dialect_local_k108": full_B_loc,
        },
        "by_davis_scribe_global_k108": {
            "unanimous": unan_scribes,
            "full_zl": full_scribes,
        },
        "currier_ab_statistical_tests": ab_tests,
        "dialect_mixing_ratio_estimates": {
            "unanimous_Currier_A": w_est_unan_A,
            "unanimous_Currier_B": w_est_unan_B,
            "full_zl_Currier_A": w_est_full_A,
            "full_zl_Currier_B": w_est_full_B,
        },
        "summary": {
            "unanimous_d1_raw_A_vs_B_pct": ab_tests["unanimous_global_k108"]["d1_raw_share_A_vs_B_pct"],
            "unanimous_d1_raw_fisher_p": p_d1_unan,
            "full_zl_d1_raw_A_vs_B_pct": ab_tests["full_zl_global_k108"]["d1_raw_share_A_vs_B_pct"],
            "full_zl_d1_raw_fisher_p": p_d1_full,
            "full_zl_local_k108_d1_raw_A_vs_B_pct": ab_tests["full_zl_dialect_local_k108"]["d1_raw_share_A_vs_B_pct"],
            "full_zl_slot_chi2_p": p_slot_full,
            "w_ring_mle_raw_unan_A_vs_B": [
                w_est_unan_A["w_ring_mle_from_raw_share"],
                w_est_unan_B["w_ring_mle_from_raw_share"],
            ],
            "w_ring_mle_raw_full_A_vs_B": [
                w_est_full_A["w_ring_mle_from_raw_share"],
                w_est_full_B["w_ring_mle_from_raw_share"],
            ],
            "w_ring_mle_excess_full_A_vs_B": [
                w_est_full_A["w_ring_mle_from_excess_share"],
                w_est_full_B["w_ring_mle_from_excess_share"],
            ],
            "verdict": verdict,
        },
        "historical_plaintext_words_claimed": 0,
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2, ensure_ascii=False))
    print(f"Saved -> {OUT_JSON}")
    return result


if __name__ == "__main__":
    run_exp1171()
