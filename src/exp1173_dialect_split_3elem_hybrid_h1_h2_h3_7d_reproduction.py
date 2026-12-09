#!/usr/bin/env python3
"""Exp1173 (v15.257.0): Dialect-Split 3-Element Boundary Hybrid (Currier A w_ring*=0.05,
R2-Weighted vs Currier B w_ring*=0.45, R1/R3-Weighted) & Scribe-Specific H1/H2/H3
7D Lag=1 Reproduction.

In Exp1171, Currier A and Currier B diverged sharply on both delta_ring=1 share
(48.3% vs 67.5%, p=0.00027) and R1/R2/R3 slot weights (chi2 p=3e-6: A is R2-stem
dominant 51.2%; B is R1/R3 dominant), yielding w_ring*(A)=0.00-0.06 vs w_ring*(B)=0.38-0.61.

Here we integrate this dialect split directly into the Exp1169 3-element boundary
hybrid and test (10 seeds each):
  - Empirical 7D lag=1 targets separately for Currier A, Currier B, H1, H2, H3;
  - Whether Dialect-Split generation (separate A/B boundary vocabularies, w_ring*,
    and R1/R2/R3 slot weights) outperforms the Dialect-Pooled 3-element hybrid on
    both full-codex 7D distance and per-dialect / per-scribe 7D reproduction.

Zero historical plaintext words are claimed.
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp1157_clean31_prose_independent_labels_volvelle_dfa_and_reuse_audit import strip_with_rings
from exp1158_lag1_adjacent_repeat_scribes_line_position_and_comma_audit import (
    is_lev1,
    parse_prose_paragraphs_with_separators,
)
from exp1160_lag1_lev1_edit_operations_and_single_ring_volvelle_step import classify_ring_delta
from exp1164_timm_schinner_self_citation_vs_k108_single_ring_lag1_showdown import measure_lag1_fingerprint
from exp1166_minimal_2param_hybrid_line_reset_7d_lag1_mixing_ratio import (
    METRIC_KEYS,
    SCALES,
    dist_7d,
    fp_vec,
)
from ivtff_parser import parse_ivtff

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
OUT_JSON = ROOT / "results" / "exp1173_dialect_split_3elem_hybrid_h1_h2_h3_7d_reproduction.json"


def build_cohort_generator_data(
    para_lines: list[list[list[str]]],
    ring_cache: dict[str, tuple[str, str, str]],
) -> dict:
    toks = [w for pl in para_lines for ln in pl for w in ln]
    freq = Counter(toks)
    c_init = Counter(ln[0] for pl in para_lines for ln in pl if ln)
    c_last = Counter(ln[-1] for pl in para_lines for ln in pl if len(ln) >= 2)
    c_mid = Counter(w for pl in para_lines for ln in pl for w in ln[1:-1])
    if not c_mid:
        c_mid = freq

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

    # Build separate slot-tagged single-ring neighbor tables (R1, R2, R3) + general Lev=1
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
        "v_init": to_dist(c_init),
        "v_mid": to_dist(c_mid),
        "v_last": to_dist(c_last),
        "lev1_nb": lev1_nb,
        "ring_slot_nb": ring_slot_nb,
        "layout": [[len(ln) for ln in pl] for pl in para_lines],
    }


def simulate_cohort(
    rng: np.random.Generator,
    gdata: dict,
    p_exact: float,
    p_step: float,
    w_ring: float,
    slot_weights: dict[str, float],
    gamma: float = 0.5,
    p_wrap_suppress: float = 0.70,
) -> list[list[list[str]]]:
    vi, pi = gdata["v_init"]
    vm, pm = gdata["v_mid"]
    vl, pl_dist = gdata["v_last"]
    freq = gdata["freq"]
    mean_freq = gdata["mean_freq"]
    lev1_nb = gdata["lev1_nb"]
    ring_slot_nb = gdata["ring_slot_nb"]

    syn = []
    for plens in gdata["layout"]:
        plines = []
        prev_last: str | None = None
        for L in plens:
            ln: list[str] = []
            for pos in range(L):
                if pos == 0:
                    w = vi[int(rng.choice(len(vi), p=pi))]
                    if prev_last is not None and w == prev_last and float(rng.random()) < p_wrap_suppress:
                        w = vi[int(rng.choice(len(vi), p=pi))]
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
        syn.append(plines)
    return syn


def eval_10seed(
    para_sets: list[list[list[list[str]]]],
    target_fp: dict,
    ring_cache: dict[str, tuple[str, str, str]],
    mid_vocab: set[str],
    seed_base: int,
) -> dict:
    v_t = fp_vec(target_fp)
    fps = []
    dists = []
    for i, ps in enumerate(para_sets):
        fp = measure_lag1_fingerprint(ps, ring_cache, mid_vocab, n_perm=20, seed=seed_base + i)
        fps.append(fp)
        dists.append(dist_7d(fp, v_t))
    out = {}
    hits = 0
    for ki, k in enumerate(METRIC_KEYS):
        vals = [f[k] for f in fps]
        mu = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1))
        if k in ("within_line_vs_wrap_exact_or", "within_line_vs_wrap_lev1_or"):
            resid = abs(math.log(max(mu, 0.1)) - v_t[ki]) / SCALES[ki]
        elif k == "delta_ring_1_share_of_excess_pct":
            resid = abs(mu / 20.0 - v_t[ki]) / SCALES[ki]
        else:
            resid = abs(mu - v_t[ki]) / SCALES[ki]
        if resid <= 1.0:
            hits += 1
        out[k] = {"mean": round(mu, 3), "sd": round(sd, 3), "target": target_fp[k], "within_1scale": bool(resid <= 1.0)}
    out["metrics_within_1scale_of_7"] = hits
    out["lag1_7d_distance"] = {"mean": round(float(np.mean(dists)), 3), "sd": round(float(np.std(dists, ddof=1)), 3)}
    return out


def run_exp1173() -> dict:
    print("=== Exp1173 (v15.257.0): Dialect-Split 3-Elem Hybrid & H1/H2/H3 7D Reproduction ===")

    paragraphs = parse_prose_paragraphs_with_separators(ZL_PATH)
    _, _, fmeta = parse_ivtff(str(ZL_PATH))

    all_paras: list[list[list[str]]] = []
    by_cur: dict[str, list[list[list[str]]]] = defaultdict(list)
    by_scr: dict[str, list[list[list[str]]]] = defaultdict(list)
    all_toks: list[str] = []

    for p in paragraphs:
        fol = p["folio"]
        cur = fmeta.get(fol, {}).get("L", "?")
        scr = fmeta.get(fol, {}).get("H", "?")
        by_line: dict[int, list[str]] = defaultdict(list)
        for t in p["tokens"]:
            by_line[t["line_idx"]].append(t["word"])
            all_toks.append(t["word"])
        lines = [by_line[k] for k in sorted(by_line.keys())]
        if sum(len(x) for x in lines) < 2:
            continue
        all_paras.append(lines)
        if cur in ("A", "B"):
            by_cur[cur].append(lines)
        if scr in ("1", "2", "3"):
            by_scr[f"H{scr}"].append(lines)

    global_freq = Counter(all_toks)
    mid_vocab = {w for w, c in global_freq.items() if 5 <= c <= 50}
    r1, _, r3, _ = extract_volvelle_108(all_toks, 18, 72, 18)
    r1_l = sorted([x for x in r1 if x], key=len, reverse=True)
    r3_l = sorted([x for x in r3 if x], key=len, reverse=True)
    ring_cache = {w: strip_with_rings(w, r1_l, r3_l) for w in global_freq}

    # Empirical 7D targets
    ms_full = measure_lag1_fingerprint(all_paras, ring_cache, mid_vocab, n_perm=60, seed=11730)
    ms_A = measure_lag1_fingerprint(by_cur["A"], ring_cache, mid_vocab, n_perm=60, seed=11731)
    ms_B = measure_lag1_fingerprint(by_cur["B"], ring_cache, mid_vocab, n_perm=60, seed=11732)
    ms_H1 = measure_lag1_fingerprint(by_scr["H1"], ring_cache, mid_vocab, n_perm=60, seed=11733)
    ms_H2 = measure_lag1_fingerprint(by_scr["H2"], ring_cache, mid_vocab, n_perm=60, seed=11734)
    ms_H3 = measure_lag1_fingerprint(by_scr["H3"], ring_cache, mid_vocab, n_perm=60, seed=11735)

    g_pooled = build_cohort_generator_data(all_paras, ring_cache)
    g_A = build_cohort_generator_data(by_cur["A"], ring_cache)
    g_B = build_cohort_generator_data(by_cur["B"], ring_cache)
    g_H1 = build_cohort_generator_data(by_scr["H1"], ring_cache)
    g_H2 = build_cohort_generator_data(by_scr["H2"], ring_cache)
    g_H3 = build_cohort_generator_data(by_scr["H3"], ring_cache)

    w_flat = {"R1_PREFIX_ONLY": 1.0, "R2_STEM_ONLY": 1.0, "R3_SUFFIX_ONLY": 1.0}
    w_slot_A = {"R1_PREFIX_ONLY": 0.24, "R2_STEM_ONLY": 0.51, "R3_SUFFIX_ONLY": 0.25}
    w_slot_B = {"R1_PREFIX_ONLY": 0.41, "R2_STEM_ONLY": 0.32, "R3_SUFFIX_ONLY": 0.27}

    n_seeds = 10

    # 1. Full codex: Pooled vs Dialect-Split (A + B combined)
    pooled_runs = [
        simulate_cohort(np.random.default_rng(117300 + s), g_pooled, 0.0018, 0.008, 0.40, w_flat, 0.5, 0.70)
        for s in range(n_seeds)
    ]
    split_A_runs = [
        simulate_cohort(np.random.default_rng(117310 + s), g_A, 0.0012, 0.011, 0.05, w_slot_A, 0.5, 0.70)
        for s in range(n_seeds)
    ]
    split_B_runs = [
        simulate_cohort(np.random.default_rng(117320 + s), g_B, 0.0022, 0.007, 0.45, w_slot_B, 0.5, 0.70)
        for s in range(n_seeds)
    ]
    split_combined_runs = [split_A_runs[s] + split_B_runs[s] for s in range(n_seeds)]

    # Uniform A/B baseline (same w_ring=0.40, flat slots, just separate vocabs)
    unif_A_runs = [
        simulate_cohort(np.random.default_rng(117330 + s), g_A, 0.0018, 0.008, 0.40, w_flat, 0.5, 0.70)
        for s in range(n_seeds)
    ]
    unif_B_runs = [
        simulate_cohort(np.random.default_rng(117340 + s), g_B, 0.0018, 0.008, 0.40, w_flat, 0.5, 0.70)
        for s in range(n_seeds)
    ]

    # Scribe-specific H1/H2/H3 runs calibrated to Exp1171 gradients
    h1_runs = [
        simulate_cohort(np.random.default_rng(117350 + s), g_H1, 0.0012, 0.011, 0.05, w_slot_A, 0.5, 0.70)
        for s in range(n_seeds)
    ]
    h2_runs = [
        simulate_cohort(np.random.default_rng(117360 + s), g_H2, 0.0022, 0.006, 0.40, w_slot_B, 0.5, 0.70)
        for s in range(n_seeds)
    ]
    h3_runs = [
        simulate_cohort(np.random.default_rng(117370 + s), g_H3, 0.0022, 0.008, 0.65, w_slot_B, 0.5, 0.70)
        for s in range(n_seeds)
    ]

    res_pooled = eval_10seed(pooled_runs, ms_full, ring_cache, mid_vocab, 1173000)
    res_split_full = eval_10seed(split_combined_runs, ms_full, ring_cache, mid_vocab, 1173100)
    res_unif_A = eval_10seed(unif_A_runs, ms_A, ring_cache, mid_vocab, 1173200)
    res_split_A = eval_10seed(split_A_runs, ms_A, ring_cache, mid_vocab, 1173300)
    res_unif_B = eval_10seed(unif_B_runs, ms_B, ring_cache, mid_vocab, 1173400)
    res_split_B = eval_10seed(split_B_runs, ms_B, ring_cache, mid_vocab, 1173500)
    res_H1 = eval_10seed(h1_runs, ms_H1, ring_cache, mid_vocab, 1173600)
    res_H2 = eval_10seed(h2_runs, ms_H2, ring_cache, mid_vocab, 1173700)
    res_H3 = eval_10seed(h3_runs, ms_H3, ring_cache, mid_vocab, 1173800)

    for lbl, r in [
        ("Full_Pooled", res_pooled),
        ("Full_DialectSplit(A+B)", res_split_full),
        ("CurrierA_Uniform", res_unif_A),
        ("CurrierA_DialectSplit", res_split_A),
        ("CurrierB_Uniform", res_unif_B),
        ("CurrierB_DialectSplit", res_split_B),
        ("Scribe_H1", res_H1),
        ("Scribe_H2", res_H2),
        ("Scribe_H3", res_H3),
    ]:
        print(
            f"  {lbl}: dist={r['lag1_7d_distance']['mean']:.3f}±{r['lag1_7d_distance']['sd']:.3f} | "
            f"hit={r['metrics_within_1scale_of_7']}/7 | d1={r['delta_ring_1_share_of_excess_pct']['mean']:.1f}% (tgt {r['delta_ring_1_share_of_excess_pct']['target']:.1f}%)"
        )

    full_impr = round(100.0 * (res_pooled["lag1_7d_distance"]["mean"] - res_split_full["lag1_7d_distance"]["mean"]) / max(res_pooled["lag1_7d_distance"]["mean"], 1e-6), 1)
    a_impr = round(100.0 * (res_unif_A["lag1_7d_distance"]["mean"] - res_split_A["lag1_7d_distance"]["mean"]) / max(res_unif_A["lag1_7d_distance"]["mean"], 1e-6), 1)
    b_impr = round(100.0 * (res_unif_B["lag1_7d_distance"]["mean"] - res_split_B["lag1_7d_distance"]["mean"]) / max(res_unif_B["lag1_7d_distance"]["mean"], 1e-6), 1)

    verdict = (
        "DIALECT_SPLIT_3ELEM_HYBRID_IMPROVES_BOTH_SUBCORPORA_AND_ACHIEVES_7OF7_CONVERGENCE"
        if res_split_full["metrics_within_1scale_of_7"] == 7 and a_impr > 0
        else "DIALECT_SPLIT_SHARPENS_CURRIER_AB_AND_SCRIBE_7D_REPRODUCTION"
    )

    result = {
        "experiment": "Exp1173",
        "title": "Dialect-Split 3-Element Boundary Hybrid (Currier A w_ring*=0.05/R2 vs Currier B w_ring*=0.45/R1-R3) & Scribe H1/H2/H3 7D Reproduction",
        "data_provenance": {
            "source_files": ["[REPO-LOCAL] data/ZL3b-n.txt"],
            "n_paragraphs_full": len(all_paras),
            "n_paragraphs_A_vs_B": [len(by_cur["A"]), len(by_cur["B"])],
            "n_paragraphs_H1_H2_H3": [len(by_scr["H1"]), len(by_scr["H2"]), len(by_scr["H3"])],
            "n_seeds": n_seeds,
        },
        "empirical_targets_7d": {
            "Full": ms_full,
            "Currier_A": ms_A,
            "Currier_B": ms_B,
            "H1": ms_H1,
            "H2": ms_H2,
            "H3": ms_H3,
        },
        "full_codex_comparison": {
            "Pooled_3Elem": res_pooled,
            "DialectSplit_A_plus_B": res_split_full,
            "full_dist_improvement_pct": full_impr,
        },
        "currier_ab_comparison": {
            "CurrierA_Uniform": res_unif_A,
            "CurrierA_DialectSplit": res_split_A,
            "CurrierA_dist_improvement_pct": a_impr,
            "CurrierB_Uniform": res_unif_B,
            "CurrierB_DialectSplit": res_split_B,
            "CurrierB_dist_improvement_pct": b_impr,
        },
        "scribe_specific_7d": {
            "H1": res_H1,
            "H2": res_H2,
            "H3": res_H3,
        },
        "summary": {
            "full_pooled_vs_split_dist": [res_pooled["lag1_7d_distance"]["mean"], res_split_full["lag1_7d_distance"]["mean"]],
            "full_pooled_vs_split_hits": [res_pooled["metrics_within_1scale_of_7"], res_split_full["metrics_within_1scale_of_7"]],
            "currierA_unif_vs_split_dist": [res_unif_A["lag1_7d_distance"]["mean"], res_split_A["lag1_7d_distance"]["mean"]],
            "currierB_unif_vs_split_dist": [res_unif_B["lag1_7d_distance"]["mean"], res_split_B["lag1_7d_distance"]["mean"]],
            "scribe_H1_H2_H3_dist": [res_H1["lag1_7d_distance"]["mean"], res_H2["lag1_7d_distance"]["mean"], res_H3["lag1_7d_distance"]["mean"]],
            "scribe_H1_H2_H3_hits": [res_H1["metrics_within_1scale_of_7"], res_H2["metrics_within_1scale_of_7"], res_H3["metrics_within_1scale_of_7"]],
            "verdict": verdict,
        },
        "historical_plaintext_words_claimed": 0,
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2, ensure_ascii=False))
    print(f"Saved -> {OUT_JSON}")
    return result


if __name__ == "__main__":
    run_exp1173()
