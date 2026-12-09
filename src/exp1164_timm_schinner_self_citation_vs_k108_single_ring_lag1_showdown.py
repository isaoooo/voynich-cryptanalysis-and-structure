#!/usr/bin/env python3
"""Exp1164 (v15.254.0): Direct Mechanistic Lag=1 Generative Showdown —
Timm-Schinner Local Self-Citation vs K*=108 Single-Ring Step (+ Line-Wrap Reset).

NOTE: This is NOT a 10-gate scorecard tuning exercise (permanently sealed since Exp1133).
Instead, this experiment directly confronts competing physical/procedural mechanisms
against the exact 7-dimensional lag=1 adjacent-repeat fingerprint discovered in
Exp1158 and Exp1160:
  T1. All-prose lag=1 exact repeat obs/null ratio
  T2. Mid-freq (5..50) lag=1 exact repeat obs/null ratio (MS 408: ~2.27x)
  T3. All-prose lag=1 Lev=1 obs/null ratio (MS 408: ~1.30x)
  T4. Mid-freq (5..50) lag=1 Lev=1 obs/null ratio (MS 408: ~1.49x)
  T5. Within-line vs Line-Wrap exact repeat odds ratio (MS 408: ~5.86x)
  T6. Within-line vs Line-Wrap Lev=1 odds ratio (MS 408: ~1.99x)
  T7. K*=108 delta_ring=1 share of Lev=1 excess above paragraph shuffle (MS 408: ~69.9%)

We simulate 5 transparent, matched-layout (exact MS 408 paragraph/line lengths &
empirical vocabulary) mechanistic generators across 5 independent random seeds:
  M0: Unigram_LineIndependent_Null (independent draws from empirical prose unigrams)
  M1: TimmSchinner_WindowSelfCitation (lookback W=12 across line wraps, copy/mutate)
  M1b: TimmSchinner_Window_Plus_LineReset (lookback W=12, hard reset at line wraps)
  M2: K108_SingleRing_Step_LineReset (3-ring volvelle: stay / delta_ring=1 step / jump,
      hard reset at line wraps)
  M3: Hybrid_SelfCopy_And_SingleRing_LineReset (exact word repeat + single-ring step,
      hard reset at line wraps)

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

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
OUT_JSON = ROOT / "results" / "exp1164_timm_schinner_self_citation_vs_k108_single_ring_lag1_showdown.json"


def measure_lag1_fingerprint(
    para_lines: list[list[list[str]]],
    ring_cache: dict[str, tuple[str, str, str]],
    mid_vocab: set[str],
    n_perm: int = 80,
    seed: int = 1,
) -> dict:
    """Measure the exact 7-metric lag=1 fingerprint on a corpus of paragraphs -> lines -> words."""
    rng = np.random.default_rng(seed)

    # Flatten per paragraph with line indices
    para_flat = []
    wl_ex = wl_l1 = wl_tot = 0
    wr_ex = wr_l1 = wr_tot = 0
    all_ex = all_l1 = all_tot = 0
    mid_ex = mid_l1 = mid_tot = 0
    obs_d1 = 0
    obs_r_counts = Counter()

    lev1_cache: dict[tuple[str, str], bool] = {}

    def fast_lev1(a: str, b: str) -> bool:
        if a == b:
            return False
        k = (a, b) if a < b else (b, a)
        v = lev1_cache.get(k)
        if v is None:
            v = is_lev1(a, b)
            lev1_cache[k] = v
        return v

    for lines in para_lines:
        flat = []
        for li, lws in enumerate(lines):
            for w in lws:
                flat.append((w, li))
        if len(flat) < 2:
            continue
        para_flat.append([w for w, _ in flat])
        for i in range(len(flat) - 1):
            w1, l1 = flat[i]
            w2, l2 = flat[i + 1]
            same_line = l1 == l2
            is_ex = w1 == w2
            is_l1 = (not is_ex) and fast_lev1(w1, w2)
            all_tot += 1
            if is_ex:
                all_ex += 1
            elif is_l1:
                all_l1 += 1
                rd = classify_ring_delta(w1, w2, ring_cache)
                obs_r_counts[rd] += 1
                if rd in ("R1_PREFIX_ONLY", "R2_STEM_ONLY", "R3_SUFFIX_ONLY"):
                    obs_d1 += 1

            if same_line:
                wl_tot += 1
                if is_ex:
                    wl_ex += 1
                elif is_l1:
                    wl_l1 += 1
            else:
                wr_tot += 1
                if is_ex:
                    wr_ex += 1
                elif is_l1:
                    wr_l1 += 1

            if w1 in mid_vocab:
                mid_tot += 1
                if is_ex:
                    mid_ex += 1
                elif is_l1:
                    mid_l1 += 1

    # Within-paragraph word-order shuffle null
    n_all_ex = np.zeros(n_perm)
    n_all_l1 = np.zeros(n_perm)
    n_mid_ex = np.zeros(n_perm)
    n_mid_l1 = np.zeros(n_perm)
    n_d1 = np.zeros(n_perm)

    for r in range(n_perm):
        ae = al = me = ml = d1 = 0
        for ws in para_flat:
            shuf = ws.copy()
            rng.shuffle(shuf)
            for i in range(len(shuf) - 1):
                w1, w2 = shuf[i], shuf[i + 1]
                if w1 == w2:
                    ae += 1
                    if w1 in mid_vocab:
                        me += 1
                elif fast_lev1(w1, w2):
                    al += 1
                    if w1 in mid_vocab:
                        ml += 1
                    rd = classify_ring_delta(w1, w2, ring_cache)
                    if rd in ("R1_PREFIX_ONLY", "R2_STEM_ONLY", "R3_SUFFIX_ONLY"):
                        d1 += 1
        n_all_ex[r] = ae
        n_all_l1[r] = al
        n_mid_ex[r] = me
        n_mid_l1[r] = ml
        n_d1[r] = d1

    all_ex_ratio = all_ex / max(float(np.mean(n_all_ex)), 1e-6)
    mid_ex_ratio = mid_ex / max(float(np.mean(n_mid_ex)), 1e-6)
    all_l1_ratio = all_l1 / max(float(np.mean(n_all_l1)), 1e-6)
    mid_l1_ratio = mid_l1 / max(float(np.mean(n_mid_l1)), 1e-6)

    # Haldane-Anscombe 0.5 continuity correction for OR if 0
    wl_ex_rate = (wl_ex + 0.5) / (wl_tot - wl_ex + 0.5)
    wr_ex_rate = (wr_ex + 0.5) / (wr_tot - wr_ex + 0.5)
    or_ex = wl_ex_rate / max(wr_ex_rate, 1e-9)

    wl_l1_rate = (wl_l1 + 0.5) / (wl_tot - wl_l1 + 0.5)
    wr_l1_rate = (wr_l1 + 0.5) / (wr_tot - wr_l1 + 0.5)
    or_l1 = wl_l1_rate / max(wr_l1_rate, 1e-9)

    tot_l1_exc = all_l1 - float(np.mean(n_all_l1))
    d1_exc = obs_d1 - float(np.mean(n_d1))
    d1_share_of_exc = (100.0 * d1_exc / tot_l1_exc) if tot_l1_exc > 10.0 else (100.0 * obs_d1 / max(all_l1, 1))
    d1_raw_share = 100.0 * obs_d1 / max(all_l1, 1)

    return {
        "all_exact_ratio": round(float(all_ex_ratio), 3),
        "mid_exact_ratio": round(float(mid_ex_ratio), 3),
        "all_lev1_ratio": round(float(all_l1_ratio), 3),
        "mid_lev1_ratio": round(float(mid_l1_ratio), 3),
        "within_line_vs_wrap_exact_or": round(float(or_ex), 3),
        "within_line_vs_wrap_lev1_or": round(float(or_l1), 3),
        "delta_ring_1_share_of_excess_pct": round(float(d1_share_of_exc), 2),
        "delta_ring_1_raw_share_pct": round(float(d1_raw_share), 2),
        "all_exact_n": all_ex,
        "all_lev1_n": all_l1,
        "wrap_exact_n": wr_ex,
        "wrap_lev1_n": wr_l1,
    }


def run_exp1164() -> dict:
    print("=== Exp1164 (v15.254.0): Timm-Schinner Self-Citation vs K*=108 Single-Ring Step Lag=1 Showdown ===")

    paragraphs = parse_prose_paragraphs_with_separators(ZL_PATH)
    real_para_lines: list[list[list[str]]] = []
    all_prose_tokens: list[str] = []
    for p in paragraphs:
        by_line: dict[int, list[str]] = defaultdict(list)
        for t in p["tokens"]:
            by_line[t["line_idx"]].append(t["word"])
            all_prose_tokens.append(t["word"])
        lines = [by_line[k] for k in sorted(by_line.keys())]
        if sum(len(x) for x in lines) >= 2:
            real_para_lines.append(lines)

    prose_freq = Counter(all_prose_tokens)
    vocab = sorted(prose_freq.keys())
    probs = np.array([prose_freq[w] for w in vocab], dtype=float)
    probs /= probs.sum()
    mid_vocab = {w for w, c in prose_freq.items() if 5 <= c <= 50}

    # K*=108 3-ring decomposition
    r1_set, r2_set, r3_set, _ = extract_volvelle_108(all_prose_tokens, 18, 72, 18)
    r1_list = sorted([x for x in r1_set if x], key=len, reverse=True)
    r3_list = sorted([x for x in r3_set if x], key=len, reverse=True)
    ring_cache = {w: strip_with_rings(w, r1_list, r3_list) for w in vocab}

    # Precompute fast lookup tables for generators:
    # 1. Lev=1 neighbors within empirical vocab (for Timm-Schinner local mutation)
    by_len: dict[int, list[str]] = defaultdict(list)
    for w in vocab:
        by_len[len(w)].append(w)

    # Restrict to freq >= 2 or full vocab for realistic neighbor lookup (fast via 1-deletion index)
    del_index: dict[str, list[str]] = defaultdict(list)
    for w in vocab:
        for i in range(len(w)):
            del_index[w[:i] + w[i + 1 :]].append(w)

    lev1_neighbors: dict[str, tuple[list[str], np.ndarray]] = {}
    for w in vocab:
        cands = set()
        # Same-length substitutions via shared 1-deletion
        for i in range(len(w)):
            for cw in del_index[w[:i] + w[i + 1 :]]:
                if cw != w and len(cw) == len(w):
                    cands.add(cw)
        # Deletions (len - 1)
        for i in range(len(w)):
            d = w[:i] + w[i + 1 :]
            if d in prose_freq:
                cands.add(d)
        # Insertions (len + 1)
        for cw in del_index.get(w, ()):
            if len(cw) == len(w) + 1:
                cands.add(cw)
        if cands:
            cl = sorted(cands)
            cp = np.array([prose_freq[x] for x in cl], dtype=float)
            cp /= cp.sum()
            lev1_neighbors[w] = (cl, cp)

    # 2. Single-ring neighbors (sharing 2 of 3 K*=108 rings AND Lev=1 or any valid ring step)
    by_r2r3: dict[tuple[str, str], list[str]] = defaultdict(list)
    by_r1r3: dict[tuple[str, str], list[str]] = defaultdict(list)
    by_r1r2: dict[tuple[str, str], list[str]] = defaultdict(list)
    for w in vocab:
        p, s, f = ring_cache[w]
        by_r2r3[(s, f)].append(w)
        by_r1r3[(p, f)].append(w)
        by_r1r2[(p, s)].append(w)

    ring_step_neighbors: dict[str, tuple[list[str], np.ndarray]] = {}
    for w in vocab:
        p, s, f = ring_cache[w]
        cands = set()
        for cw in by_r2r3[(s, f)]:
            if cw != w:
                cands.add(cw)
        for cw in by_r1r3[(p, f)]:
            if cw != w:
                cands.add(cw)
        for cw in by_r1r2[(p, s)]:
            if cw != w:
                cands.add(cw)
        if cands:
            cl = sorted(cands)
            cp = np.array([prose_freq[x] for x in cl], dtype=float)
            cp /= cp.sum()
            ring_step_neighbors[w] = (cl, cp)

    # Empirical MS 408 target vector
    print("  Measuring real MS 408 lag=1 fingerprint...")
    ms408_fp = measure_lag1_fingerprint(real_para_lines, ring_cache, mid_vocab, n_perm=100, seed=1164)

    # Pre-sample line lengths layout
    layout = [[len(l) for l in lines] for lines in real_para_lines]
    n_vocab = len(vocab)

    def gen_unigram(rng: np.random.Generator) -> list[list[list[str]]]:
        out = []
        for plens in layout:
            pl = []
            for L in plens:
                idx = rng.choice(n_vocab, size=L, p=probs)
                pl.append([vocab[i] for i in idx])
            out.append(pl)
        return out

    def gen_timm_schinner(rng: np.random.Generator, line_reset: bool, p_copy_exact: float, p_copy_mut: float, window: int = 12) -> list[list[list[str]]]:
        out = []
        for plens in layout:
            pl = []
            hist: list[str] = []
            for L in plens:
                if line_reset:
                    hist = []
                lws = []
                for _ in range(L):
                    u = rng.random()
                    if hist and u < p_copy_exact:
                        # Recency-weighted pick from lookback window (exponential decay favoring lag=1)
                        sub = hist[-window:]
                        ws_w = np.array([0.65 ** (len(sub) - 1 - k) for k in range(len(sub))], dtype=float)
                        ws_w /= ws_w.sum()
                        w = sub[int(rng.choice(len(sub), p=ws_w))]
                    elif hist and u < p_copy_exact + p_copy_mut:
                        sub = hist[-window:]
                        ws_w = np.array([0.65 ** (len(sub) - 1 - k) for k in range(len(sub))], dtype=float)
                        ws_w /= ws_w.sum()
                        src = sub[int(rng.choice(len(sub), p=ws_w))]
                        nb = lev1_neighbors.get(src)
                        if nb is not None:
                            w = nb[0][int(rng.choice(len(nb[0]), p=nb[1]))]
                        else:
                            w = vocab[int(rng.choice(n_vocab, p=probs))]
                    else:
                        w = vocab[int(rng.choice(n_vocab, p=probs))]
                    lws.append(w)
                    hist.append(w)
                pl.append(lws)
            out.append(pl)
        return out

    def gen_k108_single_ring(rng: np.random.Generator, p_stay: float, p_step: float, line_reset: bool = True) -> list[list[list[str]]]:
        out = []
        for plens in layout:
            pl = []
            prev: str | None = None
            for L in plens:
                if line_reset:
                    prev = None
                lws = []
                for _ in range(L):
                    u = rng.random()
                    if prev is not None and u < p_stay:
                        w = prev
                    elif prev is not None and u < p_stay + p_step:
                        nb = ring_step_neighbors.get(prev)
                        if nb is not None:
                            w = nb[0][int(rng.choice(len(nb[0]), p=nb[1]))]
                        else:
                            w = vocab[int(rng.choice(n_vocab, p=probs))]
                    else:
                        w = vocab[int(rng.choice(n_vocab, p=probs))]
                    lws.append(w)
                    prev = w
                pl.append(lws)
            out.append(pl)
        return out

    def gen_hybrid(rng: np.random.Generator, p_exact_lag1: float, p_ring_step: float, p_lev1_mut: float) -> list[list[list[str]]]:
        out = []
        for plens in layout:
            pl = []
            for L in plens:
                prev: str | None = None
                lws = []
                for _ in range(L):
                    u = rng.random()
                    if prev is not None and u < p_exact_lag1:
                        w = prev
                    elif prev is not None and u < p_exact_lag1 + p_ring_step:
                        nb = ring_step_neighbors.get(prev)
                        if nb is not None:
                            w = nb[0][int(rng.choice(len(nb[0]), p=nb[1]))]
                        else:
                            w = vocab[int(rng.choice(n_vocab, p=probs))]
                    elif prev is not None and u < p_exact_lag1 + p_ring_step + p_lev1_mut:
                        nb = lev1_neighbors.get(prev)
                        if nb is not None:
                            w = nb[0][int(rng.choice(len(nb[0]), p=nb[1]))]
                        else:
                            w = vocab[int(rng.choice(n_vocab, p=probs))]
                    else:
                        w = vocab[int(rng.choice(n_vocab, p=probs))]
                    lws.append(w)
                    prev = w
                pl.append(lws)
            out.append(pl)
        return out

    # Run 5 seeds per model (calibrated to match MS 408's ~0.3% excess exact + ~0.8% excess Lev=1)
    n_seeds = 5
    model_specs = {
        "M0_Unigram_Null": lambda rng: gen_unigram(rng),
        "M1_TimmSchinner_CrossWrap": lambda rng: gen_timm_schinner(rng, line_reset=False, p_copy_exact=0.0045, p_copy_mut=0.025, window=12),
        "M1b_TimmSchinner_LineReset": lambda rng: gen_timm_schinner(rng, line_reset=True, p_copy_exact=0.0050, p_copy_mut=0.028, window=12),
        "M2_K108_SingleRing_LineReset": lambda rng: gen_k108_single_ring(rng, p_stay=0.0032, p_step=0.040, line_reset=True),
        "M3_Hybrid_SelfCopy_Plus_SingleRing_Reset": lambda rng: gen_hybrid(rng, p_exact_lag1=0.0032, p_ring_step=0.025, p_lev1_mut=0.006),
    }

    metric_keys = [
        "all_exact_ratio",
        "mid_exact_ratio",
        "all_lev1_ratio",
        "mid_lev1_ratio",
        "within_line_vs_wrap_exact_or",
        "within_line_vs_wrap_lev1_or",
        "delta_ring_1_share_of_excess_pct",
    ]

    # Scales for standardized distance (log-ratio for odds ratios, unit scale for ratios/pct)
    def vec(fp: dict) -> np.ndarray:
        return np.array(
            [
                fp["all_exact_ratio"],
                fp["mid_exact_ratio"],
                fp["all_lev1_ratio"],
                fp["mid_lev1_ratio"],
                math.log(max(fp["within_line_vs_wrap_exact_or"], 0.1)),
                math.log(max(fp["within_line_vs_wrap_lev1_or"], 0.1)),
                fp["delta_ring_1_share_of_excess_pct"] / 20.0,
            ],
            dtype=float,
        )

    v_ms = vec(ms408_fp)
    scales = np.array([0.25, 0.40, 0.15, 0.20, 0.50, 0.25, 0.50], dtype=float)

    model_results = {}
    for mname, fn in model_specs.items():
        print(f"  Simulating {mname} ({n_seeds} seeds)...")
        seed_fps = []
        dists = []
        for s in range(n_seeds):
            rng = np.random.default_rng(116400 + s * 17 + abs(hash(mname)) % 997)
            corp = fn(rng)
            fp = measure_lag1_fingerprint(corp, ring_cache, mid_vocab, n_perm=50, seed=500 + s)
            seed_fps.append(fp)
            d = float(np.sqrt(np.mean(((vec(fp) - v_ms) / scales) ** 2)))
            dists.append(d)

        agg = {}
        for mk in metric_keys + ["delta_ring_1_raw_share_pct"]:
            vals = [x[mk] for x in seed_fps]
            agg[mk] = {"mean": round(float(np.mean(vals)), 3), "sd": round(float(np.std(vals, ddof=1)), 3)}
        agg["lag1_7d_distance_to_ms408"] = {
            "mean": round(float(np.mean(dists)), 3),
            "sd": round(float(np.std(dists, ddof=1)), 3),
        }
        model_results[mname] = agg

    ranking = sorted(
        [(m, model_results[m]["lag1_7d_distance_to_ms408"]["mean"]) for m in model_specs],
        key=lambda x: x[1],
    )
    winner = ranking[0][0]

    result = {
        "experiment": "Exp1164",
        "title": "Direct Mechanistic Lag=1 Showdown: Timm-Schinner Local Self-Citation vs K*=108 Single-Ring Step (+ Line-Wrap Reset)",
        "data_provenance": {
            "source_files": ["[REPO-LOCAL] data/ZL3b-n.txt"],
            "n_paragraphs": len(real_para_lines),
            "n_tokens": len(all_prose_tokens),
            "n_seeds_per_model": n_seeds,
        },
        "ms408_empirical_target_7d": ms408_fp,
        "models_5seed_summary": model_results,
        "ranking_by_7d_lag1_distance": [{"rank": i + 1, "model": m, "mean_7d_dist": d} for i, (m, d) in enumerate(ranking)],
        "summary": {
            "ms408_target_key_values": {
                "mid_exact_ratio": ms408_fp["mid_exact_ratio"],
                "within_line_vs_wrap_exact_or": ms408_fp["within_line_vs_wrap_exact_or"],
                "within_line_vs_wrap_lev1_or": ms408_fp["within_line_vs_wrap_lev1_or"],
                "delta_ring_1_share_of_excess_pct": ms408_fp["delta_ring_1_share_of_excess_pct"],
            },
            "ranking_7d_dist": ranking,
            "winner": winner,
            "verdict": f"LAG1_MECHANISTIC_WINNER_{winner}",
        },
        "historical_plaintext_words_claimed": 0,
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2, ensure_ascii=False))
    print(f"Saved -> {OUT_JSON}")
    return result


if __name__ == "__main__":
    run_exp1164()
