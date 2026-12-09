#!/usr/bin/env python3
"""Exp1160 (v15.253.0): Forensic Edit-Operation Anatomy of Within-Line Lag=1
Lev=1 Adjacent Repeats (1,129 Pairs) & K*=108 Single-Ring Step (delta_ring=1) Test.

Exp1158 proved that MS 408 exhibits a strong codex-wide lag=1 adjacent Lev=1
near-repeat excess (all prose: 3.341% vs 2.564% null, z=+9.091, p=0.001;
mid-freq 5..50: 2.830% vs 1.894%, z=+6.858, p=0.001), which drops sharply at
line wraps (1.789% vs 3.400% clear dot / 5.134% comma).

This experiment dissects EVERY Lev=1 adjacent pair (w_i, w_{i+1}) to identify
the exact generative operation behind the excess above within-paragraph shuffle:
  1. Edit operation type (SUB vs INS vs DEL), word zone (WORD_INITIAL pos=0,
     WORD_INTERIOR, WORD_FINAL pos=L-1), and top-20 specific character edits
     (c1->c2, +c, -c).
  2. K*=108 3-ring decomposition (18 R1 Pre x 72 R2 Stem x 18 R3 Suf): tests
     whether the Lev=1 excess is concentrated in single-ring steps (delta_ring=1:
     R1_ONLY prefix step vs R2_ONLY stem step vs R3_ONLY suffix step) vs
     multi-ring shifts, benchmarked directly against 500x within-paragraph
     word-order shuffles (z-scores & empirical p-values for every category).
  3. Separator split (Clear Dot '.' vs Uncertain Comma ',' vs Line Wrap) for
     R1_ONLY / R2_ONLY / R3_ONLY and SUB / INS / DEL.

Zero historical plaintext words are claimed.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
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

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
OUT_JSON = ROOT / "results" / "exp1160_lag1_lev1_edit_operations_and_single_ring_volvelle_step.json"


def classify_lev1_edit(a: str, b: str) -> tuple[str, str, str]:
    """Return (op_type, zone, edit_label) for a verified Lev=1 pair (a, b)."""
    la, lb = len(a), len(b)
    if la == lb:
        for i, (ca, cb) in enumerate(zip(a, b)):
            if ca != cb:
                zone = "INITIAL" if i == 0 else ("FINAL" if i == la - 1 else "INTERIOR")
                return "SUB", zone, f"{ca}->{cb}"
    elif lb == la + 1:
        # Insertion in b
        i = 0
        while i < la and a[i] == b[i]:
            i += 1
        zone = "INITIAL" if i == 0 else ("FINAL" if i == la else "INTERIOR")
        return "INS", zone, f"+{b[i]}"
    else:
        # Deletion from a (la == lb + 1)
        i = 0
        while i < lb and a[i] == b[i]:
            i += 1
        zone = "INITIAL" if i == 0 else ("FINAL" if i == lb else "INTERIOR")
        return "DEL", zone, f"-{a[i]}"
    return "UNK", "UNK", "UNK"


def classify_ring_delta(
    a: str,
    b: str,
    ring_cache: dict[str, tuple[str, str, str]],
) -> str:
    p1, s1, f1 = ring_cache[a]
    p2, s2, f2 = ring_cache[b]
    dp = p1 != p2
    ds = s1 != s2
    df = f1 != f2
    k = int(dp) + int(ds) + int(df)
    if k == 1:
        if dp:
            return "R1_PREFIX_ONLY"
        if ds:
            return "R2_STEM_ONLY"
        return "R3_SUFFIX_ONLY"
    if k == 2:
        if dp and ds:
            return "R1_R2_SHIFT"
        if ds and df:
            return "R2_R3_SHIFT"
        return "R1_R3_SHIFT"
    return "ALL_3_RINGS" if k == 3 else "ZERO_RING"


def run_exp1160() -> dict:
    print("=== Exp1160 (v15.253.0): Lag=1 Lev=1 Edit Operations & Single-Ring K*=108 Volvelle Step Test ===")

    paragraphs = parse_prose_paragraphs_with_separators(ZL_PATH)
    all_prose_tokens = [t["word"] for p in paragraphs for t in p["tokens"]]
    vocab = sorted(set(all_prose_tokens))

    # Extract K*=108 3-ring volvelle from @P prose
    r1_set, r2_set, r3_set, _ = extract_volvelle_108(all_prose_tokens, 18, 72, 18)
    r1_list = sorted([x for x in r1_set if x], key=len, reverse=True)
    r3_list = sorted([x for x in r3_set if x], key=len, reverse=True)
    ring_cache = {w: strip_with_rings(w, r1_list, r3_list) for w in vocab}

    # Pre-cache edit & ring classifications for observed pairs and build fast para_words
    para_words = [[t["word"] for t in p["tokens"]] for p in paragraphs if len(p["tokens"]) >= 2]
    total_pairs = sum(len(ws) - 1 for ws in para_words)

    op_keys = ("SUB", "INS", "DEL")
    zone_keys = ("INITIAL", "INTERIOR", "FINAL")
    ring_keys = ("R1_PREFIX_ONLY", "R2_STEM_ONLY", "R3_SUFFIX_ONLY", "R1_R2_SHIFT", "R2_R3_SHIFT", "R1_R3_SHIFT", "ALL_3_RINGS")

    obs_op = Counter()
    obs_zone = Counter()
    obs_ring = Counter()
    obs_edit_labels = Counter()
    obs_edit_by_zone = Counter()
    obs_by_sep = {sep: {"n_lev1": 0, "op": Counter(), "zone": Counter(), "ring": Counter()} for sep in ("DOT", "COMMA", "WRAP")}

    # Memoize pair classification for speed across 500 permutations
    pair_cache: dict[tuple[str, str], tuple[str, str, str, str] | None] = {}

    def eval_pair(w1: str, w2: str) -> tuple[str, str, str, str] | None:
        key = (w1, w2)
        if key in pair_cache:
            return pair_cache[key]
        if w1 == w2 or not is_lev1(w1, w2):
            pair_cache[key] = None
            return None
        op, zone, elbl = classify_lev1_edit(w1, w2)
        rdelta = classify_ring_delta(w1, w2, ring_cache)
        res = (op, zone, elbl, rdelta)
        pair_cache[key] = res
        return res

    # Observed pass
    n_obs_lev1 = 0
    for p in paragraphs:
        toks = p["tokens"]
        for i in range(len(toks) - 1):
            t1, t2 = toks[i], toks[i + 1]
            res = eval_pair(t1["word"], t2["word"])
            if res is None:
                continue
            op, zone, elbl, rdelta = res
            n_obs_lev1 += 1
            obs_op[op] += 1
            obs_zone[zone] += 1
            obs_ring[rdelta] += 1
            obs_edit_labels[elbl] += 1
            obs_edit_by_zone[f"{zone}:{op}"] += 1

            sep = "WRAP" if t1["line_idx"] != t2["line_idx"] else t1["sep_after"]
            if sep not in obs_by_sep:
                sep = "DOT"
            obs_by_sep[sep]["n_lev1"] += 1
            obs_by_sep[sep]["op"][op] += 1
            obs_by_sep[sep]["zone"][zone] += 1
            obs_by_sep[sep]["ring"][rdelta] += 1

    # 500x within-paragraph word-order shuffle null
    n_perm = 500
    rng = np.random.default_rng(1160)
    null_op = {k: np.zeros(n_perm, dtype=float) for k in op_keys}
    null_zone = {k: np.zeros(n_perm, dtype=float) for k in zone_keys}
    null_ring = {k: np.zeros(n_perm, dtype=float) for k in ring_keys}
    null_delta1 = np.zeros(n_perm, dtype=float)
    null_total_lev1 = np.zeros(n_perm, dtype=float)

    for r in range(n_perm):
        c_op = Counter()
        c_zn = Counter()
        c_rg = Counter()
        tot_l1 = 0
        for ws in para_words:
            shuf = ws.copy()
            rng.shuffle(shuf)
            for i in range(len(shuf) - 1):
                res = eval_pair(shuf[i], shuf[i + 1])
                if res is not None:
                    op, zone, _, rdelta = res
                    tot_l1 += 1
                    c_op[op] += 1
                    c_zn[zone] += 1
                    c_rg[rdelta] += 1
        null_total_lev1[r] = tot_l1
        for k in op_keys:
            null_op[k][r] = c_op[k]
        for k in zone_keys:
            null_zone[k][r] = c_zn[k]
        for k in ring_keys:
            null_ring[k][r] = c_rg[k]
        null_delta1[r] = c_rg["R1_PREFIX_ONLY"] + c_rg["R2_STEM_ONLY"] + c_rg["R3_SUFFIX_ONLY"]

    def summarize_cat(obs_cnt: int, null_arr: np.ndarray, denom_obs: int, denom_null: np.ndarray) -> dict:
        mu = float(np.mean(null_arr))
        sd = float(np.std(null_arr, ddof=1))
        z = (obs_cnt - mu) / max(sd, 1e-9)
        p_hi = float((np.sum(null_arr >= obs_cnt) + 1) / (n_perm + 1))
        # Share among Lev=1 pairs
        obs_sh = 100.0 * obs_cnt / max(denom_obs, 1)
        null_sh_arr = 100.0 * null_arr / np.maximum(denom_null, 1.0)
        mu_sh = float(np.mean(null_sh_arr))
        sd_sh = float(np.std(null_sh_arr, ddof=1))
        z_sh = (obs_sh - mu_sh) / max(sd_sh, 1e-9)
        return {
            "obs_n": int(obs_cnt),
            "null_mean_n": round(mu, 2),
            "excess_n": round(obs_cnt - mu, 2),
            "ratio_obs_to_null": round(obs_cnt / max(mu, 1e-9), 3),
            "count_z": round(float(z), 3),
            "count_p_hi": round(p_hi, 5),
            "obs_share_pct": round(obs_sh, 2),
            "null_share_pct": round(mu_sh, 2),
            "share_z": round(float(z_sh), 3),
        }

    op_summary = {k: summarize_cat(obs_op[k], null_op[k], n_obs_lev1, null_total_lev1) for k in op_keys}
    zone_summary = {k: summarize_cat(obs_zone[k], null_zone[k], n_obs_lev1, null_total_lev1) for k in zone_keys}
    ring_summary = {k: summarize_cat(obs_ring[k], null_ring[k], n_obs_lev1, null_total_lev1) for k in ring_keys}

    obs_delta1_n = obs_ring["R1_PREFIX_ONLY"] + obs_ring["R2_STEM_ONLY"] + obs_ring["R3_SUFFIX_ONLY"]
    delta1_summary = summarize_cat(obs_delta1_n, null_delta1, n_obs_lev1, null_total_lev1)

    # Excess attribution: what % of total Lev=1 excess above null comes from delta_ring==1 vs each ring?
    total_excess = n_obs_lev1 - float(np.mean(null_total_lev1))
    excess_attribution = {
        "total_lev1_obs": n_obs_lev1,
        "total_lev1_null_mean": round(float(np.mean(null_total_lev1)), 2),
        "total_lev1_excess": round(total_excess, 2),
        "delta_ring_1_share_of_excess_pct": round(100.0 * delta1_summary["excess_n"] / max(total_excess, 1e-9), 2),
        "R1_PREFIX_ONLY_share_of_excess_pct": round(100.0 * ring_summary["R1_PREFIX_ONLY"]["excess_n"] / max(total_excess, 1e-9), 2),
        "R2_STEM_ONLY_share_of_excess_pct": round(100.0 * ring_summary["R2_STEM_ONLY"]["excess_n"] / max(total_excess, 1e-9), 2),
        "R3_SUFFIX_ONLY_share_of_excess_pct": round(100.0 * ring_summary["R3_SUFFIX_ONLY"]["excess_n"] / max(total_excess, 1e-9), 2),
        "INITIAL_share_of_excess_pct": round(100.0 * zone_summary["INITIAL"]["excess_n"] / max(total_excess, 1e-9), 2),
        "INTERIOR_share_of_excess_pct": round(100.0 * zone_summary["INTERIOR"]["excess_n"] / max(total_excess, 1e-9), 2),
        "FINAL_share_of_excess_pct": round(100.0 * zone_summary["FINAL"]["excess_n"] / max(total_excess, 1e-9), 2),
    }

    # Finalize separator breakdown
    sep_out = {}
    for sep, d in obs_by_sep.items():
        n = max(d["n_lev1"], 1)
        d1 = d["ring"]["R1_PREFIX_ONLY"] + d["ring"]["R2_STEM_ONLY"] + d["ring"]["R3_SUFFIX_ONLY"]
        sep_out[sep] = {
            "n_lev1": d["n_lev1"],
            "delta_ring_1_pct": round(100.0 * d1 / n, 2),
            "R1_pct": round(100.0 * d["ring"]["R1_PREFIX_ONLY"] / n, 2),
            "R2_pct": round(100.0 * d["ring"]["R2_STEM_ONLY"] / n, 2),
            "R3_pct": round(100.0 * d["ring"]["R3_SUFFIX_ONLY"] / n, 2),
            "INITIAL_pct": round(100.0 * d["zone"]["INITIAL"] / n, 2),
            "INTERIOR_pct": round(100.0 * d["zone"]["INTERIOR"] / n, 2),
            "FINAL_pct": round(100.0 * d["zone"]["FINAL"] / n, 2),
            "SUB_pct": round(100.0 * d["op"]["SUB"] / n, 2),
            "INS_pct": round(100.0 * d["op"]["INS"] / n, 2),
            "DEL_pct": round(100.0 * d["op"]["DEL"] / n, 2),
        }

    # Determine dominant driver verdict
    top_ring = max(("R1_PREFIX_ONLY", "R2_STEM_ONLY", "R3_SUFFIX_ONLY"), key=lambda k: ring_summary[k]["count_z"])
    if delta1_summary["obs_share_pct"] >= 65.0 and delta1_summary["count_z"] >= 5.0:
        verdict = f"SINGLE_RING_STEP_DOMINATED_LAG1_LEV1_EXCESS_LED_BY_{top_ring}"
    else:
        verdict = f"MULTI_SLOT_LOCAL_MUTATION_EXCESS_LED_BY_{top_ring}"

    result = {
        "experiment": "Exp1160",
        "title": "Edit-Operation Anatomy of Lag=1 Lev=1 Adjacent Repeats (1,129 Pairs) & K*=108 Single-Ring Step (delta_ring=1) Test",
        "data_provenance": {
            "source_files": ["[REPO-LOCAL] data/ZL3b-n.txt"],
            "n_total_adjacent_pairs": total_pairs,
            "n_obs_lev1_pairs": n_obs_lev1,
            "n_permutations": n_perm,
        },
        "by_edit_operation": op_summary,
        "by_word_zone": zone_summary,
        "by_k108_ring_delta": ring_summary,
        "delta_ring_1_combined": delta1_summary,
        "excess_attribution": excess_attribution,
        "by_separator": sep_out,
        "top20_specific_edits": obs_edit_labels.most_common(20),
        "by_zone_and_op": dict(obs_edit_by_zone.most_common()),
        "summary": {
            "n_obs_lev1_vs_null": [n_obs_lev1, round(float(np.mean(null_total_lev1)), 2)],
            "delta_ring_1_obs_share_and_count_z": [
                delta1_summary["obs_share_pct"],
                delta1_summary["null_share_pct"],
                delta1_summary["count_z"],
                delta1_summary["count_p_hi"],
            ],
            "ring_count_z_R1_R2_R3": [
                ring_summary["R1_PREFIX_ONLY"]["count_z"],
                ring_summary["R2_STEM_ONLY"]["count_z"],
                ring_summary["R3_SUFFIX_ONLY"]["count_z"],
            ],
            "ring_excess_share_pct_R1_R2_R3": [
                excess_attribution["R1_PREFIX_ONLY_share_of_excess_pct"],
                excess_attribution["R2_STEM_ONLY_share_of_excess_pct"],
                excess_attribution["R3_SUFFIX_ONLY_share_of_excess_pct"],
            ],
            "zone_count_z_INIT_INT_FINAL": [
                zone_summary["INITIAL"]["count_z"],
                zone_summary["INTERIOR"]["count_z"],
                zone_summary["FINAL"]["count_z"],
            ],
            "op_count_z_SUB_INS_DEL": [
                op_summary["SUB"]["count_z"],
                op_summary["INS"]["count_z"],
                op_summary["DEL"]["count_z"],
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
    run_exp1160()
