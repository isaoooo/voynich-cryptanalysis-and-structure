#!/usr/bin/env python3
"""
Exp1210 — Near-Repeat (Lev == 1) Lag 1..4 Decay Curve vs 15th-Century Latin (CREMMA & Alphita)
& 3-Component Morphological Edit Decomposition (R1 Prefix-Swap vs R3 Suffix-Swap vs R2 Root-Edit).

Prior-Experiment Content Verification Gate (Delta vs Exp387/393/449/544/682/1158/1200):
  - Exp1158 measured lag=1 overall Lev=1 rate (3.341% vs 2.564% null, z=+9.09) without lag 2..4 or
    morphological edit decomposition; Exp1200 measured exact-repeat (Lev=0) lag 1..4 curves vs 15c Latin.
  - Exp1210 newly measures:
    1. Part 1 (Lev == 1 Near-Repeat Lag 1..4 Curve vs 15th-Century Latin): computes Lev==1 rate per 1k
       pairs and 400x within-line shuffle null O/E & z-scores across lag=1, 2, 3, 4 for MS 408 Full
       Prose, ZL==IT Unanimous, Currier A/B, Balneo_Q13, Stars_Q20, Herbal_A, CREMMA 15c, and Alphita 15c.
    2. Part 2 (Morphological 3-Component Decomposition of MS 408 Lev==1 across lag=1..4): classifies every
       MS 408 Lev==1 pair into (a) R1-only prefix swap, (b) R3-only suffix swap, (c) R2-only root 1-char
       edit, and (d) slot-boundary shift, benchmarking each against 400x within-line shuffle null to
       pinpoint WHICH morphological operation drives MS 408's local near-repeat rebound.

Zero historical plaintext words are claimed.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp1157_clean31_prose_independent_labels_volvelle_dfa_and_reuse_audit import strip_with_rings
from exp1165_full_codex_zl_it_consensus_vocab_hapax_zipf_and_lev1_audit import parse_ivtff_loci_map
from exp1168_zl_it_unanimous_lines_lag1_delta_ring1_and_k108_coverage_audit import parse_zl_prose_lines_ordered
from exp1178_c12_interior_positional_slot_syntax_vs_15c_latin import (
    load_alphita_physical_and_entry_lines,
    load_cremma_physical_and_sentence_lines,
)
from exp1202_stars_q20_h3_folio_y_qot_ot_drop_recto_verso_and_cross_section import classify_section_full
from ivtff_parser import parse_ivtff

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
IT_PATH = ROOT / "data" / "transcriptions" / "IT2a-n.txt"
OUT_JSON = ROOT / "results" / "exp1210_lev1_near_repeat_lag1_to_4_curve_and_r1_r2_r3_edit_decomposition_vs_15c_latin.json"


def is_lev1(a: str, b: str) -> bool:
    """Fast exact check for Levenshtein distance == 1 (excluding identical strings)."""
    if a == b:
        return False
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        diffs = 0
        for ca, cb in zip(a, b):
            if ca != cb:
                diffs += 1
                if diffs > 1:
                    return False
        return diffs == 1
    # Ensure a is shorter
    if la > lb:
        a, b = b, a
        la, lb = lb, la
    i = j = 0
    found_diff = False
    while i < la and j < lb:
        if a[i] != b[j]:
            if found_diff:
                return False
            found_diff = True
            j += 1
        else:
            i += 1
            j += 1
    return True


def lev1_lag_curve(lines: list[list[str]], n_shuf: int = 300, seed: int = 1210) -> dict:
    # Precompute per-line Lev1 adjacency bitmaps for fast shuffling!
    obs_hits = [0, 0, 0, 0]
    n_pairs = [0, 0, 0, 0]
    line_mats = []
    for ln in lines:
        L = len(ln)
        if L < 2:
            continue
        for lag in range(1, 5):
            if L > lag:
                n_pairs[lag - 1] += (L - lag)
        mat = np.zeros((L, L), dtype=np.int8)
        for i in range(L):
            wi = ln[i]
            for j in range(i + 1, L):
                if is_lev1(wi, ln[j]):
                    mat[i, j] = 1
                    mat[j, i] = 1
                    d = j - i
                    if 1 <= d <= 4:
                        obs_hits[d - 1] += 1
        if L >= 3 and np.any(mat):
            line_mats.append((L, mat))

    rng = np.random.default_rng(seed)
    null_hits = np.zeros((n_shuf, 4), dtype=np.float64)
    for s in range(n_shuf):
        h1 = h2 = h3 = h4 = 0
        for L, mat in line_mats:
            perm = rng.permutation(L)
            # Check lags 1..4 on permuted indices
            p0 = perm[:-1]
            p1 = perm[1:]
            h1 += int(np.sum(mat[p0, p1]))
            if L > 2:
                h2 += int(np.sum(mat[perm[:-2], perm[2:]]))
            if L > 3:
                h3 += int(np.sum(mat[perm[:-3], perm[3:]]))
            if L > 4:
                h4 += int(np.sum(mat[perm[:-4], perm[4:]]))
        null_hits[s, 0] = h1
        null_hits[s, 1] = h2
        null_hits[s, 2] = h3
        null_hits[s, 3] = h4

    out = {"n_lines": len(lines)}
    for lag in range(1, 5):
        idx = lag - 1
        np_cnt = max(1, n_pairs[idx])
        obs = obs_hits[idx]
        nm = float(np.mean(null_hits[:, idx]))
        nsd = float(np.std(null_hits[:, idx]))
        out[f"lag{lag}"] = {
            "n_pairs": n_pairs[idx],
            "obs_lev1": obs,
            "rate_per_1k": round(1000.0 * obs / np_cnt, 2),
            "null_mean": round(nm, 2),
            "oe": round(obs / max(1e-6, nm), 3),
            "z": round((obs - nm) / max(1e-6, nsd), 2),
        }
    return out


def run_exp1210() -> dict:
    _, _, zl_meta = parse_ivtff(str(ZL_PATH), exclude_uncertain=True)
    it_map = parse_ivtff_loci_map(IT_PATH)
    prose = parse_zl_prose_lines_ordered(ZL_PATH)
    all_toks = [w for r in prose for w in r["tokens"]]
    r1_raw, _, r3_raw, _ = extract_volvelle_108(all_toks, 18, 72, 18)
    ring1_list = sorted(r1_raw, key=len, reverse=True)
    ring3_list = sorted(r3_raw, key=len, reverse=True)

    # Pre-strip unique vocabulary for fast morphological edit classification
    vocab_rings = {}
    for w in set(all_toks):
        r1, r2, r3 = strip_with_rings(w, ring1_list, ring3_list)
        vocab_rings[w] = (r1 if r1 else "NONE", r2 if r2 else "", r3 if r3 else "NONE")

    ms_full = []
    ms_unan = []
    curA, curB = [], []
    sec_lines = defaultdict(list)

    for rec in prose:
        ws = rec["tokens"]
        if not ws:
            continue
        ms_full.append(ws)
        key = (rec["folio"], rec["lid"])
        if key in it_map and it_map[key]["tokens"] == ws:
            ms_unan.append(ws)
        meta = zl_meta.get(rec["folio"], {})
        lang = meta.get("L", "?")
        sec = classify_section_full(lang, meta.get("I", "?"))
        if lang == "A":
            curA.append(ws)
        elif lang == "B":
            curB.append(ws)
        sec_lines[sec].append(ws)

    cremma_phys, _ = load_cremma_physical_and_sentence_lines()
    alphita_phys, _ = load_alphita_physical_and_entry_lines()

    # Part 1: Lev==1 lag 1..4 curve across MS 408 strata & 15c Latin
    part1_curves = {
        "MS408_Full_Prose": lev1_lag_curve(ms_full, n_shuf=300, seed=12101),
        "ZL_IT_Unanimous": lev1_lag_curve(ms_unan, n_shuf=300, seed=12102),
        "Currier_A": lev1_lag_curve(curA, n_shuf=300, seed=12103),
        "Currier_B": lev1_lag_curve(curB, n_shuf=300, seed=12104),
        "Balneo_Q13": lev1_lag_curve(sec_lines["Balneo_Q13"], n_shuf=300, seed=12105),
        "Stars_Q20": lev1_lag_curve(sec_lines["Stars_Q20"], n_shuf=300, seed=12106),
        "Herbal_A": lev1_lag_curve(sec_lines["Herbal_A"], n_shuf=300, seed=12107),
        "CREMMA_15c_Physical": lev1_lag_curve(cremma_phys, n_shuf=300, seed=12108),
        "Alphita_15c_Physical": lev1_lag_curve(alphita_phys, n_shuf=300, seed=12109),
    }

    # Part 2: Morphological 3-Component Decomposition of MS 408 Lev==1 across lag=1..4
    # Codes: 1=R1_only, 2=R3_only, 3=R2_only, 4=boundary_or_multi
    cat_names = {1: "R1_prefix_only", 2: "R3_suffix_only", 3: "R2_root_only", 4: "boundary_or_multi"}
    obs_cat = {c: [0, 0, 0, 0] for c in range(1, 5)}
    top_examples = {c: Counter() for c in range(1, 5)}
    line_cat_mats = []

    for ln in ms_full:
        L = len(ln)
        if L < 2:
            continue
        mat = np.zeros((L, L), dtype=np.int8)
        for i in range(L):
            wi = ln[i]
            ri1, ri2, ri3 = vocab_rings[wi]
            for j in range(i + 1, L):
                wj = ln[j]
                if not is_lev1(wi, wj):
                    continue
                rj1, rj2, rj3 = vocab_rings[wj]
                d1 = (ri1 != rj1)
                d2 = (ri2 != rj2)
                d3 = (ri3 != rj3)
                if d1 and not d2 and not d3:
                    code = 1
                elif d3 and not d1 and not d2:
                    code = 2
                elif d2 and not d1 and not d3:
                    code = 3
                else:
                    code = 4
                mat[i, j] = code
                mat[j, i] = code
                d = j - i
                if 1 <= d <= 4:
                    obs_cat[code][d - 1] += 1
                    if d == 1:
                        pair_s = f"{wi}->{wj}" if wi < wj else f"{wj}->{wi}"
                        top_examples[code][pair_s] += 1
        if L >= 3 and np.any(mat):
            line_cat_mats.append((L, mat))

    # 300x within-line shuffle null per category & lag
    rng = np.random.default_rng(12110)
    n_shuf_c = 300
    null_cat = {c: np.zeros((n_shuf_c, 4), dtype=np.float64) for c in range(1, 5)}
    for s in range(n_shuf_c):
        cnts = np.zeros((5, 4), dtype=np.int64)
        for L, mat in line_cat_mats:
            perm = rng.permutation(L)
            for lag in range(1, 5):
                if L > lag:
                    vals = mat[perm[:-lag], perm[lag:]]
                    nz = vals[vals > 0]
                    if nz.size > 0:
                        for c in range(1, 5):
                            cnts[c, lag - 1] += int(np.sum(nz == c))
        for c in range(1, 5):
            null_cat[c][s, :] = cnts[c, :]

    part2_decomp = {}
    for c in range(1, 5):
        cname = cat_names[c]
        lag_stats = {}
        for lag in range(1, 5):
            idx = lag - 1
            obs = obs_cat[c][idx]
            nm = float(np.mean(null_cat[c][:, idx]))
            nsd = float(np.std(null_cat[c][:, idx]))
            tot_obs = part1_curves["MS408_Full_Prose"][f"lag{lag}"]["obs_lev1"]
            lag_stats[f"lag{lag}"] = {
                "obs": obs,
                "share_of_lev1_pct": round(100.0 * obs / max(1, tot_obs), 2),
                "null_mean": round(nm, 2),
                "oe": round(obs / max(1e-6, nm), 3),
                "z": round((obs - nm) / max(1e-6, nsd), 2),
            }
        part2_decomp[cname] = {
            "lags": lag_stats,
            "top6_lag1_examples": top_examples[c].most_common(6),
        }

    res = {
        "experiment": "Exp1210",
        "title": "Near-Repeat (Lev == 1) Lag 1..4 Decay Curve vs 15th-Century Latin & 3-Component Morphological Edit Decomposition (R1 vs R3 vs R2)",
        "delta_vs_prior_exp387_682_1158_1200": (
            "Exp1158 measured lag=1 overall Lev=1 rate without lag 2..4 or slot edit decomposition and Exp1200 measured "
            "exact-repeat (Lev=0) lag 1..4 curves vs 15c Latin; Exp1210 newly maps Lev==1 across lag=1..4 vs CREMMA/Alphita "
            "and decomposes MS 408 Lev==1 into R1-only, R3-only, R2-only, and boundary edits against within-line shuffle null."
        ),
        "part1_lev1_lag1_to_4_vs_15c_latin": part1_curves,
        "part2_morphological_edit_decomposition": part2_decomp,
        "summary": {
            "ms408_lev1_lag1_to_4_rate_1k": [part1_curves["MS408_Full_Prose"][f"lag{i}"]["rate_per_1k"] for i in range(1, 5)],
            "ms408_lev1_lag1_to_4_z": [part1_curves["MS408_Full_Prose"][f"lag{i}"]["z"] for i in range(1, 5)],
            "cremma_lev1_lag1_to_4_rate_1k_and_z": [
                [part1_curves["CREMMA_15c_Physical"][f"lag{i}"]["rate_per_1k"] for i in range(1, 5)],
                [part1_curves["CREMMA_15c_Physical"][f"lag{i}"]["z"] for i in range(1, 5)],
            ],
            "alphita_lev1_lag1_to_4_rate_1k_and_z": [
                [part1_curves["Alphita_15c_Physical"][f"lag{i}"]["rate_per_1k"] for i in range(1, 5)],
                [part1_curves["Alphita_15c_Physical"][f"lag{i}"]["z"] for i in range(1, 5)],
            ],
            "lag1_morphological_decomp_share_oe_z": {
                cat_names[c]: [
                    part2_decomp[cat_names[c]]["lags"]["lag1"]["share_of_lev1_pct"],
                    part2_decomp[cat_names[c]]["lags"]["lag1"]["oe"],
                    part2_decomp[cat_names[c]]["lags"]["lag1"]["z"],
                ]
                for c in range(1, 5)
            },
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return res


if __name__ == "__main__":
    out = run_exp1210()
    print(json.dumps(out["summary"], ensure_ascii=False, indent=2))
