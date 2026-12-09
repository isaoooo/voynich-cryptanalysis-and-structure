#!/usr/bin/env python3
"""Exp1181 (v15.260.0): R1 18-Prefix Strict-Interior Relative-Position Gradient,
Left-to-Right Directed Transition Chains & Cross-Cohort (Currier A/B, Scribes H1/H2/H3,
Sections, Odd/Even, ZL==IT) Rank Invariance.

In Exp1178, strict-interior positional syntax (W1..W_{L-2}, L>=5; MS 408 Full z=+19.775)
was overwhelmingly driven by the R1 prefix ring (z=+55.447 vs R2 +9.544, R3 +13.675), with
relative line position 5.9x more stable than absolute word index.

This experiment dissects all 18 K*=108 R1 prefixes (+ bare-stem <NULL_R1>) directly:
  1. Complete 18-prefix strict-interior mean relative position ranking (Full ZL3b-n & ZL==IT).
  2. Cross-cohort rank invariance: Currier A vs B, H1 vs H2 vs H3, Sections (H/B/P/S),
     Odd vs Even folios, and Short (L=5..6) vs Long (L>=9) lines.
  3. Within-line directed left-to-right asymmetry (R1_i -> R1_j): both strict-interior
     adjacent lag=1 pairs and all ordered pairs (i < j), testing exact binomial asymmetry
     (BH-FDR q < 0.05) and alignment with the global 1D relative-position gradient.

Zero synthetic model expansion. Zero historical plaintext words are claimed.
"""
from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp1157_clean31_prose_independent_labels_volvelle_dfa_and_reuse_audit import strip_with_rings
from exp1165_full_codex_zl_it_consensus_vocab_hapax_zipf_and_lev1_audit import parse_ivtff_loci_map
from exp1168_zl_it_unanimous_lines_lag1_delta_ring1_and_k108_coverage_audit import (
    parse_zl_prose_lines_ordered,
)
from exp1178_c12_interior_positional_slot_syntax_vs_15c_latin import bh_fdr
from ivtff_parser import parse_ivtff

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
IT_PATH = ROOT / "data" / "transcriptions" / "IT2a-n.txt"
OUT_JSON = ROOT / "results" / "exp1181_r1_18prefix_relative_position_gradient_chains_and_invariance.json"


def compute_prefix_positions(
    lines: list[list[str]],
    r1_cache: dict[str, str],
) -> dict[str, list[float]]:
    pos: dict[str, list[float]] = defaultdict(list)
    for ws in lines:
        if len(ws) < 5:
            continue
        mid = ws[1:-1]
        m = len(mid)
        for idx, w in enumerate(mid):
            rel = idx / (m - 1) if m > 1 else 0.5
            pos[r1_cache[w]].append(rel)
    return pos


def cohort_spearman(
    pos_a: dict[str, list[float]],
    pos_b: dict[str, list[float]],
    keys: list[str],
    min_n: int = 10,
) -> dict:
    shared = [k for k in keys if len(pos_a.get(k, [])) >= min_n and len(pos_b.get(k, [])) >= min_n]
    if len(shared) < 5:
        return {"n_shared_prefixes": len(shared), "spearman_r": None, "p_val": None}
    va = [float(np.mean(pos_a[k])) for k in shared]
    vb = [float(np.mean(pos_b[k])) for k in shared]
    r, p = spearmanr(va, vb)
    return {
        "n_shared_prefixes": len(shared),
        "spearman_r": round(float(r), 4),
        "p_val": float(f"{p:.3e}"),
    }


def directed_r1_asymmetry(
    lines: list[list[str]],
    r1_cache: dict[str, str],
    prefix_means: dict[str, float],
    adjacent_only: bool = False,
    min_pair_total: int = 20,
) -> dict:
    pair_counts: Counter = Counter()
    for ws in lines:
        if len(ws) < 5:
            continue
        r1s = [r1_cache[w] for w in ws[1:-1]]
        m = len(r1s)
        if adjacent_only:
            for i in range(m - 1):
                if r1s[i] != r1s[i + 1]:
                    pair_counts[(r1s[i], r1s[i + 1])] += 1
        else:
            for i in range(m):
                for j in range(i + 1, m):
                    if r1s[i] != r1s[j]:
                        pair_counts[(r1s[i], r1s[j])] += 1

    seen = set()
    rows = []
    pvals = []
    for (a, b), cab in pair_counts.items():
        key = tuple(sorted((a, b)))
        if key in seen:
            continue
        seen.add(key)
        cba = pair_counts[(b, a)]
        tot = cab + cba
        if tot < min_pair_total:
            continue
        # Orient so fwd >= rev
        if cab >= cba:
            src, dst, fwd, rev = a, b, cab, cba
        else:
            src, dst, fwd, rev = b, a, cba, cab
        p = float(binomtest(fwd, tot, 0.5).pvalue)
        pvals.append(p)
        pred_matches_1d = (
            prefix_means.get(src, 0.5) < prefix_means.get(dst, 0.5)
        )
        rows.append({
            "chain": f"{src} -> {dst}",
            "src": src,
            "dst": dst,
            "fwd_n": fwd,
            "rev_n": rev,
            "total_n": tot,
            "fwd_share_pct": round(100.0 * fwd / tot, 2),
            "ratio_fwd_rev": round(fwd / max(rev, 1), 3),
            "p_val": p,
            "agrees_with_1d_gradient": pred_matches_1d,
            "delta_1d_pos": round(prefix_means.get(dst, 0.5) - prefix_means.get(src, 0.5), 4),
        })

    qvals = bh_fdr(pvals)
    for r, q in zip(rows, qvals):
        r["q_fdr"] = float(f"{q:.3e}")
        r["p_val"] = float(f"{r['p_val']:.3e}")

    sig = [r for r in rows if r["q_fdr"] < 0.05]
    sig.sort(key=lambda x: (-x["fwd_share_pct"], -x["total_n"]))
    agree_n = sum(1 for r in sig if r["agrees_with_1d_gradient"])
    return {
        "n_tested_unordered_pairs": len(rows),
        "n_sig_bh_fdr_005": len(sig),
        "sig_share_pct": round(100.0 * len(sig) / max(1, len(rows)), 2),
        "sig_agreeing_with_1d_gradient_n": agree_n,
        "sig_agreeing_with_1d_gradient_pct": round(100.0 * agree_n / max(1, len(sig)), 2),
        "top20_asymmetric_chains": sig[:20],
    }


def run_exp1181() -> dict:
    if (not ZL_PATH.is_file() or not IT_PATH.is_file()) and OUT_JSON.is_file():
        return json.loads(OUT_JSON.read_text(encoding="utf-8"))

    _, _, meta = parse_ivtff(str(ZL_PATH), exclude_uncertain=True)
    zl_lines = parse_zl_prose_lines_ordered(ZL_PATH)
    it_map = parse_ivtff_loci_map(IT_PATH)

    full_lines = [ln["tokens"] for ln in zl_lines]
    all_toks = [w for ws in full_lines for w in ws]

    # Exact K*=108 R1/R3 rings
    r1_list, _, r3_list, _ = extract_volvelle_108(all_toks, 18, 72, 18)
    r1_s = sorted([x for x in r1_list if x], key=len, reverse=True)
    r3_s = sorted([x for x in r3_list if x], key=len, reverse=True)

    r1_cache: dict[str, str] = {}
    for w in set(all_toks):
        p, _, _ = strip_with_rings(w, r1_s, r3_s)
        r1_cache[w] = p if p else "<NULL_R1>"

    # Partition cohorts
    cohorts: dict[str, list[list[str]]] = defaultdict(list)
    for ln in zl_lines:
        fol = ln["folio"]
        ws = ln["tokens"]
        fm = meta.get(fol, {})
        dial = fm.get("L", "?")
        scr = fm.get("H", "?")
        sec = fm.get("I", "?")
        m_num = re.search(r"(\d+)", fol)
        is_odd = (int(m_num.group(1)) % 2 == 1) if m_num else False

        cohorts["Full"].append(ws)
        cohorts["Odd" if is_odd else "Even"].append(ws)
        if dial in ("A", "B"):
            cohorts[f"Currier_{dial}"].append(ws)
        if scr in ("1", "2", "3"):
            cohorts[f"H{scr}"].append(ws)
        if sec in ("H", "B", "P", "S"):
            cohorts[f"Sec_{sec}"].append(ws)
        if 5 <= len(ws) <= 6:
            cohorts["Short_L5_6"].append(ws)
        elif len(ws) >= 9:
            cohorts["Long_L9plus"].append(ws)

        it_rec = it_map.get((fol, ln["lid"]))
        if it_rec and it_rec["tokens"] == ws:
            cohorts["ZL_IT_Unanimous"].append(ws)

    pos_by_cohort = {k: compute_prefix_positions(v, r1_cache) for k, v in cohorts.items()}
    all_r1_keys = sorted(set(r1_s) | {"<NULL_R1>"})
    nonnull_r1_keys = sorted(set(r1_s))

    # 1. Full 18-prefix (+ <NULL_R1>) ranking table
    full_pos = pos_by_cohort["Full"]
    unan_pos = pos_by_cohort["ZL_IT_Unanimous"]
    curA_pos = pos_by_cohort["Currier_A"]
    curB_pos = pos_by_cohort["Currier_B"]

    ranking = []
    pvals = []
    for k in all_r1_keys:
        ps = np.array(full_pos.get(k, []), dtype=float)
        n = len(ps)
        if n == 0:
            continue
        mu = float(ps.mean())
        sd = float(ps.std(ddof=1)) if n > 1 else 0.289
        z = (mu - 0.5) / max(1e-9, sd / math.sqrt(n))
        p = float(math.erfc(abs(z) / math.sqrt(2.0)))
        pvals.append(p)
        u_ps = unan_pos.get(k, [])
        a_ps = curA_pos.get(k, [])
        b_ps = curB_pos.get(k, [])
        ranking.append({
            "r1_prefix": k,
            "n_interior": n,
            "mean_rel_pos": round(mu, 4),
            "sd_rel_pos": round(sd, 4),
            "z_vs_050": round(z, 3),
            "p_val": p,
            "unan_n": len(u_ps),
            "unan_mean_rel_pos": round(float(np.mean(u_ps)), 4) if len(u_ps) >= 5 else None,
            "currierA_mean": round(float(np.mean(a_ps)), 4) if len(a_ps) >= 5 else None,
            "currierB_mean": round(float(np.mean(b_ps)), 4) if len(b_ps) >= 5 else None,
        })

    qvals = bh_fdr(pvals)
    for r, q in zip(ranking, qvals):
        r["q_fdr"] = float(f"{q:.3e}")
        r["p_val"] = float(f"{r['p_val']:.3e}")
    ranking.sort(key=lambda x: x["mean_rel_pos"])

    prefix_means = {r["r1_prefix"]: r["mean_rel_pos"] for r in ranking}
    sig_prefixes = [r for r in ranking if r["q_fdr"] < 0.05]

    # 2. Cross-cohort rank invariance (18 non-null prefixes + including <NULL_R1>)
    invariance_pairs = [
        ("Full_vs_ZL_IT_Unanimous", "Full", "ZL_IT_Unanimous"),
        ("Odd_vs_Even_Folios", "Odd", "Even"),
        ("Currier_A_vs_Currier_B", "Currier_A", "Currier_B"),
        ("Scribe_H1_vs_H2", "H1", "H2"),
        ("Scribe_H1_vs_H3", "H1", "H3"),
        ("Scribe_H2_vs_H3", "H2", "H3"),
        ("Sec_Herbal_vs_Balneo", "Sec_H", "Sec_B"),
        ("Sec_Herbal_vs_Stars", "Sec_H", "Sec_S"),
        ("Sec_Balneo_vs_Stars", "Sec_B", "Sec_S"),
        ("Short_L5_6_vs_Long_L9plus", "Short_L5_6", "Long_L9plus"),
    ]
    invariance = {}
    for label, ca, cb in invariance_pairs:
        invariance[label] = cohort_spearman(pos_by_cohort[ca], pos_by_cohort[cb], all_r1_keys, min_n=10)

    # 3. Within-line directed left-to-right chains
    all_pairs_asym = directed_r1_asymmetry(cohorts["Full"], r1_cache, prefix_means, adjacent_only=False, min_pair_total=30)
    adj_pairs_asym = directed_r1_asymmetry(cohorts["Full"], r1_cache, prefix_means, adjacent_only=True, min_pair_total=20)
    unan_pairs_asym = directed_r1_asymmetry(cohorts["ZL_IT_Unanimous"], r1_cache, prefix_means, adjacent_only=False, min_pair_total=15)

    span_pp = round((ranking[-1]["mean_rel_pos"] - ranking[0]["mean_rel_pos"]) * 100.0, 2)
    ab_r = invariance["Currier_A_vs_Currier_B"]["spearman_r"]
    h12_r = invariance["Scribe_H1_vs_H2"]["spearman_r"]
    h13_r = invariance["Scribe_H1_vs_H3"]["spearman_r"]
    h23_r = invariance["Scribe_H2_vs_H3"]["spearman_r"]

    verdict = (
        "UNIVERSAL_CODEX_WIDE_R1_PREFIX_RELATIVE_POSITION_GRADIENT"
        if (ab_r is not None and ab_r >= 0.70 and all_pairs_asym["sig_agreeing_with_1d_gradient_pct"] >= 85.0)
        else "STRONG_R1_GRADIENT_WITH_DIALECT_OR_PAIRWISE_EXCEPTIONS"
    )

    out = {
        "experiment": "Exp1181",
        "title": "R1 18-Prefix Strict-Interior Relative-Position Gradient, Directed Left-to-Right Chains & Cross-Cohort Invariance",
        "data_provenance": {
            "source_files": ["data/ZL3b-n.txt", "data/transcriptions/IT2a-n.txt"],
            "n_r1_prefixes_nonnull": len(nonnull_r1_keys),
            "r1_prefixes_list": nonnull_r1_keys,
            "n_lines_ge5_full": sum(1 for ws in cohorts["Full"] if len(ws) >= 5),
            "n_lines_ge5_unanimous": sum(1 for ws in cohorts["ZL_IT_Unanimous"] if len(ws) >= 5),
        },
        "r1_interior_ranking": ranking,
        "cross_cohort_rank_invariance": invariance,
        "directed_lr_chains_all_interior_pairs": all_pairs_asym,
        "directed_lr_chains_adjacent_lag1": adj_pairs_asym,
        "directed_lr_chains_unanimous_zl_it": unan_pairs_asym,
        "summary": {
            "n_sig_r1_prefixes_fdr005": [len(sig_prefixes), len(ranking)],
            "earliest_3_r1": [(r["r1_prefix"], r["mean_rel_pos"]) for r in ranking[:3]],
            "latest_3_r1": [(r["r1_prefix"], r["mean_rel_pos"]) for r in ranking[-3:]],
            "gradient_span_pct_pts": span_pp,
            "currier_A_vs_B_r": ab_r,
            "scribes_H12_H13_H23_r": [h12_r, h13_r, h23_r],
            "odd_even_and_unan_r": [
                invariance["Odd_vs_Even_Folios"]["spearman_r"],
                invariance["Full_vs_ZL_IT_Unanimous"]["spearman_r"],
            ],
            "all_pairs_sig_chains_and_1d_agreement": [
                all_pairs_asym["n_sig_bh_fdr_005"],
                all_pairs_asym["n_tested_unordered_pairs"],
                all_pairs_asym["sig_agreeing_with_1d_gradient_pct"],
            ],
            "adj_lag1_sig_chains_and_1d_agreement": [
                adj_pairs_asym["n_sig_bh_fdr_005"],
                adj_pairs_asym["n_tested_unordered_pairs"],
                adj_pairs_asym["sig_agreeing_with_1d_gradient_pct"],
            ],
            "verdict": verdict,
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Exp1181 complete -> {OUT_JSON.name}")
    print("  Summary:", json.dumps(out["summary"], ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp1181()
