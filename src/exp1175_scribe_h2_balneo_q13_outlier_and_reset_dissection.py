#!/usr/bin/env python3
"""Exp1175 (v15.258.0): Scribe H2 (Balneo Q13 vs Herbal B) Outlier & Reset Dissection.

In Exp1173, Scribe H2 was isolated from H1 (dist=1.300, 5/7) and H3 (dist=1.630, 5/7)
with an elevated 7D distance (dist=2.068, 3/7 hits), extreme delta_ring=1 excess
share (91.3%), and elevated mid-frequency exact repeats.

Here we decompose Scribe H2 by codicological section (Balneo Q13 vs Herbal B vs
other H2 sections) and test whether H2's outlier profile is driven by:
  1. Balneo Q13's bursty qokeedy/shedy/chedy vocabulary and mid-frequency share;
  2. Section-specific line-wrap reset strength (within_line_vs_wrap_exact_or & lev1_or);
  3. Whether splitting H2 into H2_Balneo_Q13 vs H2_Herbal_B sharpens 7D reproduction
     (10 seeds each).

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
from exp1158_lag1_adjacent_repeat_scribes_line_position_and_comma_audit import (
    is_lev1,
    parse_prose_paragraphs_with_separators,
)
from exp1160_lag1_lev1_edit_operations_and_single_ring_volvelle_step import classify_ring_delta
from exp1164_timm_schinner_self_citation_vs_k108_single_ring_lag1_showdown import measure_lag1_fingerprint
from exp1173_dialect_split_3elem_hybrid_h1_h2_h3_7d_reproduction import (
    build_cohort_generator_data,
    eval_10seed,
    simulate_cohort,
)
from ivtff_parser import parse_ivtff

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
OUT_JSON = ROOT / "results" / "exp1175_scribe_h2_balneo_q13_outlier_and_reset_dissection.json"


def summarize_subcohort_vocab(
    para_lines: list[list[list[str]]],
    ring_cache: dict[str, tuple[str, str, str]],
    mid_vocab: set[str],
) -> dict:
    toks = [w for pl in para_lines for ln in pl for w in ln]
    n_tok = len(toks)
    freq = Counter(toks)
    mid_share_pct = 100.0 * sum(1 for w in toks if w in mid_vocab) / max(n_tok, 1)

    qok_sh_ch = sum(1 for w in toks if w.startswith(("qok", "sh", "ch")))
    exact_pairs = Counter()
    lev1_ring_pairs = Counter()
    within_ex = within_l1 = within_n = 0
    wrap_ex = wrap_l1 = wrap_n = 0

    for pl in para_lines:
        for li, ln in enumerate(pl):
            for i in range(len(ln) - 1):
                w1, w2 = ln[i], ln[i + 1]
                within_n += 1
                if w1 == w2:
                    within_ex += 1
                    exact_pairs[f"{w1}={w2}"] += 1
                elif is_lev1(w1, w2):
                    within_l1 += 1
                    lbl = classify_ring_delta(w1, w2, ring_cache)
                    if lbl.endswith("_ONLY"):
                        lev1_ring_pairs[f"{w1}->{w2}({lbl[:2]})"] += 1
            if li + 1 < len(pl) and ln and pl[li + 1]:
                w1, w2 = ln[-1], pl[li + 1][0]
                wrap_n += 1
                if w1 == w2:
                    wrap_ex += 1
                elif is_lev1(w1, w2):
                    wrap_l1 += 1

    return {
        "n_paragraphs": len(para_lines),
        "n_tokens": n_tok,
        "n_types": len(freq),
        "ttr": round(len(freq) / max(n_tok, 1), 4),
        "mid_vocab_token_share_pct": round(mid_share_pct, 2),
        "qok_sh_ch_family_share_pct": round(100.0 * qok_sh_ch / max(n_tok, 1), 2),
        "within_exact_n": within_ex,
        "within_exact_rate_pct": round(100.0 * within_ex / max(within_n, 1), 3),
        "wrap_exact_n": wrap_ex,
        "wrap_total_n": wrap_n,
        "within_lev1_n": within_l1,
        "wrap_lev1_n": wrap_l1,
        "top5_exact_pairs": exact_pairs.most_common(5),
        "top5_ring1_pairs": lev1_ring_pairs.most_common(5),
    }


def run_exp1175() -> dict:
    print("=== Exp1175 (v15.258.0): Scribe H2 (Balneo Q13 vs Herbal B) Outlier Dissection ===")

    paragraphs = parse_prose_paragraphs_with_separators(ZL_PATH)
    _, _, fmeta = parse_ivtff(str(ZL_PATH))

    all_toks: list[str] = []
    h2_sections: dict[str, list[list[list[str]]]] = defaultdict(list)
    h2_q13: list[list[list[str]]] = []
    h2_non_q13: list[list[list[str]]] = []
    by_scr: dict[str, list[list[list[str]]]] = defaultdict(list)

    for p in paragraphs:
        fol = p["folio"]
        meta = fmeta.get(fol, {})
        scr = meta.get("H", "?")
        sec = meta.get("S", "?")
        q = meta.get("Q", "?")
        by_line: dict[int, list[str]] = defaultdict(list)
        for t in p["tokens"]:
            by_line[t["line_idx"]].append(t["word"])
            all_toks.append(t["word"])
        lines = [by_line[k] for k in sorted(by_line.keys())]
        if sum(len(x) for x in lines) < 2:
            continue
        if scr in ("1", "2", "3"):
            by_scr[f"H{scr}"].append(lines)
        if scr == "2":
            h2_sections[sec].append(lines)
            if q == "M" or sec == "B":  # Q13 is Quire M (Balneo)
                h2_q13.append(lines)
            else:
                h2_non_q13.append(lines)

    global_freq = Counter(all_toks)
    mid_vocab = {w for w, c in global_freq.items() if 5 <= c <= 50}
    r1, _, r3, _ = extract_volvelle_108(all_toks, 18, 72, 18)
    r1_l = sorted([x for x in r1 if x], key=len, reverse=True)
    r3_l = sorted([x for x in r3 if x], key=len, reverse=True)
    ring_cache = {w: strip_with_rings(w, r1_l, r3_l) for w in global_freq}

    # Section breakdown of H2
    sec_profiles = {}
    for sname, pl_list in sorted(h2_sections.items()):
        fp = measure_lag1_fingerprint(pl_list, ring_cache, mid_vocab, n_perm=50, seed=11750)
        voc = summarize_subcohort_vocab(pl_list, ring_cache, mid_vocab)
        sec_profiles[f"H2_sec_{sname}"] = {"vocab_profile": voc, "empirical_7d": fp}
        print(
            f"  H2_sec_{sname}: N={voc['n_tokens']}, paras={voc['n_paragraphs']}, "
            f"qok/sh/ch={voc['qok_sh_ch_family_share_pct']:.1f}%, "
            f"d1_excess={fp['delta_ring_1_share_of_excess_pct']:.1f}%, "
            f"exOR={fp['within_line_vs_wrap_exact_or']:.2f}, "
            f"mid_ex={fp['mid_exact_ratio']:.2f}"
        )

    # Compare H2_Balneo_Q13 vs H2_NonBalneo (Herbal B / Astro / etc.) vs H1 / H3
    cohorts = {
        "H1": by_scr["H1"],
        "H2_All": by_scr["H2"],
        "H2_Balneo_Q13": h2_q13,
        "H2_NonBalneo_HerbalB": h2_non_q13,
        "H3": by_scr["H3"],
    }
    cohort_profiles = {}
    for cname, pl_list in cohorts.items():
        fp = measure_lag1_fingerprint(pl_list, ring_cache, mid_vocab, n_perm=60, seed=11751)
        voc = summarize_subcohort_vocab(pl_list, ring_cache, mid_vocab)
        cohort_profiles[cname] = {"vocab_profile": voc, "empirical_7d": fp}

    # 10-seed generative reproduction test:
    # Compare Exp1173 baseline on H2_All vs H2_Balneo_Q13 vs H2_NonBalneo_HerbalB
    w_slot_B = {"R1_PREFIX_ONLY": 0.41, "R2_STEM_ONLY": 0.32, "R3_SUFFIX_ONLY": 0.27}
    n_seeds = 10

    g_h2_all = build_cohort_generator_data(by_scr["H2"], ring_cache)
    g_h2_q13 = build_cohort_generator_data(h2_q13, ring_cache)
    g_h2_nonq13 = build_cohort_generator_data(h2_non_q13, ring_cache)

    runs_all_base = [
        simulate_cohort(np.random.default_rng(117500 + s), g_h2_all, 0.0022, 0.006, 0.40, w_slot_B, 0.5, 0.70)
        for s in range(n_seeds)
    ]
    runs_q13 = [
        simulate_cohort(np.random.default_rng(117510 + s), g_h2_q13, 0.0028, 0.006, 0.65, w_slot_B, 0.5, 0.80)
        for s in range(n_seeds)
    ]
    runs_nonq13 = [
        simulate_cohort(np.random.default_rng(117520 + s), g_h2_nonq13, 0.0018, 0.006, 0.50, w_slot_B, 0.5, 0.70)
        for s in range(n_seeds)
    ]
    runs_h2_split_comb = [runs_q13[s] + runs_nonq13[s] for s in range(n_seeds)]

    res_all_base = eval_10seed(runs_all_base, cohort_profiles["H2_All"]["empirical_7d"], ring_cache, mid_vocab, 1175000)
    res_q13 = eval_10seed(runs_q13, cohort_profiles["H2_Balneo_Q13"]["empirical_7d"], ring_cache, mid_vocab, 1175100)
    res_nonq13 = eval_10seed(runs_nonq13, cohort_profiles["H2_NonBalneo_HerbalB"]["empirical_7d"], ring_cache, mid_vocab, 1175200)
    res_h2_split = eval_10seed(runs_h2_split_comb, cohort_profiles["H2_All"]["empirical_7d"], ring_cache, mid_vocab, 1175300)

    for lbl, r in [
        ("H2_All_Exp1173Base", res_all_base),
        ("H2_Balneo_Q13_Split", res_q13),
        ("H2_NonBalneo_HerbalB_Split", res_nonq13),
        ("H2_All_Via_SectionSplit", res_h2_split),
    ]:
        print(
            f"  {lbl}: dist={r['lag1_7d_distance']['mean']:.3f}±{r['lag1_7d_distance']['sd']:.3f} | "
            f"hit={r['metrics_within_1scale_of_7']}/7 | "
            f"d1={r['delta_ring_1_share_of_excess_pct']['mean']:.1f}% (tgt {r['delta_ring_1_share_of_excess_pct']['target']:.1f}%)"
        )

    impr_pct = round(
        100.0
        * (res_all_base["lag1_7d_distance"]["mean"] - res_h2_split["lag1_7d_distance"]["mean"])
        / max(res_all_base["lag1_7d_distance"]["mean"], 1e-6),
        1,
    )

    verdict = (
        "H2_OUTLIER_DRIVEN_BY_BALNEO_Q13_BURSTY_VOCAB_AND_WRAP_RESET"
        if cohort_profiles["H2_Balneo_Q13"]["empirical_7d"]["delta_ring_1_share_of_excess_pct"]
        > cohort_profiles["H2_NonBalneo_HerbalB"]["empirical_7d"]["delta_ring_1_share_of_excess_pct"]
        and impr_pct > 0
        else "H2_OUTLIER_UNIFORM_ACROSS_BALNEO_AND_HERBAL_B"
    )

    result = {
        "experiment": "Exp1175",
        "title": "Scribe H2 (Balneo Q13 vs Herbal B) Outlier & Line-Wrap Reset Dissection",
        "data_provenance": {
            "source_files": ["[REPO-LOCAL] data/ZL3b-n.txt"],
            "n_h2_paragraphs": len(by_scr["H2"]),
            "n_h2_balneo_q13_paragraphs": len(h2_q13),
            "n_h2_nonbalneo_paragraphs": len(h2_non_q13),
            "n_seeds": n_seeds,
        },
        "h2_section_breakdown": sec_profiles,
        "cohort_comparison": cohort_profiles,
        "generative_10seed_ablation": {
            "H2_All_Exp1173Base": res_all_base,
            "H2_Balneo_Q13_Split": res_q13,
            "H2_NonBalneo_HerbalB_Split": res_nonq13,
            "H2_All_Via_SectionSplit": res_h2_split,
            "h2_dist_improvement_pct": impr_pct,
        },
        "summary": {
            "h2_balneo_q13_tokens": cohort_profiles["H2_Balneo_Q13"]["vocab_profile"]["n_tokens"],
            "h2_nonbalneo_tokens": cohort_profiles["H2_NonBalneo_HerbalB"]["vocab_profile"]["n_tokens"],
            "h2_balneo_q13_qok_sh_ch_pct": cohort_profiles["H2_Balneo_Q13"]["vocab_profile"]["qok_sh_ch_family_share_pct"],
            "h2_nonbalneo_qok_sh_ch_pct": cohort_profiles["H2_NonBalneo_HerbalB"]["vocab_profile"]["qok_sh_ch_family_share_pct"],
            "h2_balneo_q13_7d": cohort_profiles["H2_Balneo_Q13"]["empirical_7d"],
            "h2_nonbalneo_7d": cohort_profiles["H2_NonBalneo_HerbalB"]["empirical_7d"],
            "h2_base_vs_split_dist": [res_all_base["lag1_7d_distance"]["mean"], res_h2_split["lag1_7d_distance"]["mean"]],
            "h2_base_vs_split_hits": [res_all_base["metrics_within_1scale_of_7"], res_h2_split["metrics_within_1scale_of_7"]],
            "h2_dist_improvement_pct": impr_pct,
            "verdict": verdict,
        },
        "historical_plaintext_words_claimed": 0,
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2, ensure_ascii=False))
    print(f"Saved -> {OUT_JSON}")
    return result


if __name__ == "__main__":
    run_exp1175()
