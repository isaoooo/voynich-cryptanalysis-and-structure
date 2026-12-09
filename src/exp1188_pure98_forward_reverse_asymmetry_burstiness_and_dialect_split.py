#!/usr/bin/env python3
"""Exp1188 (v15.262.0): Forward-vs-Reverse Directional Asymmetry, Within-Paragraph Burstiness
& Currier A (20) vs Currier B (66) Structural Contrast Across the Pure-98 Formulaic Chains.

In Exp1185, the 98 pure Gate-C13 formulaic 2-word chains (767 occurrences; 20 Currier A,
66 Currier B, 12 Shared A/B) showed that 57.94% of Currier B chains collapse into a single
super-frame [sh-/ch- + -edy/-ey] -> [qo-/qok-/ok-/ot-], while 3-word expansion is shallow
(12 trigrams, 6.52%).

This experiment quantifies three structural properties of the exact 98 pure chains:
  1. Forward (w1 w2) vs Reverse (w2 w1) Directional Asymmetry:
       - Strict one-way share (rev == 0), mean asymmetry index (fwd - rev)/(fwd + rev),
         and exact binomial significance across all 98 chains and by dialect (A vs B vs Shared).
       - Direct comparison of Currier B [sh-/ch-+-edy/-ey]->[qo-/ok-/ot-] vs Currier A
         [ch-/sh-+-ol/-or]<->[daiin] frames.
  2. Within-Paragraph Burstiness & Paragraph-Specificity:
       - Same-paragraph repeat rate (fraction of occurrences sharing a paragraph with another
         occurrence of the exact same chain) vs a dialect-matched random-paragraph permutation
         null (500 shuffles), yielding exact z-score and empirical p-value.
       - Folio concentration (HHI & max-folio share) to distinguish codex-wide syntactic
         templates from local folio-specific bursts.
  3. Currier A (20) vs Currier B (66) Direct Structural Contrast & ZL==IT Unanimous Check.

Zero synthetic model expansion. Zero historical plaintext words are claimed.
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, fisher_exact, mannwhitneyu, poisson

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp1163_lev1_directional_asymmetry_and_comma_r2_spike_anatomy import (
    parse_it_prose_lines,
    parse_zl_prose_loci_with_ids,
)
from exp1165_full_codex_zl_it_consensus_vocab_hapax_zipf_and_lev1_audit import parse_ivtff_loci_map
from exp1168_zl_it_unanimous_lines_lag1_delta_ring1_and_k108_coverage_audit import (
    parse_zl_prose_lines_ordered,
)
from exp1178_c12_interior_positional_slot_syntax_vs_15c_latin import bh_fdr
from ivtff_parser import parse_ivtff

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
IT_PATH = ROOT / "data" / "transcriptions" / "IT2a-n.txt"
OUT_JSON = ROOT / "results" / "exp1188_pure98_forward_reverse_asymmetry_burstiness_and_dialect_split.json"


def same_para_repeat_fraction(occ_para_ids: list[tuple[str, int]]) -> float:
    if not occ_para_ids:
        return 0.0
    c = Counter(occ_para_ids)
    rep = sum(v for v in c.values() if v >= 2)
    return rep / len(occ_para_ids)


def run_exp1188() -> dict:
    if (not ZL_PATH.is_file() or not IT_PATH.is_file()) and OUT_JSON.is_file():
        return json.loads(OUT_JSON.read_text(encoding="utf-8"))

    _, _, meta = parse_ivtff(str(ZL_PATH), exclude_uncertain=True)
    zl_ordered = parse_zl_prose_lines_ordered(ZL_PATH)
    zl_loci = parse_zl_prose_loci_with_ids(ZL_PATH)
    it_lines = parse_it_prose_lines(IT_PATH)
    it_map = parse_ivtff_loci_map(IT_PATH)

    all_toks = [w for ln in zl_ordered for w in ln["tokens"]]
    word_counts = Counter(all_toks)

    bg_pairs = Counter()
    bg_pairs_unan = Counter()
    prev_w_cnt = Counter()
    next_w_cnt = Counter()
    char_trans = Counter()
    prev_c_cnt = Counter()
    next_c_cnt = Counter()

    # Paragraph metadata for dialect-matched permutation null
    para_bigram_slots_by_dial: dict[str, list[tuple[str, int]]] = defaultdict(list)
    pair_occ_paras: dict[tuple[str, str], list[tuple[str, int]]] = defaultdict(list)
    pair_occ_folios: dict[tuple[str, str], list[str]] = defaultdict(list)

    for ln in zl_ordered:
        ws = ln["tokens"]
        fol = ln["folio"]
        pkey = (fol, ln["para_id"])
        dial = meta.get(fol, {}).get("L", "?")
        it_rec = it_map.get((fol, ln["lid"]))
        is_u = bool(it_rec and it_rec["tokens"] == ws)
        for i in range(len(ws) - 1):
            w1, w2 = ws[i], ws[i + 1]
            pair = (w1, w2)
            bg_pairs[pair] += 1
            if is_u:
                bg_pairs_unan[pair] += 1
            prev_w_cnt[w1] += 1
            next_w_cnt[w2] += 1
            char_trans[(w1[-1], w2[0])] += 1
            prev_c_cnt[w1[-1]] += 1
            next_c_cnt[w2[0]] += 1
            para_bigram_slots_by_dial[dial].append(pkey)
            pair_occ_paras[pair].append(pkey)
            pair_occ_folios[pair].append(fol)

    cand_pairs = [(k, v) for k, v in bg_pairs.items() if v >= 5]
    pvals, oes = [], []
    for (w1, w2), obs in cand_pairs:
        exp_dom = prev_w_cnt[w1] * (char_trans[(w1[-1], w2[0])] / max(1, prev_c_cnt[w1[-1]])) * (next_w_cnt[w2] / max(1, next_c_cnt[w2[0]]))
        oes.append(obs / max(1e-9, exp_dom))
        pvals.append(float(poisson.sf(obs - 1, max(1e-9, exp_dom))))
    qvals = bh_fdr(pvals)
    sig158 = {k for (k, _), oe, qv in zip(cand_pairs, oes, qvals) if qv < 0.05 and oe >= 2.0 and k[0] != k[1]}

    pair_seps: dict[tuple[str, str], list[str]] = defaultdict(list)
    pair_it_fus: dict[tuple[str, str], list[bool]] = defaultdict(list)
    pair_dials: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for ln in zl_loci:
        ws, seps = ln["tokens"], ln["seps"]
        fol, lid = ln["folio"], ln["lid"]
        dial = meta.get(fol, {}).get("L", "?")
        it_ws = it_lines.get((fol, lid))
        it_set = set(it_ws) if it_ws else set()
        it_bgs = set(zip(it_ws[:-1], it_ws[1:])) if (it_ws and len(it_ws) >= 2) else set()
        for i in range(len(ws) - 1):
            pair = (ws[i], ws[i + 1])
            if pair not in sig158:
                continue
            pair_seps[pair].append(seps[i])
            pair_dials[pair][dial] += 1
            if it_ws is not None:
                pair_it_fus[pair].append((ws[i] + ws[i + 1]) in it_set and pair not in it_bgs)

    pure98: dict[tuple[str, str], str] = {}
    for pair in sig158:
        w1, w2 = pair
        joined_cnt = word_counts.get(w1 + w2, 0)
        seps = pair_seps[pair]
        comma_pct = 100.0 * sum(1 for s in seps if s == "COMMA") / max(1, len(seps))
        fus_list = pair_it_fus[pair]
        it_fus_pct = 100.0 * sum(fus_list) / max(1, len(fus_list)) if fus_list else 0.0
        is_art = (joined_cnt >= 5 or it_fus_pct >= 10.0 or (comma_pct >= 25.0 and min(len(w1), len(w2)) <= 2))
        if not is_art and joined_cnt == 0 and it_fus_pct < 5.0 and comma_pct < 25.0:
            cA, cB = pair_dials[pair]["A"], pair_dials[pair]["B"]
            tot = max(1, cA + cB)
            if cA / tot >= 0.80:
                pure98[pair] = "Currier_A"
            elif cB / tot >= 0.80:
                pure98[pair] = "Currier_B"
            else:
                pure98[pair] = "Shared_AB"

    # Part 1 & 2: Compute asymmetry, burstiness, and folio concentration for all 98 pure chains
    chain_rows = []
    for (w1, w2), grp in sorted(pure98.items(), key=lambda x: -bg_pairs[x[0]]):
        fwd = bg_pairs[(w1, w2)]
        rev = bg_pairs[(w2, w1)]
        tot_fr = fwd + rev
        asym = (fwd - rev) / max(1, tot_fr)
        bp = float(binomtest(fwd, tot_fr, 0.5, alternative="greater").pvalue) if tot_fr > 0 else 1.0
        fwd_u = bg_pairs_unan[(w1, w2)]
        rev_u = bg_pairs_unan[(w2, w1)]

        paras = pair_occ_paras[(w1, w2)]
        n_paras = len(set(paras))
        rep_rate = same_para_repeat_fraction(paras)
        fols = pair_occ_folios[(w1, w2)]
        fc = Counter(fols)
        hhi = sum((v / len(fols)) ** 2 for v in fc.values())
        max_fol_share = max(fc.values()) / max(1, len(fols))

        is_b_super = (
            grp == "Currier_B"
            and (w1.startswith(("sh", "ch")) or w1.endswith(("edy", "ey")))
            and w2.startswith(("qo", "ok", "ot"))
        )
        is_a_daiin = (
            grp == "Currier_A"
            and ("daiin" in (w1, w2) or (w1.startswith(("ch", "sh")) and w1.endswith(("ol", "or"))))
        )
        chain_rows.append({
            "pair": f"{w1} {w2}",
            "dialect": grp,
            "fwd": fwd,
            "rev": rev,
            "asym_index": round(asym, 4),
            "strict_oneway": (rev == 0),
            "binom_p": float(f"{bp:.3e}"),
            "unan_fwd_rev": [fwd_u, rev_u],
            "n_active_paras": n_paras,
            "occ_per_active_para": round(fwd / max(1, n_paras), 3),
            "same_para_repeat_pct": round(100.0 * rep_rate, 2),
            "folio_hhi": round(hhi, 4),
            "max_folio_share_pct": round(100.0 * max_fol_share, 2),
            "is_b_superframe": is_b_super,
            "is_a_daiin_or_chor": is_a_daiin,
        })

    # Dialect-matched random-paragraph permutation null (500 shuffles) for within-paragraph burstiness
    rng = np.random.default_rng(1188)
    slots_all = para_bigram_slots_by_dial["A"] + para_bigram_slots_by_dial["B"]
    slots_map = {
        "Currier_A": para_bigram_slots_by_dial["A"],
        "Currier_B": para_bigram_slots_by_dial["B"],
        "Shared_AB": slots_all,
    }

    def burst_summary(rows: list[dict], n_perm: int = 500) -> dict:
        if not rows:
            return {}
        tot_occ = sum(r["fwd"] for r in rows)
        tot_rev = sum(r["rev"] for r in rows)
        obs_rep_occ = sum(r["fwd"] * (r["same_para_repeat_pct"] / 100.0) for r in rows)
        obs_rep_pct = 100.0 * obs_rep_occ / max(1, tot_occ)

        # Permutation null: sample each chain's occurrences uniformly from its dialect's paragraph bigram slots
        null_pcts = []
        for _ in range(n_perm):
            null_rep = 0
            for r in rows:
                pool = slots_map[r["dialect"]]
                idxs = rng.integers(0, len(pool), size=r["fwd"])
                c = Counter(pool[i] for i in idxs)
                null_rep += sum(v for v in c.values() if v >= 2)
            null_pcts.append(100.0 * null_rep / max(1, tot_occ))
        null_arr = np.array(null_pcts, dtype=float)
        null_mu = float(null_arr.mean())
        null_sd = float(null_arr.std(ddof=1))
        z_burst = (obs_rep_pct - null_mu) / max(1e-9, null_sd)
        p_burst = float((np.sum(null_arr >= obs_rep_pct) + 1) / (n_perm + 1))

        oneway_n = sum(1 for r in rows if r["strict_oneway"])
        sig_asym_n = sum(1 for r in rows if r["binom_p"] < 0.05)
        u_fwd = sum(r["unan_fwd_rev"][0] for r in rows)
        u_rev = sum(r["unan_fwd_rev"][1] for r in rows)
        return {
            "n_chains": len(rows),
            "total_fwd_occ": tot_occ,
            "total_rev_occ": tot_rev,
            "pooled_fwd_share_pct": round(100.0 * tot_occ / max(1, tot_occ + tot_rev), 2),
            "pooled_fwd_to_rev_ratio": round(tot_occ / max(1, tot_rev), 2),
            "mean_asym_index": round(float(np.mean([r["asym_index"] for r in rows])), 4),
            "strict_oneway_n_and_pct": [oneway_n, round(100.0 * oneway_n / len(rows), 2)],
            "binom_sig_asym_n_and_pct": [sig_asym_n, round(100.0 * sig_asym_n / len(rows), 2)],
            "unan_pooled_fwd_rev_and_pct": [u_fwd, u_rev, round(100.0 * u_fwd / max(1, u_fwd + u_rev), 2)],
            "within_para_repeat_obs_pct": round(obs_rep_pct, 2),
            "within_para_repeat_null_pct": round(null_mu, 2),
            "within_para_repeat_excess_ratio": round(obs_rep_pct / max(1e-6, null_mu), 2),
            "within_para_repeat_z": round(float(z_burst), 2),
            "within_para_repeat_perm_p": float(f"{p_burst:.4f}"),
            "mean_folio_hhi": round(float(np.mean([r["folio_hhi"] for r in rows])), 4),
            "mean_max_folio_share_pct": round(float(np.mean([r["max_folio_share_pct"] for r in rows])), 2),
        }

    all_s = burst_summary(chain_rows)
    a_rows = [r for r in chain_rows if r["dialect"] == "Currier_A"]
    b_rows = [r for r in chain_rows if r["dialect"] == "Currier_B"]
    sh_rows = [r for r in chain_rows if r["dialect"] == "Shared_AB"]
    b_super_rows = [r for r in chain_rows if r["is_b_superframe"]]
    a_frame_rows = [r for r in chain_rows if r["is_a_daiin_or_chor"]]

    a_s = burst_summary(a_rows)
    b_s = burst_summary(b_rows)
    sh_s = burst_summary(sh_rows)
    b_super_s = burst_summary(b_super_rows, n_perm=300)
    a_frame_s = burst_summary(a_frame_rows, n_perm=300)

    # Direct Currier A vs Currier B contrast tests
    _, p_asym_ab = mannwhitneyu([r["asym_index"] for r in a_rows], [r["asym_index"] for r in b_rows], alternative="two-sided")
    _, p_rep_ab = mannwhitneyu([r["same_para_repeat_pct"] for r in a_rows], [r["same_para_repeat_pct"] for r in b_rows], alternative="two-sided")
    _, p_hhi_ab = mannwhitneyu([r["folio_hhi"] for r in a_rows], [r["folio_hhi"] for r in b_rows], alternative="two-sided")
    or_oneway, p_oneway = fisher_exact([
        [b_s["strict_oneway_n_and_pct"][0], len(b_rows) - b_s["strict_oneway_n_and_pct"][0]],
        [a_s["strict_oneway_n_and_pct"][0], len(a_rows) - a_s["strict_oneway_n_and_pct"][0]],
    ])

    verdict = (
        "STRONGLY_UNIDIRECTIONAL_AND_PARAGRAPH_BURSTY_PURE98_WITH_CURRIER_B_STRICTER_DIRECTIONALITY"
        if (all_s["pooled_fwd_share_pct"] >= 80.0 and all_s["within_para_repeat_z"] >= 3.0)
        else "DIRECTIONAL_PURE98_WITH_MODEST_OR_DIALECT_SPECIFIC_BURSTINESS"
    )

    out = {
        "experiment": "Exp1188",
        "title": "Forward-vs-Reverse Directional Asymmetry, Within-Paragraph Burstiness & Currier A vs B Structural Contrast Across Pure-98 Formulaic Chains",
        "data_provenance": {
            "source_files": ["data/ZL3b-n.txt", "data/transcriptions/IT2a-n.txt"],
            "n_pure_chains": len(chain_rows),
        },
        "by_cohort": {
            "All_Pure98": all_s,
            "Currier_A_20": a_s,
            "Currier_B_66": b_s,
            "Shared_AB_12": sh_s,
            "Currier_B_Superframe_edy_to_qo": b_super_s,
            "Currier_A_daiin_or_chor_frame": a_frame_s,
        },
        "currier_A_vs_B_contrast_tests": {
            "asym_index_mw_p": float(f"{p_asym_ab:.3e}"),
            "strict_oneway_B_vs_A_OR_and_p": [round(float(or_oneway), 3), float(f"{p_oneway:.3e}")],
            "same_para_repeat_mw_p": float(f"{p_rep_ab:.3e}"),
            "folio_hhi_mw_p": float(f"{p_hhi_ab:.3e}"),
        },
        "top15_most_bursty_chains": sorted(chain_rows, key=lambda x: (-x["same_para_repeat_pct"], -x["fwd"]))[:15],
        "top10_most_reversible_chains": sorted(chain_rows, key=lambda x: (x["asym_index"], -x["fwd"]))[:10],
        "summary": {
            "all_pooled_fwd_share_pct_and_ratio": [all_s["pooled_fwd_share_pct"], all_s["pooled_fwd_to_rev_ratio"]],
            "all_strict_oneway_pct": all_s["strict_oneway_n_and_pct"][1],
            "currierA_vs_B_fwd_share_pct": [a_s["pooled_fwd_share_pct"], b_s["pooled_fwd_share_pct"]],
            "currierA_vs_B_oneway_pct_and_p": [
                a_s["strict_oneway_n_and_pct"][1],
                b_s["strict_oneway_n_and_pct"][1],
                float(f"{p_oneway:.3e}"),
            ],
            "all_within_para_repeat_obs_null_z": [
                all_s["within_para_repeat_obs_pct"],
                all_s["within_para_repeat_null_pct"],
                all_s["within_para_repeat_z"],
            ],
            "currierA_vs_B_within_para_repeat_pct": [
                a_s["within_para_repeat_obs_pct"],
                b_s["within_para_repeat_obs_pct"],
            ],
            "verdict": verdict,
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Exp1188 complete -> {OUT_JSON.name}")
    print("  Summary:", json.dumps(out["summary"], ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp1188()
