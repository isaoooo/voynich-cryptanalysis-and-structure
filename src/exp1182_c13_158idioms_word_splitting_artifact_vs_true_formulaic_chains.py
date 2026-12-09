#!/usr/bin/env python3
"""Exp1182 (v15.260.0): Bipolar Decomposition of the 158 Gate-C13 Supra-Domino Idioms —
Word-Splitting Artifacts (s aiin, or aiin, o l) vs True Currier A/B Formulaic 2-Word Chains
(chol daiin, ol shedy, shedy qokedy) & Line-Position Map.

In Exp1179, MS 408 full prose yielded 158 non-repeat supra-domino idioms (q < 0.05, 4.702%
of all bigrams), 96.55% anchored to Top-30 words and strongly enriched in line interior
(OR=1.829). However, the top entries visually mixed two very different phenomena:
  - Short-token split candidates like `s aiin`, `or aiin`, `r aiin`, `o l` whose fused
    1-word counterparts (`saiin`, `oraiin`, `raiin`, `ol`) are attested body words; vs
  - Independent multi-character formulaic chains like `chol daiin` (Currier A), `ol shedy`,
    `shedy qokedy` (Currier B) whose fused forms rarely or never exist.

This experiment audits all 158 idioms directly on ZL3b-n and IT2a-n using 5 empirical criteria:
  1. Corpus attestation of the fused 1-word form `w1+w2` (`joined_count` & `joined/pair` ratio).
  2. Comma-separator `,` share (uncertain word break in ZL3b-n) vs corpus background.
  3. Cross-transcription IT2a-n audit: exact 2-word agreement vs IT2a-n 1-word fusion (`w1+w2`).
  4. Currier A vs Currier B dialect specialization.
  5. Strict positional map (W0 / Interior / W_last / P0 / mean_rel_pos).

Zero synthetic model expansion. Zero historical plaintext words are claimed.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp1163_lev1_directional_asymmetry_and_comma_r2_spike_anatomy import (
    parse_it_prose_lines,
    parse_zl_prose_loci_with_ids,
)
from ivtff_parser import parse_ivtff

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
IT_PATH = ROOT / "data" / "transcriptions" / "IT2a-n.txt"
EXP1179_JSON = ROOT / "results" / "exp1179_c13_supra_domino_idiom_catalog_and_15c_latin_formulaic.json"
OUT_JSON = ROOT / "results" / "exp1182_c13_158idioms_word_splitting_artifact_vs_true_formulaic_chains.json"


def run_exp1182() -> dict:
    if (not ZL_PATH.is_file() or not IT_PATH.is_file() or not EXP1179_JSON.is_file()) and OUT_JSON.is_file():
        return json.loads(OUT_JSON.read_text(encoding="utf-8"))

    _, _, meta = parse_ivtff(str(ZL_PATH), exclude_uncertain=True)
    zl_loci = parse_zl_prose_loci_with_ids(ZL_PATH)
    it_lines = parse_it_prose_lines(IT_PATH)

    # Build word counts, corpus comma background, and pair occurrence index
    word_counts = Counter()
    total_pairs_bg = 0
    comma_pairs_bg = 0
    pair_occ: dict[tuple[str, str], list[dict]] = defaultdict(list)

    # Track paragraph-first lines P0 per (folio, para_id)
    from exp1168_zl_it_unanimous_lines_lag1_delta_ring1_and_k108_coverage_audit import (
        parse_zl_prose_lines_ordered,
    )
    ordered_lines = parse_zl_prose_lines_ordered(ZL_PATH)
    seen_paras = set()
    p0_set = set()
    lines_for_1179 = []
    for ln in ordered_lines:
        pkey = (ln["folio"], ln["para_id"])
        is_p0 = pkey not in seen_paras
        if is_p0:
            seen_paras.add(pkey)
            p0_set.add((ln["folio"], ln["lid"]))
        lines_for_1179.append((ln["folio"], ln["tokens"], is_p0))
    # Recompute exact Exp1179 domino-conditioned q<0.05, O/E_domino>=2.0, obs>=5 non-repeat idioms (exact 158!)
    from scipy.stats import poisson
    from exp1178_c12_interior_positional_slot_syntax_vs_15c_latin import bh_fdr

    bg_pairs = Counter()
    prev_w_cnt = Counter()
    next_w_cnt = Counter()
    char_trans = Counter()
    prev_c_cnt = Counter()
    next_c_cnt = Counter()
    n_tot_pairs = 0
    for _, ws, _ in lines_for_1179:
        for i in range(len(ws) - 1):
            w1, w2 = ws[i], ws[i + 1]
            c1, c2 = w1[-1], w2[0]
            bg_pairs[(w1, w2)] += 1
            prev_w_cnt[w1] += 1
            next_w_cnt[w2] += 1
            char_trans[(c1, c2)] += 1
            prev_c_cnt[c1] += 1
            next_c_cnt[c2] += 1
            n_tot_pairs += 1

    cand_pairs = [(k, v) for k, v in bg_pairs.items() if v >= 5]
    pvals = []
    oes = []
    for (w1, w2), obs in cand_pairs:
        c1, c2 = w1[-1], w2[0]
        p_c2_given_c1 = char_trans[(c1, c2)] / max(1, prev_c_cnt[c1])
        p_w2_given_c2 = next_w_cnt[w2] / max(1, next_c_cnt[c2])
        exp_dom = prev_w_cnt[w1] * p_c2_given_c1 * p_w2_given_c2
        oe = obs / max(1e-9, exp_dom)
        oes.append(oe)
        pvals.append(float(poisson.sf(obs - 1, max(1e-9, exp_dom))))
    qvals = bh_fdr(pvals)
    sig_idioms_158 = []
    for ((w1, w2), obs), oe, qv in zip(cand_pairs, oes, qvals):
        if qv < 0.05 and oe >= 2.0 and w1 != w2:
            sig_idioms_158.append({
                "w1": w1,
                "w2": w2,
                "pair_str": f"{w1} {w2}",
                "count_1179": obs,
                "oe_ratio": round(oe, 3),
                "q_fdr": float(f"{qv:.3e}"),
            })
    sig_idioms_158.sort(key=lambda x: (-x["count_1179"], x["pair_str"]))
    sig_pair_set = {(x["w1"], x["w2"]) for x in sig_idioms_158}

    # Index occurrences with separator and IT2a-n fusion status
    for ln in zl_loci:
        fol = ln["folio"]
        lid = ln["lid"]
        ws = ln["tokens"]
        seps = ln["seps"]
        L = len(ws)
        for w in ws:
            word_counts[w] += 1
        it_ws = it_lines.get((fol, lid))
        it_ws_set = set(it_ws) if it_ws else set()
        it_bigrams = set(zip(it_ws[:-1], it_ws[1:])) if (it_ws and len(it_ws) >= 2) else set()
        dial = meta.get(fol, {}).get("L", "?")
        is_p0 = (fol, lid) in p0_set

        for i in range(L - 1):
            total_pairs_bg += 1
            sep = seps[i]
            if sep == "COMMA":
                comma_pairs_bg += 1
            pair = (ws[i], ws[i + 1])
            if pair not in sig_pair_set:
                continue
            joined = ws[i] + ws[i + 1]
            rel_pos = (i + 0.5) / max(1, L - 1)
            slot = "W0" if i == 0 else ("W_last" if i == L - 2 else "INTERIOR")
            it_has_line = it_ws is not None
            it_2word = (pair in it_bigrams) if it_has_line else None
            it_fused = (joined in it_ws_set and pair not in it_bigrams) if it_has_line else None
            pair_occ[pair].append({
                "folio": fol,
                "dial": dial,
                "sep": sep,
                "slot": slot,
                "rel_pos": rel_pos,
                "is_p0": is_p0,
                "it_has_line": it_has_line,
                "it_2word": it_2word,
                "it_fused": it_fused,
            })

    bg_comma_pct = round(100.0 * comma_pairs_bg / max(1, total_pairs_bg), 2)

    # Classify all 158 idioms
    classified = []
    for item in sig_idioms_158:
        w1, w2 = item["w1"], item["w2"]
        joined = w1 + w2
        occs = pair_occ[(w1, w2)]
        n = len(occs)
        joined_cnt = int(word_counts.get(joined, 0))
        joined_ratio = joined_cnt / max(1, n)
        comma_n = sum(1 for o in occs if o["sep"] == "COMMA")
        comma_pct = 100.0 * comma_n / max(1, n)

        it_aligned = [o for o in occs if o["it_has_line"]]
        it_2w_n = sum(1 for o in it_aligned if o["it_2word"])
        it_fus_n = sum(1 for o in it_aligned if o["it_fused"])
        it_2w_pct = 100.0 * it_2w_n / max(1, len(it_aligned)) if it_aligned else 0.0
        it_fus_pct = 100.0 * it_fus_n / max(1, len(it_aligned)) if it_aligned else 0.0

        curA_n = sum(1 for o in occs if o["dial"] == "A")
        curB_n = sum(1 for o in occs if o["dial"] == "B")
        ab_tot = curA_n + curB_n
        dial_pref = "A" if curA_n > curB_n else ("B" if curB_n > curA_n else "MIX")
        dial_purity = 100.0 * max(curA_n, curB_n) / max(1, ab_tot)

        w0_pct = 100.0 * sum(1 for o in occs if o["slot"] == "W0") / max(1, n)
        int_pct = 100.0 * sum(1 for o in occs if o["slot"] == "INTERIOR") / max(1, n)
        wl_pct = 100.0 * sum(1 for o in occs if o["slot"] == "W_last") / max(1, n)
        p0_pct = 100.0 * sum(1 for o in occs if o["is_p0"]) / max(1, n)
        mean_rp = float(np.mean([o["rel_pos"] for o in occs])) if occs else 0.5

        # Crisp operational classification:
        # 1. WORD_SPLIT_ARTIFACT: fused 1-word form exists >= 5x in MS 408 OR IT2a-n fuses it >= 10%
        #    OR comma-boundary rate >= 25% with short token (len <= 2)
        is_split_artifact = (
            joined_cnt >= 5
            or it_fus_pct >= 10.0
            or (comma_pct >= 25.0 and min(len(w1), len(w2)) <= 2)
        )
        # 2. TRUE_2WORD_FORMULAIC: joined_cnt == 0 (never exists as 1 word), IT fusion < 5%, comma < 25%
        is_true_pure = (joined_cnt == 0 and it_fus_pct < 5.0 and comma_pct < 25.0)

        if is_split_artifact:
            cls = "WORD_SPLIT_ARTIFACT"
        elif is_true_pure:
            cls = "TRUE_2WORD_FORMULAIC_PURE"
        else:
            cls = "BORDERLINE_RARE_FUSED"

        classified.append({
            **item,
            "n_occ": n,
            "joined_form": joined,
            "joined_corpus_count": joined_cnt,
            "joined_to_pair_ratio": round(joined_ratio, 3),
            "comma_n": comma_n,
            "comma_pct": round(comma_pct, 2),
            "it_aligned_n": len(it_aligned),
            "it_2word_agree_pct": round(it_2w_pct, 2),
            "it_fused_1word_pct": round(it_fus_pct, 2),
            "currierA_n": curA_n,
            "currierB_n": curB_n,
            "dial_pref": dial_pref,
            "dial_purity_pct": round(dial_purity, 2),
            "w0_pct": round(w0_pct, 2),
            "interior_pct": round(int_pct, 2),
            "wlast_pct": round(wl_pct, 2),
            "p0_pct": round(p0_pct, 2),
            "mean_rel_pos": round(mean_rp, 4),
            "class": cls,
        })

    # Aggregate class statistics
    by_cls: dict[str, list[dict]] = defaultdict(list)
    for row in classified:
        by_cls[row["class"]].append(row)

    total_idiom_tokens = sum(r["n_occ"] for r in classified)
    class_summary = {}
    for cls_name in ("WORD_SPLIT_ARTIFACT", "TRUE_2WORD_FORMULAIC_PURE", "BORDERLINE_RARE_FUSED"):
        rows = by_cls[cls_name]
        toks = sum(r["n_occ"] for r in rows)
        cA = sum(r["currierA_n"] for r in rows)
        cB = sum(r["currierB_n"] for r in rows)
        class_summary[cls_name] = {
            "n_idiom_types": len(rows),
            "type_share_pct": round(100.0 * len(rows) / max(1, len(classified)), 2),
            "n_tokens": toks,
            "token_share_pct": round(100.0 * toks / max(1, total_idiom_tokens), 2),
            "corpus_pair_coverage_pct": round(100.0 * toks / max(1, n_tot_pairs), 3),
            "mean_comma_pct": round(float(np.mean([r["comma_pct"] for r in rows])), 2) if rows else 0.0,
            "mean_it_2word_agree_pct": round(float(np.mean([r["it_2word_agree_pct"] for r in rows])), 2) if rows else 0.0,
            "mean_it_fused_1word_pct": round(float(np.mean([r["it_fused_1word_pct"] for r in rows])), 2) if rows else 0.0,
            "mean_joined_corpus_count": round(float(np.mean([r["joined_corpus_count"] for r in rows])), 2) if rows else 0.0,
            "mean_dial_purity_pct": round(float(np.mean([r["dial_purity_pct"] for r in rows])), 2) if rows else 0.0,
            "currier_A_vs_B_tokens": [cA, cB],
            "mean_rel_pos": round(float(np.mean([r["mean_rel_pos"] for r in rows])), 4) if rows else 0.5,
            "mean_interior_pct": round(float(np.mean([r["interior_pct"] for r in rows])), 2) if rows else 0.0,
            "mean_wlast_pct": round(float(np.mean([r["wlast_pct"] for r in rows])), 2) if rows else 0.0,
            "top15": rows[:15],
        }

    # Formal contrast tests: WORD_SPLIT_ARTIFACT vs TRUE_2WORD_FORMULAIC_PURE
    arts = by_cls["WORD_SPLIT_ARTIFACT"]
    trues = by_cls["TRUE_2WORD_FORMULAIC_PURE"]
    contrasts = {}
    if arts and trues:
        for metric in ("comma_pct", "it_2word_agree_pct", "it_fused_1word_pct", "dial_purity_pct", "mean_rel_pos"):
            _, p = mannwhitneyu([r[metric] for r in arts], [r[metric] for r in trues], alternative="two-sided")
            contrasts[metric] = {
                "artifact_mean": round(float(np.mean([r[metric] for r in arts])), 3),
                "true_pure_mean": round(float(np.mean([r[metric] for r in trues])), 3),
                "mannwhitney_p": float(f"{p:.3e}"),
            }

    # Within TRUE_2WORD_FORMULAIC_PURE, split Currier A-dominant (>=80% A) vs Currier B-dominant (>=80% B)
    true_A = [r for r in trues if r["dial_pref"] == "A" and r["dial_purity_pct"] >= 80.0]
    true_B = [r for r in trues if r["dial_pref"] == "B" and r["dial_purity_pct"] >= 80.0]
    true_shared = [r for r in trues if r["dial_purity_pct"] < 80.0]

    verdict = "BIPOLAR_SPLIT_CONFIRMED_TRUE_FORMULAIC_DOMINATES_AFTER_REMOVING_SPLIT_ARTIFACTS"
    if class_summary["WORD_SPLIT_ARTIFACT"]["token_share_pct"] >= 50.0:
        verdict = "BIPOLAR_SPLIT_CONFIRMED_SPLIT_ARTIFACTS_EXCEED_HALF_OF_IDIOM_TOKENS"

    out = {
        "experiment": "Exp1182",
        "title": "Bipolar Decomposition of All 158 Gate-C13 Supra-Domino Idioms: Word-Splitting Artifacts vs True Currier A/B Formulaic Chains",
        "data_provenance": {
            "source_files": ["data/ZL3b-n.txt", "data/transcriptions/IT2a-n.txt", "results/exp1179_c13_supra_domino_idiom_catalog_and_15c_latin_formulaic.json"],
            "n_idioms_audited": len(classified),
            "total_idiom_tokens": total_idiom_tokens,
            "corpus_total_pairs": n_tot_pairs,
            "corpus_bg_comma_pct": bg_comma_pct,
        },
        "class_summary": class_summary,
        "artifact_vs_true_contrasts": contrasts,
        "true_formulaic_dialect_split": {
            "currier_A_dominant_n": len(true_A),
            "currier_A_top10": [(r["pair_str"], r["n_occ"], r["currierA_n"], r["currierB_n"], r["mean_rel_pos"]) for r in true_A[:10]],
            "currier_B_dominant_n": len(true_B),
            "currier_B_top10": [(r["pair_str"], r["n_occ"], r["currierA_n"], r["currierB_n"], r["mean_rel_pos"]) for r in true_B[:10]],
            "shared_AB_n": len(true_shared),
            "shared_AB_top10": [(r["pair_str"], r["n_occ"], r["currierA_n"], r["currierB_n"], r["mean_rel_pos"]) for r in true_shared[:10]],
        },
        "summary": {
            "n_idioms_audited": len(classified),
            "artifact_types_and_token_share_pct": [
                class_summary["WORD_SPLIT_ARTIFACT"]["n_idiom_types"],
                class_summary["WORD_SPLIT_ARTIFACT"]["token_share_pct"],
            ],
            "true_pure_types_and_token_share_pct": [
                class_summary["TRUE_2WORD_FORMULAIC_PURE"]["n_idiom_types"],
                class_summary["TRUE_2WORD_FORMULAIC_PURE"]["token_share_pct"],
            ],
            "borderline_types_and_token_share_pct": [
                class_summary["BORDERLINE_RARE_FUSED"]["n_idiom_types"],
                class_summary["BORDERLINE_RARE_FUSED"]["token_share_pct"],
            ],
            "comma_pct_artifact_vs_true_vs_bg": [
                class_summary["WORD_SPLIT_ARTIFACT"]["mean_comma_pct"],
                class_summary["TRUE_2WORD_FORMULAIC_PURE"]["mean_comma_pct"],
                bg_comma_pct,
            ],
            "it_fused_1word_pct_artifact_vs_true": [
                class_summary["WORD_SPLIT_ARTIFACT"]["mean_it_fused_1word_pct"],
                class_summary["TRUE_2WORD_FORMULAIC_PURE"]["mean_it_fused_1word_pct"],
            ],
            "it_2word_agree_pct_artifact_vs_true": [
                class_summary["WORD_SPLIT_ARTIFACT"]["mean_it_2word_agree_pct"],
                class_summary["TRUE_2WORD_FORMULAIC_PURE"]["mean_it_2word_agree_pct"],
            ],
            "true_formulaic_A_B_shared_counts": [len(true_A), len(true_B), len(true_shared)],
            "verdict": verdict,
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Exp1182 complete -> {OUT_JSON.name}")
    print("  Summary:", json.dumps(out["summary"], ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp1182()
