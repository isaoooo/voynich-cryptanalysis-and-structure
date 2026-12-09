#!/usr/bin/env python3
"""Exp1157 (v15.252.0): Anatomy of the 31 Strict Clean Consensus Prose-Independent
@L Survivors (Exp1154) — 3-Part Prose Decomposition, K*=108 3-Ring Volvelle &
DFA-104 Reachability, Locus/Section/Scribe Distribution & Cross-Folio Reuse.

Exp1154 narrowed the 82 deep-irreducible @L-exclusive stems (Exp1151) down to
31 strict clean consensus survivors (37.80% of 82; 6.80% of 456 @L-exclusive
types; incl. 4/11 Pharma @Lc: koeeorain, ofyskydal, opaloiiry, porshols) that
have ZL==IT exact same-folio agreement, zero ZL [a:b]/* uncertainty, and zero
rare/alien glyph recovery.

This experiment tests whether those 31 clean survivors form a separate cohesive
naming layer or are simply long peripheral extensions of the prose grammar:
  1. K*=108 3-ring volvelle (18 R1 Pre x 72 R2 Stem x 18 R3 Suf) reachability
     and slot-by-slot hit rates (R1, R2, R3, R2 Lev<=1, 2-part volvelle) vs
     Decomp-155 @L controls, ProseShared @L controls, and length-matched @P
     prose types (len >= 5).
  2. Q20 DFA-104 (Exp1129) reachability, longest accepted prefix coverage, and
     Paleo 1-glyph bigram legality (vs DFA-104 102/484 allowed bigrams and full
     @P prose Paleo bigrams).
  3. Locus subtype (@Lf/@Lc/@Lz/@Ls/@Lt/@Lx), section, Currier A/B, Davis 5
     scribe (H1-H5) distribution, cross-folio reuse, and internal pairwise
     EVA/Paleo Levenshtein density.

Zero historical plaintext words are claimed.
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

from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp1129_euro_syllable_split_and_dfa104_decompiled_blueprint import (
    build_minimal_dfa,
    load_section_paleo_core,
)
from exp1145_irreducible_stem_catalog_and_folio_specificity import to_paleo_1glyph
from exp1149_diagram_label_reuse_network_and_prose_transfer import parse_all_loci
from exp1154_deep_irreducible_82_transcriber_glyph_and_ink_audit import norm_lev, parse_ivtff_l_lines
from ivtff_parser import parse_ivtff

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
EXP1151_JSON = ROOT / "results" / "exp1151_label_exclusive_compound_decomposition_audit.json"
EXP1154_JSON = ROOT / "results" / "exp1154_deep_irreducible_82_transcriber_glyph_and_ink_audit.json"
OUT_JSON = ROOT / "results" / "exp1157_clean31_prose_independent_labels_volvelle_dfa_and_reuse_audit.json"


def full_lev(a: str, b: str) -> int:
    la, lb = len(a), len(b)
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * lb
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[lb]


def strip_with_rings(w: str, r1_s: list[str], r3_s: list[str]) -> tuple[str, str, str]:
    pre, rem, suf = "", w, ""
    for p in r1_s:
        if rem.startswith(p) and len(rem) > len(p):
            pre = p
            rem = rem[len(p):]
            break
    for s in r3_s:
        if rem.endswith(s) and len(rem) > len(s):
            suf = s
            rem = rem[:-len(s)]
            break
    return pre, rem, suf


def dfa_trace(word_paleo: str, start_state: int, trans: dict[int, tuple[bool, dict[str, int]]]) -> tuple[bool, int]:
    st = start_state
    matched = 0
    for ch in word_paleo:
        _, edges = trans[st]
        if ch in edges:
            st = edges[ch]
            matched += 1
        else:
            return False, matched
    is_acc, _ = trans[st]
    return is_acc, matched


def paleo_bigram_legality(word_paleo: str, allowed_bg: set[tuple[str, str]]) -> float:
    if len(word_paleo) < 2:
        return 1.0
    bgs = [(word_paleo[i], word_paleo[i + 1]) for i in range(len(word_paleo) - 1)]
    return sum(1 for bg in bgs if bg in allowed_bg) / len(bgs)


def run_exp1157() -> dict:
    print("=== Exp1157 (v15.252.0): Anatomy of the 31 Clean Consensus Prose-Independent @L Survivors ===")

    # 1. Load Exp1154 clean 31 survivors & Exp1151 cohorts
    d1154 = json.loads(EXP1154_JSON.read_text(encoding="utf-8"))

    clean31_words = sorted(
        r["word"] for r in d1154["detailed_82_audit"] if r.get("is_strict_clean_survivor")
    )
    deep82_words = sorted(r["word"] for r in d1154["detailed_82_audit"])
    assert len(clean31_words) == 31, f"Expected 31 clean survivors, got {len(clean31_words)}"

    # Parse ZL3b-n.txt for all @P prose and all @L loci + folio metadata
    loci_records = parse_all_loci()
    zl_l_lines = parse_ivtff_l_lines(ZL_PATH)
    _, _, fmeta = parse_ivtff(str(ZL_PATH))

    prose_tokens: list[str] = []
    prose_types: set[str] = set()
    for rec in loci_records:
        if rec["locus_type"] == "P":
            w = rec["word"]
            prose_tokens.append(w)
            prose_types.add(w)

    label_occurrences: dict[str, list[dict]] = defaultdict(list)
    all_label_types: set[str] = set()
    all_label_loci_counts = Counter()
    all_label_sec_counts = Counter()

    for (fol, num), info in zl_l_lines.items():
        meta_f = fmeta.get(fol, {})
        sec = meta_f.get("I", "?")
        lang = meta_f.get("L", "?")
        hand = f"H{meta_f.get('H', '?')}" if meta_f.get("H") else "?"
        ltype = info["tag"]
        for w in info["tokens"]:
            all_label_types.add(w)
            all_label_loci_counts[ltype] += 1
            all_label_sec_counts[sec] += 1
            label_occurrences[w].append(
                {
                    "folio": fol,
                    "locus_id": num,
                    "ltype": ltype,
                    "section": sec,
                    "currier": lang,
                    "scribe": hand,
                }
            )

    prose_shared_labels = sorted(w for w in all_label_types if w in prose_types)
    # Decomp-155 controls: @L-exclusive words not in deep82 (specifically exact 2-word decomposable from Exp1151)
    decomp_words = sorted(
        w
        for w in all_label_types
        if w not in prose_types and w not in set(deep82_words)
    )
    # Length-matched @P prose types (len >= 5, matching clean31 min length)
    min_len_31 = min(len(w) for w in clean31_words)
    prose_len_matched = sorted(w for w in prose_types if len(w) >= min_len_31)

    # 2. Extract K*=108 3-ring volvelle from @P prose
    r1_set, r2_set, r3_set, _ = extract_volvelle_108(prose_tokens, 18, 72, 18)
    r1_list = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_list = sorted([s for s in r3_set if s], key=len, reverse=True)
    r2_list = sorted(r2_set)

    # Build generated K*=108 word set (18*72*18 <= 23,328 combinations)
    volvelle_words: set[str] = set()
    for p in r1_set:
        for st in r2_set:
            for s in r3_set:
                volvelle_words.add(p + st + s)

    def has_2part_volvelle(w: str) -> bool:
        for i in range(2, len(w) - 1):
            if w[:i] in volvelle_words and w[i:] in volvelle_words:
                return True
        return False

    def min_lev_to_set(s: str, target_list: list[str]) -> int:
        if s in target_list:
            return 0
        best = 99
        ls = len(s)
        for t in target_list:
            if abs(len(t) - ls) >= best:
                continue
            d = full_lev(s, t)
            if d < best:
                best = d
                if best == 1:
                    return 1
        return best

    # 3. Build Q20 DFA-104 & Paleo bigram legality tables
    q20_core = load_section_paleo_core("Q20")
    dfa_start, dfa_trans = build_minimal_dfa(q20_core)

    dfa_allowed_bg: set[tuple[str, str]] = set()
    for w_p in q20_core:
        for i in range(len(w_p) - 1):
            dfa_allowed_bg.add((w_p[i], w_p[i + 1]))

    prose_paleo_bg: set[tuple[str, str]] = set()
    for w in prose_types:
        wp = to_paleo_1glyph(w)
        for i in range(len(wp) - 1):
            prose_paleo_bg.add((wp[i], wp[i + 1]))

    def audit_cohort(words: list[str], sample_cap: int | None = None) -> dict:
        ws = words
        if sample_cap is not None and len(ws) > sample_cap:
            rng = np.random.default_rng(1157)
            idx = sorted(rng.choice(len(ws), size=sample_cap, replace=False))
            ws = [ws[i] for i in idx]

        n = len(ws)
        r1_hits = 0
        r3_hits = 0
        r2_exact = 0
        r2_lev1 = 0
        v108_exact = 0
        v108_2part = 0
        dfa_exact = 0
        dfa_pref_covs = []
        dfa_bg_rates = []
        prose_bg_rates = []
        eva_lens = []
        paleo_lens = []
        stem_lens = []
        per_word = []

        for w in ws:
            pre, stem, suf = strip_with_rings(w, r1_list, r3_list)
            h_r1 = pre != ""
            h_r3 = suf != ""
            h_r2_ex = stem in r2_set
            d_r2 = 0 if h_r2_ex else min_lev_to_set(stem, r2_list)
            h_r2_l1 = d_r2 <= 1
            h_v_ex = w in volvelle_words
            h_v_2p = has_2part_volvelle(w)

            wp = to_paleo_1glyph(w)
            acc, m_len = dfa_trace(wp, dfa_start, dfa_trans)
            p_cov = m_len / max(len(wp), 1)
            bg_dfa = paleo_bigram_legality(wp, dfa_allowed_bg)
            bg_pr = paleo_bigram_legality(wp, prose_paleo_bg)

            r1_hits += int(h_r1)
            r3_hits += int(h_r3)
            r2_exact += int(h_r2_ex)
            r2_lev1 += int(h_r2_l1)
            v108_exact += int(h_v_ex)
            v108_2part += int(h_v_2p)
            dfa_exact += int(acc)
            dfa_pref_covs.append(p_cov)
            dfa_bg_rates.append(bg_dfa)
            prose_bg_rates.append(bg_pr)
            eva_lens.append(len(w))
            paleo_lens.append(len(wp))
            stem_lens.append(len(stem))

            if len(ws) <= 40:
                per_word.append(
                    {
                        "word": w,
                        "eva_len": len(w),
                        "paleo": wp,
                        "paleo_len": len(wp),
                        "r1_pre": pre,
                        "r2_stem": stem,
                        "r3_suf": suf,
                        "r2_min_lev": d_r2,
                        "volvelle108_exact": h_v_ex,
                        "volvelle108_2part": h_v_2p,
                        "dfa104_exact": acc,
                        "dfa104_prefix_cov": round(p_cov, 4),
                        "dfa104_bigram_legality": round(bg_dfa, 4),
                        "prose_paleo_bigram_legality": round(bg_pr, 4),
                    }
                )

        return {
            "n_types": n,
            "mean_eva_len": round(float(np.mean(eva_lens)), 3),
            "mean_paleo_len": round(float(np.mean(paleo_lens)), 3),
            "mean_r2_stem_len": round(float(np.mean(stem_lens)), 3),
            "r1_prefix_hit_pct": round(100.0 * r1_hits / n, 2),
            "r3_suffix_hit_pct": round(100.0 * r3_hits / n, 2),
            "r1_and_r3_frame_hit_pct": round(
                100.0
                * sum(
                    1
                    for w in ws
                    if strip_with_rings(w, r1_list, r3_list)[0] != ""
                    and strip_with_rings(w, r1_list, r3_list)[2] != ""
                )
                / n,
                2,
            ),
            "r2_stem_exact_pct": round(100.0 * r2_exact / n, 2),
            "r2_stem_lev_le1_pct": round(100.0 * r2_lev1 / n, 2),
            "volvelle108_exact_pct": round(100.0 * v108_exact / n, 2),
            "volvelle108_2part_pct": round(100.0 * v108_2part / n, 2),
            "dfa104_exact_pct": round(100.0 * dfa_exact / n, 2),
            "dfa104_mean_prefix_cov": round(float(np.mean(dfa_pref_covs)), 4),
            "dfa104_mean_bigram_legality": round(float(np.mean(dfa_bg_rates)), 4),
            "prose_paleo_mean_bigram_legality": round(float(np.mean(prose_bg_rates)), 4),
            "_raw_dfa_pref": dfa_pref_covs,
            "_raw_dfa_bg": dfa_bg_rates,
            "_raw_prose_bg": prose_bg_rates,
            "_counts": {
                "r1": r1_hits,
                "r3": r3_hits,
                "r2_ex": r2_exact,
                "r2_l1": r2_lev1,
                "v108_ex": v108_exact,
                "v108_2p": v108_2part,
                "dfa_ex": dfa_exact,
            },
            "per_word": per_word,
        }

    c_clean31 = audit_cohort(clean31_words)
    c_decomp = audit_cohort(decomp_words)
    c_shared = audit_cohort(prose_shared_labels)
    c_prose = audit_cohort(prose_len_matched, sample_cap=500)

    # Statistical comparisons: Clean-31 vs Decomp-Excl and Clean-31 vs Prose (len>=5)
    mw_dfa_bg_vs_decomp = mannwhitneyu(
        c_clean31["_raw_dfa_bg"], c_decomp["_raw_dfa_bg"], alternative="two-sided"
    )
    mw_prose_bg_vs_prose = mannwhitneyu(
        c_clean31["_raw_prose_bg"], c_prose["_raw_prose_bg"], alternative="two-sided"
    )
    mw_dfa_pref_vs_decomp = mannwhitneyu(
        c_clean31["_raw_dfa_pref"], c_decomp["_raw_dfa_pref"], alternative="two-sided"
    )
    _, p_r1_vs_prose = fisher_exact(
        [
            [c_clean31["_counts"]["r1"], c_clean31["n_types"] - c_clean31["_counts"]["r1"]],
            [c_prose["_counts"]["r1"], c_prose["n_types"] - c_prose["_counts"]["r1"]],
        ]
    )
    _, p_r3_vs_prose = fisher_exact(
        [
            [c_clean31["_counts"]["r3"], c_clean31["n_types"] - c_clean31["_counts"]["r3"]],
            [c_prose["_counts"]["r3"], c_prose["n_types"] - c_prose["_counts"]["r3"]],
        ]
    )

    # 4. Part 3: Locus, Section, Currier, Scribe Distribution & Cross-Folio Reuse of Clean-31
    c31_ltype_counts = Counter()
    c31_sec_counts = Counter()
    c31_currier_counts = Counter()
    c31_scribe_counts = Counter()
    c31_folio_counts = Counter()
    total_occ = 0
    reused_words = []
    per_word_occ = {}

    for w in clean31_words:
        occs = label_occurrences.get(w, [])
        total_occ += len(occs)
        fols = sorted({o["folio"] for o in occs})
        ltypes = sorted({o["ltype"] for o in occs})
        secs = sorted({o["section"] for o in occs})
        scribes = sorted({o["scribe"] for o in occs})
        for o in occs:
            c31_ltype_counts[o["ltype"]] += 1
            c31_sec_counts[o["section"]] += 1
            c31_currier_counts[o["currier"]] += 1
            c31_scribe_counts[o["scribe"]] += 1
            c31_folio_counts[o["folio"]] += 1
        if len(fols) >= 2:
            reused_words.append({"word": w, "folios": fols, "n_occ": len(occs), "ltypes": ltypes})
        per_word_occ[w] = {
            "n_occ": len(occs),
            "n_folios": len(fols),
            "folios": fols,
            "ltypes": ltypes,
            "sections": secs,
            "scribes": scribes,
        }

    # Attach occurrence metadata to clean31 per_word rows
    for row in c_clean31["per_word"]:
        row.update(per_word_occ[row["word"]])

    # Locus-type enrichment of Clean-31 vs all @L occurrences
    total_all_l = sum(all_label_loci_counts.values())
    ltype_enrichment = {}
    for lt, cnt in c31_ltype_counts.most_common():
        bg_cnt = all_label_loci_counts[lt]
        _, p_lt = fisher_exact(
            [[cnt, total_occ - cnt], [bg_cnt - cnt, (total_all_l - total_occ) - (bg_cnt - cnt)]]
        )
        ltype_enrichment[lt] = {
            "clean31_n": cnt,
            "clean31_pct": round(100.0 * cnt / max(total_occ, 1), 2),
            "all_label_pct": round(100.0 * bg_cnt / max(total_all_l, 1), 2),
            "ratio": round((cnt / max(total_occ, 1)) / max(bg_cnt / max(total_all_l, 1), 1e-9), 2),
            "fisher_p": round(float(p_lt), 6),
        }

    # Internal pairwise cohesion among Clean-31 (EVA & Paleo min Levenshtein to nearest other Clean-31)
    eva_min_dists = []
    paleo_min_dists = []
    paleo_31 = [to_paleo_1glyph(w) for w in clean31_words]
    for i, w in enumerate(clean31_words):
        d_eva = min(full_lev(w, clean31_words[j]) for j in range(len(clean31_words)) if j != i)
        d_pal = min(full_lev(paleo_31[i], paleo_31[j]) for j in range(len(clean31_words)) if j != i)
        eva_min_dists.append(d_eva)
        paleo_min_dists.append(d_pal)

    internal_cohesion = {
        "mean_min_eva_lev": round(float(np.mean(eva_min_dists)), 3),
        "eva_lev_le1_pct": round(100.0 * sum(1 for d in eva_min_dists if d <= 1) / len(clean31_words), 2),
        "eva_lev_le2_pct": round(100.0 * sum(1 for d in eva_min_dists if d <= 2) / len(clean31_words), 2),
        "mean_min_paleo_lev": round(float(np.mean(paleo_min_dists)), 3),
        "paleo_lev_le1_pct": round(100.0 * sum(1 for d in paleo_min_dists if d <= 1) / len(clean31_words), 2),
        "paleo_lev_le2_pct": round(100.0 * sum(1 for d in paleo_min_dists if d <= 2) / len(clean31_words), 2),
    }

    # Strip private arrays before JSON dump
    for c in (c_clean31, c_decomp, c_shared, c_prose):
        for k in ("_raw_dfa_pref", "_raw_dfa_bg", "_raw_prose_bg", "_counts"):
            c.pop(k, None)

    # Determine verdict
    high_frame = c_clean31["r1_prefix_hit_pct"] >= 65.0 and c_clean31["r3_suffix_hit_pct"] >= 55.0
    high_prose_bg = c_clean31["prose_paleo_mean_bigram_legality"] >= 0.85
    if high_frame and high_prose_bg and internal_cohesion["paleo_lev_le1_pct"] < 15.0:
        verdict = "PERIPHERAL_LONG_PROSE_GRAMMAR_EXTENSIONS_NOT_SEPARATE_SYSTEM"
    elif internal_cohesion["paleo_lev_le1_pct"] >= 30.0 and not high_prose_bg:
        verdict = "SEPARATE_COHESIVE_NAMING_LAYER"
    else:
        verdict = "MIXED_PROSE_FRAME_WITH_EXTENDED_NON_VOLVELLE_STEMS"

    result = {
        "experiment": "Exp1157",
        "title": "Anatomy of the 31 Strict Clean Consensus Prose-Independent @L Survivors: K*=108 Volvelle, DFA-104 Reachability & Reuse Audit",
        "data_provenance": {
            "source_files": [
                "[REPO-LOCAL] data/ZL3b-n.txt",
                "[REPO-LOCAL] results/exp1154_deep_irreducible_82_transcriber_glyph_and_ink_audit.json",
                "[REPO-LOCAL] results/exp1151_label_exclusive_compound_decomposition_audit.json",
            ],
            "volvelle_spec": "K*=108 (18 R1 x 72 R2 x 18 R3) trained on @P prose tokens",
            "dfa_spec": "Q20 Paleo 1-Glyph Minimal DFA-104 (Exp1129)",
        },
        "cohorts": {
            "clean_31_survivors": c_clean31,
            "decomp_label_excl_ctrl": c_decomp,
            "prose_shared_label_ctrl": c_shared,
            "prose_len_matched_ctrl_n500": c_prose,
        },
        "statistical_comparisons": {
            "dfa104_bigram_clean31_vs_decomp_mw_p": round(float(mw_dfa_bg_vs_decomp.pvalue), 6),
            "prose_paleo_bigram_clean31_vs_prose_mw_p": round(float(mw_prose_bg_vs_prose.pvalue), 6),
            "dfa104_prefix_cov_clean31_vs_decomp_mw_p": round(float(mw_dfa_pref_vs_decomp.pvalue), 6),
            "r1_prefix_hit_clean31_vs_prose_fisher_p": round(float(p_r1_vs_prose), 6),
            "r3_suffix_hit_clean31_vs_prose_fisher_p": round(float(p_r3_vs_prose), 6),
        },
        "distribution_and_reuse": {
            "total_occurrences": total_occ,
            "unique_folios": len(c31_folio_counts),
            "cross_folio_reused_n": len(reused_words),
            "cross_folio_reused_words": reused_words,
            "by_ltype": dict(c31_ltype_counts.most_common()),
            "ltype_enrichment": ltype_enrichment,
            "by_section": dict(c31_sec_counts.most_common()),
            "by_currier": dict(c31_currier_counts.most_common()),
            "by_scribe": dict(c31_scribe_counts.most_common()),
            "top_folios": c31_folio_counts.most_common(10),
        },
        "internal_cohesion": internal_cohesion,
        "summary": {
            "n_clean31": len(clean31_words),
            "mean_eva_len_clean31_vs_prose": [c_clean31["mean_eva_len"], c_prose["mean_eva_len"]],
            "r1_r3_frame_hit_pct_clean31": [
                c_clean31["r1_prefix_hit_pct"],
                c_clean31["r3_suffix_hit_pct"],
                c_clean31["r1_and_r3_frame_hit_pct"],
            ],
            "volvelle108_exact_and_2part_pct": [
                c_clean31["volvelle108_exact_pct"],
                c_clean31["volvelle108_2part_pct"],
            ],
            "dfa104_exact_and_bigram_legality": [
                c_clean31["dfa104_exact_pct"],
                c_clean31["dfa104_mean_bigram_legality"],
            ],
            "prose_paleo_bigram_legality_clean31_vs_prose": [
                c_clean31["prose_paleo_mean_bigram_legality"],
                c_prose["prose_paleo_mean_bigram_legality"],
            ],
            "cross_folio_reused_n": len(reused_words),
            "internal_paleo_lev1_pct": internal_cohesion["paleo_lev_le1_pct"],
            "verdict": verdict,
        },
        "historical_plaintext_words_claimed": 0,
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2, ensure_ascii=False))
    print(f"Saved -> {OUT_JSON}")
    return result


if __name__ == "__main__":
    run_exp1157()
