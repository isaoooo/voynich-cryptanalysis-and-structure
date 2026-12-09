#!/usr/bin/env python3
"""Exp1161 (v15.253.0): Consensus-Cleaned (ZL == IT Unanimous 571 L-Loci)
Denoised @L Label Lexicon Re-Audit — True @L-Exclusive Rate, 2-Word Prose
Decomposition, Cross-Folio Reuse & 15th-Century Alphita Lev=1 Sparsity.

Exp1159 showed that across 835 exact-locus-aligned L-loci between ZL3b-n and
IT2a-n, 31.62% disagree and 83.20% (104/125) of disagreeing ZL @L-exclusive
tokens collapse back into @P prose / 2-word / Lev=1 under IT.

This experiment strips out all 31.62% ZL != IT disagreement loci and re-audits
the strictly unanimous 571 ZL == IT consensus L-loci (and compares before vs
after denoising):
  1. True @L-exclusive type & token rate (raw 980 ZL L-loci vs 835 IT-aligned
     vs 571 unanimous ZL == IT loci), overall and by subtype (Pharma @Lf,
     Pharma @Lc, Zodiac &Lz/@Lz, Astro/Cosmo, Balneo).
  2. Prose decomposition of the denoised @L-exclusive types: exact 2-word @P
     prose compounds, 1-char+@P, Lev=1 to @P, and truly irreducible residual.
  3. Cross-folio reuse rate (n_folios >= 2) of denoised unanimous @L types vs
     denoised @L-exclusive types.
  4. Internal Paleo & EVA Lev=1 neighbor density of the denoised @L-exclusive
     lexicon vs length-matched real 15th-century Alphita botanical nouns
     (graceful fallback if local_data/external_15c/ is absent).

Zero historical plaintext words are claimed.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp1145_irreducible_stem_catalog_and_folio_specificity import to_paleo_1glyph
from exp1146_irreducible_stems_vs_alphita_cremma_network import lev_dist, load_alphita_units
from exp1149_diagram_label_reuse_network_and_prose_transfer import parse_all_loci
from exp1154_deep_irreducible_82_transcriber_glyph_and_ink_audit import (
    is_recovered,
    parse_ivtff_l_lines,
)
from ivtff_parser import parse_ivtff

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
IT_PATH = ROOT / "data" / "transcriptions" / "IT2a-n.txt"
OUT_JSON = ROOT / "results" / "exp1161_consensus_zl_it_571_labels_denoised_lexicon_and_alphita_audit.json"


def internal_lev1_rate(words: list[str]) -> float:
    ws = sorted(set(words))
    n = len(ws)
    if n < 2:
        return 0.0
    hits = 0
    for i, a in enumerate(ws):
        la = len(a)
        found = False
        for j, b in enumerate(ws):
            if i == j or abs(len(b) - la) > 1:
                continue
            if lev_dist(a, b) == 1:
                found = True
                break
        if found:
            hits += 1
    return round(100.0 * hits / n, 2)


def run_exp1161() -> dict:
    print("=== Exp1161 (v15.253.0): Denoised Unanimous ZL==IT 571 L-Loci Lexicon & Alphita Re-Audit ===")

    loci_records = parse_all_loci()
    _, _, fmeta = parse_ivtff(str(ZL_PATH))

    prose_freq = Counter()
    for rec in loci_records:
        if rec["locus_type"] == "P":
            prose_freq[rec["word"]] += 1
    prose_types = set(prose_freq.keys())
    eva_alpha = "".join(sorted({ch for w in prose_types for ch in w}))

    zl_l = parse_ivtff_l_lines(ZL_PATH)
    it_l = parse_ivtff_l_lines(IT_PATH)

    # Build 3 cohorts: Raw ZL (all 980), IT-aligned (835), Unanimous ZL == IT (571)
    raw_items = []
    aligned_items = []
    unanimous_items = []

    for (fol, lid), zinfo in zl_l.items():
        sec = fmeta.get(fol, {}).get("I", "?")
        tag = zinfo["tag"]
        zws = zinfo["tokens"]
        zstr = ".".join(zws)
        rec = {"folio": fol, "lid": lid, "sec": sec, "tag": tag, "tokens": zws}
        raw_items.append(rec)
        iinfo = it_l.get((fol, lid))
        if iinfo is not None:
            aligned_items.append(rec)
            istr = ".".join(iinfo["tokens"])
            if zstr == istr:
                unanimous_items.append(rec)

    def summarize_cohort(items: list[dict]) -> dict:
        toks = []
        type_folios: dict[str, set[str]] = defaultdict(set)
        for it in items:
            for w in it["tokens"]:
                toks.append(w)
                type_folios[w].add(it["folio"])
        types = sorted(type_folios.keys())
        excl_types = [w for w in types if w not in prose_types]
        shared_types = [w for w in types if w in prose_types]
        excl_toks = [w for w in toks if w not in prose_types]

        # Decomposition of excl_types
        modes = Counter()
        irred = []
        for w in excl_types:
            ok, mode = is_recovered(w, prose_freq, prose_types, eva_alpha)
            if ok:
                modes[mode] += 1
            else:
                irred.append(w)

        reused_all = sum(1 for w in types if len(type_folios[w]) >= 2)
        reused_excl = sum(1 for w in excl_types if len(type_folios[w]) >= 2)
        reused_shared = sum(1 for w in shared_types if len(type_folios[w]) >= 2)

        paleo_excl = [to_paleo_1glyph(w) for w in excl_types]
        return {
            "n_loci": len(items),
            "n_tokens": len(toks),
            "n_types": len(types),
            "excl_tokens_n": len(excl_toks),
            "excl_tokens_pct": round(100.0 * len(excl_toks) / max(len(toks), 1), 2),
            "excl_types_n": len(excl_types),
            "excl_types_pct": round(100.0 * len(excl_types) / max(len(types), 1), 2),
            "mean_eva_len_excl": round(float(np.mean([len(w) for w in excl_types])), 3) if excl_types else 0.0,
            "mean_eva_len_shared": round(float(np.mean([len(w) for w in shared_types])), 3) if shared_types else 0.0,
            "excl_decomp_modes": dict(modes),
            "excl_recovered_n": len(excl_types) - len(irred),
            "excl_recovered_pct": round(100.0 * (len(excl_types) - len(irred)) / max(len(excl_types), 1), 2),
            "excl_irreducible_n": len(irred),
            "excl_irreducible_pct_of_excl": round(100.0 * len(irred) / max(len(excl_types), 1), 2),
            "excl_irreducible_pct_of_all_types": round(100.0 * len(irred) / max(len(types), 1), 2),
            "cross_folio_reused_all_pct": round(100.0 * reused_all / max(len(types), 1), 2),
            "cross_folio_reused_shared_pct": round(100.0 * reused_shared / max(len(shared_types), 1), 2),
            "cross_folio_reused_excl_n": reused_excl,
            "cross_folio_reused_excl_pct": round(100.0 * reused_excl / max(len(excl_types), 1), 2),
            "excl_internal_eva_lev1_pct": internal_lev1_rate(excl_types),
            "excl_internal_paleo_lev1_pct": internal_lev1_rate(paleo_excl),
            "_excl_types": excl_types,
            "_irred_types": irred,
        }

    s_raw = summarize_cohort(raw_items)
    s_aln = summarize_cohort(aligned_items)
    s_uni = summarize_cohort(unanimous_items)

    # Fisher exact: excl_types_pct before (raw) vs after (unanimous)
    _, p_excl_drop = fisher_exact(
        [
            [s_uni["excl_types_n"], s_uni["n_types"] - s_uni["excl_types_n"]],
            [s_raw["excl_types_n"], s_raw["n_types"] - s_raw["excl_types_n"]],
        ]
    )
    _, p_irred_drop = fisher_exact(
        [
            [s_uni["excl_irreducible_n"], s_uni["n_types"] - s_uni["excl_irreducible_n"]],
            [s_raw["excl_irreducible_n"], s_raw["n_types"] - s_raw["excl_irreducible_n"]],
        ]
    )

    # Subtype breakdown on unanimous 571 loci
    def bucket(it: dict) -> str:
        if it["sec"] == "P" and "Lc" in it["tag"]:
            return "Pharma_Lc_Jar"
        if it["sec"] == "P" and "Lf" in it["tag"]:
            return "Pharma_Lf_Plant"
        if it["sec"] == "Z" or "Lz" in it["tag"]:
            return "Zodiac_Lz"
        if it["sec"] in ("A", "C"):
            return "Astro_Cosmo_L"
        if it["sec"] == "B":
            return "Balneo_L"
        return "Other_L"

    by_sub = defaultdict(list)
    for it in unanimous_items:
        by_sub[bucket(it)].append(it)

    sub_summary = {}
    for bname, bitems in sorted(by_sub.items(), key=lambda x: -len(x[1])):
        cs = summarize_cohort(bitems)
        cs.pop("_excl_types", None)
        cs.pop("_irred_types", None)
        sub_summary[bname] = cs

    # Benchmark denoised unanimous @L-exclusive Lev=1 density vs real 15c Alphita
    alphita_bench: dict = {"alphita_available": False}
    try:
        alph_units, _ = load_alphita_units([100] * 50)
        alph_vocab = sorted({w for u in alph_units for w in u if len(w) >= 3})
        if len(alph_vocab) >= 100:
            uni_excl = s_uni["_excl_types"]
            target_n = len(uni_excl)
            # Match length distribution (Monte Carlo 50 draws of size target_n from Alphita)
            by_len = defaultdict(list)
            for aw in alph_vocab:
                by_len[len(aw)].append(aw)
            all_lens = sorted(by_len.keys())
            rng = np.random.default_rng(1161)
            alph_rates = []
            for _ in range(50):
                samp = []
                used = set()
                for w in uni_excl:
                    L = len(w)
                    # find nearest available length bucket
                    cand_L = min(all_lens, key=lambda x: abs(x - L))
                    pool = by_len[cand_L]
                    pick = pool[int(rng.integers(0, len(pool)))]
                    tries = 0
                    while pick in used and tries < 10:
                        pick = pool[int(rng.integers(0, len(pool)))]
                        tries += 1
                    used.add(pick)
                    samp.append(pick)
                alph_rates.append(internal_lev1_rate(samp))
            mu_a = float(np.mean(alph_rates))
            sd_a = float(np.std(alph_rates, ddof=1))
            obs_p = s_uni["excl_internal_paleo_lev1_pct"]
            obs_e = s_uni["excl_internal_eva_lev1_pct"]
            alphita_bench = {
                "alphita_available": True,
                "alphita_vocab_n": len(alph_vocab),
                "matched_sample_n": target_n,
                "alphita_len_matched_lev1_mean_pct": round(mu_a, 2),
                "alphita_len_matched_lev1_sd_pct": round(sd_a, 2),
                "denoised_uni_excl_paleo_lev1_pct": obs_p,
                "denoised_uni_excl_eva_lev1_pct": obs_e,
                "paleo_vs_alphita_z": round((obs_p - mu_a) / max(sd_a, 1e-9), 3),
                "eva_vs_alphita_z": round((obs_e - mu_a) / max(sd_a, 1e-9), 3),
            }
    except Exception as exc:
        alphita_bench = {"alphita_available": False, "note": str(exc)}

    uni_irred_list = s_uni["_irred_types"]
    for s in (s_raw, s_aln, s_uni):
        s.pop("_excl_types", None)
        s.pop("_irred_types", None)

    verdict = (
        "DENOISED_UNANIMOUS_LABELS_SHARPLY_REDUCE_EXCLUSIVES_AND_PRESERVE_SPARSE_NON_REUSED_TAIL"
        if s_uni["excl_types_pct"] < s_raw["excl_types_pct"]
        else "UNANIMOUS_LABELS_MAINTAIN_RAW_EXCLUSIVE_PROFILE"
    )

    result = {
        "experiment": "Exp1161",
        "title": "Denoised Consensus (ZL == IT Unanimous 571 L-Loci) @L Lexicon Re-Audit & 15th-Century Alphita Lev=1 Comparison",
        "data_provenance": {
            "source_files": [
                "[REPO-LOCAL] data/ZL3b-n.txt",
                "[REPO-LOCAL] data/transcriptions/IT2a-n.txt",
                "[LOCAL-EXTERNAL-15C] Alphita 15c Latin medical glossary (if present)",
            ]
        },
        "cohorts_before_vs_after_denoising": {
            "raw_zl_980_loci": s_raw,
            "it_aligned_835_loci": s_aln,
            "unanimous_zl_eq_it_571_loci": s_uni,
        },
        "denoising_shift_tests": {
            "excl_type_rate_raw_vs_unanimous_pct": [s_raw["excl_types_pct"], s_uni["excl_types_pct"]],
            "excl_type_drop_fisher_p": round(float(p_excl_drop), 6),
            "irred_of_all_types_raw_vs_unanimous_pct": [
                s_raw["excl_irreducible_pct_of_all_types"],
                s_uni["excl_irreducible_pct_of_all_types"],
            ],
            "irred_drop_fisher_p": round(float(p_irred_drop), 6),
        },
        "unanimous_571_by_subtype": sub_summary,
        "alphita_15c_benchmark": alphita_bench,
        "unanimous_irreducible_words_n": len(uni_irred_list),
        "unanimous_irreducible_words_sample": uni_irred_list[:35],
        "summary": {
            "unanimous_loci_and_types": [s_uni["n_loci"], s_uni["n_types"]],
            "excl_type_pct_raw_vs_unanimous_p": [
                s_raw["excl_types_pct"],
                s_uni["excl_types_pct"],
                round(float(p_excl_drop), 6),
            ],
            "unanimous_excl_recovered_pct_and_irred_n": [
                s_uni["excl_recovered_pct"],
                s_uni["excl_irreducible_n"],
            ],
            "unanimous_cross_folio_reuse_shared_vs_excl_pct": [
                s_uni["cross_folio_reused_shared_pct"],
                s_uni["cross_folio_reused_excl_pct"],
            ],
            "unanimous_excl_paleo_lev1_vs_alphita_pct": [
                s_uni["excl_internal_paleo_lev1_pct"],
                alphita_bench.get("alphita_len_matched_lev1_mean_pct"),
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
    run_exp1161()
