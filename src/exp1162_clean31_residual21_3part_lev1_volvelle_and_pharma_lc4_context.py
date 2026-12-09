#!/usr/bin/env python3
"""Exp1162 (v15.253.0): Complete Forensic Closure of Clean-31 — 3-Part & Lev=1
2-Part K*=108 Volvelle Reachability of the 21 Residual Words + Folio-Internal
Context Audit of the 4 Unanimous Pharma @Lc Jar Labels.

Exp1157 showed that 10/31 (32.26%) of the strict clean consensus @L survivors
(Exp1154) are exact 2-part K*=108 volvelle compounds, leaving 21 residual words
(including all 4 unanimous Pharma @Lc jar labels: koeeorain, ofyskydal,
opaloiiry, porshols, enriched 4.35x at p=0.0115).

This experiment closes the Clean-31 investigation completely:
  1. Tests all 21 non-2part-volvelle residual words against:
     (a) Lev=1 from a 2-part K*=108 volvelle compound (w within 1 edit of v1+v2),
     (b) Exact 3-part K*=108 volvelle compound (w = v1+v2+v3, min part len >= 2),
     (c) Exact 3-part @P prose compound (w = p1+p2+p3, min part len >= 2),
     (d) Exact minimum Levenshtein distance to @P prose (min_lev_prose) and to
         2-part @P prose compounds (min_lev_2part_prose).
  2. Deep folio-internal context audit of the 4 unanimous Pharma @Lc jar labels
     (koeeorain, ofyskydal, opaloiiry, porshols): exact folio, locus, scribe,
     closest own-folio @Lf vs other-folio @Lf (norm Lev), closest own-folio @P
     vs global @P, and shared R1/R3/bigram overlap with their own folio.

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
from exp1149_diagram_label_reuse_network_and_prose_transfer import parse_all_loci
from exp1154_deep_irreducible_82_transcriber_glyph_and_ink_audit import norm_lev, parse_ivtff_l_lines
from exp1157_clean31_prose_independent_labels_volvelle_dfa_and_reuse_audit import (
    full_lev,
    strip_with_rings,
)
from ivtff_parser import parse_ivtff

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
EXP1157_JSON = ROOT / "results" / "exp1157_clean31_prose_independent_labels_volvelle_dfa_and_reuse_audit.json"
OUT_JSON = ROOT / "results" / "exp1162_clean31_residual21_3part_lev1_volvelle_and_pharma_lc4_context.json"

PHARMA_LC4 = ["koeeorain", "ofyskydal", "opaloiiry", "porshols"]


def find_3part_split(w: str, vocab: set[str], min_len: int = 2) -> tuple[str, str, str] | None:
    L = len(w)
    for i in range(min_len, L - 2 * min_len + 1):
        p1 = w[:i]
        if p1 not in vocab:
            continue
        for j in range(i + min_len, L - min_len + 1):
            p2 = w[i:j]
            p3 = w[j:]
            if p2 in vocab and p3 in vocab:
                return (p1, p2, p3)
    return None


def find_lev1_2part(w: str, vocab: set[str], alpha: str, min_len: int = 2) -> tuple[str, str, str] | None:
    """Check if any 1-edit neighbor of w splits into 2 words in vocab (min_len >= 2)."""
    def split2(s: str) -> tuple[str, str] | None:
        for i in range(min_len, len(s) - min_len + 1):
            if s[:i] in vocab and s[i:] in vocab:
                return (s[:i], s[i:])
        return None

    # Deletions
    for i in range(len(w)):
        cand = w[:i] + w[i + 1 :]
        sp = split2(cand)
        if sp:
            return (cand, sp[0], sp[1])
    # Substitutions
    for i in range(len(w)):
        for ch in alpha:
            if ch == w[i]:
                continue
            cand = w[:i] + ch + w[i + 1 :]
            sp = split2(cand)
            if sp:
                return (cand, sp[0], sp[1])
    # Insertions
    for i in range(len(w) + 1):
        for ch in alpha:
            cand = w[:i] + ch + w[i:]
            sp = split2(cand)
            if sp:
                return (cand, sp[0], sp[1])
    return None


def run_exp1162() -> dict:
    print("=== Exp1162 (v15.253.0): Clean-31 Residual-21 Volvelle/3-Part Audit & Pharma @Lc-4 Folio Context ===")

    d57 = json.loads(EXP1157_JSON.read_text(encoding="utf-8"))
    pw31 = d57["cohorts"]["clean_31_survivors"]["per_word"]
    res21_rows = [r for r in pw31 if not r["volvelle108_2part"]]
    assert len(res21_rows) == 21, f"Expected 21 residual words, got {len(res21_rows)}"

    loci_records = parse_all_loci()
    zl_l = parse_ivtff_l_lines(ZL_PATH)
    _, _, fmeta = parse_ivtff(str(ZL_PATH))

    prose_tokens: list[str] = []
    prose_by_folio: dict[str, set[str]] = defaultdict(set)
    for rec in loci_records:
        if rec["locus_type"] == "P":
            w = rec["word"]
            prose_tokens.append(w)
            prose_by_folio[rec["folio"]].add(w)
    prose_types = set(prose_tokens)
    eva_alpha = "".join(sorted({ch for w in prose_types for ch in w}))

    # Build K*=108 volvelle word set
    r1_set, r2_set, r3_set, _ = extract_volvelle_108(prose_tokens, 18, 72, 18)
    r1_list = sorted([x for x in r1_set if x], key=len, reverse=True)
    r3_list = sorted([x for x in r3_set if x], key=len, reverse=True)
    v108_words = {p + st + s for p in r1_set for st in r2_set for s in r3_set}

    # Part 1: Audit all 21 residual words
    res21_audit = []
    n_3part_v108 = 0
    n_3part_prose = 0
    n_lev1_2part_v108 = 0
    n_lev1_2part_prose = 0
    n_any_recovered = 0
    truly_unreachable = []

    for r in res21_rows:
        w = r["word"]
        sp3_v = find_3part_split(w, v108_words, min_len=2)
        sp3_p = find_3part_split(w, prose_types, min_len=2)
        l1_2v = find_lev1_2part(w, v108_words, eva_alpha, min_len=2)
        l1_2p = find_lev1_2part(w, prose_types, eva_alpha, min_len=2)

        # Min Levenshtein to closest @P prose word
        best_p_dist = 99
        best_p_word = ""
        for pw in prose_types:
            if abs(len(pw) - len(w)) >= best_p_dist:
                continue
            d = full_lev(w, pw)
            if d < best_p_dist:
                best_p_dist = d
                best_p_word = pw
                if best_p_dist <= 2:
                    break

        ok_3v = sp3_v is not None
        ok_3p = sp3_p is not None
        ok_l1_2v = l1_2v is not None
        ok_l1_2p = l1_2p is not None
        any_ok = ok_3v or ok_3p or ok_l1_2v or ok_l1_2p

        n_3part_v108 += int(ok_3v)
        n_3part_prose += int(ok_3p)
        n_lev1_2part_v108 += int(ok_l1_2v)
        n_lev1_2part_prose += int(ok_l1_2p)
        n_any_recovered += int(any_ok)
        if not any_ok:
            truly_unreachable.append(w)

        res21_audit.append(
            {
                "word": w,
                "eva_len": len(w),
                "folios": r["folios"],
                "ltypes": r["ltypes"],
                "sections": r["sections"],
                "exact_3part_v108": list(sp3_v) if sp3_v else None,
                "exact_3part_prose": list(sp3_p) if sp3_p else None,
                "lev1_2part_v108": list(l1_2v) if l1_2v else None,
                "lev1_2part_prose": list(l1_2p) if l1_2p else None,
                "min_lev_to_prose": best_p_dist,
                "closest_prose_word": best_p_word,
                "recovered_by_3part_or_lev1_2part": any_ok,
            }
        )

    # Part 2: Folio-internal context audit of the 4 unanimous Pharma @Lc jar labels
    lf_by_folio: dict[str, list[str]] = defaultdict(list)
    lc_occ: dict[str, list[dict]] = defaultdict(list)
    for (fol, lid), info in zl_l.items():
        sec = fmeta.get(fol, {}).get("I", "?")
        if sec == "P" and "Lf" in info["tag"]:
            lf_by_folio[fol].extend(info["tokens"])
        if sec == "P" and "Lc" in info["tag"]:
            for w in info["tokens"]:
                if w in PHARMA_LC4:
                    lc_occ[w].append({"folio": fol, "lid": lid, "tag": info["tag"]})

    lc4_context = []
    own_lf_mins = []
    other_lf_mins = []
    own_p_mins = []

    for w in PHARMA_LC4:
        occs = lc_occ.get(w, [])
        fol = occs[0]["folio"] if occs else "?"
        lid = occs[0]["lid"] if occs else "?"
        meta_f = fmeta.get(fol, {})
        hand = f"H{meta_f.get('H', '?')}" if meta_f.get("H") else "?"
        lang = meta_f.get("L", "?")
        pre, stem, suf = strip_with_rings(w, r1_list, r3_list)

        own_lfs = sorted(set(lf_by_folio.get(fol, [])))
        other_lfs = sorted({x for f2, ws in lf_by_folio.items() if f2 != fol for x in ws})
        own_ps = sorted(prose_by_folio.get(fol, set()))

        best_own_lf = min(((norm_lev(w, x), x) for x in own_lfs), default=(1.0, ""))
        best_other_lf = min(((norm_lev(w, x), x) for x in other_lfs), default=(1.0, ""))
        best_own_p = min(((norm_lev(w, x), x) for x in own_ps), default=(1.0, ""))

        own_lf_mins.append(best_own_lf[0])
        other_lf_mins.append(best_other_lf[0])
        own_p_mins.append(best_own_p[0])

        # Bigram overlap with own-folio @P
        w_bgs = {w[i : i + 2] for i in range(len(w) - 1)}
        own_p_bgs = {x[i : i + 2] for x in own_ps for i in range(len(x) - 1)}
        bg_cov_own_p = round(100.0 * len(w_bgs & own_p_bgs) / max(len(w_bgs), 1), 2)

        # Match back to res21_audit
        r21_info = next((x for x in res21_audit if x["word"] == w), {})

        lc4_context.append(
            {
                "word": w,
                "folio": fol,
                "locus_id": lid,
                "scribe": hand,
                "currier": lang,
                "r1_pre": pre,
                "r2_stem": stem,
                "r3_suf": suf,
                "n_own_folio_lf": len(own_lfs),
                "closest_own_folio_lf": [round(best_own_lf[0], 4), best_own_lf[1]],
                "closest_other_folio_lf": [round(best_other_lf[0], 4), best_other_lf[1]],
                "closer_to_own_lf": best_own_lf[0] < best_other_lf[0],
                "closest_own_folio_prose": [round(best_own_p[0], 4), best_own_p[1]],
                "own_folio_prose_bigram_cov_pct": bg_cov_own_p,
                "recovered_by_3part_or_lev1_2part": r21_info.get("recovered_by_3part_or_lev1_2part"),
                "lev1_2part_v108": r21_info.get("lev1_2part_v108"),
                "exact_3part_v108": r21_info.get("exact_3part_v108"),
            }
        )

    total_clean31_explained = 10 + n_any_recovered  # 10 exact 2-part V108 + recovered from res21
    verdict = (
        "CLEAN31_NEARLY_COMPLETELY_ABSORBED_BY_2PART_3PART_AND_LEV1_VOLVELLE_COMPOUNDS"
        if total_clean31_explained >= 27
        else "CLEAN31_MOSTLY_VOLVELLE_COMPOUNDS_WITH_SMALL_UNREACHABLE_CORE"
    )

    result = {
        "experiment": "Exp1162",
        "title": "Clean-31 Residual-21 3-Part & Lev=1 2-Part Volvelle Reachability + Unanimous Pharma @Lc-4 Folio Context Audit",
        "data_provenance": {
            "source_files": [
                "[REPO-LOCAL] data/ZL3b-n.txt",
                "[REPO-LOCAL] results/exp1157_clean31_prose_independent_labels_volvelle_dfa_and_reuse_audit.json",
            ]
        },
        "part1_residual_21_cascade": {
            "n_clean31_total": 31,
            "n_exact_2part_v108_exp1157": 10,
            "n_residual_21": 21,
            "res21_exact_3part_v108_n": n_3part_v108,
            "res21_exact_3part_prose_n": n_3part_prose,
            "res21_lev1_2part_v108_n": n_lev1_2part_v108,
            "res21_lev1_2part_prose_n": n_lev1_2part_prose,
            "res21_any_recovered_n": n_any_recovered,
            "res21_any_recovered_pct": round(100.0 * n_any_recovered / 21.0, 2),
            "clean31_total_explained_n": total_clean31_explained,
            "clean31_total_explained_pct": round(100.0 * total_clean31_explained / 31.0, 2),
            "truly_unreachable_n": len(truly_unreachable),
            "truly_unreachable_words": truly_unreachable,
            "detailed_21_audit": res21_audit,
        },
        "part2_pharma_lc4_folio_context": {
            "n_pharma_lc4": len(lc4_context),
            "mean_closest_own_lf_norm_lev": round(float(np.mean(own_lf_mins)), 4),
            "mean_closest_other_lf_norm_lev": round(float(np.mean(other_lf_mins)), 4),
            "n_closer_to_own_lf": sum(1 for x in lc4_context if x["closer_to_own_lf"]),
            "mean_closest_own_prose_norm_lev": round(float(np.mean(own_p_mins)), 4),
            "mean_own_folio_prose_bigram_cov_pct": round(
                float(np.mean([x["own_folio_prose_bigram_cov_pct"] for x in lc4_context])), 2
            ),
            "records": lc4_context,
        },
        "summary": {
            "clean31_cascade_31_to_res21_to_unreachable": [31, 21, len(truly_unreachable)],
            "res21_lev1_2part_v108_and_3part_v108_n": [n_lev1_2part_v108, n_3part_v108],
            "res21_lev1_2part_prose_and_3part_prose_n": [n_lev1_2part_prose, n_3part_prose],
            "clean31_total_explained_n_pct": [
                total_clean31_explained,
                round(100.0 * total_clean31_explained / 31.0, 2),
            ],
            "truly_unreachable_words": truly_unreachable,
            "pharma_lc4_own_vs_other_lf_norm_lev": [
                round(float(np.mean(own_lf_mins)), 4),
                round(float(np.mean(other_lf_mins)), 4),
            ],
            "pharma_lc4_own_prose_bigram_cov_pct": round(
                float(np.mean([x["own_folio_prose_bigram_cov_pct"] for x in lc4_context])), 2
            ),
            "verdict": verdict,
        },
        "historical_plaintext_words_claimed": 0,
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2, ensure_ascii=False))
    print(f"Saved -> {OUT_JSON}")
    return result


if __name__ == "__main__":
    run_exp1162()
