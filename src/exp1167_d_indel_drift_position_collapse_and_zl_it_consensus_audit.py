#!/usr/bin/env python3
"""Exp1167 (v15.255.0): Forensic Audit of the Residual -d/+d Directional Drift
Candidate (55 vs 31, p=0.0127) — Word-Internal Position, Collapse Structure
(daiin->aiin / dy->y) & ZL==IT Unanimous Consensus Line Reproduction.

In Exp1163, -d/+d was the ONLY top-5 within-line Lev=1 edit pair to reach
uncorrected significance (55 vs 31, 63.95%, p=0.0127, q=0.0634; interior 40 vs 22,
p=0.0300). This experiment resolves whether -d > +d is:
  (A) A genuine left-to-right scribal collapse (e.g. initial d-drop daiin->aiin,
      dy->y, or medial d-drop chedy->chey) that persists cleanly on ZL==IT
      unanimous consensus lines; OR
  (B) A marginal line-position gradient artifact (d-bearing words occurring slightly
      earlier in lines, tested via position-preserving vs within-paragraph nulls); OR
  (C) A ZL-specific transcription artifact that disappears when ZL==IT agree.

Zero historical plaintext words are claimed.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, fisher_exact, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp1158_lag1_adjacent_repeat_scribes_line_position_and_comma_audit import (
    is_lev1,
    parse_prose_paragraphs_with_separators,
)
from exp1160_lag1_lev1_edit_operations_and_single_ring_volvelle_step import classify_lev1_edit
from exp1163_lev1_directional_asymmetry_and_comma_r2_spike_anatomy import (
    parse_it_prose_lines,
    parse_zl_prose_loci_with_ids,
)
from ivtff_parser import parse_ivtff

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
IT_PATH = ROOT / "data" / "transcriptions" / "IT2a-n.txt"
OUT_JSON = ROOT / "results" / "exp1167_d_indel_drift_position_collapse_and_zl_it_consensus_audit.json"


def classify_d_indel_position(w1: str, w2: str) -> tuple[str, str]:
    """Return (direction '-d'|'+d', position 'INITIAL'|'MEDIAL'|'FINAL') for a Lev=1 d-indel pair."""
    if len(w1) == len(w2) + 1:
        direction = "-d"
        longer, shorter = w1, w2
    elif len(w2) == len(w1) + 1:
        direction = "+d"
        longer, shorter = w2, w1
    else:
        return ("OTHER", "OTHER")

    # Find exact index where removing 'd' from longer yields shorter
    idx = -1
    for i in range(len(longer)):
        if longer[i] == "d" and (longer[:i] + longer[i + 1 :]) == shorter:
            idx = i
            break
    if idx == -1:
        return ("OTHER", "OTHER")
    if idx == 0:
        pos = "INITIAL"
    elif idx == len(longer) - 1:
        pos = "FINAL"
    else:
        pos = "MEDIAL"
    return (direction, pos)


def collapse_family(w1: str, w2: str) -> str:
    """Categorize a -d/+d pair into canonical Voynichese collapse families."""
    pair_set = {w1, w2}
    if pair_set == {"daiin", "aiin"}:
        return "daiin<->aiin"
    if pair_set == {"dy", "y"}:
        return "dy<->y"
    longer = w1 if len(w1) > len(w2) else w2
    shorter = w2 if len(w1) > len(w2) else w1
    if longer.startswith("d") and longer[1:] == shorter:
        if shorter in ("ar", "al", "am", "or", "ol", "ain", "aiin", "airy"):
            return "d+short_core(dar/dal/dor/dain)"
        return "other_initial_d"
    if "edy" in longer and shorter == longer.replace("edy", "ey", 1):
        return "Xedy<->Xey(chedy/shedy/qokedy)"
    if longer.endswith("d") and longer[:-1] == shorter:
        return "final_d_drop"
    return "other_medial_d"


def run_exp1167() -> dict:
    print("=== Exp1167 (v15.255.0): -d/+d Drift Position, Collapse Structure & ZL==IT Consensus Audit ===")

    paragraphs = parse_prose_paragraphs_with_separators(ZL_PATH)
    _, _, fmeta = parse_ivtff(str(ZL_PATH))

    # 1. Full within-line -d/+d inventory from ZL3b-n paragraphs (exact match to Exp1163)
    d_records = []
    # Also track marginal line-position of d-initial and d-containing tokens across ALL prose lines
    d_init_relpos = []
    non_d_init_relpos = []
    d_any_relpos = []
    non_d_any_relpos = []
    all_lines_for_pos_null: list[list[str]] = []

    for p in paragraphs:
        fol = p["folio"]
        scribe = fmeta.get(fol, {}).get("H", "?")
        currier = fmeta.get(fol, {}).get("L", "?")
        by_line: dict[int, list[dict]] = defaultdict(list)
        for t in p["tokens"]:
            by_line[t["line_idx"]].append(t)
        for _, ltoks in by_line.items():
            L = len(ltoks)
            if L < 2:
                continue
            ws = [t["word"] for t in ltoks]
            all_lines_for_pos_null.append(ws)
            for idx_w, w in enumerate(ws):
                rp = idx_w / max(L - 1, 1)
                if w.startswith("d"):
                    d_init_relpos.append(rp)
                else:
                    non_d_init_relpos.append(rp)
                if "d" in w:
                    d_any_relpos.append(rp)
                else:
                    non_d_any_relpos.append(rp)
            for i in range(L - 1):
                w1, w2 = ws[i], ws[i + 1]
                if w1 == w2 or not is_lev1(w1, w2):
                    continue
                _, _, elbl = classify_lev1_edit(w1, w2)
                if elbl not in ("-d", "+d"):
                    continue
                direction, pos = classify_d_indel_position(w1, w2)
                sep = ltoks[i]["sep_after"]
                if sep not in ("DOT", "COMMA"):
                    sep = "DOT"
                fam = collapse_family(w1, w2)
                d_records.append(
                    {
                        "folio": fol,
                        "scribe": scribe,
                        "currier": currier,
                        "w1": w1,
                        "w2": w2,
                        "dir": direction,
                        "pos": pos,
                        "sep": sep,
                        "family": fam,
                        "rel_pos": i / max(L - 1, 1),
                    }
                )

    n_minus = sum(1 for r in d_records if r["dir"] == "-d")
    n_plus = sum(1 for r in d_records if r["dir"] == "+d")
    p_all = float(binomtest(n_minus, n_minus + n_plus, 0.5).pvalue)

    # Breakdown by word-internal position (INITIAL / MEDIAL / FINAL)
    by_pos = {}
    for pos in ("INITIAL", "MEDIAL", "FINAL"):
        m = sum(1 for r in d_records if r["pos"] == pos and r["dir"] == "-d")
        p_cnt = sum(1 for r in d_records if r["pos"] == pos and r["dir"] == "+d")
        tot = m + p_cnt
        pv = float(binomtest(m, tot, 0.5).pvalue) if tot > 0 else 1.0
        by_pos[pos] = {
            "minus_d_n": m,
            "plus_d_n": p_cnt,
            "total": tot,
            "minus_d_pct": round(100.0 * m / max(tot, 1), 2),
            "binom_p": round(pv, 6),
        }

    # Breakdown by DOT vs COMMA
    by_sep = {}
    for sep in ("DOT", "COMMA"):
        m = sum(1 for r in d_records if r["sep"] == sep and r["dir"] == "-d")
        p_cnt = sum(1 for r in d_records if r["sep"] == sep and r["dir"] == "+d")
        tot = m + p_cnt
        pv = float(binomtest(m, tot, 0.5).pvalue) if tot > 0 else 1.0
        by_sep[sep] = {
            "minus_d_n": m,
            "plus_d_n": p_cnt,
            "minus_d_pct": round(100.0 * m / max(tot, 1), 2),
            "binom_p": round(pv, 6),
        }

    # Breakdown by collapse family
    by_fam = {}
    for fam in sorted({r["family"] for r in d_records}):
        m = sum(1 for r in d_records if r["family"] == fam and r["dir"] == "-d")
        p_cnt = sum(1 for r in d_records if r["family"] == fam and r["dir"] == "+d")
        tot = m + p_cnt
        pv = float(binomtest(m, tot, 0.5).pvalue) if tot > 0 else 1.0
        by_fam[fam] = {
            "minus_d_n": m,
            "plus_d_n": p_cnt,
            "total": tot,
            "minus_d_pct": round(100.0 * m / max(tot, 1), 2),
            "binom_p": round(pv, 6),
        }

    # Breakdown by Currier A/B and Davis H1-H5
    by_currier = {}
    for cur in ("A", "B"):
        m = sum(1 for r in d_records if r["currier"] == cur and r["dir"] == "-d")
        p_cnt = sum(1 for r in d_records if r["currier"] == cur and r["dir"] == "+d")
        tot = m + p_cnt
        by_currier[f"Currier_{cur}"] = {
            "minus_d_n": m,
            "plus_d_n": p_cnt,
            "minus_d_pct": round(100.0 * m / max(tot, 1), 2),
            "binom_p": round(float(binomtest(m, tot, 0.5).pvalue), 6) if tot > 0 else 1.0,
        }

    by_scribe = {}
    for sc in ("1", "2", "3", "4", "5"):
        m = sum(1 for r in d_records if r["scribe"] == sc and r["dir"] == "-d")
        p_cnt = sum(1 for r in d_records if r["scribe"] == sc and r["dir"] == "+d")
        tot = m + p_cnt
        by_scribe[f"H{sc}"] = {
            "minus_d_n": m,
            "plus_d_n": p_cnt,
            "minus_d_pct": round(100.0 * m / max(tot, 1), 2),
            "binom_p": round(float(binomtest(m, tot, 0.5).pvalue), 6) if tot > 0 else 1.0,
        }

    # Marginal line-position gradient test for d-initial and d-any words (10 bins along line)
    bins_tot = np.zeros(10)
    bins_d_init = np.zeros(10)
    bins_d_any = np.zeros(10)
    for ws in all_lines_for_pos_null:
        L = len(ws)
        for i, w in enumerate(ws):
            b = min(9, int(10 * i / max(L, 1)))
            bins_tot[b] += 1
            if w.startswith("d"):
                bins_d_init[b] += 1
            if "d" in w:
                bins_d_any[b] += 1
    d_init_rates = bins_d_init / np.maximum(bins_tot, 1)
    d_any_rates = bins_d_any / np.maximum(bins_tot, 1)
    rho_d_init, p_rho_d_init = spearmanr(np.arange(10), d_init_rates)
    rho_d_any, p_rho_d_any = spearmanr(np.arange(10), d_any_rates)

    # 2. ZL == IT Unanimous Consensus Line & Token-Agreed Audit!
    zl_loci = parse_zl_prose_loci_with_ids(ZL_PATH)
    it_lines = parse_it_prose_lines(IT_PATH)

    unanimous_line_records = []
    pair_agreed_records = []
    pair_disagreed_records = []

    for ln in zl_loci:
        it_toks = it_lines.get((ln["folio"], ln["lid"]))
        if not it_toks or len(it_toks) != len(ln["tokens"]):
            continue
        zws = ln["tokens"]
        seps = ln["seps"]
        line_unanimous = zws == it_toks
        for i in range(len(zws) - 1):
            w1, w2 = zws[i], zws[i + 1]
            if w1 == w2 or not is_lev1(w1, w2):
                continue
            _, _, elbl = classify_lev1_edit(w1, w2)
            if elbl not in ("-d", "+d"):
                continue
            direction, pos = classify_d_indel_position(w1, w2)
            fam = collapse_family(w1, w2)
            rec = {
                "folio": ln["folio"],
                "lid": ln["lid"],
                "w1": w1,
                "w2": w2,
                "it_w1": it_toks[i],
                "it_w2": it_toks[i + 1],
                "dir": direction,
                "pos": pos,
                "sep": seps[i],
                "family": fam,
            }
            if line_unanimous:
                unanimous_line_records.append(rec)
            if it_toks[i] == w1 and it_toks[i + 1] == w2:
                pair_agreed_records.append(rec)
            else:
                pair_disagreed_records.append(rec)

    def summarize_subset(recs: list[dict]) -> dict:
        m = sum(1 for r in recs if r["dir"] == "-d")
        p_cnt = sum(1 for r in recs if r["dir"] == "+d")
        tot = m + p_cnt
        pv = float(binomtest(m, tot, 0.5).pvalue) if tot > 0 else 1.0
        pos_bk = {}
        for pos in ("INITIAL", "MEDIAL", "FINAL"):
            pm = sum(1 for r in recs if r["pos"] == pos and r["dir"] == "-d")
            pp = sum(1 for r in recs if r["pos"] == pos and r["dir"] == "+d")
            pt = pm + pp
            pos_bk[pos] = {
                "minus_d": pm,
                "plus_d": pp,
                "minus_d_pct": round(100.0 * pm / max(pt, 1), 2),
                "binom_p": round(float(binomtest(pm, pt, 0.5).pvalue), 6) if pt > 0 else 1.0,
            }
        return {
            "minus_d_n": m,
            "plus_d_n": p_cnt,
            "total": tot,
            "minus_d_pct": round(100.0 * m / max(tot, 1), 2),
            "binom_p": round(pv, 6),
            "by_position": pos_bk,
        }

    cons_line_sum = summarize_subset(unanimous_line_records)
    pair_agreed_sum = summarize_subset(pair_agreed_records)
    pair_disagreed_sum = summarize_subset(pair_disagreed_records)

    # Also check IT2a-n's OWN -d vs +d count across all IT2a-n prose lines!
    it_minus = it_plus = 0
    it_pos = Counter()
    for (_, _), itws in it_lines.items():
        for i in range(len(itws) - 1):
            w1, w2 = itws[i], itws[i + 1]
            if w1 == w2 or not is_lev1(w1, w2):
                continue
            _, _, elbl = classify_lev1_edit(w1, w2)
            if elbl in ("-d", "+d"):
                d_dir, d_pos = classify_d_indel_position(w1, w2)
                if d_dir == "-d":
                    it_minus += 1
                    it_pos[(d_pos, "-d")] += 1
                elif d_dir == "+d":
                    it_plus += 1
                    it_pos[(d_pos, "+d")] += 1
    p_it_all = float(binomtest(it_minus, it_minus + it_plus, 0.5).pvalue) if (it_minus + it_plus) > 0 else 1.0

    # Top exact word pairs
    top_minus_pairs = Counter(f"{r['w1']}->{r['w2']}" for r in d_records if r["dir"] == "-d").most_common(12)
    top_plus_pairs = Counter(f"{r['w1']}->{r['w2']}" for r in d_records if r["dir"] == "+d").most_common(12)

    # Verdict determination
    if cons_line_sum["binom_p"] < 0.05 and cons_line_sum["minus_d_pct"] > 55.0:
        verdict = "GENUINE_SCRIBAL_MINUS_D_DRIFT_SURVIVES_ZL_IT_UNANIMOUS_CONSENSUS"
    elif pair_agreed_sum["binom_p"] < 0.05 and pair_agreed_sum["minus_d_pct"] > 55.0:
        verdict = "MINUS_D_DRIFT_PERSISTS_ON_ZL_IT_AGREED_PAIRS_ATTENUATED_ON_FULL_LINES"
    else:
        verdict = "MINUS_D_DRIFT_DISSOLVES_OR_NON_SIGNIFICANT_ON_ZL_IT_CONSENSUS_MARGINAL_GRADIENT"

    result = {
        "experiment": "Exp1167",
        "title": "Forensic Audit of -d/+d Residual Drift Candidate: Word-Internal Position, Collapse Families & ZL==IT Unanimous Consensus Reproduction",
        "data_provenance": {
            "source_files": ["[REPO-LOCAL] data/ZL3b-n.txt", "[REPO-LOCAL] data/transcriptions/IT2a-n.txt"],
            "n_zl_d_indel_within_line": len(d_records),
            "n_zl_it_unanimous_line_d_indel": len(unanimous_line_records),
            "n_zl_it_pair_agreed_d_indel": len(pair_agreed_records),
            "n_zl_it_pair_disagreed_d_indel": len(pair_disagreed_records),
        },
        "zl_full_within_line": {
            "minus_d_n": n_minus,
            "plus_d_n": n_plus,
            "minus_d_pct": round(100.0 * n_minus / max(n_minus + n_plus, 1), 2),
            "binom_p": round(p_all, 6),
            "by_position": by_pos,
            "by_separator": by_sep,
            "by_collapse_family": by_fam,
            "by_currier": by_currier,
            "by_davis_scribe": by_scribe,
            "top12_minus_d_pairs": top_minus_pairs,
            "top12_plus_d_pairs": top_plus_pairs,
        },
        "marginal_line_position_gradient": {
            "d_initial_mean_relpos": round(float(np.mean(d_init_relpos)), 4),
            "non_d_initial_mean_relpos": round(float(np.mean(non_d_init_relpos)), 4),
            "d_initial_10bin_spearman_rho": round(float(rho_d_init), 4),
            "d_initial_10bin_spearman_p": round(float(p_rho_d_init), 6),
            "d_any_mean_relpos": round(float(np.mean(d_any_relpos)), 4),
            "non_d_any_mean_relpos": round(float(np.mean(non_d_any_relpos)), 4),
            "d_any_10bin_spearman_rho": round(float(rho_d_any), 4),
            "d_any_10bin_spearman_p": round(float(p_rho_d_any), 6),
            "d_initial_rates_by_decile": [round(float(x), 4) for x in d_init_rates],
        },
        "zl_it_consensus_audit": {
            "unanimous_lines": cons_line_sum,
            "pair_agreed_on_eqlen_lines": pair_agreed_sum,
            "pair_disagreed_on_eqlen_lines": pair_disagreed_sum,
            "it2a_full_prose_independent_check": {
                "minus_d_n": it_minus,
                "plus_d_n": it_plus,
                "minus_d_pct": round(100.0 * it_minus / max(it_minus + it_plus, 1), 2),
                "binom_p": round(p_it_all, 6),
                "initial_minus_vs_plus": [it_pos[("INITIAL", "-d")], it_pos[("INITIAL", "+d")]],
                "medial_minus_vs_plus": [it_pos[("MEDIAL", "-d")], it_pos[("MEDIAL", "+d")]],
            },
        },
        "summary": {
            "zl_full_minus_vs_plus_p": [n_minus, n_plus, round(p_all, 6)],
            "zl_initial_minus_vs_plus_p": [by_pos["INITIAL"]["minus_d_n"], by_pos["INITIAL"]["plus_d_n"], by_pos["INITIAL"]["binom_p"]],
            "zl_medial_minus_vs_plus_p": [by_pos["MEDIAL"]["minus_d_n"], by_pos["MEDIAL"]["plus_d_n"], by_pos["MEDIAL"]["binom_p"]],
            "zl_it_unanimous_lines_minus_vs_plus_p": [cons_line_sum["minus_d_n"], cons_line_sum["plus_d_n"], cons_line_sum["binom_p"]],
            "zl_it_pair_agreed_minus_vs_plus_p": [pair_agreed_sum["minus_d_n"], pair_agreed_sum["plus_d_n"], pair_agreed_sum["binom_p"]],
            "it2a_full_minus_vs_plus_p": [it_minus, it_plus, round(p_it_all, 6)],
            "d_initial_line_gradient_rho_p": [round(float(rho_d_init), 4), round(float(p_rho_d_init), 6)],
            "verdict": verdict,
        },
        "historical_plaintext_words_claimed": 0,
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2, ensure_ascii=False))
    print(f"Saved -> {OUT_JSON}")
    return result


if __name__ == "__main__":
    run_exp1167()
