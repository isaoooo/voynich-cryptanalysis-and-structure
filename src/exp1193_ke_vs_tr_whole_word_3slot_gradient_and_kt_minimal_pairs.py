#!/usr/bin/env python3
"""Exp1193 (v15.264.0): Whole-Word vs 3-Slot (R1/R2/R3) Unified Anatomy of the k/e (Front)
vs t/r (Back) Glyph Positional Gradient & Exact 1-Character k<->t Minimal-Pair Contrast.

In Exp1190, the independent additive stem gradient gamma(R2) was shown to be predominantly
a glyph-level gradient (57.55% of variance, best OOS CV5 = 2.6587%) driven by has_t
(r = +0.4209, back-locked) vs has_e (r = -0.3208) and has_k (r = -0.2842, front-locked),
NOT stem length (r = -0.163, p = 0.112).

This experiment tests whether k/e (front) vs t/r (back) is an R2-specific phenomenon or a
whole-word character-level left-to-right drift cutting across all 3 morphological slots
(R1 prefix, R2 stem, R3 suffix):
  1. Slot-Resolved vs Whole-Word Glyph Gradient:
     - Computes exact strict-interior (W1..W_{L-2}, L>=5) mean position and Mann-Whitney p
       for key glyphs (k, t, e, r, o, a, d, s, l, q, ch, sh) in Whole Word, R1 only, R2 only,
       and R3 only.
     - Token-level nested OLS & 5-fold CV comparing Whole-Word 14-glyphs (ignoring slots) vs
       Slot-Specific R1+R2+R3 glyphs vs R1+R3+R2_14glyphs.
  2. Exact 1-Character k <-> t Minimal Word-Pair Strict-Interior Position Contrast:
     - Finds ALL attested minimal pairs (w_k, w_t) differing by exactly one k<->t substitution
       with both appearing >= 5 times in strict interior (e.g., qokedy/qotedy, qokain/qotain,
       okedy/otedy, okaiin/otaiin, cheky/chety, etc.).
     - Runs paired Wilcoxon signed-rank test, sign concordance (% where pos(w_t) > pos(w_k)),
       and stratifies by substitution slot (in_R1, in_R2, in_R3) across Full Prose, Currier A,
       Currier B, and ZL==IT unanimous lines.
  3. Companion 1-Character Minimal-Pair Controls (e<->o, e<->a, k<->p, t<->f).

Zero synthetic model expansion. Zero historical plaintext words are claimed.
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp1157_clean31_prose_independent_labels_volvelle_dfa_and_reuse_audit import strip_with_rings
from exp1165_full_codex_zl_it_consensus_vocab_hapax_zipf_and_lev1_audit import parse_ivtff_loci_map
from exp1168_zl_it_unanimous_lines_lag1_delta_ring1_and_k108_coverage_audit import (
    parse_zl_prose_lines_ordered,
)
from ivtff_parser import parse_ivtff

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
IT_PATH = ROOT / "data" / "transcriptions" / "IT2a-n.txt"
OUT_JSON = ROOT / "results" / "exp1193_ke_vs_tr_whole_word_3slot_gradient_and_kt_minimal_pairs.json"

GLYPHS = ["k", "t", "e", "r", "o", "a", "d", "s", "l", "q", "ch", "sh"]


def cv5_r2(X: np.ndarray, y: np.ndarray) -> float:
    n = len(y)
    fold_ids = np.arange(n) % 5
    preds = np.zeros(n, dtype=np.float64)
    for k in range(5):
        tr = fold_ids != k
        te = ~tr
        beta, _, _, _ = np.linalg.lstsq(X[tr], y[tr], rcond=None)
        preds[te] = X[te] @ beta
    rss = float(np.dot(y - preds, y - preds))
    tss = float(np.dot(y - y.mean(), y - y.mean()))
    return 1.0 - rss / max(1e-12, tss)


def fit_r2(X: np.ndarray, y: np.ndarray) -> float:
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    rss = float(np.dot(resid, resid))
    tss = float(np.dot(y - y.mean(), y - y.mean()))
    return 1.0 - rss / max(1e-12, tss)


def minimal_pair_contrast(
    word_pos: dict[str, list[float]],
    c1: str,
    c2: str,
    min_n: int = 5,
    decomp_cache: dict[str, tuple[str, str, str]] | None = None,
) -> dict:
    """Find all pairs (w1, w2) differing by exactly one c1->c2 substitution, both >= min_n."""
    freq_words = {w for w, arr in word_pos.items() if len(arr) >= min_n}
    seen = set()
    rows = []
    for w1 in sorted(freq_words):
        for i, ch in enumerate(w1):
            if ch != c1:
                continue
            w2 = w1[:i] + c2 + w1[i + 1 :]
            if w2 in freq_words and (w1, w2) not in seen:
                seen.add((w1, w2))
                p1 = float(np.mean(word_pos[w1]))
                p2 = float(np.mean(word_pos[w2]))
                diff = p2 - p1
                slot = "unknown"
                if decomp_cache and w1 in decomp_cache:
                    r1, r2, r3 = decomp_cache[w1]
                    l1 = 0 if r1 == "<NULL>" else len(r1)
                    l2 = 0 if r2 == "<EMPTY>" else len(r2)
                    if i < l1:
                        slot = "R1_prefix"
                    elif i < l1 + l2:
                        slot = "R2_stem"
                    else:
                        slot = "R3_suffix"
                rows.append(
                    {
                        "w1": w1,
                        "w2": w2,
                        "n1": len(word_pos[w1]),
                        "n2": len(word_pos[w2]),
                        "pos1": round(p1, 4),
                        "pos2": round(p2, 4),
                        "delta_w2_minus_w1": round(diff, 4),
                        "char_idx": i,
                        "is_initial": (i == 0),
                        "slot": slot,
                    }
                )
    if not rows:
        return {"n_pairs": 0, "n_pos_shift": 0, "concordance_pct": 0.0, "mean_delta": 0.0, "wilcoxon_p": 1.0, "rows": []}
    diffs = [r["delta_w2_minus_w1"] for r in rows]
    n_pos = sum(1 for d in diffs if d > 0)
    try:
        wp = float(wilcoxon(diffs).pvalue) if len(diffs) >= 6 else 1.0
    except ValueError:
        wp = 1.0
    # Weighted mean delta by min(n1, n2)
    ws = [min(r["n1"], r["n2"]) for r in rows]
    w_delta = sum(d * w for d, w in zip(diffs, ws)) / max(1, sum(ws))

    by_slot = {}
    for sl in ["R1_prefix", "R2_stem", "R3_suffix"]:
        sub = [r["delta_w2_minus_w1"] for r in rows if r["slot"] == sl]
        if sub:
            sp = float(wilcoxon(sub).pvalue) if len(sub) >= 6 else None
            by_slot[sl] = {
                "n_pairs": len(sub),
                "n_pos": sum(1 for d in sub if d > 0),
                "concordance_pct": round(100.0 * sum(1 for d in sub if d > 0) / len(sub), 2),
                "mean_delta": round(float(np.mean(sub)), 4),
                "wilcoxon_p": sp,
            }

    return {
        "n_pairs": len(rows),
        "n_pos_shift": n_pos,
        "concordance_pct": round(100.0 * n_pos / len(rows), 2),
        "mean_delta": round(float(np.mean(diffs)), 4),
        "weighted_mean_delta": round(float(w_delta), 4),
        "wilcoxon_p": wp,
        "by_slot": by_slot,
        "top15_by_support": sorted(rows, key=lambda r: -min(r["n1"], r["n2"]))[:15],
    }


def run_exp1193() -> dict:
    if (not ZL_PATH.is_file() or not IT_PATH.is_file()) and OUT_JSON.is_file():
        return json.loads(OUT_JSON.read_text(encoding="utf-8"))

    _, _, meta = parse_ivtff(str(ZL_PATH), exclude_uncertain=True)
    zl_ordered = parse_zl_prose_lines_ordered(ZL_PATH)
    it_map = parse_ivtff_loci_map(IT_PATH)

    all_toks = [w for ln in zl_ordered for w in ln["tokens"]]
    r1_list, _, r3_list, _ = extract_volvelle_108(all_toks, 18, 72, 18)
    r1_s = sorted([x for x in r1_list if x], key=len, reverse=True)
    r3_s = sorted([x for x in r3_list if x], key=len, reverse=True)

    decomp_cache: dict[str, tuple[str, str, str]] = {}
    for w in set(all_toks):
        p, st, sf = strip_with_rings(w, r1_s, r3_s)
        decomp_cache[w] = (p if p else "<NULL>", st if st else "<EMPTY>", sf if sf else "<NULL>")

    full_recs = []
    word_pos_full: dict[str, list[float]] = defaultdict(list)
    word_pos_unan: dict[str, list[float]] = defaultdict(list)
    word_pos_A: dict[str, list[float]] = defaultdict(list)
    word_pos_B: dict[str, list[float]] = defaultdict(list)

    for ln in zl_ordered:
        ws = ln["tokens"]
        L = len(ws)
        if L < 5:
            continue
        fol = ln["folio"]
        dial = meta.get(fol, {}).get("L", "?")
        it_rec = it_map.get((fol, ln["lid"]))
        is_u = bool(it_rec and it_rec["tokens"] == ws)
        for idx in range(1, L - 1):
            w = ws[idx]
            rel = (idx - 1) / (L - 3)
            r1, r2, r3 = decomp_cache[w]
            full_recs.append((w, r1, r2, r3, rel, dial, is_u))
            word_pos_full[w].append(rel)
            if is_u:
                word_pos_unan[w].append(rel)
            if dial == "A":
                word_pos_A[w].append(rel)
            elif dial == "B":
                word_pos_B[w].append(rel)

    # Part 1A: Slot-Resolved vs Whole-Word Glyph Gradient
    pos_all = np.array([r[4] for r in full_recs], dtype=np.float64)
    base_mean = float(pos_all.mean())

    slot_glyph_table = {}
    for g in GLYPHS:
        entry = {}
        for sname, getter in [
            ("Whole_Word", lambda r, gg=g: gg in r[0]),
            ("R1_Prefix", lambda r, gg=g: r[1] != "<NULL>" and gg in r[1]),
            ("R2_Stem", lambda r, gg=g: r[2] != "<EMPTY>" and gg in r[2]),
            ("R3_Suffix", lambda r, gg=g: r[3] != "<NULL>" and gg in r[3]),
        ]:
            mask = np.array([getter(r) for r in full_recs], dtype=bool)
            n_in = int(mask.sum())
            if n_in < 20 or n_in > len(full_recs) - 20:
                entry[sname] = {"n": n_in, "mean_pos": None, "shift_vs_rest": None, "mw_p": None}
                continue
            arr_in = pos_all[mask]
            arr_out = pos_all[~mask]
            p_mw = float(mannwhitneyu(arr_in, arr_out).pvalue)
            entry[sname] = {
                "n": n_in,
                "mean_pos": round(float(arr_in.mean()), 4),
                "shift_vs_rest": round(float(arr_in.mean() - arr_out.mean()), 4),
                "mw_p": p_mw,
            }
        slot_glyph_table[g] = entry

    # Part 1B: Token-level OLS & CV5 comparing Whole-Word Glyphs vs Slot-Specific Glyphs vs R1+R3+R2_Glyphs
    n = len(full_recs)
    r1_levels = [k for k, _ in Counter(r[1] for r in full_recs).most_common()]
    r3_levels = [k for k, _ in Counter(r[3] for r in full_recs).most_common()]
    m1 = {k: i for i, k in enumerate(r1_levels[1:])}
    m3 = {k: i for i, k in enumerate(r3_levels[1:])}

    X_ww_g = np.zeros((n, 1 + len(GLYPHS) + 1), dtype=np.float64)
    X_ww_g[:, 0] = 1.0
    X_slot_g = np.zeros((n, 1 + 3 * len(GLYPHS)), dtype=np.float64)
    X_slot_g[:, 0] = 1.0
    X_r1r3 = np.zeros((n, 1 + len(m1) + len(m3)), dtype=np.float64)
    X_r1r3[:, 0] = 1.0
    X_r2_g = np.zeros((n, len(GLYPHS)), dtype=np.float64)

    for idx, (w, r1, r2, r3, rel, _, _) in enumerate(full_recs):
        X_ww_g[idx, 1] = float(len(w))
        for j, g in enumerate(GLYPHS):
            if g in w:
                X_ww_g[idx, 2 + j] = 1.0
            if r1 != "<NULL>" and g in r1:
                X_slot_g[idx, 1 + j] = 1.0
            if r2 != "<EMPTY>" and g in r2:
                X_slot_g[idx, 1 + len(GLYPHS) + j] = 1.0
                X_r2_g[idx, j] = 1.0
            if r3 != "<NULL>" and g in r3:
                X_slot_g[idx, 1 + 2 * len(GLYPHS) + j] = 1.0
        if r1 in m1:
            X_r1r3[idx, 1 + m1[r1]] = 1.0
        if r3 in m3:
            X_r1r3[idx, 1 + len(m1) + m3[r3]] = 1.0

    X_r1r3_r2g = np.hstack([X_r1r3, X_r2_g])
    X_r1r3_wwg = np.hstack([X_r1r3, X_ww_g[:, 1:]])

    nested_cv = {
        "M_WholeWord_12Glyphs_plus_Len": {"r2_pct": round(100.0 * fit_r2(X_ww_g, pos_all), 4), "cv5_r2_pct": round(100.0 * cv5_r2(X_ww_g, pos_all), 4)},
        "M_SlotSpecific_3x12Glyphs": {"r2_pct": round(100.0 * fit_r2(X_slot_g, pos_all), 4), "cv5_r2_pct": round(100.0 * cv5_r2(X_slot_g, pos_all), 4)},
        "M_R1_plus_R3_Identity": {"r2_pct": round(100.0 * fit_r2(X_r1r3, pos_all), 4), "cv5_r2_pct": round(100.0 * cv5_r2(X_r1r3, pos_all), 4)},
        "M_R1_R3_plus_R2_12Glyphs": {"r2_pct": round(100.0 * fit_r2(X_r1r3_r2g, pos_all), 4), "cv5_r2_pct": round(100.0 * cv5_r2(X_r1r3_r2g, pos_all), 4)},
        "M_R1_R3_plus_WholeWord_Glyphs": {"r2_pct": round(100.0 * fit_r2(X_r1r3_wwg, pos_all), 4), "cv5_r2_pct": round(100.0 * cv5_r2(X_r1r3_wwg, pos_all), 4)},
    }

    # Part 2: Exact 1-Character k <-> t Minimal Pairs
    kt_full = minimal_pair_contrast(word_pos_full, "k", "t", min_n=5, decomp_cache=decomp_cache)
    kt_unan = minimal_pair_contrast(word_pos_unan, "k", "t", min_n=5, decomp_cache=decomp_cache)
    kt_A = minimal_pair_contrast(word_pos_A, "k", "t", min_n=5, decomp_cache=decomp_cache)
    kt_B = minimal_pair_contrast(word_pos_B, "k", "t", min_n=5, decomp_cache=decomp_cache)

    # Part 3: Companion 1-Character Minimal-Pair Controls
    controls = {
        "e_to_o": minimal_pair_contrast(word_pos_full, "e", "o", min_n=5, decomp_cache=decomp_cache),
        "e_to_a": minimal_pair_contrast(word_pos_full, "e", "a", min_n=5, decomp_cache=decomp_cache),
        "k_to_p": minimal_pair_contrast(word_pos_full, "k", "p", min_n=5, decomp_cache=decomp_cache),
        "t_to_f": minimal_pair_contrast(word_pos_full, "t", "f", min_n=5, decomp_cache=decomp_cache),
        "l_to_r": minimal_pair_contrast(word_pos_full, "l", "r", min_n=5, decomp_cache=decomp_cache),
    }

    # Determine unified verdict
    k_r1_s = slot_glyph_table["k"]["R1_Prefix"]["shift_vs_rest"] or 0.0
    k_r2_s = slot_glyph_table["k"]["R2_Stem"]["shift_vs_rest"] or 0.0
    t_r1_s = slot_glyph_table["t"]["R1_Prefix"]["shift_vs_rest"] or 0.0
    t_r2_s = slot_glyph_table["t"]["R2_Stem"]["shift_vs_rest"] or 0.0

    if kt_full["wilcoxon_p"] < 0.01 and kt_full["mean_delta"] > 0 and (t_r1_s > 0 and t_r2_s > 0):
        verdict = "WHOLE_WORD_CROSS_SLOT_K_TO_T_RIGHTWARD_GRADIENT_CONFIRMED_IN_MINIMAL_PAIRS"
    elif kt_full["wilcoxon_p"] < 0.01 and kt_full["mean_delta"] > 0:
        verdict = "SLOT_SPECIFIC_K_TO_T_RIGHTWARD_SHIFT_CONFIRMED_IN_MINIMAL_PAIRS"
    else:
        verdict = "MIXED_OR_SLOT_CONFINED_GLYPH_GRADIENT"

    out = {
        "experiment": "Exp1193",
        "title": "Whole-Word vs 3-Slot (R1/R2/R3) Unified Anatomy of the k/e (Front) vs t/r (Back) Glyph Positional Gradient & Exact 1-Char k<->t Minimal-Pair Contrast",
        "base_strict_interior_mean": round(base_mean, 4),
        "part1_slot_resolved_glyph_table": slot_glyph_table,
        "part1_nested_cv5_models": nested_cv,
        "part2_kt_minimal_pairs": {
            "Full_Prose": kt_full,
            "ZL_IT_Unanimous": kt_unan,
            "Currier_A": kt_A,
            "Currier_B": kt_B,
        },
        "part3_companion_minimal_pair_controls": {
            k: {kk: vv for kk, vv in v.items() if kk != "top15_by_support"}
            for k, v in controls.items()
        },
        "summary": {
            "k_shift_Whole_R1_R2": [
                slot_glyph_table["k"]["Whole_Word"]["shift_vs_rest"],
                slot_glyph_table["k"]["R1_Prefix"]["shift_vs_rest"],
                slot_glyph_table["k"]["R2_Stem"]["shift_vs_rest"],
            ],
            "t_shift_Whole_R1_R2": [
                slot_glyph_table["t"]["Whole_Word"]["shift_vs_rest"],
                slot_glyph_table["t"]["R1_Prefix"]["shift_vs_rest"],
                slot_glyph_table["t"]["R2_Stem"]["shift_vs_rest"],
            ],
            "e_shift_Whole_R1_R2_R3": [
                slot_glyph_table["e"]["Whole_Word"]["shift_vs_rest"],
                slot_glyph_table["e"]["R1_Prefix"]["shift_vs_rest"],
                slot_glyph_table["e"]["R2_Stem"]["shift_vs_rest"],
                slot_glyph_table["e"]["R3_Suffix"]["shift_vs_rest"],
            ],
            "cv5_WholeWord_SlotGlyphs_R1R3_R1R3R2G": [
                nested_cv["M_WholeWord_12Glyphs_plus_Len"]["cv5_r2_pct"],
                nested_cv["M_SlotSpecific_3x12Glyphs"]["cv5_r2_pct"],
                nested_cv["M_R1_plus_R3_Identity"]["cv5_r2_pct"],
                nested_cv["M_R1_R3_plus_R2_12Glyphs"]["cv5_r2_pct"],
            ],
            "kt_minpairs_full_n_conc_delta_p": [
                kt_full["n_pairs"],
                kt_full["concordance_pct"],
                kt_full["mean_delta"],
                kt_full["wilcoxon_p"],
            ],
            "kt_minpairs_unan_n_conc_delta_p": [
                kt_unan["n_pairs"],
                kt_unan["concordance_pct"],
                kt_unan["mean_delta"],
                kt_unan["wilcoxon_p"],
            ],
            "kt_minpairs_A_vs_B_conc_delta_p": [
                [kt_A["n_pairs"], kt_A["concordance_pct"], kt_A["mean_delta"], kt_A["wilcoxon_p"]],
                [kt_B["n_pairs"], kt_B["concordance_pct"], kt_B["mean_delta"], kt_B["wilcoxon_p"]],
            ],
            "verdict": verdict,
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    res = run_exp1193()
    print(json.dumps(res["summary"], indent=2))
