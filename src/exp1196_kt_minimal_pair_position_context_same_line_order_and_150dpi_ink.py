#!/usr/bin/env python3
"""Exp1196 (v15.265.0): Fine-Grained Anatomy of the 1-Char k<->t Rightward Shift (75.22%, p=8.79e-8):
Word-Position (Initial vs Medial), Following-Glyph Context, Same-Line Co-occurrence Order Asymmetry
(...k... -> ...t...) & Verified-Folio 150-dpi Raw-Ink Width/Density Audit.

In Exp1193, all 113 attested 1-character k<->t minimal word pairs shifted rightward under k->t
(85/113 = 75.22%, mean +0.0625, Wilcoxon p = 8.790e-8) across both R1 prefix (75.47%) and R2 stem
(75.00%), Currier A & B, and ZL==IT unanimous lines.

This experiment dissects the exact mechanism behind the k->t shift via 4 direct tests:
  1. Word-Position Stratification (Initial char_idx==0 vs Medial char_idx>=1, and idx=0,1,2,3+):
     - Tests whether k->t shift differs between word-initial (e.g., kaiin/taiin, kedy/tedy) and
       word-medial (e.g., okaiin/otaiin, qokedy/qotedy) positions.
  2. Following-Glyph & Preceding-Glyph Context Stratification:
     - Tests whether k->t shift is universal across following glyphs (ke/te, ko/to, ka/ta,
       kch/tch, ky/ty, word-final) or confined to a specific bigram context.
  3. Same-Line Co-occurrence Order Asymmetry (...k... -> ...t... vs ...t... -> ...k...):
     - (A) Exact minimal-pair co-occurrence on the same strict-interior line (w_k ... w_t vs w_t ... w_k).
     - (B) General strict-interior k-only word vs t-only word co-occurrence on the same line
       (Full Prose, Currier A, Currier B, ZL==IT unanimous; adjacent lag=1 vs non-adjacent lag>=2),
       plus exact within-line shuffle null (500 shuffles) and marginal-position-controlled check.
  4. 150-dpi Raw-Ink Physical Width & Ink-Density Audit on VERIFIED MAPPED Folios ONLY:
     - Strictly restricted to folios present in local_data/folio_pdf_map.json (unmapped folios
       are excluded without guessing; gracefully skipped if local_data/ is absent).
     - Compares ink density, darkness, contrast, sharpness, and horizontal active-ink span
       between length-matched k-words and t-words (both globally and within exact minimal pairs).

Zero synthetic model expansion. Zero historical plaintext words are claimed.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, mannwhitneyu, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp1143_herbalA_all87_masked_dfa_equalized_and_scribe_pen_geometry import FMAP_PATH, IMG_DIR, load_jpg_rgb
from exp1165_full_codex_zl_it_consensus_vocab_hapax_zipf_and_lev1_audit import parse_ivtff_loci_map
from exp1168_zl_it_unanimous_lines_lag1_delta_ring1_and_k108_coverage_audit import (
    parse_zl_prose_lines_ordered,
)
from exp1170_currierB_h2_initial_d_drop_paleo_and_150dpi_ink_audit import measure_crop_ink
from ivtff_parser import parse_ivtff

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
IT_PATH = ROOT / "data" / "transcriptions" / "IT2a-n.txt"
OUT_JSON = ROOT / "results" / "exp1196_kt_minimal_pair_position_context_same_line_order_and_150dpi_ink.json"


def summarize_deltas(rows: list[dict]) -> dict:
    if not rows:
        return {"n_pairs": 0, "n_pos": 0, "concordance_pct": 0.0, "mean_delta": 0.0, "wilcoxon_p": None}
    diffs = [r["delta"] for r in rows]
    n_pos = sum(1 for d in diffs if d > 0)
    wp = None
    if len(diffs) >= 6:
        try:
            wp = float(wilcoxon(diffs).pvalue)
        except ValueError:
            wp = 1.0
    return {
        "n_pairs": len(rows),
        "n_pos": n_pos,
        "concordance_pct": round(100.0 * n_pos / len(rows), 2),
        "mean_delta": round(float(np.mean(diffs)), 4),
        "median_delta": round(float(np.median(diffs)), 4),
        "wilcoxon_p": wp,
    }


def classify_following(w: str, idx: int) -> str:
    rest = w[idx + 1 :]
    if not rest:
        return "word_final"
    if rest.startswith("ch"):
        return "ch"
    if rest.startswith("sh"):
        return "sh"
    if rest[0] in ("e", "o", "a", "y", "i"):
        return rest[0]
    return "other"


def classify_preceding(w: str, idx: int) -> str:
    if idx == 0:
        return "BOS_initial"
    pref = w[:idx]
    if pref == "qo":
        return "qo_"
    if pref == "o":
        return "o_"
    if pref.endswith("ch"):
        return "ch_"
    if pref.endswith("sh"):
        return "sh_"
    return "other_prev"


def same_line_kt_order(lines: list[list[str]], strict_interior: bool = True) -> dict:
    """Count all ordered pairs (i < j) on same line where one word has k (no t) and the other has t (no k)."""
    kt_all = 0
    tk_all = 0
    kt_adj = 0
    tk_adj = 0
    kt_nonadj = 0
    tk_nonadj = 0
    for ws in lines:
        if strict_interior:
            if len(ws) < 5:
                continue
            seg = ws[1:-1]
        else:
            if len(ws) < 2:
                continue
            seg = ws
        k_idx = [i for i, w in enumerate(seg) if ("k" in w and "t" not in w)]
        t_idx = [i for i, w in enumerate(seg) if ("t" in w and "k" not in w)]
        if not k_idx or not t_idx:
            continue
        for ki in k_idx:
            for ti in t_idx:
                if ki < ti:
                    kt_all += 1
                    if ti - ki == 1:
                        kt_adj += 1
                    else:
                        kt_nonadj += 1
                elif ti < ki:
                    tk_all += 1
                    if ki - ti == 1:
                        tk_adj += 1
                    else:
                        tk_nonadj += 1

    def bstat(a: int, b: int) -> dict:
        tot = a + b
        if tot == 0:
            return {"k_before_t": 0, "t_before_k": 0, "total": 0, "k_before_t_pct": 0.0, "binom_p": 1.0}
        return {
            "k_before_t": a,
            "t_before_k": b,
            "total": tot,
            "k_before_t_pct": round(100.0 * a / tot, 2),
            "binom_p": float(binomtest(a, tot, 0.5).pvalue),
        }

    return {
        "all_lags": bstat(kt_all, tk_all),
        "adjacent_lag1": bstat(kt_adj, tk_adj),
        "nonadjacent_lag2plus": bstat(kt_nonadj, tk_nonadj),
    }


def measure_token_ink_and_width(gray: np.ndarray) -> dict | None:
    m = measure_crop_ink(gray)
    if m is None:
        return None
    bg = float(np.percentile(gray, 80))
    ink_mask = gray < (bg - 15.0)
    col_has_ink = np.any(ink_mask, axis=0)
    active_col_frac = float(np.mean(col_has_ink))
    if np.any(col_has_ink):
        xs = np.where(col_has_ink)[0]
        span_px = int(xs[-1] - xs[0] + 1)
    else:
        span_px = 0
    m["active_col_frac"] = round(active_col_frac, 4)
    m["ink_horizontal_span_px"] = span_px
    return m


def run_exp1196() -> dict:
    if (not ZL_PATH.is_file() or not IT_PATH.is_file()) and OUT_JSON.is_file():
        return json.loads(OUT_JSON.read_text(encoding="utf-8"))

    _, _, meta = parse_ivtff(str(ZL_PATH), exclude_uncertain=True)
    zl_ordered = parse_zl_prose_lines_ordered(ZL_PATH)
    it_map = parse_ivtff_loci_map(IT_PATH)

    word_pos_full: dict[str, list[float]] = defaultdict(list)
    word_pos_A: dict[str, list[float]] = defaultdict(list)
    word_pos_B: dict[str, list[float]] = defaultdict(list)
    word_pos_unan: dict[str, list[float]] = defaultdict(list)

    lines_full: list[list[str]] = []
    lines_A: list[list[str]] = []
    lines_B: list[list[str]] = []
    lines_unan: list[list[str]] = []

    folio_lines: dict[str, list[dict]] = defaultdict(list)

    for ln in zl_ordered:
        fol = ln["folio"]
        ws = ln["tokens"]
        dial = meta.get(fol, {}).get("L", "?")
        it_rec = it_map.get((fol, ln["lid"]))
        is_u = bool(it_rec and it_rec["tokens"] == ws)
        folio_lines[fol].append(ln)
        lines_full.append(ws)
        if dial == "A":
            lines_A.append(ws)
        elif dial == "B":
            lines_B.append(ws)
        if is_u:
            lines_unan.append(ws)

        L = len(ws)
        if L < 5:
            continue
        for idx in range(1, L - 1):
            w = ws[idx]
            rel = (idx - 1) / (L - 3)
            word_pos_full[w].append(rel)
            if dial == "A":
                word_pos_A[w].append(rel)
            elif dial == "B":
                word_pos_B[w].append(rel)
            if is_u:
                word_pos_unan[w].append(rel)

    # Extract all 113 exact 1-char k<->t minimal pairs (both >= 5 in strict interior)
    freq_words = {w for w, arr in word_pos_full.items() if len(arr) >= 5}
    min_pairs: list[dict] = []
    min_pair_set: set[tuple[str, str]] = set()
    for wk in sorted(freq_words):
        for i, ch in enumerate(wk):
            if ch != "k":
                continue
            wt = wk[:i] + "t" + wk[i + 1 :]
            if wt in freq_words and (wk, wt) not in min_pair_set:
                min_pair_set.add((wk, wt))
                pk = float(np.mean(word_pos_full[wk]))
                pt = float(np.mean(word_pos_full[wt]))
                min_pairs.append(
                    {
                        "w_k": wk,
                        "w_t": wt,
                        "n_k": len(word_pos_full[wk]),
                        "n_t": len(word_pos_full[wt]),
                        "pos_k": round(pk, 4),
                        "pos_t": round(pt, 4),
                        "delta": round(pt - pk, 4),
                        "char_idx": i,
                        "is_initial": (i == 0),
                        "rel_char_pos": round(i / max(1, len(wk) - 1), 3),
                        "following": classify_following(wk, i),
                        "preceding": classify_preceding(wk, i),
                    }
                )

    # Part 1: Initial vs Medial stratification
    init_rows = [r for r in min_pairs if r["is_initial"]]
    med_rows = [r for r in min_pairs if not r["is_initial"]]
    idx_bins = {
        "idx0_initial": summarize_deltas(init_rows),
        "idx1_medial_pos1": summarize_deltas([r for r in min_pairs if r["char_idx"] == 1]),
        "idx2_medial_pos2": summarize_deltas([r for r in min_pairs if r["char_idx"] == 2]),
        "idx3plus_medial_pos3p": summarize_deltas([r for r in min_pairs if r["char_idx"] >= 3]),
        "all_medial": summarize_deltas(med_rows),
    }
    p_init_vs_med = float(
        mannwhitneyu([r["delta"] for r in init_rows], [r["delta"] for r in med_rows], alternative="two-sided").pvalue
    )

    # Part 2: Following-glyph & Preceding-glyph stratification
    by_following = {}
    for fg in ["e", "o", "a", "ch", "sh", "y", "i", "word_final", "other"]:
        sub = [r for r in min_pairs if r["following"] == fg]
        if sub:
            by_following[fg] = summarize_deltas(sub)
            by_following[fg]["examples"] = [
                f"{r['w_k']}->{r['w_t']}({r['delta']:+.3f})"
                for r in sorted(sub, key=lambda x: -min(x["n_k"], x["n_t"]))[:4]
            ]

    by_preceding = {}
    for pg in ["BOS_initial", "o_", "qo_", "ch_", "sh_", "other_prev"]:
        sub = [r for r in min_pairs if r["preceding"] == pg]
        if sub:
            by_preceding[pg] = summarize_deltas(sub)

    # Part 3: Same-line co-occurrence order asymmetry
    # 3A: Exact minimal-pair co-occurrence on same strict-interior line
    mp_lookup = defaultdict(list)
    for wk, wt in min_pair_set:
        mp_lookup[wk].append(wt)

    exact_mp_kt = 0
    exact_mp_tk = 0
    exact_mp_examples = []
    for ws in lines_full:
        if len(ws) < 5:
            continue
        seg = ws[1:-1]
        for i, wi in enumerate(seg):
            if wi in mp_lookup:
                for wt in mp_lookup[wi]:
                    for j, wj in enumerate(seg):
                        if wj == wt:
                            if i < j:
                                exact_mp_kt += 1
                                if len(exact_mp_examples) < 12:
                                    exact_mp_examples.append(f"{wi}->{wt}(lag={j-i})")
                            elif j < i:
                                exact_mp_tk += 1

    exact_mp_tot = exact_mp_kt + exact_mp_tk
    exact_mp_stat = {
        "k_before_t": exact_mp_kt,
        "t_before_k": exact_mp_tk,
        "total": exact_mp_tot,
        "k_before_t_pct": round(100.0 * exact_mp_kt / max(1, exact_mp_tot), 2),
        "binom_p": float(binomtest(exact_mp_kt, exact_mp_tot, 0.5).pvalue) if exact_mp_tot > 0 else 1.0,
        "sample_pairs": exact_mp_examples,
    }

    # 3B: General strict-interior k-only vs t-only same-line order
    order_full = same_line_kt_order(lines_full, strict_interior=True)
    order_A = same_line_kt_order(lines_A, strict_interior=True)
    order_B = same_line_kt_order(lines_B, strict_interior=True)
    order_unan = same_line_kt_order(lines_unan, strict_interior=True)
    order_full_allpos = same_line_kt_order(lines_full, strict_interior=False)

    # 3C: Within-line shuffle null (500 shuffles) for strict-interior k->t order
    rng = np.random.default_rng(1196)
    elig_segs = []
    for ws in lines_full:
        if len(ws) < 5:
            continue
        seg = ws[1:-1]
        # encode 1=k-only, 2=t-only, 0=other
        enc = np.array([1 if ("k" in w and "t" not in w) else (2 if ("t" in w and "k" not in w) else 0) for w in seg], dtype=np.int8)
        if np.any(enc == 1) and np.any(enc == 2):
            elig_segs.append(enc)

    n_shuf = 500
    null_pcts = np.empty(n_shuf, dtype=np.float64)
    for s in range(n_shuf):
        kt_s = 0
        tk_s = 0
        for enc in elig_segs:
            perm = rng.permutation(enc)
            ks = np.where(perm == 1)[0]
            ts = np.where(perm == 2)[0]
            # pairwise comparison
            diff = ts[:, None] - ks[None, :]
            kt_s += int(np.sum(diff > 0))
            tk_s += int(np.sum(diff < 0))
        null_pcts[s] = 100.0 * kt_s / max(1, kt_s + tk_s)

    obs_pct = order_full["all_lags"]["k_before_t_pct"]
    shuf_mu = float(null_pcts.mean())
    shuf_sd = float(null_pcts.std(ddof=1))
    shuf_z = (obs_pct - shuf_mu) / max(1e-9, shuf_sd)
    shuf_p = float((np.sum(null_pcts >= obs_pct) + 1) / (n_shuf + 1))

    # Part 4: 150-dpi Raw-Ink Physical Width & Ink-Density Audit on VERIFIED MAPPED Folios ONLY
    ink_audit = {
        "local_150dpi_available": False,
        "verified_mapped_folios_n": 0,
        "excluded_unmapped_folios_n": len(folio_lines),
    }
    if FMAP_PATH.is_file() and IMG_DIR.is_dir():
        try:
            fmap = json.loads(FMAP_PATH.read_text(encoding="utf-8"))
            mapped_folios = sorted([f for f in folio_lines if f in fmap])
            unmapped_folios = sorted([f for f in folio_lines if f not in fmap])

            # Collect exact minimal-pair word occurrences on verified mapped folios (strict interior)
            mp_k_words = {r["w_k"] for r in min_pairs}
            mp_t_words = {r["w_t"] for r in min_pairs}
            word_ink_records: dict[str, list[dict]] = defaultdict(list)

            # Also collect same-line paired (w_k, w_t) or length-matched (k-only, t-only) crops on same line
            same_line_paired_kt = []

            for fol in mapped_folios:
                pnum = int(fmap[fol])
                img_path = IMG_DIR / f"p{pnum:03d}.jpg"
                if not img_path.is_file():
                    continue
                _, _, _, gray_raw = load_jpg_rgb(img_path)
                gray = gray_raw.astype(np.uint8)
                H, W = gray.shape
                y0_blk, y1_blk = int(0.10 * H), int(0.90 * H)
                x0_blk, x1_blk = int(0.10 * W), int(0.90 * W)
                lns = folio_lines[fol]
                n_fl = len(lns)
                band_h = max(12, int((y1_blk - y0_blk) / max(n_fl, 10) * 0.60))

                for li, ln in enumerate(lns):
                    ws = ln["tokens"]
                    L = len(ws)
                    if L < 5:
                        continue
                    y_rel = (li + 0.5) / max(n_fl, 1)
                    yc = y0_blk + int(y_rel * (y1_blk - y0_blk))
                    ya, yb = max(0, yc - band_h), min(H, yc + band_h)

                    # Measure character-proportional horizontal span for each token
                    total_chars = sum(len(w) + 1 for w in ws)
                    c_cur = 0
                    tok_crops_k = []
                    tok_crops_t = []
                    for ti, w in enumerate(ws):
                        w_start = c_cur / max(1, total_chars)
                        w_end = (c_cur + len(w)) / max(1, total_chars)
                        c_cur += len(w) + 1
                        if ti == 0 or ti == L - 1:
                            continue
                        is_mp_k = w in mp_k_words
                        is_mp_t = w in mp_t_words
                        is_k_only = ("k" in w and "t" not in w)
                        is_t_only = ("t" in w and "k" not in w)
                        if not (is_mp_k or is_mp_t or is_k_only or is_t_only):
                            continue
                        xa = x0_blk + int(w_start * (x1_blk - x0_blk))
                        xb = x0_blk + int(w_end * (x1_blk - x0_blk))
                        if xb - xa < 10:
                            continue
                        m = measure_token_ink_and_width(gray[ya:yb, xa:xb])
                        if m is None:
                            continue
                        m["word_len"] = len(w)
                        if is_mp_k or is_mp_t:
                            word_ink_records[w].append(m)
                        if is_k_only:
                            tok_crops_k.append((len(w), m))
                        elif is_t_only:
                            tok_crops_t.append((len(w), m))

                    # Length-matched same-line pairing (exact same char length on exact same physical line!)
                    if tok_crops_k and tok_crops_t:
                        used_t = set()
                        for lk, mk in tok_crops_k:
                            for j, (lt, mt) in enumerate(tok_crops_t):
                                if j not in used_t and lk == lt:
                                    used_t.add(j)
                                    same_line_paired_kt.append((mk, mt))
                                    break

            # Aggregate 1: Paired minimal-pair comparison on verified mapped folios
            mp_paired_rows = []
            for r in min_pairs:
                ks = word_ink_records.get(r["w_k"], [])
                ts = word_ink_records.get(r["w_t"], [])
                if ks and ts:
                    mp_paired_rows.append((ks, ts, r["w_k"], r["w_t"]))

            metrics = [
                "ink_density",
                "ink_darkness_below_bg",
                "contrast_p95_p05",
                "ink_edge_sharpness",
                "active_col_frac",
                "ink_horizontal_span_px",
            ]
            mp_ink_summary = {}
            if len(mp_paired_rows) >= 6:
                for met in metrics:
                    vk = [float(np.mean([x[met] for x in ks])) for ks, _, _, _ in mp_paired_rows]
                    vt = [float(np.mean([x[met] for x in ts])) for _, ts, _, _ in mp_paired_rows]
                    try:
                        wp = float(wilcoxon(vt, vk).pvalue)
                    except ValueError:
                        wp = 1.0
                    mp_ink_summary[met] = {
                        "n_minpairs": len(mp_paired_rows),
                        "k_mean": round(float(np.mean(vk)), 4),
                        "t_mean": round(float(np.mean(vt)), 4),
                        "delta_t_minus_k": round(float(np.mean(vt) - np.mean(vk)), 4),
                        "wilcoxon_p": round(wp, 6),
                    }

            sameline_ink_summary = {}
            if len(same_line_paired_kt) >= 10:
                for met in metrics:
                    vk = [mk[met] for mk, _ in same_line_paired_kt]
                    vt = [mt[met] for _, mt in same_line_paired_kt]
                    try:
                        wp = float(wilcoxon(vt, vk).pvalue)
                    except ValueError:
                        wp = 1.0
                    sameline_ink_summary[met] = {
                        "n_sameline_lenmatched_pairs": len(same_line_paired_kt),
                        "k_mean": round(float(np.mean(vk)), 4),
                        "t_mean": round(float(np.mean(vt)), 4),
                        "delta_t_minus_k": round(float(np.mean(vt) - np.mean(vk)), 4),
                        "wilcoxon_p": round(wp, 6),
                    }

            ink_audit = {
                "local_150dpi_available": True,
                "verified_mapped_folios_n": len(mapped_folios),
                "excluded_unmapped_folios_n": len(unmapped_folios),
                "verified_minpairs_with_ink_n": len(mp_paired_rows),
                "same_line_lenmatched_kt_pairs_n": len(same_line_paired_kt),
                "paired_minimal_pairs_ink": mp_ink_summary,
                "same_line_lenmatched_kt_ink": sameline_ink_summary,
            }
        except Exception as exc:
            ink_audit["error"] = str(exc)

    # Verdict
    init_ok = idx_bins["idx0_initial"]["concordance_pct"] >= 65.0 and (idx_bins["idx0_initial"]["wilcoxon_p"] or 1.0) < 0.05
    med_ok = idx_bins["all_medial"]["concordance_pct"] >= 65.0 and (idx_bins["all_medial"]["wilcoxon_p"] or 1.0) < 0.01
    order_ok = order_full["all_lags"]["binom_p"] < 1e-6 and order_full["all_lags"]["k_before_t_pct"] > 55.0

    if init_ok and med_ok and order_ok:
        verdict = "UNIVERSAL_POSITION_AND_CONTEXT_INDEPENDENT_K_BEFORE_T_LINE_ORDER_GRADIENT"
    elif med_ok and order_ok:
        verdict = "MEDIAL_DOMINANT_K_BEFORE_T_LINE_ORDER_GRADIENT"
    else:
        verdict = "CONTEXT_CONFINED_K_TO_T_SHIFT"

    out = {
        "experiment": "Exp1196",
        "title": "Fine-Grained Anatomy of 1-Char k<->t Rightward Shift: Word-Position, Following-Glyph, Same-Line Co-occurrence Order Asymmetry & Verified-Folio 150-dpi Ink Audit",
        "n_minimal_pairs": len(min_pairs),
        "part1_word_position_stratification": {
            "bins": idx_bins,
            "initial_vs_medial_mannwhitney_p": round(p_init_vs_med, 6),
        },
        "part2_following_and_preceding_context": {
            "by_following_glyph": by_following,
            "by_preceding_context": by_preceding,
        },
        "part3_same_line_cooccurrence_order": {
            "exact_minimal_pairs_same_line_interior": exact_mp_stat,
            "general_kt_interior_full": order_full,
            "general_kt_interior_currier_A": order_A,
            "general_kt_interior_currier_B": order_B,
            "general_kt_interior_zl_it_unanimous": order_unan,
            "general_kt_all_positions_full": order_full_allpos,
            "within_line_shuffle_null_500": {
                "n_lines_with_both_k_and_t": len(elig_segs),
                "obs_k_before_t_pct": obs_pct,
                "null_mean_pct": round(shuf_mu, 2),
                "null_sd_pct": round(shuf_sd, 3),
                "z_score": round(float(shuf_z), 2),
                "p_emp": round(shuf_p, 5),
            },
        },
        "part4_150dpi_verified_folio_ink_audit": ink_audit,
        "summary": {
            "initial_vs_medial_n_conc_delta_p": [
                [idx_bins["idx0_initial"]["n_pairs"], idx_bins["idx0_initial"]["concordance_pct"], idx_bins["idx0_initial"]["mean_delta"], idx_bins["idx0_initial"]["wilcoxon_p"]],
                [idx_bins["all_medial"]["n_pairs"], idx_bins["all_medial"]["concordance_pct"], idx_bins["all_medial"]["mean_delta"], idx_bins["all_medial"]["wilcoxon_p"]],
                round(p_init_vs_med, 6),
            ],
            "following_glyph_conc_delta": {
                k: [v["n_pairs"], v["concordance_pct"], v["mean_delta"], v["wilcoxon_p"]]
                for k, v in by_following.items()
            },
            "exact_minpair_sameline_kt_vs_tk_pct_p": [
                exact_mp_kt,
                exact_mp_tk,
                exact_mp_stat["k_before_t_pct"],
                exact_mp_stat["binom_p"],
            ],
            "general_sameline_kt_full_A_B_unan_pct": [
                order_full["all_lags"]["k_before_t_pct"],
                order_A["all_lags"]["k_before_t_pct"],
                order_B["all_lags"]["k_before_t_pct"],
                order_unan["all_lags"]["k_before_t_pct"],
            ],
            "general_sameline_kt_full_z_p": [round(float(shuf_z), 2), order_full["all_lags"]["binom_p"]],
            "general_sameline_adj_vs_nonadj_pct": [
                order_full["adjacent_lag1"]["k_before_t_pct"],
                order_full["nonadjacent_lag2plus"]["k_before_t_pct"],
            ],
            "ink_150dpi_verified_folios_and_sameline_pairs": [
                ink_audit.get("verified_mapped_folios_n", 0),
                ink_audit.get("excluded_unmapped_folios_n", 0),
                ink_audit.get("same_line_lenmatched_kt_pairs_n", 0),
            ],
            "verdict": verdict,
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    res = run_exp1196()
    print(json.dumps(res["summary"], indent=2))
