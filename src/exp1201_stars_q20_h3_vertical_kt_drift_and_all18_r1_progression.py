#!/usr/bin/env python3
"""
Exp1201 — Dissection of the Stars Q20 / H3 Vertical Paragraph k/(k+t) Rise & All-18 R1 Prefix Vertical Progression.

Directly dissects the sole localized vertical drift found in Exp1198 (Stars Q20 k/(k+t) rising
0.5991 -> 0.6625, r=+0.1229, p=7.35e-5; Scribe H3 r=+0.1181, p=1.50e-4) vs stationary Balneo Q13 / H2,
with ZERO synthetic model expansion:
  1. Part 1 (k-Rate vs t-Rate Decomposition & Morphological Sub-Families):
     - Separates absolute k-word rate per 100 tokens vs t-word rate per 100 tokens across
       Early / Mid / Late body-only tertiles and continuous Spearman r vs y_rel.
     - Sub-decomposes into qok- vs qot-, ok- vs ot-, k-initial vs t-initial, ckh vs cth,
       and other_k vs other_t to pinpoint which exact lexical/morphological family drives the rise.
  2. Part 2 (All 18 R1 Prefixes Vertical Progression Audit — Stars Q20 vs Balneo Q13 & H3 vs H2):
     - Tracks all 18 R1 prefixes (from extract_volvelle_108 + strip_with_rings) vertically
       downward in body-only long paragraphs (>80 words) with BH-FDR q-values.
  3. Part 3 (Paragraph y_rel vs Physical Folio Vertical Position & P1 Startup-Transient Control):
     - Tests whether the Stars Q20 / H3 k/(k+t) rise is a true within-paragraph progression effect
       (surviving after excluding P1 as well as P0, and surviving when partialing out physical
       folio y-coordinate) or a top-of-folio / post-P0 transient.

Zero historical plaintext words are claimed.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp1157_clean31_prose_independent_labels_volvelle_dfa_and_reuse_audit import strip_with_rings
ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
IT_PATH = ROOT / "data" / "transcriptions" / "IT2a-n.txt"
from exp1168_zl_it_unanimous_lines_lag1_delta_ring1_and_k108_coverage_audit import parse_zl_prose_lines_ordered
from exp1178_c12_interior_positional_slot_syntax_vs_15c_latin import bh_fdr
from exp1194_currierB_ab_ba_oscillation_line_distance_and_vertical_alignment import map_b_section
from ivtff_parser import parse_ivtff

OUT_JSON = ROOT / "results" / "exp1201_stars_q20_h3_vertical_kt_drift_and_all18_r1_progression.json"


def classify_kt_family(w: str) -> str | None:
    has_k = "k" in w
    has_t = "t" in w
    if has_k and has_t:
        return "both_kt"
    if not (has_k or has_t):
        return None
    if has_k:
        if w.startswith("qok"):
            return "qok_fam"
        if w.startswith("ok"):
            return "ok_fam"
        if w.startswith("k"):
            return "k_init"
        if "ckh" in w:
            return "ckh_med"
        return "other_k"
    else:
        if w.startswith("qot"):
            return "qot_fam"
        if w.startswith("ot"):
            return "ot_fam"
        if w.startswith("t"):
            return "t_init"
        if "cth" in w:
            return "cth_med"
        return "other_t"


def extract_currierB_paragraphs(zl_ordered: list[dict], meta: dict) -> list[dict]:
    """Group Currier B prose lines into paragraphs with folio vertical position metadata."""
    folio_lines: dict[str, list[dict]] = defaultdict(list)
    for ln in zl_ordered:
        fol = ln["folio"]
        if meta.get(fol, {}).get("L") == "B":
            ws = [w for w in ln["tokens"] if w]
            if ws:
                folio_lines[fol].append(ln)

    paras = []
    for fol, lns in folio_lines.items():
        n_fl = len(lns)
        hand = meta.get(fol, {}).get("H", "?")
        scribe = "H2" if hand == "2" else ("H3" if hand == "3" else "Other")
        cur_para = []
        cur_pid = None
        for idx, ln in enumerate(lns):
            folio_y = idx / max(1, n_fl - 1)
            pid = ln["para_id"]
            if cur_para and pid != cur_pid:
                paras.append(cur_para)
                cur_para = []
            cur_pid = pid
            cur_para.append({
                "folio": fol,
                "section": map_b_section(meta.get(fol, {}).get("I", "")),
                "scribe": scribe,
                "folio_y": folio_y,
                "is_p0": (ln["tag"] == "@P0"),
                "tokens": [w for w in ln["tokens"] if w],
            })
        if cur_para:
            paras.append(cur_para)

    out = []
    for p in paras:
        total_w = sum(len(x["tokens"]) for x in p)
        out.append({
            "folio": p[0]["folio"],
            "section": p[0]["section"],
            "scribe": p[0]["scribe"],
            "total_words": total_w,
            "lines": p,
        })
    return out


def analyze_group_progression(
    paras: list[dict],
    r1_bank: list[str],
    r3_bank: list[str],
    skip_first_n_lines: int = 1,
) -> dict:
    """
    Analyze vertical progression across body lines (skipping P0 by default; skip_first_n_lines=2 also skips P1).
    """
    fams = ["qok_fam", "qot_fam", "ok_fam", "ot_fam", "k_init", "t_init", "ckh_med", "cth_med", "other_k", "other_t"]
    # Line-level arrays for continuous Spearman r vs y_rel
    y_rels = []
    folio_ys = []
    line_k_char_rate = []
    line_t_char_rate = []
    line_kt_ratio = []
    line_k_word_rate = []
    line_t_word_rate = []
    line_fam_rates = {f: [] for f in fams}
    line_r1_rates = {r1: [] for r1 in r1_bank}

    # Paragraph-level Early / Mid / Late tertiles
    para_tertiles = {
        "k_over_kt_char": ([], [], []),
        "k_word_per100": ([], [], []),
        "t_word_per100": ([], [], []),
        **{f: ([], [], []) for f in fams},
        **{f"R1_{r1}": ([], [], []) for r1 in r1_bank},
    }

    word_early = Counter()
    word_late = Counter()
    tot_early = 0
    tot_late = 0
    n_paras_used = 0

    for p in paras:
        body = p["lines"][skip_first_n_lines:]
        nL = len(body)
        if nL < 3:
            continue
        n_paras_used += 1
        # Tertile boundaries
        b1 = nL // 3
        b2 = (2 * nL) // 3
        tert_slices = [body[:b1], body[b1:b2], body[b2:]]

        for ti, sl in enumerate(tert_slices):
            toks = [w for ln in sl for w in ln["tokens"]]
            nt = len(toks)
            if nt == 0:
                continue
            kc = sum(w.count("k") for w in toks)
            tc = sum(w.count("t") for w in toks)
            kw = sum(1 for w in toks if "k" in w and "t" not in w)
            tw = sum(1 for w in toks if "t" in w and "k" not in w)
            para_tertiles["k_over_kt_char"][ti].append(kc / max(1, kc + tc))
            para_tertiles["k_word_per100"][ti].append(100.0 * kw / nt)
            para_tertiles["t_word_per100"][ti].append(100.0 * tw / nt)

            fc = Counter(classify_kt_family(w) for w in toks)
            for f in fams:
                para_tertiles[f][ti].append(100.0 * fc[f] / nt)

            r1c = Counter()
            for w in toks:
                r1, _, _ = strip_with_rings(w, r1_bank, r3_bank)
                if r1:
                    r1c[r1] += 1
            for r1 in r1_bank:
                para_tertiles[f"R1_{r1}"][ti].append(100.0 * r1c[r1] / nt)

            if ti == 0:
                word_early.update(toks)
                tot_early += nt
            elif ti == 2:
                word_late.update(toks)
                tot_late += nt

        # Continuous line-level measurements
        for li, ln in enumerate(body):
            ws = ln["tokens"]
            nt = len(ws)
            if nt == 0:
                continue
            yr = li / max(1, nL - 1)
            y_rels.append(yr)
            folio_ys.append(ln["folio_y"])
            kc = sum(w.count("k") for w in ws)
            tc = sum(w.count("t") for w in ws)
            kw = sum(1 for w in ws if "k" in w and "t" not in w)
            tw = sum(1 for w in ws if "t" in w and "k" not in w)
            line_k_char_rate.append(100.0 * kc / nt)
            line_t_char_rate.append(100.0 * tc / nt)
            line_kt_ratio.append(kc / (kc + tc) if (kc + tc) > 0 else np.nan)
            line_k_word_rate.append(100.0 * kw / nt)
            line_t_word_rate.append(100.0 * tw / nt)
            fc = Counter(classify_kt_family(w) for w in ws)
            for f in fams:
                line_fam_rates[f].append(100.0 * fc[f] / nt)
            r1c = Counter()
            for w in ws:
                r1, _, _ = strip_with_rings(w, r1_bank, r3_bank)
                if r1:
                    r1c[r1] += 1
            for r1 in r1_bank:
                line_r1_rates[r1].append(100.0 * r1c[r1] / nt)

    def pack_metric(key: str, line_vals: list[float]) -> dict:
        e, m, l = para_tertiles[key]
        arr_y = np.array(y_rels, dtype=np.float64)
        arr_v = np.array(line_vals, dtype=np.float64)
        valid = np.isfinite(arr_v)
        sr = spearmanr(arr_y[valid], arr_v[valid]) if np.sum(valid) >= 10 else None
        try:
            wp = float(wilcoxon(l, e).pvalue) if len(e) >= 6 and len(e) == len(l) else 1.0
        except Exception:
            wp = 1.0
        return {
            "early": round(float(np.mean(e)), 4) if e else 0.0,
            "mid": round(float(np.mean(m)), 4) if m else 0.0,
            "late": round(float(np.mean(l)), 4) if l else 0.0,
            "delta_late_minus_early": round(float(np.mean(l) - np.mean(e)), 4) if e and l else 0.0,
            "wilcoxon_p": round(wp, 6),
            "spearman_r": round(float(sr.statistic), 4) if sr is not None and np.isfinite(sr.statistic) else 0.0,
            "spearman_p": float(sr.pvalue) if sr is not None and np.isfinite(sr.pvalue) else 1.0,
        }

    core = {
        "k_over_kt_char": pack_metric("k_over_kt_char", line_kt_ratio),
        "k_word_per100": pack_metric("k_word_per100", line_k_word_rate),
        "t_word_per100": pack_metric("t_word_per100", line_t_word_rate),
    }

    fam_res = {f: pack_metric(f, line_fam_rates[f]) for f in fams}
    fam_q = bh_fdr([fam_res[f]["spearman_p"] for f in fams])
    for f, q in zip(fams, fam_q):
        fam_res[f]["spearman_q_fdr"] = round(float(q), 6)

    r1_res = {r1: pack_metric(f"R1_{r1}", line_r1_rates[r1]) for r1 in r1_bank}
    r1_q = bh_fdr([r1_res[r1]["spearman_p"] for r1 in r1_bank])
    for r1, q in zip(r1_bank, r1_q):
        r1_res[r1]["spearman_q_fdr"] = round(float(q), 6)

    # Partial check: folio_y vs k/(k+t) AND partial correlation of y_rel controlling for folio_y
    arr_y = np.array(y_rels, dtype=np.float64)
    arr_fy = np.array(folio_ys, dtype=np.float64)
    arr_kt = np.array(line_kt_ratio, dtype=np.float64)
    valid = np.isfinite(arr_kt)
    r_folio_y = spearmanr(arr_fy[valid], arr_kt[valid]) if np.sum(valid) >= 10 else None
    # Residualize both y_rel and k/(k+t) on folio_y (OLS) to compute partial correlation
    if np.sum(valid) >= 15:
        fy_v = arr_fy[valid]
        yr_v = arr_y[valid]
        kt_v = arr_kt[valid]
        X = np.column_stack([np.ones_like(fy_v), fy_v])
        yr_res = yr_v - X @ np.linalg.lstsq(X, yr_v, rcond=None)[0]
        kt_res = kt_v - X @ np.linalg.lstsq(X, kt_v, rcond=None)[0]
        pr_yr = spearmanr(yr_res, kt_res)
        partial_yrel_ctrl_folioy = {
            "partial_spearman_r": round(float(pr_yr.statistic), 4),
            "partial_p": float(pr_yr.pvalue),
        }
    else:
        partial_yrel_ctrl_folioy = {"partial_spearman_r": 0.0, "partial_p": 1.0}

    # Top shifting individual k/t words (Early vs Late rate per 1,000 tokens)
    kt_words = sorted({w for w in (set(word_early) | set(word_late)) if ("k" in w) ^ ("t" in w)})
    word_shifts = []
    for w in kt_words:
        tot_w = word_early[w] + word_late[w]
        if tot_w < 8:
            continue
        re = 1000.0 * word_early[w] / max(1, tot_early)
        rl = 1000.0 * word_late[w] / max(1, tot_late)
        word_shifts.append({
            "word": w,
            "type": "k" if "k" in w else "t",
            "early_n": word_early[w],
            "late_n": word_late[w],
            "early_per1k": round(re, 2),
            "late_per1k": round(rl, 2),
            "delta_per1k": round(rl - re, 2),
        })
    top_risers = sorted(word_shifts, key=lambda x: -x["delta_per1k"])[:8]
    top_fallers = sorted(word_shifts, key=lambda x: x["delta_per1k"])[:8]

    return {
        "n_paragraphs": n_paras_used,
        "n_body_lines": len(y_rels),
        "skip_first_n_lines": skip_first_n_lines,
        "core_kt_rates": core,
        "kt_subfamilies": fam_res,
        "all18_r1_prefixes": r1_res,
        "n_r1_fdr_sig": sum(1 for r1 in r1_bank if r1_res[r1]["spearman_q_fdr"] < 0.05),
        "folio_y_vs_kt": {
            "spearman_r": round(float(r_folio_y.statistic), 4) if r_folio_y is not None else 0.0,
            "spearman_p": float(r_folio_y.pvalue) if r_folio_y is not None else 1.0,
        },
        "partial_yrel_controlling_folio_y": partial_yrel_ctrl_folioy,
        "top_kt_word_risers": top_risers,
        "top_kt_word_fallers": top_fallers,
    }


def run_exp1201() -> dict:
    if OUT_JSON.is_file() and not ZL_PATH.is_file():
        return json.loads(OUT_JSON.read_text(encoding="utf-8"))

    _, _, meta = parse_ivtff(str(ZL_PATH), exclude_uncertain=True)
    zl_ordered = parse_zl_prose_lines_ordered(ZL_PATH)
    all_toks = [w for ln in zl_ordered for w in ln["tokens"] if w]
    r1_raw, _, r3_raw, _ = extract_volvelle_108(all_toks, 18, 72, 18)
    r1_bank = sorted([x for x in r1_raw if x], key=len, reverse=True)
    r3_bank = sorted([x for x in r3_raw if x], key=len, reverse=True)
    all_b_paras = extract_currierB_paragraphs(zl_ordered, meta)
    long_b_paras = [p for p in all_b_paras if p["total_words"] > 80]

    stars_long = [p for p in long_b_paras if p["section"] == "Stars_Q20"]
    balneo_long = [p for p in long_b_paras if p["section"] == "Balneo_Q13"]
    h3_long = [p for p in long_b_paras if p["scribe"] == "H3"]
    h2_long = [p for p in long_b_paras if p["scribe"] == "H2"]
    stars_all_ge5 = [p for p in all_b_paras if p["section"] == "Stars_Q20" and len(p["lines"]) >= 5]

    part1_2_body_excl_p0 = {
        "Stars_Q20_Long_ExclP0": analyze_group_progression(stars_long, r1_bank, r3_bank, skip_first_n_lines=1),
        "Balneo_Q13_Long_ExclP0": analyze_group_progression(balneo_long, r1_bank, r3_bank, skip_first_n_lines=1),
        "Scribe_H3_Long_ExclP0": analyze_group_progression(h3_long, r1_bank, r3_bank, skip_first_n_lines=1),
        "Scribe_H2_Long_ExclP0": analyze_group_progression(h2_long, r1_bank, r3_bank, skip_first_n_lines=1),
        "Currier_B_Long_All_ExclP0": analyze_group_progression(long_b_paras, r1_bank, r3_bank, skip_first_n_lines=1),
        "Stars_Q20_AllGe5Lines_ExclP0": analyze_group_progression(stars_all_ge5, r1_bank, r3_bank, skip_first_n_lines=1),
    }

    # Part 3: Exclude BOTH P0 and P1 (startup-transient test)
    part3_excl_p0_p1 = {
        "Stars_Q20_Long_ExclP0P1": analyze_group_progression(stars_long, r1_bank, r3_bank, skip_first_n_lines=2),
        "Scribe_H3_Long_ExclP0P1": analyze_group_progression(h3_long, r1_bank, r3_bank, skip_first_n_lines=2),
    }

    sq = part1_2_body_excl_p0["Stars_Q20_Long_ExclP0"]
    bq = part1_2_body_excl_p0["Balneo_Q13_Long_ExclP0"]
    sq_p0p1 = part3_excl_p0_p1["Stars_Q20_Long_ExclP0P1"]

    sig_fams_sq = [
        (f, sq["kt_subfamilies"][f]["spearman_r"], sq["kt_subfamilies"][f]["spearman_q_fdr"])
        for f in sq["kt_subfamilies"]
        if sq["kt_subfamilies"][f]["spearman_q_fdr"] < 0.05
    ]
    sig_r1_sq = [
        (r1, sq["all18_r1_prefixes"][r1]["spearman_r"], sq["all18_r1_prefixes"][r1]["spearman_q_fdr"])
        for r1 in r1_bank
        if sq["all18_r1_prefixes"][r1]["spearman_q_fdr"] < 0.05
    ]

    result = {
        "experiment": "Exp1201",
        "title": "Dissection of the Stars Q20 / H3 Vertical Paragraph k/(k+t) Rise & All-18 R1 Prefix Vertical Progression",
        "part1_2_body_only_progression": part1_2_body_excl_p0,
        "part3_p0_p1_startup_transient_control": part3_excl_p0_p1,
        "summary": {
            "stars_q20_k_word_rate_early_late_r_p": [
                sq["core_kt_rates"]["k_word_per100"]["early"],
                sq["core_kt_rates"]["k_word_per100"]["late"],
                sq["core_kt_rates"]["k_word_per100"]["spearman_r"],
                sq["core_kt_rates"]["k_word_per100"]["spearman_p"],
            ],
            "stars_q20_t_word_rate_early_late_r_p": [
                sq["core_kt_rates"]["t_word_per100"]["early"],
                sq["core_kt_rates"]["t_word_per100"]["late"],
                sq["core_kt_rates"]["t_word_per100"]["spearman_r"],
                sq["core_kt_rates"]["t_word_per100"]["spearman_p"],
            ],
            "balneo_q13_k_vs_t_word_rate_r_p": [
                bq["core_kt_rates"]["k_word_per100"]["spearman_r"],
                bq["core_kt_rates"]["k_word_per100"]["spearman_p"],
                bq["core_kt_rates"]["t_word_per100"]["spearman_r"],
                bq["core_kt_rates"]["t_word_per100"]["spearman_p"],
            ],
            "stars_q20_fdr_sig_kt_subfamilies": sig_fams_sq,
            "stars_q20_fdr_sig_r1_prefixes": sig_r1_sq,
            "stars_q20_partial_yrel_ctrl_folio_y": sq["partial_yrel_controlling_folio_y"],
            "stars_q20_excl_p0_p1_kt_r_p": [
                sq_p0p1["core_kt_rates"]["k_over_kt_char"]["spearman_r"],
                sq_p0p1["core_kt_rates"]["k_over_kt_char"]["spearman_p"],
            ],
            "verdict": "STARS_Q20_H3_VERTICAL_KT_DRIFT_DISSECTED",
        },
        "historical_plaintext_words_claimed": 0,
    }

    OUT_JSON.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    res = run_exp1201()
    print(json.dumps(res["summary"], indent=2))
