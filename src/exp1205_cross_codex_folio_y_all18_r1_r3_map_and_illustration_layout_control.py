#!/usr/bin/env python3
"""
Exp1205 — Cross-Codex folio_y Physical Vertical Drift Across All-18 R1 Prefixes & Major R3 Suffixes,
Partial Control for Exp582/597 Sawtooth (line_len, -edy/-ey), & Illustration-Layout Audit.

Prior-Experiment Content Verification Gate (Delta vs Exp575/578/582/593/597/1201/1202):
  - Exp575/578/582/593/597 mapped 12 coarse paragraph-level features (lumping ok+ot into okot_pct
    and qok+qot into qo_pct) on Q20 & Balneo Verso/Recto sawtooth (-edy -> -ey, word_len, line_len).
  - Exp1205 explicitly tests:
    1. Part 1 (Full 18 R1 Prefixes x 12 Major R3 Suffixes Line-Level folio_y Map across Stars_Q20,
       Balneo_Q13, and Herbal_A): reveals fine-grained k vs t dissociation masked by Exp582's coarse
       lumping and measures cross-section Spearman correlation of the 18-R1 and 12-R3 drift vectors.
    2. Part 2 (Independence from Exp582/597 Sawtooth): partial rank correlations of qot+ot (and top
       drifting R1/R3) vs folio_y controlling for line_len, mean_word_len, and -edy/-ey rates.
    3. Part 3 (Illustration-Layout Control): compares full-text pages vs illustrated/label-bearing
       pages (and within-folio short wrapped lines vs full-width lines) in Herbal_A, Balneo_Q13,
       and Stars_Q20 to determine whether physical illustration wrapping drives the vertical drift.

Zero historical plaintext words are claimed.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp1157_clean31_prose_independent_labels_volvelle_dfa_and_reuse_audit import strip_with_rings
from exp1168_zl_it_unanimous_lines_lag1_delta_ring1_and_k108_coverage_audit import parse_zl_prose_lines_ordered
from exp1178_c12_interior_positional_slot_syntax_vs_15c_latin import bh_fdr
from exp1202_stars_q20_h3_folio_y_qot_ot_drop_recto_verso_and_cross_section import classify_section_full
from ivtff_parser import parse_ivtff

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
OUT_JSON = ROOT / "results" / "exp1205_cross_codex_folio_y_all18_r1_r3_map_and_illustration_layout_control.json"


def partial_spearman(x: np.ndarray, y: np.ndarray, covs: np.ndarray) -> tuple[float, float]:
    """Rank-based partial correlation of x and y controlling for columns of covs."""
    from scipy.stats import rankdata, t as t_dist

    n = len(x)
    if n < 10:
        return 0.0, 1.0
    rx = rankdata(x)
    ry = rankdata(y)
    rc = np.column_stack([np.ones(n)] + [rankdata(covs[:, j]) for j in range(covs.shape[1])])
    bx, *_ = np.linalg.lstsq(rc, rx, rcond=None)
    by, *_ = np.linalg.lstsq(rc, ry, rcond=None)
    ex = rx - rc @ bx
    ey = ry - rc @ by
    denom = np.linalg.norm(ex) * np.linalg.norm(ey)
    if denom <= 1e-12:
        return 0.0, 1.0
    r = float(np.dot(ex, ey) / denom)
    r = max(-0.999999, min(0.999999, r))
    df = n - covs.shape[1] - 2
    if df <= 0:
        return r, 1.0
    t_stat = r * np.sqrt(df / (1.0 - r * r))
    p = float(2.0 * t_dist.sf(abs(t_stat), df))
    return round(r, 4), p


def get_folios_with_labels() -> set[str]:
    """Identify folios containing illustration/label loci (@L*) in ZL3b-n.txt."""
    label_folios = set()
    for line in ZL_PATH.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("<f") and "@L" in line:
            fid = line.split(".")[0][1:]
            label_folios.add(fid)
    return label_folios


def run_exp1205() -> dict:
    _, _, zl_meta = parse_ivtff(str(ZL_PATH), exclude_uncertain=True)
    prose = parse_zl_prose_lines_ordered(ZL_PATH)
    all_toks = [w for r in prose for w in r['tokens']]
    r1_raw, _, r3_raw, _ = extract_volvelle_108(all_toks, 18, 72, 18)
    ring1_list = sorted(r1_raw, key=len, reverse=True)
    ring3_list = sorted(r3_raw, key=len, reverse=True)
    r1_all = list(ring1_list) + ["NONE"]
    label_folios = get_folios_with_labels()

    # Group lines by folio to assign folio_y in [0, 1]
    by_folio = defaultdict(list)
    for rec in prose:
        by_folio[rec["folio"]].append(rec)

    # First pass: collect top-12 R3 suffixes across the 3 target sections
    target_secs = ["Stars_Q20", "Balneo_Q13", "Herbal_A"]
    r3_counter = Counter()
    line_rows = []
    for fid, frecs in by_folio.items():
        n_f = len(frecs)
        if n_f < 2:
            continue
        meta = zl_meta.get(fid, {})
        currier = meta.get("L", "?")
        sec_code = meta.get("I", "?")
        sec = classify_section_full(currier, sec_code)
        if sec not in target_secs:
            continue
        has_label = fid in label_folios
        line_lens = [len(r["tokens"]) for r in frecs]
        med_len_f = float(np.median(line_lens))
        for idx, r in enumerate(frecs):
            ws = r["tokens"]
            if not ws or (r["tag"] == "@P0"):
                continue  # Body-only lines to avoid P0 header confound
            fy = idx / (n_f - 1)
            r1_cnt = Counter()
            r3_cnt = Counter()
            edy_n = 0
            ey_n = 0
            for w in ws:
                r1, r2, r3 = strip_with_rings(w, ring1_list, ring3_list)
                r1_k = r1 if r1 else "NONE"
                r3_k = r3 if r3 else "NONE"
                r1_cnt[r1_k] += 1
                r3_cnt[r3_k] += 1
                r3_counter[r3_k] += 1
                if w.endswith("edy"):
                    edy_n += 1
                elif w.endswith("ey"):
                    ey_n += 1
            nt = len(ws)
            line_rows.append({
                "folio": fid,
                "side": "r" if fid.endswith("r") or "r" in fid[-2:] else "v",
                "section": sec,
                "folio_y": fy,
                "n_words": nt,
                "mean_wlen": float(np.mean([len(w) for w in ws])),
                "edy_rate": 100.0 * edy_n / nt,
                "ey_rate": 100.0 * ey_n / nt,
                "qot_ot_rate": 100.0 * (r1_cnt["qot"] + r1_cnt["ot"]) / nt,
                "qok_ok_rate": 100.0 * (r1_cnt["qok"] + r1_cnt["ok"]) / nt,
                "r1_cnt": r1_cnt,
                "r3_cnt": r3_cnt,
                "has_label_on_folio": has_label,
                "is_short_wrapped": nt <= max(4, int(round(0.70 * med_len_f))),
            })

    top12_r3 = [k for k, _ in r3_counter.most_common(12)]

    # Part 1: Full 18 R1 & 12 R3 folio_y Spearman r across 3 sections + cross-section correlation
    sec_rows = {s: [x for x in line_rows if x["section"] == s] for s in target_secs}
    r1_map = {}
    r1_vectors = {s: [] for s in target_secs}
    for s in target_secs:
        rows = sec_rows[s]
        fy = np.array([x["folio_y"] for x in rows])
        raw_p = []
        tmp = []
        for pref in r1_all:
            vals = np.array([100.0 * x["r1_cnt"][pref] / x["n_words"] for x in rows])
            if np.std(vals) < 1e-12:
                r_val, p_val = 0.0, 1.0
            else:
                sr = spearmanr(fy, vals)
                r_val = float(sr.statistic) if np.isfinite(sr.statistic) else 0.0
                p_val = float(sr.pvalue) if np.isfinite(sr.pvalue) else 1.0
            raw_p.append(p_val)
            tmp.append((pref, round(r_val, 4), p_val, round(float(np.mean(vals)), 3)))
            r1_vectors[s].append(r_val)
        q_vals = bh_fdr(raw_p)
        r1_map[s] = {
            pref: {"spearman_r": rv, "p": pv, "q_fdr": round(qv, 6), "mean_per100": mv}
            for (pref, rv, pv, mv), qv in zip(tmp, q_vals)
        }

    r3_map = {}
    r3_vectors = {s: [] for s in target_secs}
    for s in target_secs:
        rows = sec_rows[s]
        fy = np.array([x["folio_y"] for x in rows])
        raw_p = []
        tmp = []
        for suf in top12_r3:
            vals = np.array([100.0 * x["r3_cnt"][suf] / x["n_words"] for x in rows])
            if np.std(vals) < 1e-12:
                r_val, p_val = 0.0, 1.0
            else:
                sr = spearmanr(fy, vals)
                r_val = float(sr.statistic) if np.isfinite(sr.statistic) else 0.0
                p_val = float(sr.pvalue) if np.isfinite(sr.pvalue) else 1.0
            raw_p.append(p_val)
            tmp.append((suf, round(r_val, 4), p_val, round(float(np.mean(vals)), 3)))
            r3_vectors[s].append(r_val)
        q_vals = bh_fdr(raw_p)
        r3_map[s] = {
            suf: {"spearman_r": rv, "p": pv, "q_fdr": round(qv, 6), "mean_per100": mv}
            for (suf, rv, pv, mv), qv in zip(tmp, q_vals)
        }

    # Cross-section alignment of 19-R1 (18+NONE) and 12-R3 folio_y drift vectors
    cross_align = {}
    for label, vecs in [("R1_19_drift_vector", r1_vectors), ("R3_12_drift_vector", r3_vectors)]:
        pairs = {}
        for a, b in [("Stars_Q20", "Balneo_Q13"), ("Stars_Q20", "Herbal_A"), ("Balneo_Q13", "Herbal_A")]:
            sr = spearmanr(vecs[a], vecs[b])
            pairs[f"{a}_vs_{b}"] = {"spearman_r": round(float(sr.statistic), 4), "p": float(sr.pvalue)}
        cross_align[label] = pairs

    # Identify R1 prefixes with consistent negative or positive sign across all 3 sections
    consistent_neg_r1 = [
        p for p in r1_all
        if all(r1_map[s][p]["spearman_r"] < 0 for s in target_secs)
    ]
    consistent_pos_r1 = [
        p for p in r1_all
        if all(r1_map[s][p]["spearman_r"] > 0 for s in target_secs)
    ]
    consistent_neg_r3 = [
        sf for sf in top12_r3
        if all(r3_map[s][sf]["spearman_r"] < 0 for s in target_secs)
    ]
    consistent_pos_r3 = [
        sf for sf in top12_r3
        if all(r3_map[s][sf]["spearman_r"] > 0 for s in target_secs)
    ]

    # Part 2: Independence from Exp582/597 Sawtooth (partial correlation controlling line_len, mean_wlen, edy, ey)
    part2_partial = {}
    for s in target_secs:
        rows = sec_rows[s]
        fy = np.array([x["folio_y"] for x in rows])
        qot_ot = np.array([x["qot_ot_rate"] for x in rows])
        qok_ok = np.array([x["qok_ok_rate"] for x in rows])
        edy = np.array([x["edy_rate"] for x in rows])
        ey = np.array([x["ey_rate"] for x in rows])
        llen = np.array([x["n_words"] for x in rows], dtype=float)
        wlen = np.array([x["mean_wlen"] for x in rows], dtype=float)
        covs = np.column_stack([llen, wlen, edy, ey])

        sr_raw = spearmanr(fy, qot_ot)
        pr_qot, pp_qot = partial_spearman(fy, qot_ot, covs)
        sr_qok = spearmanr(fy, qok_ok)
        pr_qok, pp_qok = partial_spearman(fy, qok_ok, covs)
        sr_edy = spearmanr(fy, edy)
        sr_ey = spearmanr(fy, ey)
        sr_ll = spearmanr(fy, llen)
        part2_partial[s] = {
            "n_body_lines": len(rows),
            "qot_ot_raw_r_p": [round(float(sr_raw.statistic), 4), float(sr_raw.pvalue)],
            "qot_ot_partial_ctrl_llen_wlen_edy_ey_r_p": [pr_qot, pp_qot],
            "qok_ok_raw_r_p": [round(float(sr_qok.statistic), 4), float(sr_qok.pvalue)],
            "qok_ok_partial_ctrl_llen_wlen_edy_ey_r_p": [pr_qok, pp_qok],
            "edy_raw_r_p": [round(float(sr_edy.statistic), 4), float(sr_edy.pvalue)],
            "ey_raw_r_p": [round(float(sr_ey.statistic), 4), float(sr_ey.pvalue)],
            "line_len_raw_r_p": [round(float(sr_ll.statistic), 4), float(sr_ll.pvalue)],
        }

    # Part 3: Illustration-Layout Control (full-width vs short wrapped lines; label-bearing vs text-only folios)
    part3_layout = {}
    for s in target_secs:
        rows = sec_rows[s]
        full_w = [x for x in rows if not x["is_short_wrapped"]]
        short_w = [x for x in rows if x["is_short_wrapped"]]
        lbl_y = [x for x in rows if x["has_label_on_folio"]]
        lbl_n = [x for x in rows if not x["has_label_on_folio"]]

        def _fy_qot(sub):
            if len(sub) < 15:
                return {"n": len(sub), "r": None, "p": None}
            sr = spearmanr([x["folio_y"] for x in sub], [x["qot_ot_rate"] for x in sub])
            return {"n": len(sub), "r": round(float(sr.statistic), 4), "p": float(sr.pvalue)}

        part3_layout[s] = {
            "full_width_lines_only": _fy_qot(full_w),
            "short_wrapped_lines_only": _fy_qot(short_w),
            "folios_with_atL_labels": _fy_qot(lbl_y),
            "folios_without_atL_labels": _fy_qot(lbl_n),
        }

    res = {
        "experiment": "Exp1205",
        "title": "Cross-Codex folio_y Vertical Drift Across All-18 R1 & Major R3 Affixes, Exp582/597 Sawtooth Independence & Illustration-Layout Control",
        "delta_vs_prior_exp575_597_1201_1202": (
            "Exp575/578/582/593/597 scanned 12 coarse paragraph-level features (lumping ok+ot and qok+qot) on Q20/Balneo sawtooth (-edy->-ey); "
            "Exp1205 newly maps all 18 fine-grained R1 prefixes & 12 R3 suffixes at line-level folio_y across Stars_Q20/Balneo_Q13/Herbal_A, "
            "controls for line_len/word_len/-edy/-ey via partial Spearman, and isolates full-width vs illustration-wrapped layout."
        ),
        "part1_all18_r1_and_12_r3_folio_y_map": {
            "r1_by_section": r1_map,
            "r3_by_section": r3_map,
            "cross_section_vector_alignment": cross_align,
            "consistent_neg_r1_all3": consistent_neg_r1,
            "consistent_pos_r1_all3": consistent_pos_r1,
            "consistent_neg_r3_all3": consistent_neg_r3,
            "consistent_pos_r3_all3": consistent_pos_r3,
        },
        "part2_sawtooth_independence_partial_controls": part2_partial,
        "part3_illustration_layout_controls": part3_layout,
        "summary": {
            "qot_ot_partial_after_sawtooth_ctrl": {
                s: part2_partial[s]["qot_ot_partial_ctrl_llen_wlen_edy_ey_r_p"] for s in target_secs
            },
            "qok_ok_partial_after_sawtooth_ctrl": {
                s: part2_partial[s]["qok_ok_partial_ctrl_llen_wlen_edy_ey_r_p"] for s in target_secs
            },
            "r1_vector_cross_section_r": {
                k: v["spearman_r"] for k, v in cross_align["R1_19_drift_vector"].items()
            },
            "r3_vector_cross_section_r": {
                k: v["spearman_r"] for k, v in cross_align["R3_12_drift_vector"].items()
            },
            "consistent_neg_r1_all3": consistent_neg_r1,
            "consistent_pos_r1_all3": consistent_pos_r1,
            "full_width_only_qot_ot_r": {s: part3_layout[s]["full_width_lines_only"] for s in target_secs},
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return res


if __name__ == "__main__":
    out = run_exp1205()
    print(json.dumps(out["summary"], ensure_ascii=False, indent=2))
