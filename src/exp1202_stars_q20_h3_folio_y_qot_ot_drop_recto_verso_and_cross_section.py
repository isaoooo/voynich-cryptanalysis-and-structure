#!/usr/bin/env python3
"""
Exp1202 — Dissection of Stars Q20 / H3 Physical Folio-y Vertical qot-/ot- Drop:
Folio-by-Folio, Recto vs Verso, Top-of-Page Paragraph / Star-Marker Proximity, & Cross-Section Audit.

Directly dissects Exp1201's discovery that Stars Q20 / H3 vertical k/(k+t) rise is driven by
physical page vertical coordinate (folio_y: r=+0.1190, p=1.23e-4; partial y_rel|folio_y p=0.3785 NS)
via qot-/ot- decline, with ZERO synthetic model expansion:
  1. Part 1 (Folio-by-Folio & Recto vs Verso Audit on Stars Q20 & H3):
     - Computes folio_y Spearman r for qot+ot, qot_fam, ot_fam, t_word, k_word, and k/(k+t)
       on all Stars Q20 lines (excl. P0 and incl. P0), per individual folio (Wilcoxon signed-rank
       across folios to test universality vs 1-2 outlier folios), and split by Recto (r) vs Verso (v).
  2. Part 2 (Top-of-Page Paragraph & Star-Marker Proximity Control):
     - Tests whether qot-/ot- concentrates specifically in the top-of-page paragraph (para_rank==0)
       or star-marked P0 lines, vs decaying continuously across para_rank=0, 1, 2, 3+ and surviving
       after excluding para_rank==0 or top 20% of each folio (folio_y >= 0.20).
     - Separates between-paragraph folio_y effect (paragraph midpoint folio_y) from within-paragraph
       folio_y effect (line folio_y minus paragraph mean folio_y).
  3. Part 3 (Cross-Section Full-Codex folio_y Comparison):
     - Compares folio_y gradients across all major MS 408 sections (Stars Q20, Balneo Q13, Herbal B,
       Herbal A, Pharma A, Text/Pharma B) with BH-FDR correction.

Zero historical plaintext words are claimed.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp1168_zl_it_unanimous_lines_lag1_delta_ring1_and_k108_coverage_audit import parse_zl_prose_lines_ordered
from exp1178_c12_interior_positional_slot_syntax_vs_15c_latin import bh_fdr
from ivtff_parser import parse_ivtff

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
OUT_JSON = ROOT / "results" / "exp1202_stars_q20_h3_folio_y_qot_ot_drop_recto_verso_and_cross_section.json"


def classify_section_full(currier: str, sec_code: str) -> str:
    if currier == "B":
        if sec_code == "S":
            return "Stars_Q20"
        if sec_code == "B":
            return "Balneo_Q13"
        if sec_code == "H":
            return "Herbal_B"
        if sec_code == "T":
            return "Text_Pharma_B"
        if sec_code == "C":
            return "Cosmo_B"
        return "Other_B"
    elif currier == "A":
        if sec_code == "H":
            return "Herbal_A"
        if sec_code == "P":
            return "Pharma_A"
        if sec_code == "S":
            return "Stars_A"
        if sec_code == "T":
            return "Text_A"
        return "Other_A"
    return "Other_Unassigned"


def line_metrics(ws: list[str]) -> dict:
    nt = len(ws)
    if nt == 0:
        return {}
    qot = sum(1 for w in ws if w.startswith("qot") and "k" not in w)
    ot = sum(1 for w in ws if w.startswith("ot") and "k" not in w)
    qok = sum(1 for w in ws if w.startswith("qok") and "t" not in w)
    ok = sum(1 for w in ws if w.startswith("ok") and "t" not in w)
    tw = sum(1 for w in ws if "t" in w and "k" not in w)
    kw = sum(1 for w in ws if "k" in w and "t" not in w)
    kc = sum(w.count("k") for w in ws)
    tc = sum(w.count("t") for w in ws)
    return {
        "n_tok": nt,
        "qot_per100": 100.0 * qot / nt,
        "ot_per100": 100.0 * ot / nt,
        "qot_ot_per100": 100.0 * (qot + ot) / nt,
        "qok_ok_per100": 100.0 * (qok + ok) / nt,
        "t_word_per100": 100.0 * tw / nt,
        "k_word_per100": 100.0 * kw / nt,
        "k_over_kt": (kc / (kc + tc)) if (kc + tc) > 0 else np.nan,
    }


def summarize_folio_y_corr(records: list[dict], x_key: str = "folio_y") -> dict:
    keys = ["qot_ot_per100", "qot_per100", "ot_per100", "qok_ok_per100", "t_word_per100", "k_word_per100", "k_over_kt"]
    xs = np.array([r[x_key] for r in records], dtype=np.float64)
    out = {"n_lines": len(records)}
    for k in keys:
        ys = np.array([r[k] for r in records], dtype=np.float64)
        valid = np.isfinite(xs) & np.isfinite(ys)
        if np.sum(valid) >= 10:
            sr = spearmanr(xs[valid], ys[valid])
            r_val = float(sr.statistic) if np.isfinite(sr.statistic) else 0.0
            p_val = float(sr.pvalue) if np.isfinite(sr.pvalue) else 1.0
        else:
            r_val, p_val = 0.0, 1.0
        # Top half (folio_y < 0.5) vs Bottom half (folio_y >= 0.5)
        top_m = ys[valid & (xs < 0.5)]
        bot_m = ys[valid & (xs >= 0.5)]
        out[k] = {
            "top_half_mean": round(float(np.mean(top_m)), 4) if top_m.size else 0.0,
            "bot_half_mean": round(float(np.mean(bot_m)), 4) if bot_m.size else 0.0,
            "delta_bot_minus_top": round(float(np.mean(bot_m) - np.mean(top_m)), 4) if (top_m.size and bot_m.size) else 0.0,
            "spearman_r": round(r_val, 4),
            "spearman_p": float(p_val),
        }
    return out


def run_exp1202() -> dict:
    if OUT_JSON.is_file() and not ZL_PATH.is_file():
        return json.loads(OUT_JSON.read_text(encoding="utf-8"))

    _, _, meta = parse_ivtff(str(ZL_PATH), exclude_uncertain=True)
    zl_ordered = parse_zl_prose_lines_ordered(ZL_PATH)

    # Group lines by folio in manuscript order
    by_folio: dict[str, list[dict]] = defaultdict(list)
    for ln in zl_ordered:
        ws = [w for w in ln["tokens"] if w]
        if ws:
            by_folio[ln["folio"]].append(ln)

    all_records: list[dict] = []
    for fol, lns in by_folio.items():
        n_fl = len(lns)
        cur = meta.get(fol, {}).get("L", "?")
        sec_code = meta.get(fol, {}).get("I", "?")
        hand = meta.get(fol, {}).get("H", "?")
        section = classify_section_full(cur, sec_code)
        side = "recto" if fol.endswith("r") else ("verso" if fol.endswith("v") else "other")

        # Assign paragraph rank on folio (0 = top paragraph on folio, 1 = 2nd, ...)
        seen_pids = []
        pid_to_rank = {}
        pid_to_ys: dict[int, list[float]] = defaultdict(list)
        for idx, ln in enumerate(lns):
            fy = idx / max(1, n_fl - 1)
            pid = ln["para_id"]
            if pid not in pid_to_rank:
                pid_to_rank[pid] = len(seen_pids)
                seen_pids.append(pid)
            pid_to_ys[pid].append(fy)

        pid_mean_fy = {pid: float(np.mean(ys)) for pid, ys in pid_to_ys.items()}

        for idx, ln in enumerate(lns):
            ws = [w for w in ln["tokens"] if w]
            m = line_metrics(ws)
            fy = idx / max(1, n_fl - 1)
            pid = ln["para_id"]
            is_p0 = ln["tag"].startswith("@P") or ln["tag"].startswith("*P")
            all_records.append({
                "folio": fol,
                "side": side,
                "currier": cur,
                "section": section,
                "hand": hand,
                "para_id": pid,
                "para_rank_on_folio": pid_to_rank[pid],
                "is_p0": is_p0,
                "folio_y": fy,
                "para_mean_folio_y": pid_mean_fy[pid],
                "within_para_delta_fy": fy - pid_mean_fy[pid],
                **m,
            })

    stars_all = [r for r in all_records if r["section"] == "Stars_Q20"]
    stars_body = [r for r in stars_all if not r["is_p0"]]
    stars_p0 = [r for r in stars_all if r["is_p0"]]
    h3_body = [r for r in all_records if r["hand"] == "3" and not r["is_p0"]]

    # Part 1A: Stars Q20 & H3 overall (all lines vs body-only vs P0-only) + Recto vs Verso
    part1_overall = {
        "Stars_Q20_AllLines": summarize_folio_y_corr(stars_all),
        "Stars_Q20_BodyOnly": summarize_folio_y_corr(stars_body),
        "Stars_Q20_P0Only": summarize_folio_y_corr(stars_p0),
        "Stars_Q20_Body_Recto": summarize_folio_y_corr([r for r in stars_body if r["side"] == "recto"]),
        "Stars_Q20_Body_Verso": summarize_folio_y_corr([r for r in stars_body if r["side"] == "verso"]),
        "Scribe_H3_BodyOnly": summarize_folio_y_corr(h3_body),
        "Scribe_H3_Body_Recto": summarize_folio_y_corr([r for r in h3_body if r["side"] == "recto"]),
        "Scribe_H3_Body_Verso": summarize_folio_y_corr([r for r in h3_body if r["side"] == "verso"]),
    }

    # Part 1B: Folio-by-Folio universality audit across all Stars Q20 folios
    stars_by_fol: dict[str, list[dict]] = defaultdict(list)
    for r in stars_body:
        stars_by_fol[r["folio"]].append(r)

    per_folio_rows = []
    rs_qot_ot = []
    rs_kt = []
    rs_qot_ot_recto = []
    rs_qot_ot_verso = []
    for fol in sorted(stars_by_fol.keys()):
        recs = stars_by_fol[fol]
        if len(recs) < 10:
            continue
        s = summarize_folio_y_corr(recs)
        r_qo = s["qot_ot_per100"]["spearman_r"]
        r_kt = s["k_over_kt"]["spearman_r"]
        side = recs[0]["side"]
        rs_qot_ot.append(r_qo)
        rs_kt.append(r_kt)
        if side == "recto":
            rs_qot_ot_recto.append(r_qo)
        elif side == "verso":
            rs_qot_ot_verso.append(r_qo)
        per_folio_rows.append({
            "folio": fol,
            "side": side,
            "n_body_lines": len(recs),
            "top_qot_ot": s["qot_ot_per100"]["top_half_mean"],
            "bot_qot_ot": s["qot_ot_per100"]["bot_half_mean"],
            "r_qot_ot": r_qo,
            "p_qot_ot": round(s["qot_ot_per100"]["spearman_p"], 5),
            "r_k_over_kt": r_kt,
            "p_k_over_kt": round(s["k_over_kt"]["spearman_p"], 5),
        })

    def wilcoxon_sign(arr: list[float]) -> dict:
        a = np.array(arr, dtype=np.float64)
        if a.size < 5:
            return {"n": int(a.size), "median_r": 0.0, "mean_r": 0.0, "frac_neg": 0.0, "wilcoxon_p": 1.0}
        try:
            wp = float(wilcoxon(a).pvalue)
        except Exception:
            wp = 1.0
        return {
            "n_folios": int(a.size),
            "median_r": round(float(np.median(a)), 4),
            "mean_r": round(float(np.mean(a)), 4),
            "n_negative": int(np.sum(a < 0)),
            "n_positive": int(np.sum(a > 0)),
            "frac_negative_pct": round(100.0 * float(np.mean(a < 0)), 1),
            "wilcoxon_p": round(wp, 6),
        }

    try:
        p_rv_mw = float(mannwhitneyu(rs_qot_ot_recto, rs_qot_ot_verso, alternative="two-sided").pvalue)
    except Exception:
        p_rv_mw = 1.0

    part1_folio_universality = {
        "qot_ot_across_folios": wilcoxon_sign(rs_qot_ot),
        "k_over_kt_across_folios": wilcoxon_sign(rs_kt),
        "recto_qot_ot_folios": wilcoxon_sign(rs_qot_ot_recto),
        "verso_qot_ot_folios": wilcoxon_sign(rs_qot_ot_verso),
        "recto_vs_verso_mw_p": round(p_rv_mw, 6),
        "per_folio_table": per_folio_rows,
    }

    # Part 2: Top-of-Page Paragraph & Star-Marker Proximity Control on Stars Q20
    # 2A: Compare para_rank_on_folio = 0, 1, 2, 3+ (body-only)
    rank_buckets = {
        "rank0_top_para": [r for r in stars_body if r["para_rank_on_folio"] == 0],
        "rank1_second_para": [r for r in stars_body if r["para_rank_on_folio"] == 1],
        "rank2_third_para": [r for r in stars_body if r["para_rank_on_folio"] == 2],
        "rank3plus_lower_paras": [r for r in stars_body if r["para_rank_on_folio"] >= 3],
    }
    rank_profile = {}
    for bname, recs in rank_buckets.items():
        if not recs:
            continue
        rank_profile[bname] = {
            "n_lines": len(recs),
            "mean_folio_y": round(float(np.mean([r["folio_y"] for r in recs])), 3),
            "mean_qot_ot_per100": round(float(np.mean([r["qot_ot_per100"] for r in recs])), 3),
            "mean_qot_per100": round(float(np.mean([r["qot_per100"] for r in recs])), 3),
            "mean_ot_per100": round(float(np.mean([r["ot_per100"] for r in recs])), 3),
            "mean_t_word_per100": round(float(np.mean([r["t_word_per100"] for r in recs])), 3),
            "mean_k_word_per100": round(float(np.mean([r["k_word_per100"] for r in recs])), 3),
            "mean_k_over_kt": round(float(np.nanmean([r["k_over_kt"] for r in recs])), 4),
        }

    # 2B: Top-of-page exclusions & between-paragraph vs within-paragraph decomposition
    stars_excl_rank0 = [r for r in stars_body if r["para_rank_on_folio"] >= 1]
    stars_excl_top20 = [r for r in stars_body if r["folio_y"] >= 0.20]
    stars_only_rank0 = [r for r in stars_body if r["para_rank_on_folio"] == 0]

    # Paragraph-level (one point per paragraph: para_mean_folio_y vs para body qot+ot rate)
    para_groups: dict[int, list[dict]] = defaultdict(list)
    for r in stars_body:
        para_groups[r["para_id"]].append(r)
    para_ys = []
    para_qot_ot = []
    para_kt = []
    for pid, recs in para_groups.items():
        if len(recs) < 2:
            continue
        para_ys.append(recs[0]["para_mean_folio_y"])
        para_qot_ot.append(float(np.mean([r["qot_ot_per100"] for r in recs])))
        para_kt.append(float(np.nanmean([r["k_over_kt"] for r in recs])))
    sr_between_qot = spearmanr(para_ys, para_qot_ot)
    sr_between_kt = spearmanr(para_ys, para_kt)

    # Within-paragraph delta folio_y (controlling for paragraph identity)
    within_para_corr = summarize_folio_y_corr(stars_body, x_key="within_para_delta_fy")

    # Also compare P0 vs Body overall on Stars Q20
    p0_qot_ot = [r["qot_ot_per100"] for r in stars_p0]
    bd_qot_ot = [r["qot_ot_per100"] for r in stars_body]
    mw_p0_bd = mannwhitneyu(p0_qot_ot, bd_qot_ot, alternative="two-sided")

    part2_top_para_control = {
        "para_rank_on_folio_profile_body_only": rank_profile,
        "p0_vs_body_qot_ot": {
            "p0_n": len(p0_qot_ot),
            "p0_mean_qot_ot": round(float(np.mean(p0_qot_ot)), 3),
            "body_n": len(bd_qot_ot),
            "body_mean_qot_ot": round(float(np.mean(bd_qot_ot)), 3),
            "mw_p": float(mw_p0_bd.pvalue),
        },
        "excl_top_para_rank0_folio_y": summarize_folio_y_corr(stars_excl_rank0),
        "excl_top20pct_folio_y": summarize_folio_y_corr(stars_excl_top20),
        "only_top_para_rank0_folio_y": summarize_folio_y_corr(stars_only_rank0),
        "between_paragraph_folio_y": {
            "n_paragraphs_ge2_body_lines": len(para_ys),
            "qot_ot_spearman_r": round(float(sr_between_qot.statistic), 4),
            "qot_ot_spearman_p": float(sr_between_qot.pvalue),
            "k_over_kt_spearman_r": round(float(sr_between_kt.statistic), 4),
            "k_over_kt_spearman_p": float(sr_between_kt.pvalue),
        },
        "within_paragraph_delta_folio_y": within_para_corr,
    }

    # Part 3: Cross-Section Full-Codex folio_y Comparison (Body-Only)
    sec_order = ["Stars_Q20", "Balneo_Q13", "Herbal_B", "Text_Pharma_B", "Herbal_A", "Pharma_A"]
    cross_sec = {}
    p_list_qot = []
    p_list_kt = []
    for sec in sec_order:
        recs = [r for r in all_records if r["section"] == sec and not r["is_p0"]]
        s = summarize_folio_y_corr(recs)
        # Also per-folio median r
        s_by_f: dict[str, list[dict]] = defaultdict(list)
        for r in recs:
            s_by_f[r["folio"]].append(r)
        f_rs = []
        for f_recs in s_by_f.values():
            if len(f_recs) >= 8:
                sr_f = spearmanr([x["folio_y"] for x in f_recs], [x["qot_ot_per100"] for x in f_recs])
                if np.isfinite(sr_f.statistic):
                    f_rs.append(float(sr_f.statistic))
        s["per_folio_qot_ot"] = wilcoxon_sign(f_rs)
        cross_sec[sec] = s
        p_list_qot.append(s["qot_ot_per100"]["spearman_p"])
        p_list_kt.append(s["k_over_kt"]["spearman_p"])

    q_qot = bh_fdr(p_list_qot)
    q_kt = bh_fdr(p_list_kt)
    for sec, qq, qk in zip(sec_order, q_qot, q_kt):
        cross_sec[sec]["qot_ot_per100"]["spearman_q_fdr"] = round(float(qq), 6)
        cross_sec[sec]["k_over_kt"]["spearman_q_fdr"] = round(float(qk), 6)

    sq_bd = part1_overall["Stars_Q20_BodyOnly"]
    univ = part1_folio_universality["qot_ot_across_folios"]
    ex_r0 = part2_top_para_control["excl_top_para_rank0_folio_y"]
    ex_20 = part2_top_para_control["excl_top20pct_folio_y"]

    result = {
        "experiment": "Exp1202",
        "title": "Stars Q20 / H3 Physical Folio-y Vertical qot-/ot- Drop: Folio-by-Folio, Recto/Verso, Top-Paragraph & Cross-Section Audit",
        "part1_stars_q20_h3_overall_and_recto_verso": part1_overall,
        "part1B_folio_by_folio_universality": part1_folio_universality,
        "part2_top_paragraph_and_between_vs_within_control": part2_top_para_control,
        "part3_cross_section_folio_y_comparison": cross_sec,
        "summary": {
            "stars_q20_body_qot_ot_r_p": [
                sq_bd["qot_ot_per100"]["spearman_r"],
                sq_bd["qot_ot_per100"]["spearman_p"],
                sq_bd["qot_ot_per100"]["top_half_mean"],
                sq_bd["qot_ot_per100"]["bot_half_mean"],
            ],
            "stars_q20_per_folio_median_r_frac_neg_wilcoxon_p": [
                univ["n_folios"],
                univ["median_r"],
                univ["frac_negative_pct"],
                univ["wilcoxon_p"],
            ],
            "stars_q20_recto_vs_verso_qot_ot_r": [
                part1_overall["Stars_Q20_Body_Recto"]["qot_ot_per100"]["spearman_r"],
                part1_overall["Stars_Q20_Body_Verso"]["qot_ot_per100"]["spearman_r"],
                part1_folio_universality["recto_vs_verso_mw_p"],
            ],
            "excl_top_para_rank0_qot_ot_r_p": [
                ex_r0["qot_ot_per100"]["spearman_r"],
                ex_r0["qot_ot_per100"]["spearman_p"],
            ],
            "excl_top20pct_qot_ot_r_p": [
                ex_20["qot_ot_per100"]["spearman_r"],
                ex_20["qot_ot_per100"]["spearman_p"],
            ],
            "between_vs_within_para_qot_ot_r_p": [
                part2_top_para_control["between_paragraph_folio_y"]["qot_ot_spearman_r"],
                part2_top_para_control["between_paragraph_folio_y"]["qot_ot_spearman_p"],
                within_para_corr["qot_ot_per100"]["spearman_r"],
                within_para_corr["qot_ot_per100"]["spearman_p"],
            ],
            "cross_section_qot_ot_r_fdrq": {
                sec: [
                    cross_sec[sec]["qot_ot_per100"]["spearman_r"],
                    cross_sec[sec]["qot_ot_per100"]["spearman_q_fdr"],
                ]
                for sec in sec_order
            },
            "verdict": "STARS_Q20_H3_FOLIO_Y_QOT_OT_DROP_DISSECTED",
        },
        "historical_plaintext_words_claimed": 0,
    }

    OUT_JSON.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    res = run_exp1202()
    print(json.dumps(res["summary"], indent=2))
