#!/usr/bin/env python3
"""
Exp465: Vertical Flowchart Compliance vs. Folio Order, Top-vs-Bottom Page Fatigue,
and Botanical Visual Complexity (Herbal-A S1 & Balneo S2)!

Tests what drives compliance with (vs violations of) the vertical anti-repetition
and clockwise loop rules:
  1. Folio-Order Drift: Does vertical anti-repeat compliance drift across folio order
     (e.g., Scribe 1 getting stricter/looser from f1r to f56v)?
  2. Within-Folio Top-Half vs Bottom-Half Fatigue: Does the scribe violate anti-repetition
     more often in the bottom half of a page, or stay uniform from top to bottom?
  3. Visual Complexity Control (Herbal-A S1, 16D Beinecke descriptors): Does vertical
     anti-repeat compliance correlate with total illustration area, green_foliage_pct,
     or folio line count?
"""
import json
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp465_vertical_flowchart_compliance_vs_quire_fatigue_and_visuals.json"
CORE5_SET = {"P:o", "P:ch", "P:sh", "P:d", "P:qo"}
CLOCKWISE = {("P:o", "P:qo"), ("P:qo", "P:ch"), ("P:ch", "P:o")}
COUNTERCW = {("P:qo", "P:o"), ("P:ch", "P:qo"), ("P:o", "P:ch")}


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _eval_compliance(folio_seqs: dict[str, list[str]]) -> dict:
    # Top-half vs Bottom-half anti-repeat violation rate & clockwise loop compliance
    top_rep = top_tot = bot_rep = bot_tot = 0
    top_cw = top_ccw = bot_cw = bot_ccw = 0
    f_order, f_rep_rates, f_nlines = [], [], []
    per_folio = {}

    for f, seq in sorted(folio_seqs.items(), key=lambda kv: (_fnum(kv[0]), kv[0])):
        if len(seq) < 4:
            continue
        mid = (len(seq) - 1) // 2
        f_rep = f_tot = 0
        for i in range(len(seq) - 1):
            a, b = seq[i], seq[i + 1]
            if a in CORE5_SET:
                f_tot += 1
                is_rep = (a == b)
                if is_rep:
                    f_rep += 1
                if i < mid:
                    top_tot += 1
                    top_rep += int(is_rep)
                else:
                    bot_tot += 1
                    bot_rep += int(is_rep)
            if (a, b) in CLOCKWISE:
                if i < mid:
                    top_cw += 1
                else:
                    bot_cw += 1
            elif (a, b) in COUNTERCW:
                if i < mid:
                    top_ccw += 1
                else:
                    bot_ccw += 1
        if f_tot >= 2:
            rr = f_rep / f_tot
            f_order.append(_fnum(f))
            f_rep_rates.append(rr)
            f_nlines.append(len(seq))
            per_folio[f] = rr

    r_ord, p_ord = spearmanr(f_order, f_rep_rates)
    r_len, p_len = spearmanr(f_nlines, f_rep_rates)
    _, p_fat_rep = fisher_exact([[top_rep, top_tot - top_rep], [bot_rep, bot_tot - bot_rep]])
    _, p_fat_cw = fisher_exact([[top_cw, top_ccw], [bot_cw, bot_ccw]])

    return {
        "n_folios": len(per_folio),
        "folio_order_drift": {
            "spearman_r": round(float(r_ord), 4),
            "p_value": round(float(p_ord), 4),
        },
        "line_count_corr": {
            "spearman_r": round(float(r_len), 4),
            "p_value": round(float(p_len), 4),
        },
        "top_vs_bottom_half_fatigue": {
            "top_repeat_pct": round(100.0 * top_rep / max(top_tot, 1), 2),
            "bot_repeat_pct": round(100.0 * bot_rep / max(bot_tot, 1), 2),
            "repeat_fisher_p": round(float(p_fat_rep), 4),
            "top_cw_pct": round(100.0 * top_cw / max(top_cw + top_ccw, 1), 2),
            "bot_cw_pct": round(100.0 * bot_cw / max(bot_cw + bot_ccw, 1), 2),
            "cw_fisher_p": round(float(p_fat_cw), 4),
        },
        "_per_folio": per_folio,
    }


def run_exp465() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    vdesc = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))
    v_folios = vdesc["folios"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    ha_f, bal_f = defaultdict(list), defaultdict(list)
    for ln in lines_obj:
        fn = _fnum(ln.folio)
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if "P" not in lt or len(ws) < 4 or ln.is_para_start_line:
            continue
        p0 = _extract_5slots(ws[0], sub_map)[0]
        if ln.section == "H" and str(ln.language) == "A" and str(ln.hand) == "1":
            ha_f[ln.folio].append(p0)
        elif 75 <= fn <= 84 and str(ln.hand) == "2":
            bal_f[ln.folio].append(p0)

    ha_res = _eval_compliance(ha_f)
    bal_res = _eval_compliance(bal_f)

    # Herbal-A visual complexity check
    pf = ha_res["_per_folio"]
    shared_f = [f for f in sorted(pf) if f in v_folios]
    vis_checks = {}
    for feat in ("illus_area_pct", "green_foliage_pct", "root_to_canopy_ratio"):
        if feat in v_folios[shared_f[0]]["features_16d"]:
            r, p = spearmanr([pf[f] for f in shared_f], [float(v_folios[f]["features_16d"][feat]) for f in shared_f])
            vis_checks[feat] = {"spearman_r": round(float(r), 4), "p_value": round(float(p), 4)}

    del ha_res["_per_folio"]
    del bal_res["_per_folio"]
    ha_res["visual_complexity_checks"] = vis_checks

    result = {
        "experiment": "Exp465",
        "Herbal_A_S1": ha_res,
        "Balneo_S2": bal_res,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp465 (Vertical Compliance vs Order, Fatigue & Visuals) saved to {OUT_JSON}")
    for sec in ("Herbal_A_S1", "Balneo_S2"):
        d = result[sec]
        fat = d["top_vs_bottom_half_fatigue"]
        print(f"  {sec}: order_r={d['folio_order_drift']['spearman_r']:+.3f} (p={d['folio_order_drift']['p_value']}) | Top vs Bot rep={fat['top_repeat_pct']}% vs {fat['bot_repeat_pct']}% (p={fat['repeat_fisher_p']}) | CW={fat['top_cw_pct']}% vs {fat['bot_cw_pct']}% (p={fat['cw_fisher_p']})")
    print(f"  Herbal-A visuals: {vis_checks}")
    return result


if __name__ == "__main__":
    run_exp465()
