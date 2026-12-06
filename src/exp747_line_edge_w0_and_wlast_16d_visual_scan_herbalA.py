#!/usr/bin/env python3
"""
Exp747 (Solid 2): Line-Edge-Only (w_0 & W_last) 16D Botanical Visual Scan in Herbal-A
=====================================================================================
Exp745 found 0/32 BH-FDR survivors for whole-folio 2D (V:a, -l) vs 16D botanical visuals
across 85 Scribe-1 Herbal-A folios. Because Exp446 found a localized w_0 S:ol vs green
foliage signal (r=-0.369) and Exp737 confirmed W_last as a diagram-label slot, here we
run the exact same 16D visual scan strictly on w_0 tokens and strictly on W_last tokens!
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp739_unified_2x2_elemental_humoral_axis_test_across_4_sections import axis_scores
from exp745_745exp_milestone_herbalA_folio_2d_coordinate_vs_16d_botanical_visuals import bh_fdr, fnum, partial_spearman


def scan_edge_slot(slot_name: str, fol_toks: dict[str, list[str]], vis_fols: dict, feat_names: list[str], meta: dict, fol_nlines: dict[str, int]) -> dict:
    rows = []
    for fol in sorted(vis_fols.keys(), key=fnum):
        m = meta.get(fol, {})
        if m.get("H") != "1" or m.get("L") != "A" or m.get("I") != "H":
            continue
        ws = fol_toks.get(fol, [])
        if len(ws) < 6:
            continue
        va, vl, na, nl = axis_scores(ws)
        if na >= 3 and nl >= 2:
            rows.append({"folio": fol, "fnum": fnum(fol), "nlines": fol_nlines[fol], "va": va, "vl": vl, "f16": vis_fols[fol]["features_16d"]})

    x_va = np.array([r["va"] for r in rows])
    x_vl = np.array([r["vl"] for r in rows])
    covs = np.column_stack([[r["fnum"] for r in rows], [r["nlines"] for r in rows]])

    tests = []
    for ax_name, x_arr in [("Axis1_Va", x_va), ("Axis2_L", x_vl)]:
        for fn in feat_names:
            y_arr = np.array([r["f16"][fn] for r in rows])
            raw_r, raw_p = spearmanr(x_arr, y_arr)
            part_r, part_p = partial_spearman(x_arr, y_arr, covs)
            tests.append({"axis": ax_name, "feature": fn, "raw_r": round(float(raw_r), 4), "raw_p": float(raw_p), "partial_r": round(float(part_r), 4), "partial_p": float(part_p)})

    qs_r = bh_fdr([t["raw_p"] for t in tests])
    qs_p = bh_fdr([t["partial_p"] for t in tests])
    for t, qr, qp in zip(tests, qs_r, qs_p):
        t["raw_q"] = round(qr, 4)
        t["partial_q"] = round(qp, 4)

    ranked = sorted(tests, key=lambda x: x["partial_p"])
    n_fdr_r = sum(1 for t in tests if t["raw_q"] < 0.05)
    n_fdr_p = sum(1 for t in tests if t["partial_q"] < 0.05)
    print(f"  {slot_name:8s} (n={len(rows):2d} folios): BH-FDR<0.05 raw={n_fdr_r}/32 | partial={n_fdr_p}/32 | top={ranked[0]['axis']}:{ranked[0]['feature']} (part r={ranked[0]['partial_r']:+.3f}, p={ranked[0]['partial_p']:.4f}, q={ranked[0]['partial_q']:.3f})")
    return {"slot": slot_name, "n_folios": len(rows), "n_fdr_raw": n_fdr_r, "n_fdr_partial": n_fdr_p, "top3": ranked[:3]}


def run_exp747() -> dict:
    print("=== Exp747: Line-Edge-Only (w_0 & W_last) 16D Botanical Visual Scan in Herbal-A ===")
    vis_data = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))
    feat_names = vis_data["feature_names_16d"]
    vis_fols = vis_data["folios"]

    lines, _, meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    w0_toks, wl_toks = defaultdict(list), defaultdict(list)
    fol_nlines = defaultdict(int)
    for r in lines:
        if r.locus_class == "P" and len(r.tokens) >= 2:
            w0_toks[r.folio].append(r.tokens[0].word)
            wl_toks[r.folio].append(r.tokens[-1].word)
            fol_nlines[r.folio] += 1

    r_w0 = scan_edge_slot("w_0", w0_toks, vis_fols, feat_names, meta, fol_nlines)
    r_wl = scan_edge_slot("W_last", wl_toks, vis_fols, feat_names, meta, fol_nlines)

    out = {
        "experiment": "Exp747_LineEdge_w0_and_Wlast_16D_Visual_Scan_HerbalA",
        "w_0": r_w0,
        "W_last": r_wl,
        "summary": {
            "w0_n_fdr_partial": r_w0["n_fdr_partial"],
            "w0_min_partial_q": r_w0["top3"][0]["partial_q"],
            "wlast_n_fdr_partial": r_wl["n_fdr_partial"],
            "wlast_min_partial_q": r_wl["top3"][0]["partial_q"],
        },
        "historical_plaintext_words_claimed": 0,
    }
    (ROOT / "results/exp747_line_edge_w0_and_wlast_16d_visual_scan_herbalA.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp747()
