#!/usr/bin/env python3
"""
Exp763 (Core Bet — 240-Figure Milestone): Exhaustive 6-Dial x 4-Physical-Domain
Productive Parameter Census (Layer 3-4 Direct Audit)
================================================================================
Exp758-760 established that MS 408's V:a <-> V:e dial is a morphosyntactic dial
in prose that is productively modulated on the exact same bases in Zodiac @Lz
to track 0-param Solar Declination (OR=12.0, p=1.3e-7).

Here we run a comprehensive, strictly BH-FDR-corrected 24-cell census across
ALL 6 major productive binary dials x 4 independent physical/diagram domains:
  6 Binary Dials:
    D1_Va_vs_Ve   : (al/ar/aiin/ain) vs (ey/edy/ee)
    D2_L_vs_R     : (-al/-ol/-l)     vs (-ar/-or/-r)
    D3_O_vs_ChSh  : starts o-/ok-/ot- vs ch-/sh-
    D4_K_vs_T     : contains k (no t) vs contains t (no k)
    D5_Aiin_vs_Ain: ends -aiin       vs ends -ain
    D6_Edy_vs_Ey  : ends -edy        vs ends -ey
  4 Physical/Diagram Domains:
    P1_Zodiac_SolarDecl : 12-month @Lz vs 0-param Solar Declination (Spearman)
    P2_Pharma_Lf_vs_Lc  : Pharma Plants (@Lf) vs Containers (@Lc) (Fisher OR)
    P3_Balneo_Lt_vs_Ln  : Balneo Tubes (@Lt) vs Nymphs (@Ln) (Fisher OR)
    P4_HerbalA_GreenPct : Scribe-1 Herbal-A 85 folios vs green_foliage_pct
                          (Partial Spearman controlling folio order & line count)
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp745_745exp_milestone_herbalA_folio_2d_coordinate_vs_16d_botanical_visuals import bh_fdr, fnum, partial_spearman


def dial_counts(words: list[str]) -> dict[str, tuple[int, int]]:
    c = {k: [0, 0] for k in ("D1_Va_vs_Ve", "D2_L_vs_R", "D3_O_vs_ChSh", "D4_K_vs_T", "D5_Aiin_vs_Ain", "D6_Edy_vs_Ey")}
    for w in words:
        ha = ("al" in w or "ar" in w or "aiin" in w or "ain" in w)
        he = ("ey" in w or "edy" in w or "ee" in w)
        if ha and not he:
            c["D1_Va_vs_Ve"][0] += 1
        elif he and not ha:
            c["D1_Va_vs_Ve"][1] += 1

        if w.endswith("al") or w.endswith("ol") or w.endswith("l"):
            c["D2_L_vs_R"][0] += 1
        elif w.endswith("ar") or w.endswith("or") or w.endswith("r"):
            c["D2_L_vs_R"][1] += 1

        if w.startswith("o"):
            c["D3_O_vs_ChSh"][0] += 1
        elif w.startswith("ch") or w.startswith("sh"):
            c["D3_O_vs_ChSh"][1] += 1

        hk, ht = ("k" in w), ("t" in w)
        if hk and not ht:
            c["D4_K_vs_T"][0] += 1
        elif ht and not hk:
            c["D4_K_vs_T"][1] += 1

        if w.endswith("aiin"):
            c["D5_Aiin_vs_Ain"][0] += 1
        elif w.endswith("ain"):
            c["D5_Aiin_vs_Ain"][1] += 1

        if w.endswith("edy"):
            c["D6_Edy_vs_Ey"][0] += 1
        elif w.endswith("ey"):
            c["D6_Edy_vs_Ey"][1] += 1

    return {k: (v[0], v[1]) for k, v in c.items()}


def pct(ab: tuple[int, int]) -> float:
    return 100.0 * ab[0] / max(ab[0] + ab[1], 1)


def run_exp763() -> dict:
    print("=== Exp763 (240-Fig Milestone Core Bet): 6-Dial x 4-Physical-Domain Parameter Census ===")
    lines, _, meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    vis_data = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))
    feat_names = vis_data["feature_names_16d"]
    green_idx = feat_names.index("green_foliage_pct")
    vis_fols = vis_data["folios"]

    zod_info = [
        ("f70v2", 0), ("f70v1", 1), ("f71r", 2), ("f71v", 3),
        ("f72r1", 4), ("f72r2", 5), ("f72r3", 6), ("f72v3", 7),
        ("f72v2", 8), ("f72v1", 9), ("f73r", 10), ("f73v", 11),
    ]
    lz_by_fol = defaultdict(list)
    lf_ws, lc_ws, lt_ws, ln_ws = [], [], [], []
    ha_ws = defaultdict(list)
    ha_nlines = defaultdict(int)

    for r in lines:
        if r.locus_type.endswith("Lz"):
            lz_by_fol[r.folio].extend(t.word for t in r.tokens)
        elif r.locus_type.endswith("Lf"):
            lf_ws.extend(t.word for t in r.tokens)
        elif r.locus_type.endswith("Lc"):
            lc_ws.extend(t.word for t in r.tokens)
        elif r.locus_type.endswith("Lt"):
            lt_ws.extend(t.word for t in r.tokens)
        elif r.locus_type.endswith("Ln"):
            ln_ws.extend(t.word for t in r.tokens)
        if r.locus_class == "P" and r.tokens:
            m = meta.get(r.folio, {})
            if m.get("I") == "H" and m.get("L") == "A" and m.get("H") == "1":
                ha_ws[r.folio].extend(t.word for t in r.tokens)
                ha_nlines[r.folio] += 1

    dials = ["D1_Va_vs_Ve", "D2_L_vs_R", "D3_O_vs_ChSh", "D4_K_vs_T", "D5_Aiin_vs_Ain", "D6_Edy_vs_Ey"]
    cells = []

    # Domain 1: Zodiac @Lz vs 0-param Solar Declination
    decl = np.array([float(23.44 * np.sin(np.deg2rad(((idx - 1) % 12) * 30.0 + 15.0))) for _, idx in zod_info])
    lz_dc = [dial_counts(lz_by_fol[fol]) for fol, _ in zod_info]
    for d in dials:
        vals = np.array([pct(dc[d]) if sum(dc[d]) >= 2 else np.nan for dc in lz_dc])
        m = ~np.isnan(vals)
        r_v, p_v = spearmanr(vals[m], decl[m]) if m.sum() >= 6 else (0.0, 1.0)
        if np.isnan(r_v):
            r_v, p_v = 0.0, 1.0
        cells.append({"domain": "P1_Zodiac_SolarDecl", "dial": d, "stat_type": "spearman_r", "effect": round(float(r_v), 4), "p": float(p_v), "n": int(m.sum())})

    # Domain 2: Pharma @Lf vs @Lc
    dc_lf, dc_lc = dial_counts(lf_ws), dial_counts(lc_ws)
    for d in dials:
        a1, b1 = dc_lf[d]
        a2, b2 = dc_lc[d]
        if a1 + b1 >= 5 and a2 + b2 >= 5:
            or_v, p_v = fisher_exact([[a1, b1], [a2, b2]])
        else:
            or_v, p_v = 1.0, 1.0
        cells.append({"domain": "P2_Pharma_Lf_vs_Lc", "dial": d, "stat_type": "fisher_or", "effect": round(float(or_v), 3), "p": float(p_v), "n": a1 + b1 + a2 + b2})

    # Domain 3: Balneo @Lt vs @Ln
    dc_lt, dc_ln = dial_counts(lt_ws), dial_counts(ln_ws)
    for d in dials:
        a1, b1 = dc_lt[d]
        a2, b2 = dc_ln[d]
        if a1 + b1 >= 5 and a2 + b2 >= 5:
            or_v, p_v = fisher_exact([[a1, b1], [a2, b2]])
        else:
            or_v, p_v = 1.0, 1.0
        cells.append({"domain": "P3_Balneo_Lt_vs_Ln", "dial": d, "stat_type": "fisher_or", "effect": round(float(or_v), 3), "p": float(p_v), "n": a1 + b1 + a2 + b2})

    # Domain 4: Herbal-A Scribe-1 85 folios vs green_foliage_pct (partial controlling folio order & line count)
    ha_fols = [f for f in sorted(vis_fols.keys(), key=fnum) if f in ha_ws and len(ha_ws[f]) >= 30]
    ha_dc = {f: dial_counts(ha_ws[f]) for f in ha_fols}
    y_green = np.array([vis_fols[f]["features_16d"]["green_foliage_pct"] for f in ha_fols])
    covs = np.column_stack([[fnum(f) for f in ha_fols], [ha_nlines[f] for f in ha_fols]])
    for d in dials:
        xs, ys, cs = [], [], []
        for idx_f, f in enumerate(ha_fols):
            if sum(ha_dc[f][d]) >= 3:
                xs.append(pct(ha_dc[f][d]))
                ys.append(y_green[idx_f])
                cs.append(covs[idx_f])
        if len(xs) >= 20:
            r_v, p_v = partial_spearman(np.array(xs), np.array(ys), np.array(cs))
        else:
            r_v, p_v = 0.0, 1.0
        cells.append({"domain": "P4_HerbalA_GreenPct", "dial": d, "stat_type": "partial_r", "effect": round(float(r_v), 4), "p": float(p_v), "n": len(xs)})

    # Global BH-FDR across all 24 cells
    qs = bh_fdr([c["p"] for c in cells])
    for c, qv in zip(cells, qs):
        c["q_fdr"] = round(qv, 6) if qv >= 1e-6 else float(f"{qv:.3e}")
        c["survives_fdr_005"] = bool(qv < 0.05)

    survivors = [c for c in cells if c["survives_fdr_005"]]
    surv_by_domain = defaultdict(int)
    surv_by_dial = defaultdict(int)
    for c in survivors:
        surv_by_domain[c["domain"]] += 1
        surv_by_dial[c["dial"]] += 1

    print(f"  Total cells tested: {len(cells)} | BH-FDR < 0.05 survivors: {len(survivors)}/{len(cells)}")
    for c in sorted(cells, key=lambda x: x["p"]):
        mark = "PASS*" if c["survives_fdr_005"] else "null"
        print(f"    [{mark:5s}] {c['domain']:20s} x {c['dial']:15s} | {c['stat_type']:10s}={c['effect']:+7.3f} | p={c['p']:.2e} | q={c['q_fdr']:.4f}")

    res = {
        "experiment": "Exp763_240Fig_Milestone_6Dial_x_4Domain_Productive_Parameter_Census",
        "n_cells": len(cells),
        "n_fdr_survivors": len(survivors),
        "survivors_by_domain": dict(surv_by_domain),
        "survivors_by_dial": dict(surv_by_dial),
        "cells": cells,
        "summary": {
            "n_fdr_survivors_of_24": len(survivors),
            "n_domains_with_survivor": len(surv_by_domain),
            "n_dials_with_survivor": len(surv_by_dial),
            "min_p": float(min(c["p"] for c in cells)),
            "herbalA_n_survivors": surv_by_domain.get("P4_HerbalA_GreenPct", 0),
        },
    }
    out = ROOT / "results/exp763_240fig_milestone_6dial_x_4domain_productive_parameter_census.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved -> {out.relative_to(ROOT)}")
    return res


if __name__ == "__main__":
    run_exp763()
