#!/usr/bin/env python3
"""
Exp825 (Solid 2 — 825-Experiment Milestone, Track A): Folio-Level 2x2
Botanical-Compounding Plane (D1 V:a/V:e x D2 ok-/ot-) Across Pharma 16,
Zodiac 12, Balneo 20 & Herbal/Stars Folios
=============================================================================
Exp822 showed that MS 408's two orthogonal same-stem dials D1(V:a/V:e) and
D2(ok-/ot-) align across all 13 manuscript domains with the Medieval
Botanical-Compounding Matrix (Y r=+0.839, Joint r=+0.667, perm p=0.0006),
while rejecting Galenic Hot/Cold (p=0.234).

Here we drop from section averages down to INDIVIDUAL FOLIOS:
  1. Section-level folio separation on the 2D (D1, D2) plane:
     - Hand-1 Pharma (n=16) vs Hand-1 Herbal_A (n=80+): D1 and D2 MWU p
     - Hand-2 Herbal_B vs Hand-2 Balneo (n=20): D1 and D2 MWU p
     - Hand-3 f58r/v vs Q20 Stars (n=23): D1 and D2
  2. Within-Pharma 16 folios:
     - Do Pharma folios WITH @Lc jar labels differ in prose D1 or D2 from
       Pharma folios without @Lc jars?
     - Does Pharma prose (D1, D2) track same-folio @Lf plant-label (D1, D2)?
  3. Within-Zodiac 12 folios:
     - Confirm folio-level D1 tracks Solar Declination (r=+0.84) while D2(ok-)
       is orthogonal/opposite on the exact same 12 folios.
  4. Within-Balneo 20 folios:
     - Test whether folio-level D1 or D2 tracks Balneo's two whole-folio
       modes (aiin% / -edy%, Exp668) or same-folio @Ln/@Lt labels.
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section
from exp822_2x2_orthogonal_d1_d2_plane_vs_medieval_knowledge_taxonomies import classify_d1


def run_exp825() -> dict:
    print("=== Exp825 (Solid 2 — 825-Experiment Milestone, Track A): Folio-Level 2x2 Botanical-Compounding Map ===")
    lines, _, meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    prose_fol = defaultdict(lambda: {"va": 0, "ve": 0, "ok": 0, "ot": 0, "aiin": 0, "ain": 0, "n": 0})
    label_fol = defaultdict(lambda: defaultdict(lambda: {"va": 0, "ve": 0, "ok": 0, "ot": 0, "n": 0}))
    fol_sec = {}
    fol_hand = {}

    for r in lines:
        if not r.tokens:
            continue
        sec = map_section(r.section, r.language)
        h = meta.get(r.folio, {}).get("H", "?")
        lc = re.sub(r'^[@+*=~&]+', '', r.locus_type)
        if r.folio not in fol_hand:
            fol_hand[r.folio] = h
        if r.locus_class == "P":
            fol_sec[r.folio] = "f58rv" if r.folio in ("f58r", "f58v") else sec
            c = prose_fol[r.folio]
            for t in r.tokens:
                w = t.word
                c["n"] += 1
                d1 = classify_d1(w)
                if d1 == "VA":
                    c["va"] += 1
                elif d1 == "VE":
                    c["ve"] += 1
                if w.startswith("ok") and len(w) >= 3:
                    c["ok"] += 1
                elif w.startswith("ot") and len(w) >= 3:
                    c["ot"] += 1
                if w.endswith("aiin"):
                    c["aiin"] += 1
                elif w.endswith("ain"):
                    c["ain"] += 1
        elif r.locus_class == "L" and lc in ("Lc", "Lf", "Lz", "Ls", "Lt", "Ln"):
            c = label_fol[lc][r.folio]
            for t in r.tokens:
                w = t.word
                c["n"] += 1
                d1 = classify_d1(w)
                if d1 == "VA":
                    c["va"] += 1
                elif d1 == "VE":
                    c["ve"] += 1
                if w.startswith("ok") and len(w) >= 3:
                    c["ok"] += 1
                elif w.startswith("ot") and len(w) >= 3:
                    c["ot"] += 1

    def get_d1_d2(c):
        d1 = 100.0 * c["va"] / (c["va"] + c["ve"]) if (c["va"] + c["ve"]) >= 4 else None
        d2 = 100.0 * c["ok"] / (c["ok"] + c["ot"]) if (c["ok"] + c["ot"]) >= 4 else None
        return d1, d2

    # 1. Folio-level 2D separation across within-scribe section contrasts
    def sec_fol_vals(sec_name: str, hand_req=None):
        d1s, d2s = [], []
        for f, s in fol_sec.items():
            if s != sec_name:
                continue
            if hand_req and fol_hand.get(f) != hand_req:
                continue
            d1, d2 = get_d1_d2(prose_fol[f])
            if d1 is not None:
                d1s.append(d1)
            if d2 is not None:
                d2s.append(d2)
        return d1s, d2s

    h1_ph_d1, h1_ph_d2 = sec_fol_vals("Pharma", "1")
    h1_ha_d1, h1_ha_d2 = sec_fol_vals("Herbal_A", "1")
    h2_hb_d1, h2_hb_d2 = sec_fol_vals("Herbal_B", "2")
    h2_ba_d1, h2_ba_d2 = sec_fol_vals("Balneo", "2")
    h3_hb_d1, h3_hb_d2 = sec_fol_vals("Herbal_B", "3")
    h3_st_d1, h3_st_d2 = sec_fol_vals("Stars", "3")

    contrasts = {}
    for name, a1, a2, b1, b2 in [
        ("H1_Pharma_vs_HerbalA", h1_ph_d1, h1_ph_d2, h1_ha_d1, h1_ha_d2),
        ("H2_HerbalB_vs_Balneo", h2_hb_d1, h2_hb_d2, h2_ba_d1, h2_ba_d2),
        ("H3_HerbalB_vs_Q20Stars", h3_hb_d1, h3_hb_d2, h3_st_d1, h3_st_d2),
    ]:
        _, p1 = mannwhitneyu(a1, b1)
        _, p2 = mannwhitneyu(a2, b2)
        contrasts[name] = {
            "n_a": len(a2), "n_b": len(b2),
            "d1_a_mean": round(float(np.mean(a1)), 1), "d1_b_mean": round(float(np.mean(b1)), 1), "d1_mw_p": float(p1),
            "d2_a_mean": round(float(np.mean(a2)), 1), "d2_b_mean": round(float(np.mean(b2)), 1), "d2_mw_p": float(p2),
        }
        print(f"  [{name:24s}] D1: {np.mean(a1):4.1f}% vs {np.mean(b1):4.1f}% (p={p1:.2e}) | D2(ok-): {np.mean(a2):4.1f}% vs {np.mean(b2):4.1f}% (p={p2:.2e})")

    # 2. Within-Pharma 16 folios: prose vs @Lf and @Lc presence
    pharma_folios = sorted([f for f, s in fol_sec.items() if s == "Pharma"])
    ph_with_lc_d2, ph_no_lc_d2 = [], []
    ph_p_d1, ph_lf_d1, ph_p_d2, ph_lf_d2 = [], [], [], []
    for f in pharma_folios:
        p1, p2 = get_d1_d2(prose_fol[f])
        has_lc = label_fol["Lc"][f]["n"] > 0
        if p2 is not None:
            (ph_with_lc_d2 if has_lc else ph_no_lc_d2).append(p2)
        l1, l2 = get_d1_d2(label_fol["Lf"][f])
        if p1 is not None and l1 is not None:
            ph_p_d1.append(p1); ph_lf_d1.append(l1)
        if p2 is not None and l2 is not None:
            ph_p_d2.append(p2); ph_lf_d2.append(l2)

    _, p_lc_d2 = mannwhitneyu(ph_with_lc_d2, ph_no_lc_d2) if (len(ph_with_lc_d2) >= 2 and len(ph_no_lc_d2) >= 2) else (0.0, 1.0)
    r_ph_d1, p_ph_d1 = spearmanr(ph_p_d1, ph_lf_d1) if len(ph_p_d1) >= 4 else (0.0, 1.0)
    r_ph_d2, p_ph_d2 = spearmanr(ph_p_d2, ph_lf_d2) if len(ph_p_d2) >= 4 else (0.0, 1.0)
    print(f"  Within-Pharma ({len(pharma_folios)} fols): With @Lc (n={len(ph_with_lc_d2)}) D2={np.mean(ph_with_lc_d2):.1f}% vs No @Lc (n={len(ph_no_lc_d2)}) {np.mean(ph_no_lc_d2):.1f}% (p={p_lc_d2:.3f})")
    print(f"  Within-Pharma Prose<->@Lf same-folio: D1 r={r_ph_d1:+.3f} (p={p_ph_d1:.3f}, n={len(ph_p_d1)}) | D2 r={r_ph_d2:+.3f} (p={p_ph_d2:.3f}, n={len(ph_p_d2)})")

    # 3. Within-Zodiac 12 folios: D1 vs D2 vs Solar Declination
    zod_order = [
        ("f70v2", -7.0), ("f70v1", 7.0), ("f71r", 15.0), ("f71v", 20.0),
        ("f72r1", 23.4), ("f72r2", 20.0), ("f72r3", 15.0),
        ("f72v3", 7.0), ("f72v2", -7.0), ("f72v1", -15.0), ("f73r", -20.0), ("f73v", -23.4),
    ]
    z_decl, z_d1, z_d2 = [], [], []
    for f, decl in zod_order:
        d1, d2 = get_d1_d2(label_fol["Lz"][f])
        if d1 is not None and d2 is not None:
            z_decl.append(decl); z_d1.append(d1); z_d2.append(d2)
    r_zd1, p_zd1 = spearmanr(z_decl, z_d1)
    r_zd2, p_zd2 = spearmanr(z_decl, z_d2)
    r_z12, p_z12 = spearmanr(z_d1, z_d2)
    print(f"  Within-Zodiac (n={len(z_decl)}): D1 vs Decl r={r_zd1:+.3f} (p={p_zd1:.4f}) | D2 vs Decl r={r_zd2:+.3f} (p={p_zd2:.4f}) | D1 vs D2 r={r_z12:+.3f} (p={p_z12:.4f})")

    # 4. Within-Balneo 20 folios: D1 & D2 vs aiin/(aiin+ain) whole-folio mode (Exp668)
    bal_folios = sorted([f for f, s in fol_sec.items() if s == "Balneo"])
    b_d1, b_d2, b_aiin = [], [], []
    for f in bal_folios:
        c = prose_fol[f]
        d1, d2 = get_d1_d2(c)
        if d1 is not None and d2 is not None and (c["aiin"] + c["ain"]) >= 5:
            b_d1.append(d1); b_d2.append(d2)
            b_aiin.append(100.0 * c["aiin"] / (c["aiin"] + c["ain"]))
    r_bd1, p_bd1 = spearmanr(b_d1, b_aiin)
    r_bd2, p_bd2 = spearmanr(b_d2, b_aiin)
    r_b12, p_b12 = spearmanr(b_d1, b_d2)
    print(f"  Within-Balneo (n={len(b_aiin)}): D1 vs aiin% r={r_bd1:+.3f} (p={p_bd1:.4f}) | D2 vs aiin% r={r_bd2:+.3f} (p={p_bd2:.4f}) | D1 vs D2 r={r_b12:+.3f} (p={p_b12:.4f})")

    res = {
        "experiment": "Exp825_825Exp_Milestone_Folio_Level_2x2_Botanical_Compounding_Map",
        "within_scribe_folio_contrasts": contrasts,
        "within_pharma_16": {
            "n_folios": len(pharma_folios),
            "with_lc_n": len(ph_with_lc_d2),
            "with_lc_d2_mean": round(float(np.mean(ph_with_lc_d2)), 1) if ph_with_lc_d2 else 0.0,
            "no_lc_n": len(ph_no_lc_d2),
            "no_lc_d2_mean": round(float(np.mean(ph_no_lc_d2)), 1) if ph_no_lc_d2 else 0.0,
            "lc_presence_d2_mw_p": float(p_lc_d2),
            "prose_vs_lf_d1_r": round(float(r_ph_d1), 4), "prose_vs_lf_d1_p": float(p_ph_d1),
            "prose_vs_lf_d2_r": round(float(r_ph_d2), 4), "prose_vs_lf_d2_p": float(p_ph_d2),
        },
        "within_zodiac_12": {
            "n_folios": len(z_decl),
            "d1_vs_decl_r": round(float(r_zd1), 4), "d1_vs_decl_p": float(p_zd1),
            "d2_vs_decl_r": round(float(r_zd2), 4), "d2_vs_decl_p": float(p_zd2),
            "d1_vs_d2_r": round(float(r_z12), 4), "d1_vs_d2_p": float(p_z12),
        },
        "within_balneo_20": {
            "n_folios": len(b_aiin),
            "d1_vs_aiin_r": round(float(r_bd1), 4), "d1_vs_aiin_p": float(p_bd1),
            "d2_vs_aiin_r": round(float(r_bd2), 4), "d2_vs_aiin_p": float(p_bd2),
            "d1_vs_d2_r": round(float(r_b12), 4), "d1_vs_d2_p": float(p_b12),
        },
    }
    out_p = ROOT / "results/exp825_825exp_milestone_folio_level_2x2_botanical_compounding_map.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp825()
