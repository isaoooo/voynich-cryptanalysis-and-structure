#!/usr/bin/env python3
"""
Exp1008 ([Layer-4 Breakthrough Phase]): Stars All-Paragraph 4-Zone Template
Decomposition & Direct Connection to Pharma @Lf (Plant Parts) vs @Lc (Jars)
===========================================================================
Using Exp1007's extracted distributional substitution classes (C1..CK*), we:
  1. Decompose ALL paragraphs in Stars (f58r/v, f103r-f116r) into 4 structural
     template zones:
       - Z1: Line-0 Independent Header (`is_para_start_line`)
       - Z2: Body Line-Start (`W_0`, non-Line-0)
       - Z3: Body Interior (`W_1..W_{L-2}`, non-Line-0)
       - Z4: Body Line-End (`W_last`, non-Line-0)
     measuring the exact Class x Zone contingency matrix (Chi2, Cramer's V,
     and dominant class in every template slot) AND Mode-1 vs Mode-2 shifts!
  2. Connect Pharma `@Lf` (Plant Parts) vs `@Lc` (Jars) onto this EXACT
     4-zone template:
     - Map all prose occurrences of `@Lf`-exclusive vs `@Lc`-exclusive stems
       (and their nearest Exp1007 class) to measure WHICH template zone and
       WHICH paradigm class corresponds to Plant Parts (`@Lf`) vs Jars (`@Lc`)!

Zero historical plaintext words are claimed.
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import chi2_contingency, fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)


def run_exp1008() -> dict:
    print("=== Exp1008 ([Layer-4 Pivot]): Stars 4-Zone Template Decomposition & Pharma @Lf/@Lc Role Connection ===")
    r1007 = json.loads((ROOT / "results/exp1007_top50_core_and_affix_distributional_paradigm_substitution_classes.json").read_text(encoding="utf-8"))
    r988 = json.loads((ROOT / "results/exp988_stars_25leaves_unified_mode_discrete_clusters_vs_continuous_gradient.json").read_text(encoding="utf-8"))

    s2c = r1007["stem_to_class"]
    class_ids = [cl["class_id"] for cl in r1007["stem_paradigm_classes"]] + ["RARE"]
    stars_m1 = set(r988["k2_clusters"]["cluster_1_folios"])
    stars_m2 = set(r988["k2_clusters"]["cluster_2_folios"])

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def get_stem(w: str) -> str:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        return rem if rem else w

    # 1. Stars All-Paragraph 4-Zone Template Matrix
    zones = ["Z1_Line0_Header", "Z2_Body_W0", "Z3_Body_Interior", "Z4_Body_Wlast"]
    z_cls = {z: Counter() for z in zones}
    mode_cls = {"Mode1_Ve": Counter(), "Mode2_Va": Counter()}
    n_stars_paras = 0

    for r in lines:
        if r.locus_class != "P" or r.section != "S":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.is_para_start_line:
            n_stars_paras += 1
        n = len(ws)
        for i, w in enumerate(ws):
            st = get_stem(w)
            cid = s2c.get(st, "RARE")
            if r.is_para_start_line:
                z = "Z1_Line0_Header"
            elif i == 0:
                z = "Z2_Body_W0"
            elif i == n - 1:
                z = "Z4_Body_Wlast"
            else:
                z = "Z3_Body_Interior"
            z_cls[z][cid] += 1
            if r.folio in stars_m1:
                mode_cls["Mode1_Ve"][cid] += 1
            elif r.folio in stars_m2:
                mode_cls["Mode2_Va"][cid] += 1

    mat = np.array([[z_cls[z][c] for c in class_ids] for z in zones], dtype=float)
    chi2_z, p_z, _, _ = chi2_contingency(mat)
    cramers_v = math.sqrt(chi2_z / (mat.sum() * (min(mat.shape) - 1)))

    zone_profiles = {}
    for z in zones:
        zt = sum(z_cls[z].values())
        tot_all = mat.sum()
        prof = {}
        for idx_c, c in enumerate(class_ids):
            k = z_cls[z][c]
            ct = float(mat[:, idx_c].sum())
            exp_rate = ct / tot_all
            obs_rate = k / max(1, zt)
            prof[c] = {"count": k, "pct": round(100.0 * obs_rate, 1), "lift": round(obs_rate / max(exp_rate, 1e-9), 2)}
        zone_profiles[z] = prof

    # Mode 1 vs Mode 2 class shift
    m_mat = np.array([[mode_cls["Mode1_Ve"][c], mode_cls["Mode2_Va"][c]] for c in class_ids], dtype=float)
    chi2_m, p_m, _, _ = chi2_contingency(m_mat)
    mode_shift = {}
    m1_t, m2_t = sum(mode_cls["Mode1_Ve"].values()), sum(mode_cls["Mode2_Va"].values())
    for c in class_ids:
        k1, k2 = mode_cls["Mode1_Ve"][c], mode_cls["Mode2_Va"][c]
        orr, pv = fisher_exact([[k1, m1_t - k1], [k2, m2_t - k2]])
        mode_shift[c] = {
            "m1_pct": round(100.0 * k1 / m1_t, 2),
            "m2_pct": round(100.0 * k2 / m2_t, 2),
            "or_m1_vs_m2": round(float(orr), 2),
            "fisher_p": float(f"{pv:.4g}"),
        }

    # 2. Pharma @Lf (Plant Parts) vs @Lc (Jars) -> 4-Zone Prose Template Connection
    lf_stems, lc_stems = set(), set()
    for r in lines:
        if r.section == "P" and r.locus_type.startswith("@Lf"):
            for t in r.tokens:
                if re.match(r"^[a-z]+$", t.word):
                    lf_stems.add(get_stem(t.word))
        elif r.section == "P" and r.locus_type.startswith("@Lc"):
            for t in r.tokens:
                if re.match(r"^[a-z]+$", t.word):
                    lc_stems.add(get_stem(t.word))
    lf_only = lf_stems - lc_stems
    lc_only = lc_stems - lf_stems

    # Count where @Lf-only vs @Lc-only stems land across the 4 template zones in ALL codex prose AND in Stars
    lf_z, lc_z = Counter(), Counter()
    lf_c, lc_c = Counter(), Counter()
    for r in lines:
        if r.locus_class != "P":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        n = len(ws)
        for i, w in enumerate(ws):
            st = get_stem(w)
            z = "Z1_Line0_Header" if r.is_para_start_line else ("Z2_Body_W0" if i == 0 else ("Z4_Body_Wlast" if i == n - 1 else "Z3_Body_Interior"))
            cid = s2c.get(st, "RARE")
            if st in lf_only:
                lf_z[z] += 1
                lf_c[cid] += 1
            elif st in lc_only:
                lc_z[z] += 1
                lc_c[cid] += 1

    z_mat_ph = np.array([[lf_z[z], lc_z[z]] for z in zones], dtype=float)
    chi2_ph, p_ph, _, _ = chi2_contingency(z_mat_ph)
    lf_tot, lc_tot = sum(lf_z.values()), sum(lc_z.values())
    ph_zone_comp = {}
    for z in zones:
        k1, k2 = lf_z[z], lc_z[z]
        orr, pv = fisher_exact([[k1, lf_tot - k1], [k2, lc_tot - k2]])
        ph_zone_comp[z] = {
            "lf_pct": round(100.0 * k1 / max(1, lf_tot), 2),
            "lc_pct": round(100.0 * k2 / max(1, lc_tot), 2),
            "or_lf_vs_lc": round(float(orr), 2),
            "fisher_p": float(f"{pv:.4g}"),
        }

    print(f"  Stars Template ({n_stars_paras} paras): Zone x Class Chi2={chi2_z:.1f}, V={cramers_v:.3f}, p={p_z:.3e}")
    for z in zones:
        top_c = sorted(zone_profiles[z].items(), key=lambda kv: kv[1]["lift"], reverse=True)[:2]
        print(f"    {z:18s}: top lifts = {[(k, v['pct'], v['lift']) for k, v in top_c]}")
    print(f"  Stars Mode 1 (V:e) vs Mode 2 (V:a) Class Shift: Chi2={chi2_m:.1f}, p={p_m:.3e}")
    print(f"  Pharma @Lf-only (n={lf_tot}) vs @Lc-only (n={lc_tot}) across 4 Template Zones: Chi2={chi2_ph:.1f}, p={p_ph:.4g}")
    for z, row in ph_zone_comp.items():
        print(f"    {z:18s}: @Lf={row['lf_pct']:5.1f}% vs @Lc={row['lc_pct']:5.1f}% (OR={row['or_lf_vs_lc']:.2f}, p={row['fisher_p']})")

    out = {
        "experiment": "Exp1008_Stars_All_Paragraphs_Template_Decomposition_and_Pharma_LfLc_Mapping",
        "n_stars_paragraphs": n_stars_paras,
        "zone_x_class_chi2": round(float(chi2_z), 2),
        "zone_x_class_cramers_v": round(cramers_v, 4),
        "zone_x_class_p": float(f"{p_z:.4g}"),
        "zone_profiles": zone_profiles,
        "stars_mode1_vs_mode2_class_shift": {"chi2": round(float(chi2_m), 2), "p": float(f"{p_m:.4g}"), "by_class": mode_shift},
        "pharma_lf_vs_lc_4zone_mapping": {
            "lf_only_prose_tokens": lf_tot,
            "lc_only_prose_tokens": lc_tot,
            "chi2": round(float(chi2_ph), 2),
            "p_value": float(f"{p_ph:.4g}"),
            "by_zone": ph_zone_comp,
        },
        "plaintext_words_claimed": 0,
    }
    res_path = ROOT / "results/exp1008_stars_all_paragraphs_template_decomposition_and_pharma_lflc_mapping.json"
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {res_path}")
    return out


if __name__ == "__main__":
    run_exp1008()
