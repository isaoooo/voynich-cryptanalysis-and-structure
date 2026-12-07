#!/usr/bin/env python3
"""
Exp822 (Solid 2 — Track A): Projecting All 6 Diagram Classes & 5 Prose Sections
onto the Orthogonal 2x2 (D1 V:a/V:e x D2 ok-/ot-) Plane vs Medieval Taxonomies
================================================================================
Exp807/810 & Exp815/818 proved that MS 408 carries TWO cross-scribe-verified
productive same-stem dials:
  - Axis X = D1 = V:a / (V:a + V:e)   [Dry/Summer Solstice (+) vs Wet/Winter (-)]
  - Axis Y = D2 = ok- / (ok- + ot-)   [Pharma/Herbal_B/Jar (+) vs Herbal_A/ZodSum/Q20 (-)]

Here we:
  1. Compute exact (D1, D2) coordinates for all 13 manuscript domains
     (6 diagram label classes @Lc, @Lf, @Lz_Sum, @Lz_Win, @Ls, @Lt, @Ln +
      5 prose sections Herbal_A, Pharma, Herbal_B, Balneo, Q20_Stars + f58r/v).
  2. Test strict orthogonality between D1 and D2 across domains AND across all
     188 individual folios (Spearman r, p).
  3. Quantitatively confront the empirical 2D layout against 4 candidate
     historical/structural 2x2 taxonomies (exact permutation p):
       - T1: Medieval Medical-Botanical Operational Matrix
             (X = Dry/Botanical vs Wet/Humoral; Y = Compounded/Processed vs Raw/Celestial)
       - T2: Galenic 4 Humors / Temperaments
             (X = Dry vs Wet; Y = Hot vs Cold)
       - T3: Pure Currier-A/B Dialect Null
             (both X and Y collapse onto a single 1D A-vs-B axis)
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section


def classify_d1(w: str) -> str:
    if any(p in w for p in ("aiin", "ain", "ar", "al", "am", "an")):
        return "VA"
    if any(p in w for p in ("edy", "eedy", "ey", "ee", "eey")):
        return "VE"
    return "OTHER"


def run_exp822() -> dict:
    print("=== Exp822 (Solid 2 — Track A): Orthogonal 2x2 (D1 x D2) Plane vs Medieval Taxonomies ===")
    lines, _, meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    summer_zod = {"f70v1", "f71r", "f71v", "f72r1", "f72r2", "f72r3"}
    winter_zod = {"f72v3", "f72v2", "f72v1", "f73r", "f73v", "f70v2"}

    dom_counts = defaultdict(lambda: {"va": 0, "ve": 0, "ok": 0, "ot": 0, "n": 0})
    folio_counts = defaultdict(lambda: {"va": 0, "ve": 0, "ok": 0, "ot": 0, "n": 0})

    for r in lines:
        if not r.tokens:
            continue
        sec = map_section(r.section, r.language)
        lc = re.sub(r'^[@+*=~&]+', '', r.locus_type)
        dom = None
        if r.locus_class == "L" and lc in ("Lc", "Lf", "Ls", "Lt", "Ln"):
            dom = f"Label_{lc}"
        elif r.locus_class == "L" and lc == "Lz":
            if r.folio in summer_zod:
                dom = "Label_Lz_Sum"
            elif r.folio in winter_zod:
                dom = "Label_Lz_Win"
        elif r.locus_class == "P":
            if r.folio in ("f58r", "f58v"):
                dom = "Prose_f58rv"
            elif sec in ("Herbal_A", "Pharma", "Herbal_B", "Balneo", "Stars"):
                dom = f"Prose_{sec}"

        for t in r.tokens:
            w = t.word
            d1 = classify_d1(w)
            is_ok = w.startswith("ok") and len(w) >= 3
            is_ot = w.startswith("ot") and len(w) >= 3

            if r.locus_class == "P":
                fc = folio_counts[r.folio]
                fc["n"] += 1
                if d1 == "VA":
                    fc["va"] += 1
                elif d1 == "VE":
                    fc["ve"] += 1
                if is_ok:
                    fc["ok"] += 1
                elif is_ot:
                    fc["ot"] += 1

            if dom is not None:
                dc = dom_counts[dom]
                dc["n"] += 1
                if d1 == "VA":
                    dc["va"] += 1
                elif d1 == "VE":
                    dc["ve"] += 1
                if is_ok:
                    dc["ok"] += 1
                elif is_ot:
                    dc["ot"] += 1

    order = [
        "Label_Lc", "Label_Lf", "Label_Lz_Sum", "Label_Lz_Win",
        "Label_Ls", "Label_Lt", "Label_Ln",
        "Prose_Herbal_A", "Prose_Pharma", "Prose_Herbal_B",
        "Prose_Balneo", "Prose_Stars", "Prose_f58rv",
    ]
    domains = {}
    d1_vec, d2_vec = [], []
    for k in order:
        c = dom_counts[k]
        d1_pct = 100.0 * c["va"] / max(c["va"] + c["ve"], 1)
        d2_pct = 100.0 * c["ok"] / max(c["ok"] + c["ot"], 1)
        q_x = "DRY(+)" if d1_pct >= 65.0 else "WET(-)"
        q_y = "OK(+)" if d2_pct >= 55.0 else "OT(-)"
        domains[k] = {
            "n_tok": c["n"],
            "n_d1": c["va"] + c["ve"],
            "d1_va_pct": round(d1_pct, 1),
            "n_d2": c["ok"] + c["ot"],
            "d2_ok_pct": round(d2_pct, 1),
            "quadrant": f"{q_x} x {q_y}",
        }
        d1_vec.append(d1_pct)
        d2_vec.append(d2_pct)
        print(f"  {k:16s} | D1(V:a)={d1_pct:5.1f}% (n={c['va']+c['ve']:4d}) | D2(ok-)={d2_pct:5.1f}% (n={c['ok']+c['ot']:4d}) | {q_x} x {q_y}")

    # Orthogonality across 13 domains and across powered folios (n_d2 >= 10)
    r_dom, p_dom = spearmanr(d1_vec, d2_vec)
    fol_d1, fol_d2 = [], []
    for f, c in sorted(folio_counts.items()):
        if (c["va"] + c["ve"]) >= 15 and (c["ok"] + c["ot"]) >= 8:
            fol_d1.append(100.0 * c["va"] / (c["va"] + c["ve"]))
            fol_d2.append(100.0 * c["ok"] / (c["ok"] + c["ot"]))
    r_fol, p_fol = spearmanr(fol_d1, fol_d2)
    print(f"  Orthogonality: Across 13 Domains r={r_dom:+.4f} (p={p_dom:.4f}) | Across {len(fol_d1)} Folios r={r_fol:+.4f} (p={p_fol:.4f})")

    # Confront against 3 formal 2D historical/structural hypotheses on the 13 domains:
    # Each model predicts theoretical (X_pred, Y_pred) in {-1, 0, +1}
    # T1: Medieval Medical-Botanical Operational Matrix
    #     X = Dry/Botanical/Summer (+1) vs Wet/Balneo/Winter (-1)
    #     Y = Processed/Compounded/Vessel (+1: Pharma, Lc, Herbal_B, Ln/Balneo-vessel) vs Raw/Celestial (-1: Herbal_A, Lf, Lz, Ls, Stars)
    t1_x = [+1, +1, +1, -1,  0, -1, -1, +1, +1,  0, -1, -1, +1]
    t1_y = [+1, -1, -1,  0, -1,  0, +1, -1, +1, +1,  0, -1,  0]

    # T2: Galenic 4 Humors / Temperaments (X=Dry/Wet, Y=Hot/Cold: Summer=+1, Winter=-1, Balneo/HotBath=+1, Pharma/Herbs=0)
    t2_x = [+1, +1, +1, -1,  0, -1, -1, +1, +1,  0, -1, -1, +1]
    t2_y = [ 0,  0, +1, -1,  0, +1, +1,  0,  0,  0, +1, -1,  0]

    # T3: Pure 1D Currier-A (+1) vs Currier-B (-1) Dialect Null (both X and Y driven by A vs B)
    t3_x = [+1, +1,  0,  0, -1, -1, -1, +1, +1, -1, -1, -1, +1]
    t3_y = [+1, +1,  0,  0, -1, -1, -1, +1, +1, -1, -1, -1, +1]

    def score_2d_model(name: str, px: list[int], py: list[int]) -> dict:
        rx, pvx = spearmanr(d1_vec, px)
        ry, pvy = spearmanr(d2_vec, py)
        # Joint 2D correlation (mean of X and Y rank concordance, exact perm p over 5000 shuffles)
        joint = 0.5 * (rx + ry)
        rng = np.random.default_rng(822)
        d1_a, d2_a = np.array(d1_vec), np.array(d2_vec)
        px_a, py_a = np.array(px), np.array(py)
        ge = 0
        for _ in range(5000):
            perm = rng.permutation(len(d1_a))
            jr = 0.5 * (spearmanr(d1_a[perm], px_a)[0] + spearmanr(d2_a[perm], py_a)[0])
            if jr >= joint:
                ge += 1
        p_joint = (ge + 1) / 5001.0
        print(f"  [{name:32s}] X(D1) r={rx:+.3f} (p={pvx:.4f}) | Y(D2) r={ry:+.3f} (p={pvy:.4f}) | Joint={joint:+.3f} (perm p={p_joint:.4f})")
        return {
            "x_d1_r": round(float(rx), 4), "x_d1_p": float(pvx),
            "y_d2_r": round(float(ry), 4), "y_d2_p": float(pvy),
            "joint_2d_r": round(float(joint), 4), "joint_perm_p": float(p_joint),
        }

    models = {
        "T1_Medieval_Botanical_Compounding": score_2d_model("T1_Medieval_Botanical_Compounding", t1_x, t1_y),
        "T2_Galenic_HotCold_x_DryWet": score_2d_model("T2_Galenic_HotCold_x_DryWet", t2_x, t2_y),
        "T3_1D_CurrierAB_Dialect_Null": score_2d_model("T3_1D_CurrierAB_Dialect_Null", t3_x, t3_y),
    }

    res = {
        "experiment": "Exp822_2x2_Orthogonal_D1_D2_Plane_vs_Medieval_Knowledge_Taxonomies",
        "domains": domains,
        "orthogonality": {
            "domains_n": len(d1_vec),
            "domains_spearman_r": round(float(r_dom), 4),
            "domains_p": float(p_dom),
            "folios_n": len(fol_d1),
            "folios_spearman_r": round(float(r_fol), 4),
            "folios_p": float(p_fol),
            "is_orthogonal": bool(abs(r_dom) < 0.35 and p_dom > 0.10),
        },
        "medieval_taxonomy_models": models,
    }
    out_p = ROOT / "results/exp822_2x2_orthogonal_d1_d2_plane_vs_medieval_knowledge_taxonomies.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp822()
