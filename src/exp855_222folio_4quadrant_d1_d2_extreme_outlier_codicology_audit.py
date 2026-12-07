#!/usr/bin/env python3
"""
Exp855 (Solid 2 — Track A): Full-Codex 4-Quadrant D1 x D2 Extreme Outlier &
Codicological Scan Across All Powered Folios
=============================================================================
Exp852 showed that both physical dials (D1 V:a/V:e and D2 ok-/ot-) reset at
section boundaries while staying steady within quires. Here we scan EVERY
powered folio in MS 408 on the standardized (z_D1, z_D2) plane to:
  1. Map the 4-quadrant distribution (Q1 Dry+Compound, Q2 Dry+Raw,
     Q3 Wet+Compound, Q4 Wet+Raw) across sections (exact chi2 & Cramer's V).
  2. Identify the Top-3 extreme outlier folios in EACH quadrant and the
     Top-10 overall radial outliers with their Quire, Scribe H, and Section,
     checking whether known special folios (f57v, f58r/v, f66r, f86v6,
     Pharma f99-f102, Balneo f75-f84) surface automatically!
Zero historical plaintext words are claimed.
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import chi2_contingency, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section
from exp822_2x2_orthogonal_d1_d2_plane_vs_medieval_knowledge_taxonomies import classify_d1


def run_exp855() -> dict:
    print("=== Exp855 (Solid 2 — Track A): Full-Codex 4-Quadrant D1 x D2 Extreme Outlier Audit ===")
    lines, _, meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    by_fol = defaultdict(list)
    for r in lines:
        if r.tokens:
            by_fol[r.folio].extend(t.word for t in r.tokens)

    rows = []
    for fol, ws in sorted(by_fol.items()):
        va = sum(1 for w in ws if classify_d1(w) == "VA")
        ve = sum(1 for w in ws if classify_d1(w) == "VE")
        ok = sum(1 for w in ws if w.startswith("ok") and len(w) >= 3)
        ot = sum(1 for w in ws if w.startswith("ot") and len(w) >= 3)
        if (va + ve) >= 10 and (ok + ot) >= 8:
            rows.append({
                "folio": fol,
                "quire": str(meta.get(fol, {}).get("Q", "?")),
                "scribe": f"H{meta.get(fol, {}).get('H', '?')}",
                "section": map_section(meta.get(fol, {}).get("I", "?"), meta.get(fol, {}).get("L", "?")),
                "n_tok": len(ws),
                "d1_pct": round(100.0 * va / (va + ve), 1),
                "d2_pct": round(100.0 * ok / (ok + ot), 1),
            })

    d1_arr = np.array([x["d1_pct"] for x in rows])
    d2_arr = np.array([x["d2_pct"] for x in rows])
    m1, s1 = float(np.mean(d1_arr)), float(np.std(d1_arr))
    m2, s2 = float(np.mean(d2_arr)), float(np.std(d2_arr))
    r_orth, p_orth = spearmanr(d1_arr, d2_arr)

    quad_buckets = defaultdict(list)
    sec_quad = defaultdict(Counter)
    for x in rows:
        z1 = (x["d1_pct"] - m1) / s1
        z2 = (x["d2_pct"] - m2) / s2
        rad = math.sqrt(z1 * z1 + z2 * z2)
        if z1 >= 0 and z2 >= 0:
            q = "Q1_Dry_Compound"
        elif z1 >= 0 and z2 < 0:
            q = "Q2_Dry_Raw"
        elif z1 < 0 and z2 >= 0:
            q = "Q3_Wet_Compound"
        else:
            q = "Q4_Wet_Raw"
        x["z_d1"] = round(z1, 2)
        x["z_d2"] = round(z2, 2)
        x["radial_z"] = round(rad, 2)
        x["quadrant"] = q
        quad_buckets[q].append(x)
        sec_quad[x["section"]][q] += 1

    # Chi2 test: 5 major sections x 4 quadrants
    maj_secs = [s for s, cnt in sec_quad.items() if sum(cnt.values()) >= 8]
    qs = ["Q1_Dry_Compound", "Q2_Dry_Raw", "Q3_Wet_Compound", "Q4_Wet_Raw"]
    ctab = [[sec_quad[s][q] for q in qs] for s in sorted(maj_secs)]
    chi2, p_chi2, _, _ = chi2_contingency(ctab)
    n_tab = sum(sum(r) for r in ctab)
    cramers_v = math.sqrt(chi2 / max(n_tab * (min(len(ctab), 4) - 1), 1))

    print(
        f"  Powered Folios: n={len(rows)} | Mean D1={m1:.1f}% (SD={s1:.1f}) | Mean D2={m2:.1f}% (SD={s2:.1f}) | "
        f"Orthogonality r={r_orth:+.4f} (p={p_orth:.4f})"
    )
    print(f"  Section x 4-Quadrant Contingency ({len(maj_secs)} sections, n={n_tab}): chi2={chi2:.2f}, p={p_chi2:.3e}, V={cramers_v:.3f}")

    top_by_q = {}
    for q in qs:
        items = sorted(quad_buckets[q], key=lambda x: x["radial_z"], reverse=True)
        top_by_q[q] = items[:4]
        top_str = ", ".join(f"{x['folio']}({x['section']}/{x['scribe']} D1={x['d1_pct']}% D2={x['d2_pct']}% r={x['radial_z']})" for x in items[:3])
        print(f"  [{q:15s} n={len(items):2d}] Top-3: {top_str}")

    top10_radial = sorted(rows, key=lambda x: x["radial_z"], reverse=True)[:10]

    res = {
        "experiment": "Exp855_222Folio_4Quadrant_D1_D2_Extreme_Outlier_Codicology_Audit",
        "n_powered_folios": len(rows),
        "global_means": {"d1_mean": round(m1, 2), "d1_sd": round(s1, 2), "d2_mean": round(m2, 2), "d2_sd": round(s2, 2)},
        "orthogonality": {"spearman_r": round(float(r_orth), 4), "p": float(p_orth)},
        "section_x_4quadrant_chi2": {
            "n_sections": len(maj_secs), "n_folios": n_tab,
            "chi2": round(float(chi2), 2), "p": float(p_chi2), "cramers_v": round(cramers_v, 3),
            "counts_by_section": {s: dict(sec_quad[s]) for s in sorted(maj_secs)},
        },
        "top4_by_quadrant": top_by_q,
        "top10_radial_outliers": top10_radial,
    }
    out_p = ROOT / "results/exp855_222folio_4quadrant_d1_d2_extreme_outlier_codicology_audit.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp855()
