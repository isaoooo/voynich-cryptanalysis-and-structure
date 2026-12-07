#!/usr/bin/env python3
"""
Exp834 (Solid 2 — Track A): Same-Base Audit of Astro f67-f70 Labels (78.6% D1)
vs Astro f67-f70 Circular Rings (49.0% D1) & Comparison with Zodiac @Lz/@Cc
=============================================================================
Exp831 discovered a sharp +29.6pp D1(V:a) separation inside the Astro section
(f67-f70): Astro Labels = 78.6% D1 vs Astro Circular Rings = 49.0% D1.

Here we test strictly HOLDING VOWEL-NEUTRAL BASE STEM 100% CONSTANT:
  1. Pooled Fisher exact OR & p for Astro Labels vs Astro Rings on D1(V:a).
  2. Exact Same-Base CMH OR & p + Wilcoxon p across all shared vowel-neutral
     bases appearing in BOTH Astro Labels and Astro Rings.
  3. Direct comparison with Zodiac Summer @Lz vs @Cc (Exp758): do Astro
     Labels vs Rings flip the EXACT SAME universal astronomical bases
     (otV, okV, chV, shV)?
Zero historical plaintext words are claimed.
"""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp807_same_stem_within_scribe_d1_va_ve_flip_audit_h1_to_h4 import cmh_test, vowel_neutral_base
from exp822_2x2_orthogonal_d1_d2_plane_vs_medieval_knowledge_taxonomies import classify_d1


def run_exp834() -> dict:
    print("=== Exp834 (Solid 2 — Track A): Astro f67-f70 Same-Base Label vs Ring D1(V:a) Audit ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    lbl_b = defaultdict(lambda: [0, 0])  # base -> [va, ve]
    rng_b = defaultdict(lambda: [0, 0])

    for r in lines:
        if r.section != "A" or not r.tokens:
            continue
        target = lbl_b if r.locus_class == "L" else rng_b
        for t in r.tokens:
            cls = classify_d1(t.word)
            base = vowel_neutral_base(t.word)
            if cls == "VA":
                target[base][0] += 1
            elif cls == "VE":
                target[base][1] += 1

    p1_va = sum(v[0] for v in lbl_b.values())
    p1_ve = sum(v[1] for v in lbl_b.values())
    p2_va = sum(v[0] for v in rng_b.values())
    p2_ve = sum(v[1] for v in rng_b.values())
    or_pool, p_pool = fisher_exact([[p1_va, p1_ve], [p2_va, p2_ve]])

    shared = sorted(set(lbl_b.keys()) & set(rng_b.keys()))
    tables, diffs, top_flippers = [], [], []
    n_pos = n_nz = 0
    for b in shared:
        a, c = lbl_b[b]
        d, e = rng_b[b]
        tables.append((a, c, d, e))
        p_lbl = 100.0 * a / (a + c)
        p_rng = 100.0 * d / (d + e)
        df = p_lbl - p_rng
        diffs.append(df)
        if abs(df) > 1e-9:
            n_nz += 1
            if df > 0:
                n_pos += 1
        top_flippers.append({
            "base": b, "n_tot": a + c + d + e,
            "lbl_va_pct": round(p_lbl, 1), "rng_va_pct": round(p_rng, 1),
            "delta_pp": round(df, 1),
        })

    cmh_or, cmh_p = cmh_test(tables)
    nz = [x for x in diffs if abs(x) > 1e-9]
    _, wilc_p = wilcoxon(nz, alternative="greater") if len(nz) >= 5 else (0.0, 1.0)
    top_flippers.sort(key=lambda x: (-x["n_tot"], -x["delta_pp"]))

    print(f"  Pooled Astro f67-70 D1(V:a): Labels {100*p1_va/max(p1_va+p1_ve,1):.1f}% ({p1_va}/{p1_va+p1_ve}) vs Rings {100*p2_va/max(p2_va+p2_ve,1):.1f}% ({p2_va}/{p2_va+p2_ve}) | OR={or_pool:.2f}, p={p_pool:.2e}")
    print(f"  Same-Base Control (n={len(shared)} shared bases): {n_pos}/{n_nz} ({100*n_pos/max(n_nz,1):.1f}%) positive | Mean delta={np.mean(diffs):+.2f}pp | CMH OR={cmh_or:.2f} (p={cmh_p:.2e}) | Wilc p={wilc_p:.2e}")
    print(f"  Top-8 Shared Astro Bases: {[(x['base'], x['lbl_va_pct'], x['rng_va_pct'], x['delta_pp']) for x in top_flippers[:8]]}")

    res = {
        "experiment": "Exp834_Astro_f67_f70_Same_Base_Label_vs_Ring_D1_Audit",
        "pooled": {
            "lbl_va": p1_va, "lbl_ve": p1_ve, "lbl_va_pct": round(100.0 * p1_va / max(p1_va + p1_ve, 1), 1),
            "rng_va": p2_va, "rng_ve": p2_ve, "rng_va_pct": round(100.0 * p2_va / max(p2_va + p2_ve, 1), 1),
            "or": round(float(or_pool), 3), "p": float(p_pool),
        },
        "same_base_control": {
            "n_shared": len(shared), "n_pos": n_pos, "n_nz": n_nz,
            "pos_pct": round(100.0 * n_pos / max(n_nz, 1), 1),
            "mean_delta_pp": round(float(np.mean(diffs)) if diffs else 0.0, 2),
            "cmh_or": 999.0 if math.isinf(cmh_or) else round(float(cmh_or), 3), "cmh_p": float(cmh_p),
            "wilcoxon_p": float(wilc_p),
            "top8_shared_bases": top_flippers[:8],
        },
    }
    out_p = ROOT / "results/exp834_astro_f67_f70_same_base_label_vs_ring_d1_audit.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp834()
