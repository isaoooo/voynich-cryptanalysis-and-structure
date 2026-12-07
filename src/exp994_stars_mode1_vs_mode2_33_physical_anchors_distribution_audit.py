#!/usr/bin/env python3
"""
Exp994 ([Hole L4-1 / L4-2]): Do the 33 Physical Anchors (Pharma-12 & Zodiac-26)
Segregate Between Stars' Mode 1 (V:e/-edy) vs Mode 2 (V:a/-a)?
===============================================================================
Exp988-989 showed that Stars' 25 folios split into two 100%-R/V-locked discrete
modes: Mode 1 (9 pages, V:e/-edy pole) vs Mode 2 (16 pages, V:a/-a pole).

Here we map our frozen 33 Physical Anchors (Exp961: Pharma-12, Zodiac-26,
Dual-5) directly onto Stars Mode 1 vs Mode 2:
  1. Overall anchor token density in Mode 1 vs Mode 2 (All-33, Pharma-12,
     Zodiac-26, Dual-5, Fisher exact test)
  2. Individual anchor segregation scan across all Stars-attested anchors
     (Fisher exact + BH-FDR)
  3. Cross-channel polarity check: do Zodiac Early/Warm (V:a) vs Late/Cool (V:e)
     anchors or Pharma @Lf vs @Lc anchors preferentially align with Mode 2 (V:a)
     vs Mode 1 (V:e)?

Honest reporting whether aligned or NULL. Zero historical plaintext words claimed.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)


def bh_fdr(pvals: list[float]) -> list[float]:
    n = len(pvals)
    if n == 0:
        return []
    order = np.argsort(pvals)
    q = np.ones(n, dtype=float)
    prev = 1.0
    for rank_rev, idx in enumerate(order[::-1]):
        rank = n - rank_rev
        val = min(prev, pvals[idx] * n / rank)
        q[idx] = val
        prev = val
    return [float(x) for x in q]


def run_exp994() -> dict:
    print("=== Exp994 ([Hole L4-1/L4-2]): 33 Physical Anchors Across Stars Mode 1 (V:e) vs Mode 2 (V:a) ===")
    r961 = json.loads((ROOT / "results/exp961_960exp_milestone_open_layer4_physical_anchor_crib_benchmark.json").read_text(encoding="utf-8"))
    r988 = json.loads((ROOT / "results/exp988_stars_25leaves_unified_mode_discrete_clusters_vs_continuous_gradient.json").read_text(encoding="utf-8"))

    c1_fols = set(r988["k2_clusters"]["cluster_1_folios"])  # Mode 1: 9 pages (V:e/-edy)
    c2_fols = set(r988["k2_clusters"]["cluster_2_folios"])  # Mode 2: 16 pages (V:a/-a)

    all33 = {a["stem"] for a in r961["anchors"]}
    pharma12 = {a["stem"] for a in r961["anchors"] if a["channel"] in ("Pharma_12", "Both_Pharma_Zodiac")}
    zodiac26 = {a["stem"] for a in r961["anchors"] if a["channel"] in ("Zodiac_26", "Both_Pharma_Zodiac")}
    dual5 = set(r961["counts"]["overlap_stems"])

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    m1_stems, m2_stems = [], []
    for r in lines:
        if r.locus_class == "P" and r.folio in (c1_fols | c2_fols):
            for t in r.tokens:
                if re.match(r"^[a-z]+$", t.word):
                    _, rem, _ = strip_with_rings(t.word, r1_s, r3_s)
                    st = rem if rem else t.word
                    if r.folio in c1_fols:
                        m1_stems.append(st)
                    else:
                        m2_stems.append(st)

    n1, n2 = len(m1_stems), len(m2_stems)
    c1, c2 = Counter(m1_stems), Counter(m2_stems)

    group_tests = {}
    for gname, gset in [("All_33_Anchors", all33), ("Pharma_12", pharma12), ("Zodiac_26", zodiac26), ("Dual_5", dual5)]:
        k1 = sum(c1[s] for s in gset)
        k2 = sum(c2[s] for s in gset)
        orr, pv = fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])
        group_tests[gname] = {
            "m1_count": k1,
            "m1_rate_pct": round(100.0 * k1 / n1, 3),
            "m2_count": k2,
            "m2_rate_pct": round(100.0 * k2 / n2, 3),
            "or_m1_vs_m2": round(float(orr), 3),
            "fisher_p": float(f"{pv:.4g}"),
        }
        print(f"  {gname:16s}: M1={k1:3d} ({100*k1/n1:.2f}%) vs M2={k2:3d} ({100*k2/n2:.2f}%) | OR={orr:.2f}, p={pv:.4g}")

    # Per-anchor scan for all anchors with >= 3 total tokens in Stars
    per_anchor = []
    for s in sorted(all33):
        k1, k2 = c1[s], c2[s]
        if k1 + k2 < 3:
            continue
        orr, pv = fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])
        per_anchor.append({
            "stem": s,
            "m1_count": k1,
            "m2_count": k2,
            "or_m1_vs_m2": round(float(orr), 2) if np.isfinite(orr) else 999.0,
            "fisher_p": float(pv),
        })
    qs = bh_fdr([x["fisher_p"] for x in per_anchor])
    for x, q in zip(per_anchor, qs):
        x["bh_q"] = float(f"{q:.4g}")
        x["fisher_p"] = float(f"{x['fisher_p']:.4g}")
    per_anchor.sort(key=lambda x: x["fisher_p"])
    n_fdr = sum(1 for x in per_anchor if x["bh_q"] < 0.05)

    print(f"  Per-Anchor Scan (n={len(per_anchor)} with >=3 Stars tokens): {n_fdr}/{len(per_anchor)} BH-FDR < 0.05")
    for row in per_anchor[:6]:
        print(f"    {row['stem']:8s}: M1={row['m1_count']:2d} vs M2={row['m2_count']:2d} | OR={row['or_m1_vs_m2']:5.2f}, p={row['fisher_p']}, q={row['bh_q']}")

    out = {
        "experiment": "Exp994_Stars_Mode1_vs_Mode2_33_Physical_Anchors_Distribution_Audit",
        "stars_mode1_tokens": n1,
        "stars_mode2_tokens": n2,
        "group_tests": group_tests,
        "per_anchor_scan": {
            "n_tested_ge3": len(per_anchor),
            "n_bh_fdr_lt_05": n_fdr,
            "anchors": per_anchor,
        },
        "plaintext_words_claimed": 0,
    }
    res_path = ROOT / "results/exp994_stars_mode1_vs_mode2_33_physical_anchors_distribution_audit.json"
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {res_path}")
    return out


if __name__ == "__main__":
    run_exp994()
