#!/usr/bin/env python3
"""
Exp906 ([Hole L4-1 / L3-2]): Acid Test on Herbal-A (Different Plants on Recto vs Verso)
— Does Same-Leaf R/V Rare-Stem Cohesion Happen Even When R & V Depict DIFFERENT Plants?
=======================================================================================
Exp902 showed that in Quire 20 Stars, SameLeaf R/V shares rare stems strongly
(1.29x Drop Top-20, p=8.1e-16; 1.17x Drop Top-50, p=9.8e-3), then drops off a cliff
to 0.95x / 0.88x on FacingSpread (next leaf).

Decisive control on Herbal-A (f1r-f66v, Currier A):
  In Herbal-A, almost every recto (r) and verso (v) of the SAME physical parchment leaf
  depicts TWO COMPLETELY DIFFERENT PLANT SPECIES.
  - If Herbal-A shows the EXACT same SameLeaf R/V >> FacingSpread surge on rare stems
    (Drop Top-20, Drop Top-50, and Distant_Lev2+), then the R/V surge is a PHYSICAL
    WRITING-SESSION EFFECT (writing front & back of one sheet in one sitting), NOT
    shared plant/topic meaning!
  - Conversely, if Herbal-A R/V collapses on rare / ortho-distant stems while Stars
    survives, Stars' leaf cohesion genuinely exceeds the 1-leaf session baseline.

Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)
from exp905_stars_leaf_cohesion_ortho_distant_lev3_vs_lev2_family_test import lev


def jacc(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def folio_num_side(fol: str) -> tuple[int, str]:
    m = re.match(r"^f(\d+)([rv])$", fol)
    return (int(m.group(1)), m.group(2)) if m else (-1, "")


def run_exp906() -> dict:
    print("=== Exp906 ([Hole L4-1/L3-2]): Herbal-A (Different Plants R vs V) Leaf-Session Acid Test ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_ws = [t.word for r in lines for t in r.tokens if r.locus_class == "P"]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def ms_stem(w: str) -> str:
        _, st, _ = strip_with_rings(w, r1_s, r3_s)
        return st

    stem_freq = Counter(ms_stem(w) for w in all_ws)
    top20 = {s for s, _ in stem_freq.most_common(20)}
    top50_list = [s for s, _ in stem_freq.most_common(50)]
    top50 = set(top50_list)
    min_lev = {s: (0 if s in top50 else min(lev(s, t) for t in top50_list)) for s in stem_freq}

    # Collect full-page prose stems per folio for Herbal-A and Stars (apples-to-apples folio-level comparison!)
    sec_fol_stems = {"Herbal_A": defaultdict(list), "Stars": defaultdict(list)}
    for r in lines:
        if r.locus_class != "P" or not r.tokens:
            continue
        num, side = folio_num_side(r.folio)
        if num < 0:
            continue
        if r.section == "H" and r.language == "A":
            sec_fol_stems["Herbal_A"][r.folio].extend(ms_stem(t.word) for t in r.tokens)
        elif r.section == "S":
            sec_fol_stems["Stars"][r.folio].extend(ms_stem(t.word) for t in r.tokens)

    filters = {
        "Drop_Top20": lambda s: s not in top20,
        "Drop_Top50": lambda s: s not in top50,
        "Near_Top50_Lev1": lambda s: min_lev[s] == 1,
        "Distant_Lev2plus": lambda s: min_lev[s] >= 2,
    }

    out = {}
    for sec in ("Herbal_A", "Stars"):
        fols = sorted(sec_fol_stems[sec].keys(), key=lambda f: folio_num_side(f))
        out[sec] = {}
        print(f"  --- {sec} (n_folios={len(fols)}) ---")
        for fname, pred in filters.items():
            fsets = {f: {s for s in sec_fol_stems[sec][f] if pred(s)} for f in fols}
            rv, spread, dist = [], [], []
            for i1, f1 in enumerate(fols):
                n1, s1 = folio_num_side(f1)
                for i2 in range(i1 + 1, len(fols)):
                    f2 = fols[i2]
                    n2, s2 = folio_num_side(f2)
                    v = jacc(fsets[f1], fsets[f2])
                    if n1 == n2 and s1 == "r" and s2 == "v":
                        rv.append(v)
                    elif n2 == n1 + 1 and s1 == "v" and s2 == "r":
                        spread.append(v)
                    elif abs(n2 - n1) >= 4:
                        dist.append(v)
            dm = float(np.mean(dist)) if dist else 1e-9
            p_rv_dist = float(mannwhitneyu(rv, dist, alternative="greater").pvalue) if rv else 1.0
            p_rv_sp = float(mannwhitneyu(rv, spread, alternative="greater").pvalue) if (rv and spread) else 1.0
            p_sp_dist = float(mannwhitneyu(spread, dist, alternative="greater").pvalue) if spread else 1.0
            out[sec][fname] = {
                "n_rv": len(rv),
                "n_spread": len(spread),
                "rv_mean": round(float(np.mean(rv)), 5) if rv else 0.0,
                "spread_mean": round(float(np.mean(spread)), 5) if spread else 0.0,
                "dist_mean": round(dm, 5),
                "rv_ratio": round(float(np.mean(rv)) / max(dm, 1e-9), 3) if rv else 1.0,
                "spread_ratio": round(float(np.mean(spread)) / max(dm, 1e-9), 3) if spread else 1.0,
                "p_rv_vs_dist": p_rv_dist,
                "p_rv_vs_spread": p_rv_sp,
                "p_spread_vs_dist": p_sp_dist,
            }
            print(
                f"    [{fname:16s}] RV={out[sec][fname]['rv_ratio']:.2f}x (p={p_rv_dist:.3e}) | "
                f"Spread={out[sec][fname]['spread_ratio']:.2f}x (p={p_sp_dist:.3e}) | "
                f"RV>Spread p={p_rv_sp:.3e}"
            )

    res = {
        "experiment": "Exp906_HerbalA_Different_Plants_RV_vs_FacingSpread_Session_Acid_Test",
        "results": out,
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp906_herbalA_different_plants_rv_vs_facing_spread_session_test.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    run_exp906()
