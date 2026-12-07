#!/usr/bin/env python3
"""
Exp936 ([Hole L2-1 / L4-1]): Does Allowing Lev<=1 (1-Char Spelling Tolerance)
Unlock a Hidden Pharma @Lf/@Lc Rare_Atomic -> Same-Folio Prose Bridge?
=============================================================================
Exp930 showed that Pharma's local @Lf/@Lc -> prose bridge came from Rare_Lev1
(1.71x, p=0.028), while Rare_Atomic labels (n=66) had 0.00% EXACT matches in
the Pharma prose below. Yet Exp932 showed 37.5% of Pharma's Rare_Atomic labels
sit Lev=1 from an Herbal-A stem!

Decisive test:
  Test Pharma @Lf/@Lc labels -> same-folio Pharma prose vs diff-folio Pharma
  prose at BOTH Exact (Lev==0) and Fuzzy (Lev<=1) for Rare_Atomic,
  Rare_Compound, and Rare_Lev1 separately.

Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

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
from exp924_bimodal_core_top50_carrier_vs_rare_tail_slot_and_morphology_anatomy import (
    lev,
    min_lev_to_set,
)
from exp926_rare_lev2plus_compound_decomposition_and_stars_cohesion_survival import (
    is_2part_compound,
)


def run_exp936() -> dict:
    print("=== Exp936 ([Hole L2-1/L4-1]): Pharma Atomic Labels Lev<=1 Fuzzy Same-Folio Prose Bridge ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    all_prose_ws = [
        t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)
    ]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_prose_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def strip_core(w: str) -> str:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        return rem if rem else w

    cnt = Counter(strip_core(w) for w in all_prose_ws)
    top50 = [s for s, _ in cnt.most_common(50)]
    top50_set = set(top50)
    top100_ge2 = {s for s, _ in cnt.most_common(100) if len(s) >= 2}

    cls_cache = {}

    def classify(st: str) -> str:
        if st in cls_cache:
            return cls_cache[st]
        if st in top50_set:
            c = "Top50"
        elif min_lev_to_set(st, top50) == 1:
            c = "Rare_Lev1"
        elif is_2part_compound(st, top100_ge2, allow_bridge1=True):
            c = "Rare_Compound"
        else:
            c = "Rare_Atomic"
        cls_cache[st] = c
        return c

    ph_lbl = defaultdict(set)
    ph_prs = defaultdict(set)
    for r in lines:
        if r.section != "P" or not r.tokens:
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        lc = re.sub(r"^[@+*=~&]+", "", r.locus_type)
        if r.locus_class == "L" and lc in ("Lf", "Lc"):
            for w in ws:
                ph_lbl[r.folio].add(strip_core(w))
        elif r.locus_class == "P":
            for w in ws:
                ph_prs[r.folio].add(strip_core(w))

    fols = sorted(set(ph_lbl) & set(ph_prs))
    results = {}

    for cls in ("Rare_Atomic", "Rare_Compound", "Rare_Lev1"):
        for mode, max_d in (("Exact_Lev0", 0), ("Fuzzy_Lev1", 1)):
            sh, st_tot, dh, dt_tot = 0, 0, 0, 0
            for f1 in fols:
                lset = [s for s in ph_lbl[f1] if classify(s) == cls]
                if not lset:
                    continue
                p1 = ph_prs[f1]
                for s in lset:
                    st_tot += 1
                    hit = (s in p1) if max_d == 0 else any(abs(len(s) - len(t)) <= 1 and lev(s, t) <= 1 for t in p1)
                    if hit:
                        sh += 1
                for f2 in fols:
                    if f2 == f1:
                        continue
                    p2 = ph_prs[f2]
                    for s in lset:
                        dt_tot += 1
                        hit = (s in p2) if max_d == 0 else any(abs(len(s) - len(t)) <= 1 and lev(s, t) <= 1 for t in p2)
                        if hit:
                            dh += 1
            sr = sh / max(st_tot, 1) * 100.0
            dr = dh / max(dt_tot, 1) * 100.0
            or_v, p_v = fisher_exact([[sh, st_tot - sh], [dh, dt_tot - dh]])
            key = f"{cls}_{mode}"
            results[key] = {
                "n_labels": st_tot,
                "same_hits": sh,
                "same_pct": round(sr, 2),
                "diff_pct": round(dr, 2),
                "ratio": round(sr / max(dr, 1e-9), 2),
                "fisher_or": round(float(or_v), 2),
                "fisher_p": round(float(p_v), 4),
            }
            print(
                f"  [{key:24s} n={st_tot:3d}] Same={sr:5.2f}% ({sh:2d}) vs Diff={dr:5.2f}% "
                f"-> {sr/max(dr,1e-9):.2f}x (OR={or_v:.2f}, p={p_v:.4f})"
            )

    out = {
        "experiment": "Exp936_Pharma_Atomic_Labels_Lev1_Fuzzy_SameFolio_Bridge",
        "results": results,
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp936_pharma_atomic_labels_lev1_fuzzy_same_folio_vs_diff_folio_bridge_test.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp936()
