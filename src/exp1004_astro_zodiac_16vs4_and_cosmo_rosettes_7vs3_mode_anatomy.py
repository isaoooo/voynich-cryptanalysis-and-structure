#!/usr/bin/env python3
"""
Exp1004 ([Hole L4-1 / L2-3]): Physical, Scribal & Lexical Anatomy of
Astro/Zodiac (16 vs 4, 87.1% R/V Lock) and Cosmo/Rosettes (7 vs 3) Modes
=========================================================================
Exp1001 discovered sharp K=2 bimodality in both untested diagram frontiers:
  - Astro + Zodiac (f67-f73): 16 vs 4 folios, Same-Leaf=87.1% (p=0.0047), AshD=4.30
  - Cosmo / Rosettes (f85-f86): 7 vs 3 folios, Sil z=+4.81, AshD=4.67

Here we dissect WHAT physically, scribally, and lexically separates those
clusters:
  1. Exact folio list, section (`A` vs `Z`), Davis scribe (`hand`), and
     Currier language (`A` vs `B`) of each cluster (Fisher exact tests)
  2. V:a/(V:a+V:e) & -edy polarity comparison (Mann-Whitney U)
  3. Top discriminating stems & wrappers (Mann-Whitney U)

Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)


def run_exp1004() -> dict:
    print("=== Exp1004 ([Hole L4-1/L2-3]): Astro/Zodiac (16 vs 4) & Cosmo/Rosettes (7 vs 3) Mode Anatomy ===")
    r1001 = json.loads((ROOT / "results/exp1001_untested_codex_frontiers_pharma_astro_rosettes_bifolium_mode_audit.json").read_text(encoding="utf-8"))
    az_c = r1001["frontiers"][2]["clusters"]
    co_c = r1001["frontiers"][3]["clusters"]

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def ms_split(w: str) -> tuple[str, str]:
        p, rem, s = strip_with_rings(w, r1_s, r3_s)
        return (rem if rem else w), f"{p}|{s}"

    fol_ws = defaultdict(list)
    fol_st = defaultdict(list)
    fol_wr = defaultdict(list)
    fol_meta = {}
    for r in lines:
        fol_meta[r.folio] = {"section": r.section, "hand": r.hand, "language": r.language, "quire": r.quire}
        for t in r.tokens:
            if re.match(r"^[a-z]+$", t.word):
                st, wr = ms_split(t.word)
                fol_ws[r.folio].append(t.word)
                fol_st[r.folio].append(st)
                fol_wr[r.folio].append(wr)

    def va_pct(ws: list[str]) -> float:
        va = sum(1 for w in ws if w.endswith(("al", "ar", "am", "an", "aiin", "ain")))
        ve = sum(1 for w in ws if w.endswith(("edy", "ey", "ee", "eey")))
        return 100.0 * va / max(1, va + ve)

    def dissect(name: str, c1: list[str], c2: list[str]) -> dict:
        # Ensure c1 is larger cluster
        if len(c2) > len(c1):
            c1, c2 = c2, c1
        s1 = Counter(fol_meta[f]["section"] for f in c1)
        s2 = Counter(fol_meta[f]["section"] for f in c2)
        h1 = Counter(fol_meta[f]["hand"] for f in c1)
        h2 = Counter(fol_meta[f]["hand"] for f in c2)
        l1 = Counter(fol_meta[f]["language"] for f in c1)
        l2 = Counter(fol_meta[f]["language"] for f in c2)

        va1 = [va_pct(fol_ws[f]) for f in c1]
        va2 = [va_pct(fol_ws[f]) for f in c2]
        _, p_va = mannwhitneyu(va1, va2, alternative="two-sided")

        # Section A vs Z Fisher test if both present
        sec_p = 1.0
        if "A" in (s1 + s2) and "Z" in (s1 + s2):
            _, sec_p = fisher_exact([[s1["A"], s1["Z"]], [s2["A"], s2["Z"]]])

        # Top 4 discriminating stems
        all_f = c1 + c2
        top40 = [w for w, _ in Counter(w for f in all_f for w in fol_st[f]).most_common(40)]
        diffs = []
        for k in top40:
            v1 = [100.0 * fol_st[f].count(k) / max(1, len(fol_st[f])) for f in c1]
            v2 = [100.0 * fol_st[f].count(k) / max(1, len(fol_st[f])) for f in c2]
            _, pv = mannwhitneyu(v1, v2, alternative="two-sided")
            diffs.append({"stem": k, "c1_pct": round(float(np.mean(v1)), 2), "c2_pct": round(float(np.mean(v2)), 2), "mw_p": float(f"{pv:.4g}")})
        diffs.sort(key=lambda x: x["mw_p"])

        print(f"  [{name}] C1 (n={len(c1)}): {c1}")
        print(f"    C1 meta: sec={dict(s1)} hand={dict(h1)} lang={dict(l1)} | V:a={np.mean(va1):.1f}%")
        print(f"  [{name}] C2 (n={len(c2)}): {c2}")
        print(f"    C2 meta: sec={dict(s2)} hand={dict(h2)} lang={dict(l2)} | V:a={np.mean(va2):.1f}% (MW p={p_va:.4g}, Sec p={sec_p:.4g})")
        print(f"    Top stems: {[(d['stem'], d['c1_pct'], d['c2_pct'], d['mw_p']) for d in diffs[:4]]}")
        return {
            "c1_folios": c1,
            "c2_folios": c2,
            "c1_meta": {"section": dict(s1), "hand": dict(h1), "language": dict(l1)},
            "c2_meta": {"section": dict(s2), "hand": dict(h2), "language": dict(l2)},
            "va_c1_mean": round(float(np.mean(va1)), 2),
            "va_c2_mean": round(float(np.mean(va2)), 2),
            "va_mw_p": float(f"{p_va:.4g}"),
            "section_a_vs_z_fisher_p": float(f"{sec_p:.4g}"),
            "top6_stems": diffs[:6],
        }

    az_res = dissect("Astro_Zodiac", az_c["c1"], az_c["c2"])
    co_res = dissect("Cosmo_Rosettes", co_c["c1"], co_c["c2"])

    out = {
        "experiment": "Exp1004_Astro_Zodiac_16vs4_and_Cosmo_Rosettes_7vs3_Mode_Anatomy",
        "astro_zodiac": az_res,
        "cosmo_rosettes": co_res,
        "plaintext_words_claimed": 0,
    }
    res_path = ROOT / "results/exp1004_astro_zodiac_16vs4_and_cosmo_rosettes_7vs3_mode_anatomy.json"
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {res_path}")
    return out


if __name__ == "__main__":
    run_exp1004()
