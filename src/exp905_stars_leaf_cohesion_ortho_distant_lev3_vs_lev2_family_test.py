#!/usr/bin/env python3
"""
Exp905 ([Hole L4-1]): Is Stars' Leaf-Locked Rare-Stem Cohesion (Exp902) Driven by
Orthographically Distant Independent Stems (Lev >= 2/3 from Top-50) or Only by
1-Char Scribal Variants of Common Stems?
=================================================================================
Exp902 proved that in Quire 20 Stars, rare-stem sharing (Drop Top-50) shows zero
decay within a page (D1 1.45x == D3+ 1.47x, p=0.254), persists across the same
physical leaf (R/V 1.17x / 1.29x), and drops off a cliff across leaves (0.88x/0.95x).

Decisive Layer-4 test:
  Split Drop-Top-50 rare stems by their minimum Levenshtein edit distance to the
  Top-50 common stems:
    - Near_Top50    (min_Lev == 1 to Top-50): 1-char orthographic variants
    - Distant_Lev2p (min_Lev >= 2 to Top-50): independent rare stems
    - Distant_Lev3p (min_Lev >= 3 to Top-50): strictly far rare stems
  If Stars' leaf-locked cohesion is ONLY a 1-char scribal spelling habit, it will
  collapse in Distant_Lev2p / Distant_Lev3p. If it survives in Distant_Lev2p+,
  each physical leaf genuinely shares independent rare vocabulary.

Compared directly with Celsus Latin (Distant_Lev2p from Latin Top-50).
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
    load_latin_benchmark,
    split_latin_3ring,
    strip_with_rings,
)
from exp882_illustration_collision_gap_and_shortline_physical_constraint_audit import (
    clean_toks,
)


def lev(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if abs(len(a) - len(b)) >= 3:
        return abs(len(a) - len(b))
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def jacc(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def folio_num_side(fol: str) -> tuple[int, str]:
    m = re.match(r"^f(\d+)([rv])", fol)
    return (int(m.group(1)), m.group(2)) if m else (-1, "")


def run_exp905() -> dict:
    print("=== Exp905 ([Hole L4-1]): Stars Leaf Cohesion — Ortho-Distant (Lev>=2/3) vs Near-Top50 Variants ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_ws = [t.word for r in lines for t in r.tokens if r.locus_class == "P"]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def ms_stem(w: str) -> str:
        _, st, _ = strip_with_rings(w, r1_s, r3_s)
        return st

    stem_freq = Counter(ms_stem(w) for w in all_ws)
    top50 = [s for s, _ in stem_freq.most_common(50)]
    top50_set = set(top50)

    # Precompute min Lev distance to Top-50 for every stem
    min_lev_cache = {}
    for s in stem_freq:
        if s in top50_set:
            min_lev_cache[s] = 0
        else:
            min_lev_cache[s] = min(lev(s, t) for t in top50)

    stars_fols_set = {
        r.folio for r in lines if r.locus_class == "P" and r.section == "S" and r.tokens
    }

    by_fol = defaultdict(list)
    for ln in (ROOT / "data/ZL3b-n.txt").read_text(encoding="utf-8").splitlines():
        if ln.startswith("#") or not ln.startswith("<"):
            continue
        m = re.match(r"^<(f\d+[rv]\d*)\.([^>]+)>\s*(.*)$", ln)
        if not m:
            continue
        fol, loc, body = m.group(1), m.group(2), m.group(3)
        if fol not in stars_fols_set or (",@P" not in loc and ",+P" not in loc):
            continue
        ws = clean_toks(body)
        if not ws:
            continue
        is_new = ("<%>" in body) or (",@P" in loc)
        by_fol[fol].append((is_new, ws))

    fol_paras = {}
    for fol in sorted(by_fol.keys(), key=lambda f: (folio_num_side(f)[0], folio_num_side(f)[1], f)):
        cur, ps = [], []
        for is_new, ws in by_fol[fol]:
            if is_new and cur:
                if len(cur) >= 12:
                    ps.append(cur)
                cur = []
            cur.extend(ws)
        if len(cur) >= 12:
            ps.append(cur)
        if len(ps) >= 2:
            fol_paras[fol] = ps

    ordered_fols = list(fol_paras.keys())

    # Evaluate 3 disjoint/nested rare-stem strata:
    # 1. Near_Top50_Lev1: min_Lev == 1
    # 2. Distant_Lev2plus: min_Lev >= 2
    # 3. Distant_Lev3plus: min_Lev >= 3
    def get_min_lev(s: str) -> int:
        if s in min_lev_cache:
            return min_lev_cache[s]
        v = 0 if s in top50_set else min(lev(s, t) for t in top50)
        min_lev_cache[s] = v
        return v

    buckets = {
        "Near_Top50_Lev1": lambda s: get_min_lev(s) == 1,
        "Distant_Lev2plus": lambda s: get_min_lev(s) >= 2,
        "Distant_Lev3plus": lambda s: get_min_lev(s) >= 3,
    }

    results = {}
    for bname, pred in buckets.items():
        sets_by_fol = {
            f: [{ms_stem(w) for w in p if pred(ms_stem(w))} for p in ps]
            for f, ps in fol_paras.items()
        }
        # Count total token coverage in Stars
        tot_rare_toks = sum(
            1 for ps in fol_paras.values() for p in ps for w in p if pred(ms_stem(w))
        )
        same_all, d1, d3p, rv, spread, distant = [], [], [], [], [], []
        for f, psets in sets_by_fol.items():
            for i in range(len(psets)):
                for j in range(i + 1, len(psets)):
                    v = jacc(psets[i], psets[j])
                    same_all.append(v)
                    if j - i == 1:
                        d1.append(v)
                    elif j - i >= 3:
                        d3p.append(v)
        for i1, f1 in enumerate(ordered_fols):
            n1, s1 = folio_num_side(f1)
            for i2 in range(i1 + 1, len(ordered_fols)):
                f2 = ordered_fols[i2]
                n2, s2 = folio_num_side(f2)
                if n1 == n2 and s1 == "r" and s2 == "v":
                    target = rv
                elif n2 == n1 + 1 and s1 == "v" and s2 == "r":
                    target = spread
                elif abs(i2 - i1) >= 4:
                    target = distant
                else:
                    continue
                for a in sets_by_fol[f1]:
                    for b in sets_by_fol[f2]:
                        target.append(jacc(a, b))

        dm = float(np.mean(distant)) if distant else 1e-9
        p_same = float(mannwhitneyu(same_all, distant, alternative="greater").pvalue)
        p_d3p = float(mannwhitneyu(d3p, distant, alternative="greater").pvalue)
        p_rv = float(mannwhitneyu(rv, distant, alternative="greater").pvalue)
        results[bname] = {
            "stars_token_count": tot_rare_toks,
            "distant_mean_jacc": round(dm, 5),
            "SameFolio_All_ratio": round(float(np.mean(same_all)) / max(dm, 1e-9), 3),
            "SameFolio_All_p": p_same,
            "SameFolio_Dist1_ratio": round(float(np.mean(d1)) / max(dm, 1e-9), 3),
            "SameFolio_Dist3plus_ratio": round(float(np.mean(d3p)) / max(dm, 1e-9), 3),
            "SameFolio_Dist3plus_p": p_d3p,
            "SameLeaf_RV_ratio": round(float(np.mean(rv)) / max(dm, 1e-9), 3),
            "SameLeaf_RV_p": p_rv,
            "FacingSpread_ratio": round(float(np.mean(spread)) / max(dm, 1e-9), 3),
        }
        print(
            f"  [{bname:16s} toks={tot_rare_toks:4d}] SameAll={results[bname]['SameFolio_All_ratio']:.2f}x (p={p_same:.2e}) | "
            f"D3+={results[bname]['SameFolio_Dist3plus_ratio']:.2f}x (p={p_d3p:.2e}) | "
            f"RV={results[bname]['SameLeaf_RV_ratio']:.2f}x (p={p_rv:.2e}) | "
            f"Spread={results[bname]['FacingSpread_ratio']:.2f}x"
        )

    # Celsus Latin positive control (Distant_Lev2plus from Latin Top-50)
    _, lat_ws = load_latin_benchmark(max_tokens=18000)
    lat_stems = [split_latin_3ring(w)[1] for w in lat_ws]
    lat_freq = Counter(lat_stems)
    lat_t50 = [s for s, _ in lat_freq.most_common(50)]
    lat_t50_set = set(lat_t50)
    lat_lev = {s: (0 if s in lat_t50_set else min(lev(s, t) for t in lat_t50)) for s in lat_freq}
    lat_chaps = {
        ch: [
            {s for s in lat_stems[(ch * 10 + p) * 55 : (ch * 10 + p + 1) * 55] if lat_lev[s] >= 2}
            for p in range(10)
        ]
        for ch in range(25)
    }
    ld3p, ldist = [], []
    for c, ps in lat_chaps.items():
        for i in range(len(ps)):
            for j in range(i + 3, len(ps)):
                ld3p.append(jacc(ps[i], ps[j]))
    for c1 in range(25):
        for c2 in range(c1 + 4, 25):
            for a in lat_chaps[c1]:
                for b in lat_chaps[c2]:
                    ldist.append(jacc(a, b))
    lat_ratio = float(np.mean(ld3p)) / max(float(np.mean(ldist)), 1e-9)
    lat_p = float(mannwhitneyu(ld3p, ldist, alternative="greater").pvalue)
    print(f"  [Celsus Distant_Lev2+] D3+={lat_ratio:.2f}x (p={lat_p:.2e})")

    res = {
        "experiment": "Exp905_Stars_Leaf_Cohesion_OrthoDistant_Lev2_Lev3_vs_Lev1_Variants",
        "ms408_stars_strata": results,
        "celsus_latin_distant_lev2plus": {
            "Dist3plus_ratio": round(lat_ratio, 3),
            "Dist3plus_p": lat_p,
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp905_stars_leaf_cohesion_ortho_distant_lev3_vs_lev2_family_test.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    run_exp905()
