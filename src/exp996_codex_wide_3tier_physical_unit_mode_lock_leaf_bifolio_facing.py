#!/usr/bin/env python3
"""
Exp996 ([Hole L4-1 / L3-2]): Codex-Wide 3-Tier Physical Unit Hierarchy of
Discrete K=2 Mode Locking — Same-Leaf (R/V) vs Conjoint Bifolium vs Facing Spread
=================================================================================
Exp990 & Exp992 revealed 100% R/V mode locking in Stars, 95.2% R/V + 100% (8/8)
conjoint bifolium locking in Herbal-A, and 80.0% R/V in Herbal-B.

Here we unify ALL 4 major prose sections (Herbal-A, Herbal-B, Balneo, Stars)
onto a single 3-tier physical unit hierarchy to determine the EXACT physical
unit of discrete mode switching:
  Tier 1: Same Physical Leaf (R/V, 2 pages: fNr <-> fNv)
  Tier 2: Conjoint Bifolium (4-page parchment sheet: leaf_i <-> leaf_{n-1-i}
          inside intact quires, strictly excluding Same-Leaf R/V)
  Tier 3: Facing Spread (fNv <-> f(N+1)r: adjacent reading pages on DIFFERENT
          leaves, strictly excluding conjoint central bifolium spreads)
  Baseline: Non-conjoint, non-facing different-leaf pairs within the same section.

Zero historical plaintext words are claimed.
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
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


def run_exp996() -> dict:
    print("=== Exp996 ([Hole L4-1/L3-2]): Codex-Wide 3-Tier Physical Unit Mode Lock Hierarchy ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def ms_split(w: str) -> tuple[str, str]:
        p, rem, s = strip_with_rings(w, r1_s, r3_s)
        return (rem if rem else w), f"{p}|{s}"

    sec_st = defaultdict(lambda: defaultdict(list))
    sec_wr = defaultdict(lambda: defaultdict(list))
    fol_quire = {}
    for r in lines:
        if r.locus_class != "P":
            continue
        fol_quire[r.folio] = r.quire
        key = None
        if r.section == "S":
            key = "MS408_Stars"
        elif r.section == "B":
            key = "MS408_Balneo"
        elif r.section == "H" and r.language == "B":
            key = "MS408_Herbal_B"
        elif r.section == "H" and r.language == "A":
            key = "MS408_Herbal_A"
        if not key:
            continue
        for t in r.tokens:
            if re.match(r"^[a-z]+$", t.word):
                st, wr = ms_split(t.word)
                sec_st[key][r.folio].append(st)
                sec_wr[key][r.folio].append(wr)

    # Known exact conjoint bifolium leaf pairs across MS 408
    # (1) Quire 20 Stars (missing f109/f110 -> 6 bifolia)
    conjoint_pairs = {
        tuple(sorted(["f103", "f116"])),
        tuple(sorted(["f104", "f115"])),
        tuple(sorted(["f105", "f114"])),
        tuple(sorted(["f106", "f113"])),
        tuple(sorted(["f107", "f112"])),
        tuple(sorted(["f108", "f111"])),
        # (2) Quire 13 Balneo (f75-f84, 5 intact bifolia)
        tuple(sorted(["f75", "f84"])),
        tuple(sorted(["f76", "f83"])),
        tuple(sorted(["f77", "f82"])),
        tuple(sorted(["f78", "f81"])),
        tuple(sorted(["f79", "f80"])),
    }

    # Add standard intact 8-leaf quires automatically from folio ordering per quire
    q_to_leaves = defaultdict(set)
    for f, q in fol_quire.items():
        if re.match(r"^f\d+[rv]$", f):
            q_to_leaves[q].add(f[:-1])
    for q, lset in q_to_leaves.items():
        lfs = sorted(lset, key=lambda x: int(x[1:]))
        if len(lfs) == 8 and q not in ("M", "T"):  # standard 4-bifolium quires
            for i in range(4):
                conjoint_pairs.add(tuple(sorted([lfs[i], lfs[7 - i]])))

    def fol_num(f: str) -> int:
        m = re.match(r"^f(\d+)", f)
        return int(m.group(1)) if m else -1

    sec_out = []
    pooled = {k: [0, 0] for k in ["same_leaf_rv", "conjoint_bif", "facing_spread", "baseline_diff"]}

    for sec_name, min_tok in [
        ("MS408_Stars", 100),
        ("MS408_Herbal_A", 50),
        ("MS408_Herbal_B", 60),
        ("MS408_Balneo", 80),
    ]:
        fols = [f for f in sorted(sec_st[sec_name]) if len(sec_st[sec_name][f]) >= min_tok]
        if sec_name == "MS408_Stars":
            fols = fols[:25]
        tot_s = Counter(w for f in fols for w in sec_st[sec_name][f])
        tot_w = Counter(w for f in fols for w in sec_wr[sec_name][f])
        top50_s = [w for w, _ in tot_s.most_common(50)]
        top30_w = [w for w, _ in tot_w.most_common(30)]

        rows = []
        for f in fols:
            ns, nw = max(1, len(sec_st[sec_name][f])), max(1, len(sec_wr[sec_name][f]))
            cs, cw = Counter(sec_st[sec_name][f]), Counter(sec_wr[sec_name][f])
            rows.append([cs[k] / ns for k in top50_s] + [cw[k] / nw for k in top30_w])
        X = np.array(rows, dtype=float)
        X = X - X.mean(axis=0, keepdims=True)
        sd = X.std(axis=0, keepdims=True)
        sd[sd < 1e-9] = 1.0
        X = X / sd

        Z = linkage(pdist(X, metric="euclidean"), method="ward")
        lab = fcluster(Z, 2, criterion="maxclust")
        fmode = {f: int(c) for f, c in zip(fols, lab)}

        counts = {k: [0, 0] for k in ["same_leaf_rv", "conjoint_bif", "facing_spread", "baseline_diff"]}
        for i in range(len(fols)):
            for j in range(i + 1, len(fols)):
                fa, fb = fols[i], fols[j]
                la, lb = fa[:-1], fb[:-1]
                same_c = 1 if (fmode[fa] == fmode[fb]) else 0
                is_conj = tuple(sorted([la, lb])) in conjoint_pairs
                na, nb = fol_num(fa), fol_num(fb)
                is_facing = (
                    (na + 1 == nb and fa.endswith("v") and fb.endswith("r"))
                    or (nb + 1 == na and fb.endswith("v") and fa.endswith("r"))
                )
                if la == lb:
                    cat = "same_leaf_rv"
                elif is_conj:
                    cat = "conjoint_bif"
                elif is_facing:
                    cat = "facing_spread"
                else:
                    cat = "baseline_diff"
                counts[cat][0] += same_c
                counts[cat][1] += 1
                pooled[cat][0] += same_c
                pooled[cat][1] += 1

        row_res = {"section": sec_name}
        for k, (m, t) in counts.items():
            row_res[k] = {"match": m, "total": t, "pct": round(100.0 * m / max(1, t), 1)}
        sec_out.append(row_res)
        print(
            f"  {sec_name:16s}: RV={row_res['same_leaf_rv']['pct']:5.1f}% ({counts['same_leaf_rv'][0]}/{counts['same_leaf_rv'][1]}) "
            f"| Bif={row_res['conjoint_bif']['pct']:5.1f}% ({counts['conjoint_bif'][0]}/{counts['conjoint_bif'][1]}) "
            f"| Facing={row_res['facing_spread']['pct']:5.1f}% ({counts['facing_spread'][0]}/{counts['facing_spread'][1]}) "
            f"| Base={row_res['baseline_diff']['pct']:5.1f}%"
        )

    bm, bt = pooled["baseline_diff"]
    pooled_summary = {}
    for k in ["same_leaf_rv", "conjoint_bif", "facing_spread", "baseline_diff"]:
        m, t = pooled[k]
        if k == "baseline_diff":
            orr, pv = 1.0, 1.0
        else:
            orr, pv = fisher_exact([[m, t - m], [bm, bt - bm]], alternative="greater")
        pooled_summary[k] = {
            "match": m,
            "total": t,
            "pct": round(100.0 * m / max(1, t), 1),
            "or_vs_baseline": round(float(orr), 2) if math.isfinite(orr) else "Infinity",
            "fisher_p_vs_baseline": float(f"{pv:.4g}"),
        }
    print("  --- POOLED CODEX-WIDE 3-TIER HIERARCHY (Page-Pair Mode Concordance) ---")
    for k, v in pooled_summary.items():
        print(f"    {k:16s}: {v['match']:4d}/{v['total']:4d} ({v['pct']:5.1f}%) | OR={v['or_vs_baseline']}, p={v['fisher_p_vs_baseline']}")

    out = {
        "experiment": "Exp996_Codex_Wide_3Tier_Physical_Unit_Mode_Lock_Leaf_Bifolium_Facing",
        "by_section": sec_out,
        "pooled_codex_hierarchy": pooled_summary,
        "plaintext_words_claimed": 0,
    }
    res_path = ROOT / "results/exp996_codex_wide_3tier_physical_unit_mode_lock_leaf_bifolio_facing.json"
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {res_path}")
    return out


if __name__ == "__main__":
    run_exp996()
