#!/usr/bin/env python3
"""
Exp928 ([Hole L4-2 / L3-1]): Dissecting Exp923's Within-Folio 25.1% Pure-Core
Seam MI — Residual Affixes vs True Top-50 Carrier-to-Carrier Coupling
=============================================================================
Exp923 proved that even strictly within single folios, 18x18-stripped pure
core stems retain 25.1% (0.04635b, z=+46.2) of raw within-line Seam MI while
line-wrap resets to NULL (p=0.157).

This experiment isolates the exact source of that 25.1% within-folio core seam:
  1. Core_18x18_All (baseline: 0.04635b)
  2. Core_Top50_Only_Pairs (strictly Top-50 -> Top-50 adjacent core pairs,
     100% free of rare stems or unstripped rare affixes)
  3. Core_Rare_Involved_Pairs (pairs involving >=1 Rare stem)
  4. Core_Aggressive_36x36_Strip (stripping Top-36 prefixes + Top-36 suffixes
     recursively to test if residual affixes explain the 25.1%)
  Plus Top-5 within-folio excess `(a[-1], b[0])` transitions inside Top-50->Top-50.

Zero historical plaintext words are claimed.
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)
from exp923_pure_core_within_folio_demeaned_seam_mi_and_wrap_reset_test import (
    within_folio_excess_mi,
)


def top_wf_transitions(folio_pairs: dict[str, list[tuple[str, str]]], top_k: int = 8) -> list[dict]:
    obs_c = Counter()
    exp_c = defaultdict(float)
    tot = 0
    for ps in folio_pairs.values():
        nf = len(ps)
        if nf == 0:
            continue
        tot += nf
        ca = Counter(a for a, _ in ps)
        cb = Counter(b for _, b in ps)
        for a, b in ps:
            obs_c[(a, b)] += 1
        for a, na in ca.items():
            for b, nb in cb.items():
                exp_c[(a, b)] += (na * nb) / nf
    rows = []
    for (a, b), oc in obs_c.items():
        ec = exp_c[(a, b)]
        if oc < 30 or ec <= 0:
            continue
        contrib = (oc / tot) * math.log2(oc / ec)
        rows.append(
            {
                "pair": f"-{a} -> {b}-",
                "obs": oc,
                "wf_exp": round(ec, 1),
                "wf_lift": round(oc / ec, 3),
                "wf_contrib_bits": round(contrib, 5),
            }
        )
    rows.sort(key=lambda x: x["wf_contrib_bits"], reverse=True)
    return rows[:top_k]


def run_exp928() -> dict:
    print("=== Exp928 ([Hole L4-2/L3-1]): Dissecting the 25.1% Within-Folio Pure-Core Seam MI ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    folio_lines = defaultdict(list)
    all_ws = []
    for r in lines:
        if r.locus_class != "P" or not r.tokens:
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if ws:
            folio_lines[r.folio].append(ws)
            all_ws.extend(ws)

    r1_18, _, r3_18, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_18s = sorted([p for p in r1_18 if p], key=len, reverse=True)
    r3_18s = sorted([s for s in r3_18 if s], key=len, reverse=True)

    r1_36, _, r3_36, _ = extract_volvelle_108(all_ws, 36, 72, 36)
    r1_36s = sorted([p for p in r1_36 if p], key=len, reverse=True)
    r3_36s = sorted([s for s in r3_36 if s], key=len, reverse=True)

    def strip18(w: str) -> str:
        _, rem, _ = strip_with_rings(w, r1_18s, r3_18s)
        return rem if rem else w

    def strip36_rec(w: str) -> str:
        cur = w
        for _ in range(2):
            _, rem, _ = strip_with_rings(cur, r1_36s, r3_36s)
            if not rem or rem == cur:
                break
            cur = rem
        return cur

    cnt18 = Counter(strip18(w) for w in all_ws)
    top50 = {s for s, _ in cnt18.most_common(50)}

    raw_f = defaultdict(list)
    core_all_f = defaultdict(list)
    core_t50_f = defaultdict(list)
    core_rare_f = defaultdict(list)
    core_36_f = defaultdict(list)

    for fol, ls in folio_lines.items():
        for ws in ls:
            c18 = [strip18(w) for w in ws]
            c36 = [strip36_rec(w) for w in ws]
            for a, b in zip(ws, ws[1:]):
                raw_f[fol].append((a[-1], b[0]))
            for a, b in zip(c18, c18[1:]):
                core_all_f[fol].append((a[-1], b[0]))
                if a in top50 and b in top50:
                    core_t50_f[fol].append((a[-1], b[0]))
                else:
                    core_rare_f[fol].append((a[-1], b[0]))
            for a, b in zip(c36, c36[1:]):
                core_36_f[fol].append((a[-1], b[0]))

    r_raw = within_folio_excess_mi(raw_f, n_shuf=50, seed=928)
    base = r_raw["wf_excess_mi"]
    views = [
        ("00_Raw_WF", raw_f),
        ("01_Core18_All", core_all_f),
        ("02_Core18_Top50_Only", core_t50_f),
        ("03_Core18_Rare_Involved", core_rare_f),
        ("04_Core36_Recursive", core_36_f),
    ]
    results = {}
    for idx, (name, fp) in enumerate(views):
        res = within_folio_excess_mi(fp, n_shuf=50, seed=930 + idx)
        ret = res["wf_excess_mi"] / max(base, 1e-9) * 100.0
        res["pct_of_raw_wf_mi"] = round(ret, 1)
        results[name] = res
        print(
            f"  [{name:24s} n={res['n_pairs']:5d}] WF-Excess MI={res['wf_excess_mi']:.5f}b "
            f"(z={res['wf_z']:+6.1f}, {ret:5.1f}% of Raw)"
        )

    top_t50 = top_wf_transitions(core_t50_f, top_k=6)
    print("  Top-5 Within-Folio transitions inside Top50->Top50 core pairs:")
    for row in top_t50[:5]:
        print(
            f"    {row['pair']:10s} obs={row['obs']:4d} wf_exp={row['wf_exp']:6.1f} "
            f"lift={row['wf_lift']:.3f}x contrib={row['wf_contrib_bits']:.5f}b"
        )

    out = {
        "experiment": "Exp928_WithinFolio_25pct_Core_Seam_Affix_vs_Top50_Carrier",
        "within_folio_ablations": results,
        "top_wf_transitions_top50_only": top_t50,
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp928_within_folio_25pct_core_seam_unstripped_affix_vs_top50_carrier_test.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp928()
