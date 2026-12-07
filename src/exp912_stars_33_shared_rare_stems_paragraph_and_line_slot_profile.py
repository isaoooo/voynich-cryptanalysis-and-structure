#!/usr/bin/env python3
"""
Exp912 ([Hole L4-1]): Paragraph & Line Slot Profile of Stars' 33 Shared
Ortho-Distant Rare Stems — Body Content Words vs Header/Edge Ornaments
=======================================================================
Do Stars' 33 same-folio shared Lev>=2 rare stems (Exp908) behave like
body content words (distributed freely across Body Lines L1+ and interior
positions, with genuine prefix/suffix inflection across paragraphs), OR are
they concentrated in Line 0 / P0_w0 decorative headers?

We compare all occurrences of:
  1. Shared33_Lev2plus (the 33 cross-paragraph shared rare stems in Stars)
  2. NonShared_Lev2plus (all other Lev>=2 rare stems in Stars)
  3. Common_Top50 (the 50 most frequent core stems in Stars)
on:
  - Body Line (L1+) share vs Header Line (L0) share
  - P0_w0 (paragraph-initial word 0) share
  - Mean normalized line position, W_0%, W_last%
  - Same-folio morphological inflection rate (% of shared folio instances where
    the stem appears in >=2 DIFFERENT surface word forms across paragraphs!).

Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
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
from exp882_illustration_collision_gap_and_shortline_physical_constraint_audit import (
    clean_toks,
)
from exp905_stars_leaf_cohesion_ortho_distant_lev3_vs_lev2_family_test import lev


def run_exp912() -> dict:
    print("=== Exp912 ([Hole L4-1]): Stars 33 Shared Rare Stems — Body Content vs Header/Edge Profile ===")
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
    min_lev = {s: (0 if s in top50_set else min(lev(s, t) for t in top50)) for s in stem_freq}

    stars_fols_set = {r.folio for r in lines if r.locus_class == "P" and r.section == "S" and r.tokens}

    # Parse Stars lines preserving paragraph index and line-within-paragraph index!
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
        ws = [w for w in clean_toks(body) if re.match(r"^[a-z]+$", w)]
        if not ws:
            continue
        is_new = ("<%>" in body) or (",@P" in loc)
        by_fol[fol].append((is_new, ws))

    # Group into paragraphs of lines
    fol_para_lines = defaultdict(list)
    for fol, seq in sorted(by_fol.items()):
        cur_lines = []
        for is_new, ws in seq:
            if is_new and cur_lines:
                if sum(len(x) for x in cur_lines) >= 12:
                    fol_para_lines[fol].append(cur_lines)
                cur_lines = []
            cur_lines.append(ws)
        if cur_lines and sum(len(x) for x in cur_lines) >= 12:
            fol_para_lines[fol].append(cur_lines)

    # Identify the exact 33 shared Lev>=2 stems and track their same-folio surface forms
    shared33 = set()
    samefol_surface_forms = []  # list of n_unique_surface_forms per (fol, stem) shared pair
    for fol, paras in fol_para_lines.items():
        pcnt = Counter()
        surf_by_stem = defaultdict(set)
        for plines in paras:
            seen = set()
            for ws in plines:
                for w in ws:
                    st = ms_stem(w)
                    if min_lev.get(st, 99) >= 2:
                        seen.add(st)
                        surf_by_stem[st].add(w)
            for st in seen:
                pcnt[st] += 1
        for st, c in pcnt.items():
            if c >= 2:
                shared33.add(st)
                samefol_surface_forms.append(len(surf_by_stem[st]))

    # Profile occurrences across 3 groups
    groups = {
        "Shared33_Lev2plus": {"n": 0, "l0": 0, "p0w0": 0, "w0": 0, "wlast": 0, "pos": []},
        "NonShared_Lev2plus": {"n": 0, "l0": 0, "p0w0": 0, "w0": 0, "wlast": 0, "pos": []},
        "Common_Top50": {"n": 0, "l0": 0, "p0w0": 0, "w0": 0, "wlast": 0, "pos": []},
    }
    for fol, paras in fol_para_lines.items():
        for plines in paras:
            for li, ws in enumerate(plines):
                L = len(ws)
                for wi, w in enumerate(ws):
                    st = ms_stem(w)
                    if st in shared33:
                        g = groups["Shared33_Lev2plus"]
                    elif min_lev.get(st, 99) >= 2:
                        g = groups["NonShared_Lev2plus"]
                    elif st in top50_set:
                        g = groups["Common_Top50"]
                    else:
                        continue
                    g["n"] += 1
                    if li == 0:
                        g["l0"] += 1
                        if wi == 0:
                            g["p0w0"] += 1
                    if wi == 0:
                        g["w0"] += 1
                    if wi == L - 1:
                        g["wlast"] += 1
                    g["pos"].append(wi / max(L - 1, 1))

    out_groups = {}
    for gname, g in groups.items():
        n = max(g["n"], 1)
        out_groups[gname] = {
            "n_tokens": g["n"],
            "body_line_pct": round((1.0 - g["l0"] / n) * 100.0, 1),
            "line0_pct": round(g["l0"] / n * 100.0, 1),
            "p0w0_pct": round(g["p0w0"] / n * 100.0, 2),
            "w0_pct": round(g["w0"] / n * 100.0, 1),
            "wlast_pct": round(g["wlast"] / n * 100.0, 1),
            "mean_pos": round(float(np.mean(g["pos"])), 3) if g["pos"] else 0.0,
        }
        print(
            f"  [{gname:18s} n={g['n']:4d}] Body(L1+)={out_groups[gname]['body_line_pct']:5.1f}% | "
            f"L0={out_groups[gname]['line0_pct']:4.1f}% | P0_w0={out_groups[gname]['p0w0_pct']:4.2f}% | "
            f"W0={out_groups[gname]['w0_pct']:4.1f}% Wlast={out_groups[gname]['wlast_pct']:4.1f}% pos={out_groups[gname]['mean_pos']:.3f}"
        )

    # Fisher test: Shared33 vs NonShared on L0 share & P0_w0 share
    s_g, ns_g = groups["Shared33_Lev2plus"], groups["NonShared_Lev2plus"]
    _, p_l0 = fisher_exact([[s_g["l0"], s_g["n"] - s_g["l0"]], [ns_g["l0"], ns_g["n"] - ns_g["l0"]]])
    _, p_p0w0 = fisher_exact([[s_g["p0w0"], s_g["n"] - s_g["p0w0"]], [ns_g["p0w0"], ns_g["n"] - ns_g["p0w0"]]])

    inflected_pct = sum(1 for k in samefol_surface_forms if k >= 2) / max(len(samefol_surface_forms), 1) * 100.0
    print(
        f"  [Same-Folio Inflection] {sum(1 for k in samefol_surface_forms if k >= 2)}/{len(samefol_surface_forms)} "
        f"({inflected_pct:.1f}%) shared folio instances appear in >=2 DIFFERENT surface forms! "
        f"| L0 Shared vs NonShared p={p_l0:.3e} | P0_w0 p={p_p0w0:.3e}"
    )

    res = {
        "experiment": "Exp912_Stars_33_Shared_Rare_Stems_Paragraph_and_Line_Slot_Profile",
        "n_shared33_stems": len(shared33),
        "groups": out_groups,
        "shared_vs_nonshared_l0_p": float(p_l0),
        "shared_vs_nonshared_p0w0_p": float(p_p0w0),
        "same_folio_inflected_instances": sum(1 for k in samefol_surface_forms if k >= 2),
        "same_folio_total_instances": len(samefol_surface_forms),
        "same_folio_inflected_pct": round(inflected_pct, 1),
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp912_stars_33_shared_rare_stems_paragraph_and_line_slot_profile.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    run_exp912()
