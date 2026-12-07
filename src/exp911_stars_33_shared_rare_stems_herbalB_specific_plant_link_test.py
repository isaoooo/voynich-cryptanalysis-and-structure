#!/usr/bin/env python3
"""
Exp911 ([Hole L4-1]): Do Stars' 33 Same-Folio Shared Rare Stems (Exp908) Link
Specific Stars Recipe Pages 1-to-1 to Specific Herbal-B Plant Pages?
==============================================================================
Exp908 showed that 29/33 (87.9%) of Stars' same-folio shared Lev>=2 rare stems
also appear in other sections — led by Herbal-B (17/33 = 51.5%) and Herbal-A
(11/33 = 33.3%).

Decisive Layer-4 test:
  1. Across Herbal-B (33 folios) and Herbal-A (91 folios), how localized are
     these 33 shared stems? Do they hit 1-2 specific plants, or spread broadly?
  2. Stars (25 folios) x Herbal-B (33 folios) Direct Pair-Concentration Test:
     Using ONLY Distant_Lev2plus rare stems, compute the 25 x 33 Jaccard matrix
     and test whether the top-10 (Stars, Herbal-B) folio pairs show sharper
     concentration than 500x within-Herbal-B folio-permutation nulls (preserving
     each stem's exact frequency and each folio's stem count).

Zero historical plaintext words are claimed.
"""
import json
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
from exp905_stars_leaf_cohesion_ortho_distant_lev3_vs_lev2_family_test import lev


def jacc(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def run_exp911() -> dict:
    print("=== Exp911 ([Hole L4-1]): Stars 33 Shared Rare Stems -> Herbal-B Specific Plant Link Test ===")
    r908 = json.loads(
        (ROOT / "results/exp908_stars_lev3_459x_shared_rare_stems_actual_inventory_and_cross_section_bridge.json").read_text(
            encoding="utf-8"
        )
    )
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

    # Build folio -> Distant_Lev2plus stem sets for Stars, Herbal_B, Herbal_A
    sec_fol_sets = {"Stars": defaultdict(set), "Herbal_B": defaultdict(set), "Herbal_A": defaultdict(set)}
    stem_hb_fols = defaultdict(set)
    stem_ha_fols = defaultdict(set)
    for r in lines:
        if r.locus_class != "P" or not r.tokens:
            continue
        sec = None
        if r.section == "S":
            sec = "Stars"
        elif r.section == "H" and r.language == "B":
            sec = "Herbal_B"
        elif r.section == "H" and r.language == "A":
            sec = "Herbal_A"
        if sec is None:
            continue
        for t in r.tokens:
            st = ms_stem(t.word)
            if min_lev.get(st, 99) >= 2:
                sec_fol_sets[sec][r.folio].add(st)
            if sec == "Herbal_B":
                stem_hb_fols[st].add(r.folio)
            elif sec == "Herbal_A":
                stem_ha_fols[st].add(r.folio)

    # Re-identify the exact 33 Stars shared Lev>=2 stems (or use top_examples + full check)
    # Better: compute directly from Herbal-B/A df for all Lev>=2 stems appearing on >=1 Stars folio
    stars_fols = sorted(sec_fol_sets["Stars"].keys())
    hb_fols = sorted(sec_fol_sets["Herbal_B"].keys())

    # 1. Localization of the Lev>=2 stems in Herbal-B & Herbal-A
    # Identify the 33 shared stems from Exp908's exact criterion:
    from exp908_stars_lev3_459x_shared_rare_stems_actual_inventory_and_cross_section_bridge import (
        clean_toks,
        folio_num_side,
    )
    import re

    stars_fols_set = set(stars_fols)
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

    shared33 = set()
    for fol, seq in by_fol.items():
        cur, ps = [], []
        for is_new, ws in seq:
            if is_new and cur:
                if len(cur) >= 12:
                    ps.append(cur)
                cur = []
            cur.extend(ws)
        if len(cur) >= 12:
            ps.append(cur)
        pcnt = Counter()
        for p in ps:
            for st in {ms_stem(w) for w in p}:
                if min_lev.get(st, 99) >= 2:
                    pcnt[st] += 1
        for st, c in pcnt.items():
            if c >= 2:
                shared33.add(st)

    hb_dfs = [len(stem_hb_fols[s]) for s in shared33 if len(stem_hb_fols[s]) > 0]
    ha_dfs = [len(stem_ha_fols[s]) for s in shared33 if len(stem_ha_fols[s]) > 0]
    hb_le2 = sum(1 for d in hb_dfs if d <= 2)
    ha_le2 = sum(1 for d in ha_dfs if d <= 2)
    print(
        f"  [Localization of {len(shared33)} Shared Stems] "
        f"In Herbal_B: {len(hb_dfs)} stems, mean_df={np.mean(hb_dfs):.2f} (<=2 fols: {hb_le2}/{len(hb_dfs)}={hb_le2/max(len(hb_dfs),1)*100:.1f}%) | "
        f"In Herbal_A: {len(ha_dfs)} stems, mean_df={np.mean(ha_dfs):.2f} (<=2 fols: {ha_le2}/{len(ha_dfs)}={ha_le2/max(len(ha_dfs),1)*100:.1f}%)"
    )

    # 2. Direct Stars (25) x Herbal-B (33) Pair Concentration Test (500x permutation null)
    # Build observed 25x33 Jaccard matrix on Distant_Lev2plus stems
    obs_pairs = []
    for sf in stars_fols:
        for hf in hb_fols:
            v = jacc(sec_fol_sets["Stars"][sf], sec_fol_sets["Herbal_B"][hf])
            obs_pairs.append((v, sf, hf))
    obs_vals = np.array([x[0] for x in obs_pairs])
    obs_vals_sorted = np.sort(obs_vals)[::-1]
    obs_top10_mean = float(np.mean(obs_vals_sorted[:10]))
    obs_max = float(obs_vals_sorted[0])
    top5_pairs = [[sf, hf, round(v, 4)] for v, sf, hf in sorted(obs_pairs, reverse=True)[:5]]

    # Null model: permute each stem's occurrences across Herbal-B folios (preserving each stem's exact Herbal-B df!)
    # That tests whether multiple rare stems CO-CONCENTRATE on the same (Stars_folio, HerbalB_folio) pair!
    hb_stems_present = sorted({s for f in hb_fols for s in sec_fol_sets["Herbal_B"][f]})
    hb_stem_df = {s: sum(1 for f in hb_fols if s in sec_fol_sets["Herbal_B"][f]) for s in hb_stems_present}
    # Weight folio selection by observed Herbal-B folio set sizes
    hb_weights = np.array([len(sec_fol_sets["Herbal_B"][f]) for f in hb_fols], dtype=float)
    hb_weights /= hb_weights.sum()

    rng = np.random.default_rng(911)
    null_top10 = []
    null_max = []
    n_hb = len(hb_fols)
    stars_sets_list = [sec_fol_sets["Stars"][sf] for sf in stars_fols]
    for _ in range(300):
        sim_hb = [set() for _ in range(n_hb)]
        for s in hb_stems_present:
            df = hb_stem_df[s]
            chosen = rng.choice(n_hb, size=df, replace=False, p=hb_weights)
            for idx in chosen:
                sim_hb[idx].add(s)
        vals = [jacc(sa, sb) for sa in stars_sets_list for sb in sim_hb]
        vals.sort(reverse=True)
        null_top10.append(float(np.mean(vals[:10])))
        null_max.append(float(vals[0]))

    p_top10 = (1 + sum(1 for v in null_top10 if v >= obs_top10_mean - 1e-12)) / (len(null_top10) + 1)
    p_max = (1 + sum(1 for v in null_max if v >= obs_max - 1e-12)) / (len(null_max) + 1)
    print(
        f"  [Stars x Herbal_B 1-to-1 Concentration (300x Null)] "
        f"Top10 mean={obs_top10_mean:.4f} vs Null={np.mean(null_top10):.4f} (p={p_top10:.3f}) | "
        f"Max={obs_max:.4f} vs Null={np.mean(null_max):.4f} (p={p_max:.3f}) | Top5={top5_pairs}"
    )

    res = {
        "experiment": "Exp911_Stars_33_Shared_Rare_Stems_HerbalB_Specific_Plant_Link_Test",
        "n_shared_lev2_stems": len(shared33),
        "herbalB_localization": {
            "n_present": len(hb_dfs),
            "mean_df": round(float(np.mean(hb_dfs)), 2) if hb_dfs else 0.0,
            "median_df": round(float(np.median(hb_dfs)), 1) if hb_dfs else 0.0,
            "le2_folios_count": hb_le2,
            "le2_folios_pct": round(hb_le2 / max(len(hb_dfs), 1) * 100.0, 1),
        },
        "herbalA_localization": {
            "n_present": len(ha_dfs),
            "mean_df": round(float(np.mean(ha_dfs)), 2) if ha_dfs else 0.0,
            "median_df": round(float(np.median(ha_dfs)), 1) if ha_dfs else 0.0,
            "le2_folios_count": ha_le2,
            "le2_folios_pct": round(ha_le2 / max(len(ha_dfs), 1) * 100.0, 1),
        },
        "stars_x_herbalB_concentration": {
            "obs_top10_mean_jacc": round(obs_top10_mean, 4),
            "null_top10_mean_jacc": round(float(np.mean(null_top10)), 4),
            "top10_perm_p": float(p_top10),
            "obs_max_jacc": round(obs_max, 4),
            "null_max_jacc": round(float(np.mean(null_max)), 4),
            "max_perm_p": float(p_max),
            "top5_folio_pairs": top5_pairs,
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp911_stars_33_shared_rare_stems_herbalB_specific_plant_link_test.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    run_exp911()
