#!/usr/bin/env python3
"""
Exp933 ([Hole L4-1 / L4-2]): Internal Lev=1 Root-Family Clustering of MS 408's
Rare_Atomic Core Stems vs Length-Matched Celsus Latin Rare_Atomic Stems
==============================================================================
Exp929 showed that Stars' 9 shared atomic stems included closely related
families (pol/polch/pola, iin/iir). Across the entire manuscript, are MS 408's
Rare_Atomic core stems tightly clustered into Lev=1 orthographic/root families,
or are they isolated singletons like natural-language rare stems?

Protocol:
  Compare all MS 408 Rare_Atomic prose core stems against a strictly
  LENGTH-AND-SIZE-MATCHED sample of Celsus Latin Rare_Atomic stems on:
    1. % of stems with >=1 Lev=1 neighbor inside Rare_Atomic
    2. Mean Lev=1 degree
    3. Largest connected component & % of stems in components of size >= 3
    4. Top-5 largest Lev=1 atomic root families in MS 408.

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
    load_latin_benchmark,
    strip_with_rings,
)
from exp921_stripped_bare_core_ms408_vs_stripped_latin_zipf_and_topic_structure import (
    strip_latin_stem,
)
from exp924_bimodal_core_top50_carrier_vs_rare_tail_slot_and_morphology_anatomy import (
    lev,
    min_lev_to_set,
)
from exp926_rare_lev2plus_compound_decomposition_and_stars_cohesion_survival import (
    is_2part_compound,
)


def lev1_graph_stats(stems: list[str]) -> dict:
    n = len(stems)
    by_len = defaultdict(list)
    for idx, s in enumerate(stems):
        by_len[len(s)].append(idx)

    adj = [[] for _ in range(n)]
    for i, si in enumerate(stems):
        li = len(si)
        for dl in (0, 1):
            for j in by_len[li + dl]:
                if j <= i:
                    continue
                if lev(si, stems[j]) == 1:
                    adj[i].append(j)
                    adj[j].append(i)

    has_nb = sum(1 for a in adj if len(a) > 0)
    mean_deg = sum(len(a) for a in adj) / max(n, 1)

    # Connected components
    vis = [False] * n
    comps = []
    for i in range(n):
        if vis[i]:
            continue
        stack = [i]
        vis[i] = True
        comp = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if not vis[v]:
                    vis[v] = True
                    stack.append(v)
        comps.append(comp)
    comps.sort(key=len, reverse=True)
    in_ge3 = sum(len(c) for c in comps if len(c) >= 3)
    top5 = [[stems[u] for u in c[:10]] + ([f"...(+{len(c)-10})"] if len(c) > 10 else []) for c in comps[:5]]
    top5_sizes = [len(c) for c in comps[:5]]
    return {
        "n_stems": n,
        "mean_len": round(float(np.mean([len(s) for s in stems])), 2),
        "has_lev1_neighbor_n": has_nb,
        "has_lev1_neighbor_pct": round(has_nb / max(n, 1) * 100.0, 2),
        "mean_lev1_degree": round(mean_deg, 3),
        "largest_component": top5_sizes[0] if top5_sizes else 0,
        "in_comp_ge3_pct": round(in_ge3 / max(n, 1) * 100.0, 2),
        "top5_component_sizes": top5_sizes,
        "top5_components_preview": top5,
    }


def run_exp933() -> dict:
    print("=== Exp933 ([Hole L4-1/L4-2]): Rare_Atomic Internal Lev=1 Root-Family Clustering vs Latin ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]

    r1_set, _, r3_set, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def strip_core(w: str) -> str:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        return rem if rem else w

    cnt = Counter(strip_core(w) for w in all_ws)
    top50 = [s for s, _ in cnt.most_common(50)]
    top50_set = set(top50)
    top100_ge2 = {s for s, _ in cnt.most_common(100) if len(s) >= 2}

    ms_atomic = sorted(
        s
        for s in cnt
        if s not in top50_set and min_lev_to_set(s, top50) >= 2 and not is_2part_compound(s, top100_ge2, allow_bridge1=True)
    )

    # Celsus Latin Rare_Atomic
    _, lat_ws = load_latin_benchmark(max_tokens=len(all_ws))
    lat_cores = [strip_latin_stem(w) for w in lat_ws[: len(all_ws)]]
    lcnt = Counter(lat_cores)
    ltop50 = [s for s, _ in lcnt.most_common(50)]
    ltop50_set = set(ltop50)
    ltop100_ge2 = {s for s, _ in lcnt.most_common(100) if len(s) >= 2}
    lat_atomic_all = [
        s
        for s in lcnt
        if s not in ltop50_set and min_lev_to_set(s, ltop50) >= 2 and not is_2part_compound(s, ltop100_ge2, allow_bridge1=True)
    ]

    # Strictly length-and-size-matched sample of Latin Rare_Atomic
    rng = np.random.default_rng(933)
    lat_by_len = defaultdict(list)
    for s in lat_atomic_all:
        lat_by_len[len(s)].append(s)
    for k in lat_by_len:
        rng.shuffle(lat_by_len[k])

    lat_matched = []
    ms_len_cnt = Counter(len(s) for s in ms_atomic)
    for ln, need in sorted(ms_len_cnt.items()):
        pool = lat_by_len.get(ln, [])
        take = pool[:need]
        lat_matched.extend(take)
        # If Latin lacks enough of exact length, pull nearest length
        if len(take) < need:
            rem = need - len(take)
            for dl in (1, -1, 2, -2):
                p2 = [x for x in lat_by_len.get(ln + dl, []) if x not in set(lat_matched)]
                lat_matched.extend(p2[:rem])
                rem = need - len(take) - (len(lat_matched) - len(lat_matched))
                if len(lat_matched) >= sum(ms_len_cnt[k] for k in ms_len_cnt if k <= ln):
                    break
    lat_matched = sorted(set(lat_matched))[: len(ms_atomic)]

    ms_stats = lev1_graph_stats(ms_atomic)
    lat_stats = lev1_graph_stats(lat_matched)

    or_nb, p_nb = fisher_exact(
        [
            [ms_stats["has_lev1_neighbor_n"], ms_stats["n_stems"] - ms_stats["has_lev1_neighbor_n"]],
            [lat_stats["has_lev1_neighbor_n"], lat_stats["n_stems"] - lat_stats["has_lev1_neighbor_n"]],
        ]
    )

    print(
        f"  MS 408 Rare_Atomic (n={ms_stats['n_stems']}, len={ms_stats['mean_len']}c): "
        f"HasLev1={ms_stats['has_lev1_neighbor_pct']:.1f}% | MeanDeg={ms_stats['mean_lev1_degree']:.3f} | "
        f"MaxComp={ms_stats['largest_component']} | InComp>=3={ms_stats['in_comp_ge3_pct']:.1f}%"
    )
    print(
        f"  Latin  Matched     (n={lat_stats['n_stems']}, len={lat_stats['mean_len']}c): "
        f"HasLev1={lat_stats['has_lev1_neighbor_pct']:.1f}% | MeanDeg={lat_stats['mean_lev1_degree']:.3f} | "
        f"MaxComp={lat_stats['largest_component']} | InComp>=3={lat_stats['in_comp_ge3_pct']:.1f}%"
    )
    print(f"  MS 408 vs Length-Matched Latin HasLev1 OR={or_nb:.2f} (Fisher p={p_nb:.2e})")
    print(f"  Top-3 MS 408 Atomic Lev=1 Families (sizes {ms_stats['top5_component_sizes'][:3]}):")
    for fam in ms_stats["top5_components_preview"][:3]:
        print(f"    {fam[:8]}")

    out = {
        "experiment": "Exp933_Rare_Atomic_Internal_Lev1_Root_Family_Clustering_vs_Latin",
        "ms408_rare_atomic_graph": ms_stats,
        "latin_length_matched_graph": lat_stats,
        "ms408_vs_latin_has_lev1_or": round(float(or_nb), 3),
        "ms408_vs_latin_has_lev1_p": float(p_nb),
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp933_rare_atomic_internal_lev1_root_family_clustering_vs_latin.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp933()
