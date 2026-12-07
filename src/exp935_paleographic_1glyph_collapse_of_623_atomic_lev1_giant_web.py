#!/usr/bin/env python3
"""
Exp935 ([Hole L4-1 / L4-2]): Paleographic 1-Glyph Collapse of Exp933's
623-Stem Atomic Lev=1 Giant Web vs Length-Matched Celsus Latin
======================================================================
Exp933 showed that MS 408's 1,145 Rare_Atomic core stems have 1.98x higher
Lev=1 degree than length-matched Latin (2.463 vs 1.247), collapsing 623
stems (54.4%) into one giant connected web (`acp/ocp/ocph/octh/octho...`).

Critical paleographic control:
  In EVA, single paleographic glyphs like bench+gallows (`cth/ckh/cph/cfh`),
  benches (`ch/sh`), and double-strokes (`ee/ii`) are encoded as 2-3 ASCII
  letters. When we collapse them into 1 paleographic glyph each:
    - Does the 623-stem giant Lev=1 web shrink, or does it stay denser than
      glyph-length-matched Celsus Latin?
    - How many distinct atomic connected components remain?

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
    min_lev_to_set,
)
from exp926_rare_lev2plus_compound_decomposition_and_stars_cohesion_survival import (
    is_2part_compound,
)
from exp933_rare_atomic_internal_lev1_root_family_clustering_vs_latin import (
    lev1_graph_stats,
)


PALEO_RULES = [
    ("cth", "T"),
    ("ckh", "K"),
    ("cph", "P"),
    ("cfh", "F"),
    ("ch", "C"),
    ("sh", "S"),
    ("ii", "I"),
    ("ee", "E"),
]


def to_paleo_1glyph(s: str) -> str:
    out = s
    for src, dst in PALEO_RULES:
        out = out.replace(src, dst)
    return out


def run_exp935() -> dict:
    print("=== Exp935 ([Hole L4-1/L4-2]): Paleographic 1-Glyph Collapse of 623-Stem Atomic Lev=1 Web ===")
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
    ms_paleo = sorted({to_paleo_1glyph(s) for s in ms_atomic})

    # Length-and-size-matched Celsus Latin Rare_Atomic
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

    rng = np.random.default_rng(935)
    lat_by_len = defaultdict(list)
    for s in lat_atomic_all:
        lat_by_len[len(s)].append(s)
    for k in lat_by_len:
        rng.shuffle(lat_by_len[k])

    lat_matched = []
    used = set()
    p_len_cnt = Counter(len(s) for s in ms_paleo)
    for ln, need in sorted(p_len_cnt.items()):
        got = 0
        for dl in (0, 1, -1, 2, -2, 3, -3):
            for cand in lat_by_len.get(ln + dl, []):
                if cand not in used:
                    lat_matched.append(cand)
                    used.add(cand)
                    got += 1
                    if got >= need:
                        break
            if got >= need:
                break
    lat_matched = sorted(lat_matched)[: len(ms_paleo)]

    st_eva = lev1_graph_stats(ms_atomic)
    st_pal = lev1_graph_stats(ms_paleo)
    st_lat = lev1_graph_stats(lat_matched)

    or_nb, p_nb = fisher_exact(
        [
            [st_pal["has_lev1_neighbor_n"], st_pal["n_stems"] - st_pal["has_lev1_neighbor_n"]],
            [st_lat["has_lev1_neighbor_n"], st_lat["n_stems"] - st_lat["has_lev1_neighbor_n"]],
        ]
    )

    print(
        f"  MS 408 EVA Atomic   (n={st_eva['n_stems']:4d}, len={st_eva['mean_len']:.2f}c): "
        f"HasLev1={st_eva['has_lev1_neighbor_pct']:5.1f}% | Deg={st_eva['mean_lev1_degree']:.3f} | MaxComp={st_eva['largest_component']}"
    )
    print(
        f"  MS 408 Paleo 1-Glyph(n={st_pal['n_stems']:4d}, len={st_pal['mean_len']:.2f}g): "
        f"HasLev1={st_pal['has_lev1_neighbor_pct']:5.1f}% | Deg={st_pal['mean_lev1_degree']:.3f} | MaxComp={st_pal['largest_component']}"
    )
    print(
        f"  Latin  Matched      (n={st_lat['n_stems']:4d}, len={st_lat['mean_len']:.2f}c): "
        f"HasLev1={st_lat['has_lev1_neighbor_pct']:5.1f}% | Deg={st_lat['mean_lev1_degree']:.3f} | MaxComp={st_lat['largest_component']}"
    )
    print(
        f"  Paleo MS 408 vs Matched Latin: HasLev1 OR={or_nb:.2f} (p={p_nb:.2e}) | "
        f"DegRatio={st_pal['mean_lev1_degree']/max(st_lat['mean_lev1_degree'],1e-9):.2f}x"
    )

    out = {
        "experiment": "Exp935_Paleographic_1Glyph_Collapse_of_623_Atomic_Lev1_Web",
        "ms408_eva_atomic": st_eva,
        "ms408_paleo_1glyph_atomic": st_pal,
        "latin_glyph_length_matched": st_lat,
        "paleo_vs_latin_has_lev1_or": round(float(or_nb), 3),
        "paleo_vs_latin_has_lev1_p": float(p_nb),
        "paleo_vs_latin_deg_ratio": round(st_pal["mean_lev1_degree"] / max(st_lat["mean_lev1_degree"], 1e-9), 2),
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp935_paleographic_1glyph_collapse_of_623_atomic_lev1_giant_web.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp935()
