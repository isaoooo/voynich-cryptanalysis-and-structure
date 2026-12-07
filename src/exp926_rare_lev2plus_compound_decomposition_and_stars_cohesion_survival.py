#!/usr/bin/env python3
"""
Exp926 ([Hole L4-1 / L4-2]): Are MS 408's 4.77c Rare Lev>=2 Core Stems
Fused Top-50 Compounds, and Does Stars' Topic Cohesion Survive Splitting Them?
==============================================================================
Exp924 showed that Rare Lev>=2 core stems (10.29% of tokens) are 3.7x longer
than Top-50 stems (4.77c vs 1.28c) and heavily pack line edges & Line 0.

Crucial falsification test:
  1. What fraction of MS 408's Rare Lev>=2 core types & tokens decompose into
     two non-trivial (len>=2 + len>=2) Top-50 or Top-100 core stems (A+B or
     A+1char+B), compared to Celsus Latin's Rare Lev>=2 stems?
  2. In Quire 20 Stars (25 folios), does cross-paragraph Rare Lev>=2 leaf
     cohesion live inside COMPOUND (decomposable) stems, STRICTLY ATOMIC
     (indivisible) stems, or BOTH?

Zero historical plaintext words are claimed.
"""
import json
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
    load_latin_benchmark,
    strip_with_rings,
)
from exp921_stripped_bare_core_ms408_vs_stripped_latin_zipf_and_topic_structure import (
    cross_para_cohesion,
    strip_latin_stem,
)
from exp924_bimodal_core_top50_carrier_vs_rare_tail_slot_and_morphology_anatomy import (
    min_lev_to_set,
)


def is_2part_compound(w: str, vocab_ge2: set[str], allow_bridge1: bool = False) -> bool:
    n = len(w)
    if n < 4:
        return False
    for i in range(2, n - 1):
        if w[:i] in vocab_ge2 and w[i:] in vocab_ge2:
            return True
    if allow_bridge1 and n >= 5:
        for i in range(2, n - 2):
            if w[:i] in vocab_ge2 and w[i + 1 :] in vocab_ge2:
                return True
    return False


def subset_cohesion(folio_paras: dict[str, list[list[str]]], allowed: set[str], n_perm: int = 300, seed: int = 926) -> dict:
    f_sets = {}
    for fol, ps in folio_paras.items():
        sets = []
        for p in ps:
            s = {w for w in p if w in allowed}
            if len(s) >= 1:
                sets.append(s)
        if len(sets) >= 2:
            f_sets[fol] = sets

    def jaccard(a: set[str], b: set[str]) -> float:
        u = len(a | b)
        return len(a & b) / u if u else 0.0

    same_vals = []
    for fol, sets in f_sets.items():
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                same_vals.append(jaccard(sets[i], sets[j]))

    fols = sorted(f_sets.keys())
    rng = np.random.default_rng(seed)
    cross_vals = []
    for _ in range(min(4000, max(len(same_vals) * 4, 1000))):
        f1, f2 = rng.choice(fols, size=2, replace=False)
        s1 = f_sets[f1][int(rng.integers(0, len(f_sets[f1])))]
        s2 = f_sets[f2][int(rng.integers(0, len(f_sets[f2])))]
        cross_vals.append(jaccard(s1, s2))

    obs_same = float(np.mean(same_vals)) if same_vals else 0.0
    obs_cross = float(np.mean(cross_vals)) if cross_vals else 0.0
    ratio = obs_same / max(obs_cross, 1e-9)

    flat_sets = []
    fol_sizes = []
    for f in fols:
        fol_sizes.append(len(f_sets[f]))
        flat_sets.extend(f_sets[f])
    n_tot = len(flat_sets)
    ge = 0
    for _ in range(n_perm):
        perm = rng.permutation(n_tot)
        idx = 0
        psame = []
        for sz in fol_sizes:
            grp = [flat_sets[perm[idx + k]] for k in range(sz)]
            idx += sz
            for i in range(sz):
                for j in range(i + 1, sz):
                    psame.append(jaccard(grp[i], grp[j]))
        if psame and float(np.mean(psame)) >= obs_same:
            ge += 1
    pval = (ge + 1) / (n_perm + 1)
    return {
        "n_folios": len(f_sets),
        "n_same_pairs": len(same_vals),
        "same_jaccard": round(obs_same, 5),
        "cross_jaccard": round(obs_cross, 5),
        "ratio": round(ratio, 3),
        "perm_p": round(pval, 4),
    }


def run_exp926() -> dict:
    print("=== Exp926 ([Hole L4-1/L4-2]): Rare Lev>=2 Compound Decomposition & Stars Topic Survival ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    all_ws = []
    stars_paras = defaultdict(list)
    cur_fol = None
    cur_p = []
    for r in lines:
        if r.locus_class != "P" or not r.tokens:
            if cur_p and cur_fol:
                stars_paras[cur_fol].append(cur_p)
                cur_p = []
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        all_ws.extend(ws)
        if r.section == "S":
            if r.folio != cur_fol or r.is_para_start_line:
                if cur_p and cur_fol:
                    stars_paras[cur_fol].append(cur_p)
                cur_p = list(ws)
                cur_fol = r.folio
            else:
                cur_p.extend(ws)
        else:
            if cur_p and cur_fol:
                stars_paras[cur_fol].append(cur_p)
                cur_p = []
                cur_fol = None
    if cur_p and cur_fol:
        stars_paras[cur_fol].append(cur_p)

    r1_set, _, r3_set, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def strip_core(w: str) -> str:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        return rem if rem else w

    cores = [strip_core(w) for w in all_ws]
    cnt = Counter(cores)
    top50 = [s for s, _ in cnt.most_common(50)]
    top50_set = set(top50)
    top50_ge2 = {s for s in top50 if len(s) >= 2}
    top100_ge2 = {s for s, _ in cnt.most_common(100) if len(s) >= 2}

    rare_l2_types = [s for s in cnt if s not in top50_set and min_lev_to_set(s, top50) >= 2]
    rare_l2_set = set(rare_l2_types)

    comp50_exact = {s for s in rare_l2_types if is_2part_compound(s, top50_ge2, allow_bridge1=False)}
    comp100_exact = {s for s in rare_l2_types if is_2part_compound(s, top100_ge2, allow_bridge1=False)}
    comp100_br1 = {s for s in rare_l2_types if is_2part_compound(s, top100_ge2, allow_bridge1=True)}
    atomic_types = rare_l2_set - comp100_br1

    tot_t = len(rare_l2_types)
    tot_k = sum(cnt[s] for s in rare_l2_types)

    def share_stats(sub: set[str]) -> dict:
        return {
            "n_types": len(sub),
            "type_pct": round(len(sub) / max(tot_t, 1) * 100.0, 2),
            "n_tokens": sum(cnt[s] for s in sub),
            "token_pct": round(sum(cnt[s] for s in sub) / max(tot_k, 1) * 100.0, 2),
        }

    ms_decomp = {
        "total_rare_lev2plus": {"n_types": tot_t, "n_tokens": tot_k},
        "Top50_ge2_exact_AB": share_stats(comp50_exact),
        "Top100_ge2_exact_AB": share_stats(comp100_exact),
        "Top100_ge2_AB_or_A1B": share_stats(comp100_br1),
        "Strictly_Atomic_NonComp": share_stats(atomic_types),
    }

    # Latin control
    _, lat_ws = load_latin_benchmark(max_tokens=len(all_ws))
    lat_cores = [strip_latin_stem(w) for w in lat_ws[: len(all_ws)]]
    lcnt = Counter(lat_cores)
    ltop50 = [s for s, _ in lcnt.most_common(50)]
    ltop50_set = set(ltop50)
    ltop50_ge2 = {s for s in ltop50 if len(s) >= 2}
    ltop100_ge2 = {s for s, _ in lcnt.most_common(100) if len(s) >= 2}
    lrare_l2 = [s for s in lcnt if s not in ltop50_set and min_lev_to_set(s, ltop50) >= 2]
    ltot_t = len(lrare_l2)
    ltot_k = sum(lcnt[s] for s in lrare_l2)
    l_comp50 = {s for s in lrare_l2 if is_2part_compound(s, ltop50_ge2, allow_bridge1=False)}
    l_comp100_br1 = {s for s in lrare_l2 if is_2part_compound(s, ltop100_ge2, allow_bridge1=True)}
    lat_decomp = {
        "total_rare_lev2plus": {"n_types": ltot_t, "n_tokens": ltot_k},
        "Top50_ge2_exact_AB": {
            "type_pct": round(len(l_comp50) / max(ltot_t, 1) * 100.0, 2),
            "token_pct": round(sum(lcnt[s] for s in l_comp50) / max(ltot_k, 1) * 100.0, 2),
        },
        "Top100_ge2_AB_or_A1B": {
            "type_pct": round(len(l_comp100_br1) / max(ltot_t, 1) * 100.0, 2),
            "token_pct": round(sum(lcnt[s] for s in l_comp100_br1) / max(ltot_k, 1) * 100.0, 2),
        },
    }

    print(
        f"  MS 408 Rare Lev>=2 ({tot_t} types, {tot_k} toks): "
        f"Top50 A+B={ms_decomp['Top50_ge2_exact_AB']['type_pct']}% types ({ms_decomp['Top50_ge2_exact_AB']['token_pct']}% toks) | "
        f"Top100 A+B/A1B={ms_decomp['Top100_ge2_AB_or_A1B']['type_pct']}% types ({ms_decomp['Top100_ge2_AB_or_A1B']['token_pct']}% toks) | "
        f"Atomic={ms_decomp['Strictly_Atomic_NonComp']['type_pct']}% types ({ms_decomp['Strictly_Atomic_NonComp']['token_pct']}% toks)"
    )
    print(
        f"  Latin  Rare Lev>=2 ({ltot_t} types, {ltot_k} toks): "
        f"Top50 A+B={lat_decomp['Top50_ge2_exact_AB']['type_pct']}% types ({lat_decomp['Top50_ge2_exact_AB']['token_pct']}% toks) | "
        f"Top100 A+B/A1B={lat_decomp['Top100_ge2_AB_or_A1B']['type_pct']}% types ({lat_decomp['Top100_ge2_AB_or_A1B']['token_pct']}% toks)"
    )

    # Stars cross-paragraph cohesion on All Rare Lev>=2 vs Compounds vs Strictly Atomic
    stars_core = {f: [[strip_core(w) for w in p] for p in ps] for f, ps in stars_paras.items()}
    coh_all = subset_cohesion(stars_core, rare_l2_set, n_perm=300, seed=926)
    coh_comp = subset_cohesion(stars_core, comp100_br1, n_perm=300, seed=927)
    coh_atomic = subset_cohesion(stars_core, atomic_types, n_perm=300, seed=928)

    print("  Stars Cross-Paragraph Rare Lev>=2 Cohesion:")
    print(f"    All Rare Lev>=2       : {coh_all['ratio']:.3f}x (same={coh_all['same_jaccard']:.5f}, p={coh_all['perm_p']:.4f})")
    print(f"    Compounds (Top100 A+B): {coh_comp['ratio']:.3f}x (same={coh_comp['same_jaccard']:.5f}, p={coh_comp['perm_p']:.4f})")
    print(f"    Strictly Atomic       : {coh_atomic['ratio']:.3f}x (same={coh_atomic['same_jaccard']:.5f}, p={coh_atomic['perm_p']:.4f})")

    out = {
        "experiment": "Exp926_Rare_Lev2plus_Compound_Decomposition_and_Stars_Cohesion",
        "ms408_decomposition": ms_decomp,
        "latin_decomposition": lat_decomp,
        "stars_cohesion_by_class": {
            "All_Rare_Lev2plus": coh_all,
            "Compounds_Top100_AB_or_A1B": coh_comp,
            "Strictly_Atomic_NonComp": coh_atomic,
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp926_rare_lev2plus_compound_decomposition_and_stars_cohesion_survival.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp926()
