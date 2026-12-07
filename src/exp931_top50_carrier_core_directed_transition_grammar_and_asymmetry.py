#!/usr/bin/env python3
"""
Exp931 ([Hole L4-2 / L3-1]): Directedness & Finite-State Asymmetry of MS 408's
Top-50 -> Top-50 Carrier Core Transition Graph vs Celsus Latin Top-50 Stems
==============================================================================
Exp928 showed that strictly within individual folios, Top-50 -> Top-50 bare
core pairs alone carry 29.1% (0.05369b, z=+36.6) of raw within-line Seam MI.

Here we inspect the full 50x50 stem-identity transition graph on MS 408's
Top-50 bare core stems vs Celsus Latin's Top-50 stripped stems (matched N):
  1. Full 50x50 stem-identity within-folio excess MI (InLine vs mid-paragraph Wrap).
  2. Bigram directional antisymmetry: `sum |c(a,b)-c(b,a)| / sum(c(a,b)+c(b,a))`
     above 50x within-line shuffle null (MS 408 Top-50 vs Latin Top-50).
  3. Top-10 most strongly directed `(A -> B)` vs `(B -> A)` Top-50 core stem
     transitions with exact forward/reverse counts & binomial p-values.

Zero historical plaintext words are claimed.
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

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
from exp923_pure_core_within_folio_demeaned_seam_mi_and_wrap_reset_test import (
    within_folio_excess_mi,
)


def bigram_antisymmetry(lines_seq: list[list[str]], allowed: set[str], min_pair: int = 5, n_shuf: int = 50, seed: int = 931) -> dict:
    def compute_asym(seqs: list[list[str]]) -> float:
        c = Counter()
        for s in seqs:
            for a, b in zip(s, s[1:]):
                if a != b and a in allowed and b in allowed:
                    c[(a, b)] += 1
        seen = set()
        num, den = 0, 0
        for (a, b), cab in c.items():
            key = (a, b) if a < b else (b, a)
            if key in seen:
                continue
            seen.add(key)
            cba = c.get((b, a), 0)
            tot = cab + cba
            if tot >= min_pair:
                num += abs(cab - cba)
                den += tot
        return num / max(den, 1) * 100.0

    obs = compute_asym(lines_seq)
    rng = np.random.default_rng(seed)
    shufs = []
    for _ in range(n_shuf):
        sh_lines = []
        for s in lines_seq:
            sp = list(s)
            rng.shuffle(sp)
            sh_lines.append(sp)
        shufs.append(compute_asym(sh_lines))
    sm = float(np.mean(shufs))
    sd = float(np.std(shufs))
    return {
        "obs_antisym_pct": round(obs, 2),
        "shuffle_mean_pct": round(sm, 2),
        "excess_pp": round(obs - sm, 2),
        "z": round((obs - sm) / max(sd, 1e-6), 2),
    }


def run_exp931() -> dict:
    print("=== Exp931 ([Hole L4-2/L3-1]): Top-50 Carrier Core Directed Transition Grammar vs Latin ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    paras = []
    cur_fol = None
    cur_p = []
    for r in lines:
        if r.locus_class != "P" or not r.tokens:
            if cur_p:
                paras.append((cur_fol, cur_p))
                cur_p = []
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.folio != cur_fol or r.is_para_start_line:
            if cur_p:
                paras.append((cur_fol, cur_p))
            cur_p = [ws]
            cur_fol = r.folio
        else:
            cur_p.append(ws)
    if cur_p:
        paras.append((cur_fol, cur_p))

    all_ws = [w for _, p in paras for ws in p for w in ws]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def strip_core(w: str) -> str:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        return rem if rem else w

    cnt = Counter(strip_core(w) for w in all_ws)
    top50 = {s for s, _ in cnt.most_common(50)}

    in_f = defaultdict(list)
    wr_f = defaultdict(list)
    ms_core_lines = []
    bg_cnt = Counter()

    for fol, p in paras:
        cp = [[strip_core(w) for w in ws] for ws in p]
        for li, ws in enumerate(cp):
            ms_core_lines.append(ws)
            for a, b in zip(ws, ws[1:]):
                if a in top50 and b in top50:
                    in_f[fol].append((a, b))
                    bg_cnt[(a, b)] += 1
            if li + 1 < len(cp):
                a, b = ws[-1], cp[li + 1][0]
                if a in top50 and b in top50:
                    wr_f[fol].append((a, b))

    mi_in = within_folio_excess_mi(in_f, n_shuf=40, seed=931)
    mi_wr = within_folio_excess_mi(wr_f, n_shuf=40, seed=932)
    wr_ret = mi_wr["wf_excess_mi"] / max(mi_in["wf_excess_mi"], 1e-9) * 100.0
    ms_asym = bigram_antisymmetry(ms_core_lines, top50, min_pair=5, n_shuf=50, seed=931)

    # Celsus Latin Top-50 stripped stems on matched 9-word pseudo-lines
    _, lat_ws = load_latin_benchmark(max_tokens=len(all_ws))
    lat_stems = [strip_latin_stem(w) for w in lat_ws[: len(all_ws)]]
    ltop50 = {s for s, _ in Counter(lat_stems).most_common(50)}
    lat_lines = [lat_stems[i : i + 9] for i in range(0, len(lat_stems), 9)]
    lat_asym = bigram_antisymmetry(lat_lines, ltop50, min_pair=5, n_shuf=50, seed=933)

    # Top-10 most strongly directed Top-50 core pairs
    directed = []
    seen = set()
    for (a, b), cab in bg_cnt.items():
        if a == b:
            continue
        key = (a, b) if a < b else (b, a)
        if key in seen:
            continue
        seen.add(key)
        cba = bg_cnt.get((b, a), 0)
        tot = cab + cba
        if tot < 20:
            continue
        if cab >= cba:
            fa, fb, fwd, rev = a, b, cab, cba
        else:
            fa, fb, fwd, rev = b, a, cba, cab
        p = float(binomtest(fwd, tot, 0.5).pvalue)
        directed.append(
            {
                "pair": f"{fa} -> {fb}",
                "fwd": fwd,
                "rev": rev,
                "ratio": round(fwd / max(rev, 1), 2),
                "fwd_pct": round(fwd / tot * 100.0, 1),
                "binom_p": p,
            }
        )
    directed.sort(key=lambda x: x["binom_p"])

    print(
        f"  MS 408 Top-50 Stem Identity WF-InLine MI={mi_in['wf_excess_mi']:.5f}b (z={mi_in['wf_z']:+5.1f}) | "
        f"WF-Wrap MI={mi_wr['wf_excess_mi']:+.5f}b (z={mi_wr['wf_z']:+4.1f}, p={mi_wr['wf_p']:.3f}, ret={wr_ret:+5.1f}%)"
    )
    print(
        f"  MS 408 Top-50 Antisymmetry: obs={ms_asym['obs_antisym_pct']:.2f}% vs shuf={ms_asym['shuffle_mean_pct']:.2f}% "
        f"(excess={ms_asym['excess_pp']:+.2f}pp, z={ms_asym['z']:+.1f})"
    )
    print(
        f"  Latin  Top-50 Antisymmetry: obs={lat_asym['obs_antisym_pct']:.2f}% vs shuf={lat_asym['shuffle_mean_pct']:.2f}% "
        f"(excess={lat_asym['excess_pp']:+.2f}pp, z={lat_asym['z']:+.1f})"
    )
    print("  Top-8 Most Strongly Directed Top-50 Core Bigrams:")
    for row in directed[:8]:
        print(
            f"    {row['pair']:12s}: {row['fwd']:3d} vs {row['rev']:3d} "
            f"({row['fwd_pct']:5.1f}%, {row['ratio']:5.1f}x, p={row['binom_p']:.2e})"
        )

    out = {
        "experiment": "Exp931_Top50_Carrier_Core_Directed_Transition_Grammar",
        "ms408_top50_stem_mi": {"inline": mi_in, "wrap": mi_wr, "wf_wrap_retention_pct": round(wr_ret, 2)},
        "ms408_top50_antisymmetry": ms_asym,
        "latin_top50_antisymmetry": lat_asym,
        "top_directed_pairs": directed[:15],
        "n_directed_pairs_p_lt_001": sum(1 for d in directed if d["binom_p"] < 0.001),
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp931_top50_carrier_core_directed_transition_grammar_and_asymmetry.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp931()
