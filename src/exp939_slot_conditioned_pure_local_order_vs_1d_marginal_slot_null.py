#!/usr/bin/env python3
"""
Exp939 ([Hole L4-2 / L3-1]): Slot-Locked Null vs Free Shuffle Null —
How Much of MS 408's Word-Order Directedness Is Pure 1D Line-Slot Preference
vs True Local `A -> B` Syntax (MS 408 vs Celsus Latin)?
=============================================================================
Exp937 showed that 1D line-slot position predicts 14-particle bigram direction
at r=+0.573 (p=2.8e-8). Here we test a strict SLOT-LOCKED SHUFFLE NULL:
  - Every W_0 word is shuffled ONLY with other W_0 words across lines;
  - Every W_last word is shuffled ONLY with other W_last words across lines;
  - Interior words are shuffled ONLY inside their exact line tercile
    (Early / Mid / Late) across lines!
This preserves 100% of every word's 1D line-slot preference while destroying
local `A -> B` adjacency. We measure:
  - Free-Shuffle Excess Antisymmetry (Total L->R order)
  - Slot-Locked Excess Antisymmetry (Pure Local `A -> B` syntax beyond 1D slots)
  - % of L->R order explained by 1D line-slot preferences
across MS 408 (Raw, NonDestruct Min-2, Core 18x18) vs Celsus Latin!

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
    strip_latin_stem,
)
from exp938_nondestructive_min2glyph_strip_zipf_and_word_order_recheck import (
    MIN_SUFS,
)


def compute_asym(seqs: list[list[str]], allowed: set[str], min_pair: int = 5) -> float:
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


def slot_bin(idx: int, nw: int) -> int:
    if idx == 0:
        return 0
    if idx == nw - 1:
        return 4
    frac = idx / max(nw - 1, 1)
    if frac < 0.38:
        return 1
    if frac < 0.65:
        return 2
    return 3


def eval_slot_vs_local(seqs: list[list[str]], allowed: set[str], n_shuf: int = 40, seed: int = 939) -> dict:
    obs = compute_asym(seqs, allowed)
    rng = np.random.default_rng(seed)

    # 1. Free within-line shuffle null
    free_vals = []
    for _ in range(n_shuf):
        sh = []
        for s in seqs:
            sp = list(s)
            rng.shuffle(sp)
            sh.append(sp)
        free_vals.append(compute_asym(sh, allowed))

    # 2. Slot-locked cross-line shuffle null (preserves 100% of 1D slot marginals)
    coords_by_bin = defaultdict(list)
    words_by_bin = defaultdict(list)
    for li, s in enumerate(seqs):
        nw = len(s)
        for wi, w in enumerate(s):
            b = slot_bin(wi, nw)
            coords_by_bin[b].append((li, wi))
            words_by_bin[b].append(w)

    slot_vals = []
    for _ in range(n_shuf):
        grid = [list(s) for s in seqs]
        for b, coords in coords_by_bin.items():
            ws_b = list(words_by_bin[b])
            rng.shuffle(ws_b)
            for (li, wi), w in zip(coords, ws_b):
                grid[li][wi] = w
        slot_vals.append(compute_asym(grid, allowed))

    fm, fs = float(np.mean(free_vals)), float(np.std(free_vals))
    sm, ss = float(np.mean(slot_vals)), float(np.std(slot_vals))
    tot_exc = obs - fm
    loc_exc = obs - sm
    slot_share = (sm - fm) / max(tot_exc, 1e-9) * 100.0
    return {
        "obs_pct": round(obs, 2),
        "free_null_pct": round(fm, 2),
        "slot_null_pct": round(sm, 2),
        "total_excess_pp": round(tot_exc, 2),
        "pure_local_excess_pp": round(loc_exc, 2),
        "pure_local_z": round(loc_exc / max(ss, 1e-6), 2),
        "explained_by_1d_slot_pct": round(slot_share, 1),
    }


def run_exp939() -> dict:
    print("=== Exp939 ([Hole L4-2/L3-1]): Slot-Locked Null vs Pure Local Syntax (MS 408 vs Latin) ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    raw_lines = [
        [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        for r in lines
        if r.locus_class == "P" and r.tokens
    ]
    raw_lines = [ws for ws in raw_lines if len(ws) >= 2]
    all_ws = [w for ws in raw_lines for w in ws]

    cnt_raw = Counter(all_ws)
    att5 = {w for w, c in cnt_raw.items() if c >= 5 and len(w) >= 2}
    r1_set, _, r3_set, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def strip_nd(w: str) -> str:
        rem = w
        for p in ("s", "d", "y", "t", "p", "r", "l"):
            if rem.startswith(p) and len(rem) - 1 >= 2 and rem[1:] in att5:
                rem = rem[1:]
                break
        for s in MIN_SUFS:
            if rem.endswith(s) and len(rem) - len(s) >= 2:
                rem = rem[: -len(s)]
                break
        return rem

    def strip_core(w: str) -> str:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        return rem if rem else w

    nd_lines = [[strip_nd(w) for w in ws] for ws in raw_lines]
    core_lines = [[strip_core(w) for w in ws] for ws in raw_lines]

    _, lat_ws = load_latin_benchmark(max_tokens=len(all_ws))
    lat_ws = lat_ws[: len(all_ws)]
    lat_stems = [strip_latin_stem(w) for w in lat_ws]
    lat_lines_raw = [lat_ws[i : i + 9] for i in range(0, len(lat_ws), 9)]
    lat_lines_stem = [lat_stems[i : i + 9] for i in range(0, len(lat_stems), 9)]

    cases = [
        ("MS408_Raw_Top50", raw_lines, {w for w, _ in Counter(all_ws).most_common(50)}),
        ("MS408_NonDest_Top50", nd_lines, {w for w, _ in Counter(w for ws in nd_lines for w in ws).most_common(50)}),
        ("MS408_Core18_Top50", core_lines, {w for w, _ in Counter(w for ws in core_lines for w in ws).most_common(50)}),
        ("Latin_Raw_Top50", lat_lines_raw, {w for w, _ in Counter(lat_ws).most_common(50)}),
        ("Latin_Stem_Top50", lat_lines_stem, {w for w, _ in Counter(lat_stems).most_common(50)}),
    ]

    results = {}
    for idx, (name, seqs, top50) in enumerate(cases):
        r = eval_slot_vs_local(seqs, top50, n_shuf=40, seed=939 + idx)
        results[name] = r
        print(
            f"  [{name:20s}] Obs={r['obs_pct']:5.2f}% | FreeNull={r['free_null_pct']:5.2f}% | SlotNull={r['slot_null_pct']:5.2f}% | "
            f"1D-Slot={r['explained_by_1d_slot_pct']:5.1f}% | PureLocal={r['pure_local_excess_pp']:+5.2f}pp (z={r['pure_local_z']:+5.1f})"
        )

    out = {
        "experiment": "Exp939_Slot_Locked_Null_vs_Pure_Local_Syntax_MS408_vs_Latin",
        "results": results,
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp939_slot_conditioned_pure_local_order_vs_1d_marginal_slot_null.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp939()
