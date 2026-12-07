#!/usr/bin/env python3
"""
Exp937 ([Hole L4-2 / L3-1]): Anatomy of the 14 Single-Character Top-50 Core
Particles That Carry 100% of MS 408's Core Directedness
===========================================================================
Exp934 proved that 100% of the statistically significant L->R directedness
inside MS 408's Top-50 bare-core stems (excess=+10.47pp, z=+23.3) sits in
the 14 single-character (1c) core particles; removing them collapses the
remaining 36 multi-char Top-50 stems to NULL (+3.58pp, z=+1.0).

This experiment maps all 14 single-character Top-50 particles:
  1. Exact surface-word origins (Top-3 raw words that strip to each particle)
  2. Exact line-slot coordinates (mean fractional pos, W_0%, W_last%, Line-0%)
  3. Direct test of whether 1D line-position difference `pos(B) - pos(A)`
     predicts pairwise directedness `P(A->B) / (P(A->B)+P(B->A))` across all
     14x13/2 particle pairs (Spearman r & p).

Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)


def run_exp937() -> dict:
    print("=== Exp937 ([Hole L4-2/L3-1]): Anatomy & Line-Slot Gradient of the 14 Single-Char Top-50 Particles ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    prose_lines = []
    for r in lines:
        if r.locus_class != "P" or not r.tokens:
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if ws:
            prose_lines.append((r.is_para_start_line, ws))

    all_ws = [w for _, ws in prose_lines for w in ws]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def strip_core(w: str) -> str:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        return rem if rem else w

    cnt = Counter(strip_core(w) for w in all_ws)
    top50 = [s for s, _ in cnt.most_common(50)]
    p14 = sorted([s for s in top50 if len(s) == 1])
    p14_set = set(p14)

    origins = defaultdict(Counter)
    pos_list = defaultdict(list)
    w0_c = Counter()
    wl_c = Counter()
    l0_c = Counter()
    tot_c = Counter()
    bg = Counter()

    for is_l0, ws in prose_lines:
        nw = len(ws)
        cs = [strip_core(w) for w in ws]
        for i, (w, c) in enumerate(zip(ws, cs)):
            if c in p14_set:
                origins[c][w] += 1
                tot_c[c] += 1
                if i == 0:
                    w0_c[c] += 1
                if i == nw - 1:
                    wl_c[c] += 1
                if is_l0:
                    l0_c[c] += 1
                if nw > 1:
                    pos_list[c].append(i / (nw - 1))
        for a, b in zip(cs, cs[1:]):
            if a in p14_set and b in p14_set and a != b:
                bg[(a, b)] += 1

    atlas = []
    mean_pos_map = {}
    for c in p14:
        n = tot_c[c]
        mp = float(np.mean(pos_list[c]))
        mean_pos_map[c] = mp
        atlas.append(
            {
                "particle": c,
                "n_tokens": n,
                "share_of_corpus_pct": round(n / len(all_ws) * 100.0, 2),
                "mean_pos": round(mp, 4),
                "w0_pct": round(w0_c[c] / n * 100.0, 1),
                "wlast_pct": round(wl_c[c] / n * 100.0, 1),
                "line0_pct": round(l0_c[c] / n * 100.0, 1),
                "top3_surface_words": [f"{w}({k})" for w, k in origins[c].most_common(3)],
            }
        )
    atlas.sort(key=lambda x: x["mean_pos"])

    tot_p14_pct = sum(x["share_of_corpus_pct"] for x in atlas)
    print(f"  14 Single-Char Top-50 Particles (total {tot_p14_pct:.1f}% of all prose tokens), sorted Left -> Right:")
    for row in atlas:
        print(
            f"    '{row['particle']}' (n={row['n_tokens']:4d}, {row['share_of_corpus_pct']:4.1f}%): "
            f"pos={row['mean_pos']:.3f} | W_0={row['w0_pct']:4.1f}% W_last={row['wlast_pct']:4.1f}% | "
            f"Top3={row['top3_surface_words']}"
        )

    # Test if pos(B) - pos(A) predicts P(A->B) / (P(A->B)+P(B->A)) across pairs with >=10 occurrences
    dpos_vals = []
    fwd_vals = []
    for i, a in enumerate(p14):
        for b in p14[i + 1 :]:
            cab = bg[(a, b)]
            cba = bg[(b, a)]
            if cab + cba >= 10:
                dpos_vals.append(mean_pos_map[b] - mean_pos_map[a])
                fwd_vals.append(cab / (cab + cba))
    rho, p_rho = spearmanr(dpos_vals, fwd_vals)
    print(
        f"  1D Line-Slot Gradient Prediction across {len(dpos_vals)} particle pairs: "
        f"Spearman r={rho:+.3f} (p={p_rho:.2e})"
    )

    out = {
        "experiment": "Exp937_14_SingleChar_Top50_Particles_Origin_and_LineSlot_Atlas",
        "n_particles": len(atlas),
        "total_corpus_share_pct": round(tot_p14_pct, 2),
        "particle_atlas_sorted_by_pos": atlas,
        "slot_gradient_vs_bigram_direction": {
            "n_pairs_ge10": len(dpos_vals),
            "spearman_r": round(float(rho), 4),
            "p": float(p_rho),
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp937_14_single_char_top50_particles_surface_origin_and_line_slot_atlas.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp937()
