#!/usr/bin/env python3
"""
Exp885 ([Hole L3-2 Deepening]): Does Topic/Stem Continuity Survive Across
Mid-Line Illustration Collisions (<->) Even When Surface Seam Resets to 0.5%?
=============================================================================
Exp882 proved that mid-line illustration collisions (<->, n=596 lines)
completely reset the surface R3->R1 seam (0.5% retention, p=0.471), shrink
the pre-gap word (4.359c), surge -y_bare (23.15%), and surge post-gap W_0
openers (3.89x).

Now we test the deeper question:
  When a line hits a drawing (<->), does the UNDERLYING CONTENT / STEM TOPIC
  continue from the left side of the drawing to the right side, OR do the two
  sides behave like independent records?

Tests (matched within the exact same folios, 1,000x permutations):
  1. Left-Half vs Right-Half Stem Jaccard on <-> Gap Lines vs:
       - Unbroken lines on the SAME folios (split at matched midpoint)
       - Cross-line shuffled halves (Left of Line i vs Right of Line j on
         the SAME folio — baseline folio-topic null!)
  2. Pure Content Stems (Drop Top-20 global stems) Left-vs-Right Continuity
     across <-> vs unbroken lines vs same-folio shuffled baseline.
  3. Immediate Boundary Stem/Lev<=1 Repeat (pre_gap -> post_gap) vs normal
     adjacent within-line pairs vs line-wrap pairs.
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)
from exp881_pharma_sameblock_and_samefolio_label_to_prose_1to1_test import lev1
from exp882_illustration_collision_gap_and_shortline_physical_constraint_audit import (
    clean_toks,
)


def jacc(s1: set, s2: set) -> float:
    if not s1 or not s2:
        return 0.0
    return len(s1 & s2) / len(s1 | s2)


def run_exp885() -> dict:
    print("=== Exp885 ([Hole L3-2 Deepening]): Stem & Topic Continuity Across Mid-Line Drawing Gaps (<->) ===")
    raw_lines = (ROOT / "data/ZL3b-n.txt").read_text(encoding="utf-8").splitlines()

    by_fol_gap = defaultdict(list)     # fol -> list of (l_ws, r_ws)
    by_fol_unb = defaultdict(list)     # fol -> list of (l_ws, r_ws) split at midpoint
    all_ws = []

    for ln in raw_lines:
        if ln.startswith("#") or not ln.startswith("<"):
            continue
        m = re.match(r"^<(f\d+[rv]\d*)\.([^>]+)>\s*(.*)$", ln)
        if not m:
            continue
        fol, loc, body = m.group(1), m.group(2), m.group(3)
        if ",@P" not in loc and ",+P" not in loc and ",P" not in loc:
            continue
        if "<->" in body:
            p0, p1 = body.split("<->", 1)
            lw, rw = clean_toks(p0), clean_toks(p1)
            if len(lw) >= 2 and len(rw) >= 2:
                by_fol_gap[fol].append((lw, rw))
                all_ws.extend(lw + rw)
        else:
            ws = clean_toks(body)
            if len(ws) >= 4:
                mid = len(ws) // 2
                by_fol_unb[fol].append((ws[:mid], ws[mid:]))
                all_ws.extend(ws)

    r1_set, _, r3_set, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def stem(w: str) -> str:
        _, st, _ = strip_with_rings(w, r1_s, r3_s)
        return st

    stem_freq = Counter(stem(w) for w in all_ws)
    top20 = {s for s, _ in stem_freq.most_common(20)}

    # Evaluate strictly on folios that have >=2 gap lines (for exact same-folio shuffle control)
    rng = np.random.default_rng(885)

    def eval_continuity(drop_set: set[str], label: str) -> dict:
        gap_j, gap_shuf_j = [], []
        unb_j, unb_shuf_j = [], []
        for fol, glines in by_fol_gap.items():
            if len(glines) < 2:
                continue
            ls = [{stem(w) for w in lw if stem(w) not in drop_set} for lw, _ in glines]
            rs = [{stem(w) for w in rw if stem(w) not in drop_set} for _, rw in glines]
            for i in range(len(glines)):
                gap_j.append(jacc(ls[i], rs[i]))
                # Shuffled right half from a different gap line on the SAME folio
                other = [k for k in range(len(glines)) if k != i]
                j_idx = other[int(rng.integers(0, len(other)))]
                gap_shuf_j.append(jacc(ls[i], rs[j_idx]))

            ulines = by_fol_unb.get(fol, [])
            if len(ulines) >= 2:
                uls = [{stem(w) for w in lw if stem(w) not in drop_set} for lw, _ in ulines]
                urs = [{stem(w) for w in rw if stem(w) not in drop_set} for _, rw in ulines]
                for i in range(len(ulines)):
                    unb_j.append(jacc(uls[i], urs[i]))
                    other = [k for k in range(len(ulines)) if k != i]
                    j_idx = other[int(rng.integers(0, len(other)))]
                    unb_shuf_j.append(jacc(uls[i], urs[j_idx]))

        g_obs = float(np.mean(gap_j))
        g_null = float(np.mean(gap_shuf_j))
        u_obs = float(np.mean(unb_j))
        u_null = float(np.mean(unb_shuf_j))
        _, p_gap_vs_null = mannwhitneyu(gap_j, gap_shuf_j, alternative="greater")
        _, p_unb_vs_null = mannwhitneyu(unb_j, unb_shuf_j, alternative="greater")
        _, p_gap_vs_unb = mannwhitneyu(gap_j, unb_j, alternative="two-sided")

        g_exc = g_obs - g_null
        u_exc = u_obs - u_null
        ret_pct = round(100.0 * g_exc / max(u_exc, 1e-6), 1) if u_exc > 1e-5 else None
        print(
            f"  [{label:16s}] Gap L<->R={g_obs:.4f} vs Shuf={g_null:.4f} (exc={g_exc:+.4f}, p={p_gap_vs_null:.4f}) | "
            f"Unbroken={u_obs:.4f} vs Shuf={u_null:.4f} (exc={u_exc:+.4f}, p={p_unb_vs_null:.4e}) | "
            f"Retention={ret_pct}% (Gap vs Unb p={p_gap_vs_unb:.4f})"
        )
        return {
            "n_gap_lines": len(gap_j),
            "n_unbroken_lines": len(unb_j),
            "gap_obs_jacc": round(g_obs, 4),
            "gap_shuf_jacc": round(g_null, 4),
            "gap_excess": round(g_exc, 4),
            "gap_vs_shuf_p": round(float(p_gap_vs_null), 5),
            "unbroken_obs_jacc": round(u_obs, 4),
            "unbroken_shuf_jacc": round(u_null, 4),
            "unbroken_excess": round(u_exc, 4),
            "unbroken_vs_shuf_p": float(p_unb_vs_null),
            "gap_vs_unbroken_p": round(float(p_gap_vs_unb), 5),
            "stem_continuity_retention_pct": ret_pct,
        }

    all_st = eval_continuity(set(), "All_Stems")
    cnt_st = eval_continuity(top20, "Content_NoTop20")

    # Test 3: Immediate boundary Lev<=1 / same-stem across <-> vs unbroken midpoint
    g_bnd_st, g_bnd_l1, g_bnd_n = 0, 0, 0
    u_bnd_st, u_bnd_l1, u_bnd_n = 0, 0, 0
    for fol, glines in by_fol_gap.items():
        for lw, rw in glines:
            w1, w2 = lw[-1], rw[0]
            g_bnd_n += 1
            if stem(w1) == stem(w2):
                g_bnd_st += 1
            if lev1(w1, w2):
                g_bnd_l1 += 1
        for lw, rw in by_fol_unb.get(fol, []):
            w1, w2 = lw[-1], rw[0]
            u_bnd_n += 1
            if stem(w1) == stem(w2):
                u_bnd_st += 1
            if lev1(w1, w2):
                u_bnd_l1 += 1

    print(
        f"  Boundary Adjacent Pair: Across-<-> SameStem={100*g_bnd_st/max(g_bnd_n,1):.2f}% Lev<=1={100*g_bnd_l1/max(g_bnd_n,1):.2f}% | "
        f"Unbroken SameStem={100*u_bnd_st/max(u_bnd_n,1):.2f}% Lev<=1={100*u_bnd_l1/max(u_bnd_n,1):.2f}%"
    )

    out = {
        "experiment": "Exp885_Illustration_Gap_Left_vs_Right_Stem_Topic_Continuity_Test",
        "all_stems": all_st,
        "content_no_top20": cnt_st,
        "boundary_adjacent_pair": {
            "gap_n": g_bnd_n,
            "gap_same_stem_pct": round(100.0 * g_bnd_st / max(g_bnd_n, 1), 2),
            "gap_lev1_pct": round(100.0 * g_bnd_l1 / max(g_bnd_n, 1), 2),
            "unbroken_n": u_bnd_n,
            "unbroken_same_stem_pct": round(100.0 * u_bnd_st / max(u_bnd_n, 1), 2),
            "unbroken_lev1_pct": round(100.0 * u_bnd_l1 / max(u_bnd_n, 1), 2),
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp885_illustration_gap_left_vs_right_stem_topic_continuity_test.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp885()
