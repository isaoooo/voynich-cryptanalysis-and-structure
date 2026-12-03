#!/usr/bin/env python3
"""
Exp345: Dissecting the 140 Peeled Roots of the 344 Zodiac `Lz` Nymph Labels —
Fixed Calendar-Day Positions, Adjacent-Nymph Runs & Cross-Month Recurrent Anchors!

In Exp342, the 344 Zodiac Lz labels collapsed to 140 peeled skeletons (41.7% TTR) whose
cross-month sharing tracked the 12-month cycle (Mantel p = 0.014). Here we test WHAT those
recurrent roots are doing inside each ~30-nymph month:
  1. Part A — Recurrent Root Census (df = 1 vs df >= 2 vs df >= 4 Zodiac folios):
     Lists the top cross-month recurrent Zodiac skeletons and their exact month span &
     mean Warm/Cold position.
  2. Part B — Fixed Day-of-Month Position Test (2,000x Within-Folio Shuffles):
     If recurrent roots mark fixed lunar/calendar days (e.g., 1st, 15th, 30th day of the month),
     then occurrences of the SAME root across different months should have SMALLER circular
     day-position variance than random within-folio permutations!
  3. Part C — Within-Month Adjacent-Nymph Root Clustering (2,000x Shuffles):
     Do adjacent nymphs (k, k+1) share the same peeled root more often than chance?
"""
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp245_root_internal_allomorph_homophone_discovery import _skeletonize_core
from exp326_marginal_month_names_and_f116v_anchor_5slot_bridge import ZODIAC_CALENDAR

OUT_JSON = ROOT / "results" / "exp345_zodiac_140_peeled_roots_recurrent_calendar_rules.json"


def _circ_resultant_length(angles: list[float]) -> float:
    if len(angles) < 2:
        return 0.0
    c = sum(math.cos(a) for a in angles) / len(angles)
    s = sum(math.sin(a) for a in angles) / len(angles)
    return math.hypot(c, s)


def run_exp345() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    def _skel(w: str) -> str:
        return _skeletonize_core(_peel_voynich_core(w), sub_map)

    fol_seqs = defaultdict(list)
    for ln in lines_obj:
        if ln.folio in ZODIAC_CALENDAR and "L" in str(ln.locus_type or ""):
            for t in ln.tokens:
                fol_seqs[ln.folio].append(t.word)

    ordered = sorted([f for f in ZODIAC_CALENDAR if len(fol_seqs[f]) >= 10], key=lambda f: (ZODIAC_CALENDAR[f][0], f))

    # Build per-folio skeleton sequences & relative circular angles
    fol_skels = {}
    root_folios = defaultdict(set)
    root_months = defaultdict(list)
    root_angles = defaultdict(list)
    root_forms = defaultdict(Counter)

    for f in ordered:
        ws = fol_seqs[f]
        sks = [_skel(w) for w in ws]
        fol_skels[f] = sks
        n = len(sks)
        m_num = ZODIAC_CALENDAR[f][0]
        for idx, (w, sk) in enumerate(zip(ws, sks)):
            if len(sk) < 2:
                continue
            ang = 2.0 * math.pi * idx / max(1, n)
            root_folios[sk].add(f)
            root_months[sk].append(m_num)
            root_angles[sk].append(ang)
            root_forms[sk][w] += 1

    # Part A: Recurrent root census
    df_counts = Counter(len(fs) for fs in root_folios.values())
    recurrent_ge2 = [sk for sk, fs in root_folios.items() if len(fs) >= 2]
    recurrent_ge4 = [sk for sk, fs in root_folios.items() if len(fs) >= 4]
    top_recurrent = []
    for sk in sorted(recurrent_ge2, key=lambda x: (len(root_folios[x]), len(root_months[x])), reverse=True)[:15]:
        top_recurrent.append({
            "root_skel": sk,
            "n_folios": len(root_folios[sk]),
            "n_tokens": len(root_months[sk]),
            "mean_month": round(float(np.mean(root_months[sk])), 2),
            "min_max_month": [min(root_months[sk]), max(root_months[sk])],
            "circ_R_day_consistency": round(_circ_resultant_length(root_angles[sk]), 3),
            "top_3_surface_forms": [w for w, _ in root_forms[sk].most_common(3)],
        })

    # Part B: Fixed Day-of-Month Circular Consistency Test (2,000x within-folio shuffles)
    def _mean_R(seqs_dict: dict) -> float:
        ang_map = defaultdict(list)
        for f in ordered:
            sks = seqs_dict[f]
            n = len(sks)
            for idx, sk in enumerate(sks):
                if len(sk) >= 2 and len(root_folios[sk]) >= 2:
                    ang_map[sk].append(2.0 * math.pi * idx / max(1, n))
        rs = [_circ_resultant_length(v) for v in ang_map.values() if len(v) >= 2]
        return float(np.mean(rs)) if rs else 0.0

    # Part C: Adjacent-Nymph Same-Root Rate (circularly within each folio)
    def _adj_same_rate(seqs_dict: dict) -> float:
        hits, tot = 0, 0
        for f in ordered:
            sks = [s for s in seqs_dict[f] if len(s) >= 2]
            n = len(sks)
            for i in range(n):
                tot += 1
                if sks[i] == sks[(i + 1) % n]:
                    hits += 1
        return hits / max(1, tot)

    obs_R = _mean_R(fol_skels)
    obs_adj = _adj_same_rate(fol_skels)

    rng = random.Random(345)
    n_perm = 2000
    null_R, null_adj = [], []
    for _ in range(n_perm):
        shuf_dict = {}
        for f in ordered:
            s = fol_skels[f][:]
            rng.shuffle(s)
            shuf_dict[f] = s
        null_R.append(_mean_R(shuf_dict))
        null_adj.append(_adj_same_rate(shuf_dict))

    p_R = (sum(1 for v in null_R if v >= obs_R - 1e-12) + 1) / (n_perm + 1)
    z_R = (obs_R - float(np.mean(null_R))) / (float(np.std(null_R)) + 1e-9)
    p_adj = (sum(1 for v in null_adj if v >= obs_adj - 1e-12) + 1) / (n_perm + 1)
    z_adj = (obs_adj - float(np.mean(null_adj))) / (float(np.std(null_adj)) + 1e-9)

    out = {
        "experiment": "Exp345_Zodiac_140_Peeled_Roots_Recurrent_Calendar_Rules",
        "n_unique_peeled_roots": len(root_folios),
        "n_unique_to_1_folio": df_counts[1],
        "n_recurrent_ge2_folios": len(recurrent_ge2),
        "n_recurrent_ge4_folios": len(recurrent_ge4),
        "top_15_recurrent_roots": top_recurrent,
        "partB_fixed_day_of_month_consistency": {
            "obs_mean_circ_R": round(obs_R, 4),
            "null_mean_circ_R": round(float(np.mean(null_R)), 4),
            "z_score": round(float(z_R), 2),
            "perm_p": float(p_R),
        },
        "partC_adjacent_nymph_same_root_clustering": {
            "obs_adj_same_pct": round(obs_adj * 100.0, 2),
            "null_adj_same_pct": round(float(np.mean(null_adj)) * 100.0, 2),
            "z_score": round(float(z_adj), 2),
            "perm_p": float(p_adj),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON.relative_to(ROOT)}")
    print(f"\n=== PART A: 140 ZODIAC ROOTS CENSUS (1-folio={df_counts[1]}, >=2={len(recurrent_ge2)}, >=4={len(recurrent_ge4)}) ===")
    for r in top_recurrent[:8]:
        print(f"  {r['root_skel']:8s}: {r['n_folios']:2d} fols ({r['n_tokens']:2d} toks) | M={r['mean_month']:4.1f} {r['min_max_month']} | R={r['circ_R_day_consistency']:.3f} | forms={r['top_3_surface_forms']}")
    print(f"\n=== PART B: FIXED DAY-OF-MONTH CIRCULAR CONSISTENCY (2,000x) ===")
    print(f"  obs R={obs_R:.4f} vs null={np.mean(null_R):.4f} (z={z_R:+.2f}, p={p_R:.4f})")
    print(f"\n=== PART C: ADJACENT-NYMPH SAME-ROOT CLUSTERING (2,000x) ===")
    print(f"  obs={obs_adj*100:.2f}% vs null={np.mean(null_adj)*100:.2f}% (z={z_adj:+.2f}, p={p_adj:.4f})")
    return out


if __name__ == "__main__":
    run_exp345()
