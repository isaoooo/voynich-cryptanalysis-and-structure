#!/usr/bin/env python3
"""
Exp342: Complete 12-Sign Zodiac Nymph Root-Sharing Network & Same-Sign Ring Bridge Audit.

Dissects all 344 Zodiac Lz Nymph Labels across all 12 Zodiac folios (100% Hand 4):
  1. Part A — Within-Sign Lexical Diversity vs. Combinatorial Reuse:
     Measures exact surface TTR, peeled-root TTR, within-sign exact repeats, and within-sign
     adjacent d = 1 neighbor rate across all 12 signs.
  2. Part B — 12 x 12 Cross-Sign Peeled-Root Sharing Matrix (Mantel 2,000x):
     Tests whether adjacent/same-season months share more peeled roots than distant months,
     AND compares Within-Solstice-Half vs. Cross-Solstice-Half root sharing (testing whether
     Pre-Solstice & Post-Solstice share the same underlying root pool with flipped vowels!).
  3. Part C — Same-Sign Lz Label -> Same-Sign Circular Ring Root Bridge (2,000x):
     Tests whether a Zodiac folio's Lz nymph roots recur preferentially in THAT SAME folio's
     circular ring text vs. other Zodiac folios' rings!
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp245_root_internal_allomorph_homophone_discovery import _skeletonize_core
from exp326_marginal_month_names_and_f116v_anchor_5slot_bridge import ZODIAC_CALENDAR

OUT_JSON = ROOT / "results" / "exp342_zodiac_12signs_nymph_root_sharing_and_cross_month_network.json"


def _lev1(a: str, b: str) -> bool:
    if a == b:
        return False
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        return sum(x != y for x, y in zip(a, b)) == 1
    if la > lb:
        a, b = b, a
    i = j = diff = 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            i += 1
            j += 1
        else:
            diff += 1
            if diff > 1:
                return False
            j += 1
    return True


def run_exp342() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    pre_folios = {"f70v2", "f70v1", "f71r", "f71v", "f72r1", "f72r2", "f72r3"}

    def _skel(w: str) -> str:
        return _skeletonize_core(_peel_voynich_core(w), sub_map)

    fol_lz = defaultdict(list)
    fol_ring = defaultdict(list)
    for ln in lines_obj:
        if ln.folio not in ZODIAC_CALENDAR:
            continue
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if "L" in lt:
            fol_lz[ln.folio].extend(ws)
        elif "C" in lt or "R" in lt:
            fol_ring[ln.folio].extend(ws)

    ordered = sorted([f for f in ZODIAC_CALENDAR if len(fol_lz[f]) >= 10], key=lambda f: (ZODIAC_CALENDAR[f][0], f))
    months = np.array([ZODIAC_CALENDAR[f][0] for f in ordered], dtype=float)

    # Part A: Within-sign diversity & adjacent d=1
    per_sign = []
    sign_skels = {}
    sign_ring_skels = {}
    all_lz_words = []
    all_lz_skels = []
    for f in ordered:
        ws = fol_lz[f]
        sks = [_skel(w) for w in ws if len(_skel(w)) >= 2]
        rsks = {_skel(w) for w in fol_ring[f] if len(_skel(w)) >= 2}
        sign_skels[f] = set(sks)
        sign_ring_skels[f] = rsks
        all_lz_words.extend(ws)
        all_lz_skels.extend(sks)
        adj_d1 = sum(1 for a, b in zip(ws, ws[1:]) if _lev1(a, b))
        per_sign.append({
            "folio": f,
            "month": ZODIAC_CALENDAR[f][0],
            "sign": ZODIAC_CALENDAR[f][1],
            "n_tokens": len(ws),
            "surface_ttr": round(len(set(ws)) / max(1, len(ws)), 3),
            "peeled_skel_ttr": round(len(set(sks)) / max(1, len(sks)), 3),
            "adj_d1_pairs": adj_d1,
        })

    # Part B: 12x12 Cross-Sign Peeled-Root Sharing Matrix (Jaccard) vs Cyclic Month Distance
    n_f = len(ordered)
    J = np.zeros((n_f, n_f), dtype=float)
    dists, jaccs = [], []
    within_half_j, cross_half_j = [], []
    for i in range(n_f):
        for j in range(i + 1, n_f):
            s1, s2 = sign_skels[ordered[i]], sign_skels[ordered[j]]
            jv = len(s1 & s2) / max(1, len(s1 | s2))
            J[i, j] = J[j, i] = jv
            dm = min(abs(months[i] - months[j]), 12.0 - abs(months[i] - months[j]))
            dists.append(dm)
            jaccs.append(jv)
            same_half = (ordered[i] in pre_folios) == (ordered[j] in pre_folios)
            if same_half:
                within_half_j.append(jv)
            else:
                cross_half_j.append(jv)

    obs_r = float(spearmanr(dists, jaccs)[0])
    rng = random.Random(342)
    n_perm = 2000
    null_r = []
    idx_list = list(range(n_f))
    for _ in range(n_perm):
        rng.shuffle(idx_list)
        mp = months[idx_list]
        dp = [min(abs(mp[i] - mp[j]), 12.0 - abs(mp[i] - mp[j])) for i in range(n_f) for j in range(i + 1, n_f)]
        null_r.append(float(spearmanr(dp, jaccs)[0]))
    p_mantel = (sum(1 for v in null_r if v <= obs_r + 1e-12) + 1) / (n_perm + 1)

    # Also test same-half vs cross-half Jaccard permutation p
    obs_diff_h = float(np.mean(within_half_j) - np.mean(cross_half_j))
    null_dh = []
    half_flags = [f in pre_folios for f in ordered]
    for _ in range(n_perm):
        hf = half_flags[:]
        rng.shuffle(hf)
        w_j = [J[i, j] for i in range(n_f) for j in range(i + 1, n_f) if hf[i] == hf[j]]
        c_j = [J[i, j] for i in range(n_f) for j in range(i + 1, n_f) if hf[i] != hf[j]]
        null_dh.append(float(np.mean(w_j) - np.mean(c_j)))
    p_half = (sum(1 for v in null_dh if v >= obs_diff_h - 1e-12) + 1) / (n_perm + 1)

    # Part C: Same-Sign Lz Label -> Same-Sign Ring Root Bridge (2,000x folio perm)
    def _ring_bridge(perm_idx: list[int]) -> float:
        vals = []
        for i, fi in enumerate(ordered):
            fj = ordered[perm_idx[i]]
            l_sk = sign_skels[fi]
            r_sk = sign_ring_skels[fj]
            if l_sk and r_sk:
                vals.append(len(l_sk & r_sk) / len(l_sk))
        return float(np.mean(vals)) if vals else 0.0

    obs_rb = _ring_bridge(list(range(n_f)))
    null_rb = []
    pi = list(range(n_f))
    for _ in range(n_perm):
        rng.shuffle(pi)
        null_rb.append(_ring_bridge(pi))
    p_rb = (sum(1 for v in null_rb if v >= obs_rb - 1e-12) + 1) / (n_perm + 1)

    out = {
        "experiment": "Exp342_Zodiac_12Signs_Nymph_Root_Sharing_And_Cross_Month_Network",
        "n_total_lz_tokens": len(all_lz_words),
        "n_unique_lz_surface_words": len(set(all_lz_words)),
        "global_surface_ttr": round(len(set(all_lz_words)) / max(1, len(all_lz_words)), 3),
        "n_unique_lz_peeled_skels": len(set(all_lz_skels)),
        "global_peeled_skel_ttr": round(len(set(all_lz_skels)) / max(1, len(all_lz_skels)), 3),
        "per_sign_diversity": per_sign,
        "partB_cross_sign_root_sharing": {
            "mean_within_solstice_half_jaccard": round(float(np.mean(within_half_j)), 4),
            "mean_cross_solstice_half_jaccard": round(float(np.mean(cross_half_j)), 4),
            "diff_within_minus_cross": round(obs_diff_h, 4),
            "half_perm_p": float(p_half),
            "cyclic_month_dist_vs_root_jaccard_r": round(obs_r, 4),
            "mantel_p": float(p_mantel),
        },
        "partC_same_sign_lz_to_ring_root_bridge": {
            "obs_same_sign_overlap_pct": round(obs_rb * 100.0, 2),
            "null_cross_sign_overlap_pct": round(float(np.mean(null_rb)) * 100.0, 2),
            "perm_p": float(p_rb),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON.relative_to(ROOT)}")
    print(f"\n=== PART A: ZODIAC Lz DIVERSITY (n={len(all_lz_words)}) ===")
    print(f"  Global Surface TTR = {out['global_surface_ttr']:.3f} ({len(set(all_lz_words))}/{len(all_lz_words)}) | Peeled Skel TTR = {out['global_peeled_skel_ttr']:.3f} ({len(set(all_lz_skels))}/{len(all_lz_skels)})")
    print(f"\n=== PART B: CROSS-SIGN ROOT SHARING (12x12) ===")
    print(f"  Within-Half Jacc={out['partB_cross_sign_root_sharing']['mean_within_solstice_half_jaccard']:.4f} vs Cross-Half={out['partB_cross_sign_root_sharing']['mean_cross_solstice_half_jaccard']:.4f} (diff={obs_diff_h:+.4f}, p={p_half:.4f})")
    print(f"  Cyclic Month Dist vs Root Jaccard: r={obs_r:+.4f} (Mantel p={p_mantel:.4f})")
    print(f"\n=== PART C: SAME-SIGN Lz -> RING ROOT BRIDGE ===")
    print(f"  Same-Sign={obs_rb*100:.2f}% vs Cross-Sign Null={np.mean(null_rb)*100:.2f}% (p={p_rb:.4f})")
    return out


if __name__ == "__main__":
    run_exp342()
