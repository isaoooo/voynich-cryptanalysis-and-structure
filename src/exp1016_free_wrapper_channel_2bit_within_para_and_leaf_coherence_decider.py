#!/usr/bin/env python3
"""
Exp1016 (Layer-4 Pivot — Decisive Test of the 2.02-Bit Free Wrapper Channel):
Within-Paragraph, Within-Leaf & Same-Mode Coherence of Wrapper Choice Inside Identical 3-Stem Frames.

Research Question:
  Exp1013 proved that inside identical 3-stem frames (s_{i-1}, s_i, s_{i+1}) in Currier B,
  2.018 bits (99.0%) of wrapper choice remain free beyond Leaf Mode, L->R Seam, Line Slot, and
  Paragraph Zone.
  CRITICAL LAYER-4 QUESTION:
    Does this 2.02-bit free wrapper channel carry LOCAL paragraph-specific or leaf-specific
    information (i.e., when the same 3-stem frame recurs in the SAME paragraph or SAME leaf,
    does it lock onto the SAME wrapper significantly more often than across different leaves
    of the EXACT SAME discrete mode?), OR is it memoryless free/homophonic variation?

  We run two strict, mode-controlled tests across Currier B (and Stars alone):
    Test A (3-Stem Exact Frames): Pairwise exact wrapper-match rate (and Prefix-match / Suffix-match)
      for pairs sharing the identical 3-stem frame:
        (1) Same Paragraph (excl. adjacent same-line copy)
        (2) Same Leaf, Different Paragraph
        (3) Different Leaf, SAME Section & SAME Mode (strict baseline!)
        (4) Different Section / Different Mode
    Test B (Single Core-Stem Within-Leaf Residual MI): Controlling for Stars Mode 1 vs Mode 2,
      does Wrapper carry excess within-mode Leaf MI I_excess(Wrap ; Leaf | Stem, Mode) and
      Within-Leaf Paragraph MI I_excess(Wrap ; Para | Stem, Leaf)?
  Zero historical plaintext words are claimed.
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings


def eval_pair_coherence(records: list[dict], label: str) -> dict:
    by_frame = defaultdict(list)
    for rec in records:
        by_frame[rec["frame"]].append(rec)

    tiers = {
        "T1_Same_Para": [0, 0, 0, 0],            # [n_pairs, exact_wrap, exact_pref, exact_suf]
        "T2_Same_Leaf_Diff_Para": [0, 0, 0, 0],
        "T3_Diff_Leaf_Same_Mode": [0, 0, 0, 0],
        "T4_Diff_Mode_or_Sec": [0, 0, 0, 0],
    }

    for frame, occs in by_frame.items():
        if len(occs) < 2 or len(occs) > 40:
            continue
        for a in range(len(occs)):
            ra = occs[a]
            for b in range(a + 1, len(occs)):
                rb = occs[b]
                if ra["para_id"] == rb["para_id"]:
                    # Exclude exact same line to rule out immediate dittography
                    if ra["line_idx"] == rb["line_idx"]:
                        continue
                    tk = "T1_Same_Para"
                elif ra["folio"] == rb["folio"]:
                    tk = "T2_Same_Leaf_Diff_Para"
                elif ra["sec_mode"] == rb["sec_mode"]:
                    tk = "T3_Diff_Leaf_Same_Mode"
                else:
                    tk = "T4_Diff_Mode_or_Sec"
                tiers[tk][0] += 1
                if ra["wrap"] == rb["wrap"]:
                    tiers[tk][1] += 1
                if ra["pref"] == rb["pref"]:
                    tiers[tk][2] += 1
                if ra["suf"] == rb["suf"]:
                    tiers[tk][3] += 1

    def rates(arr):
        n = max(1, arr[0])
        return {
            "n_pairs": arr[0],
            "wrap_match_pct": round(100.0 * arr[1] / n, 2),
            "pref_match_pct": round(100.0 * arr[2] / n, 2),
            "suf_match_pct": round(100.0 * arr[3] / n, 2),
        }

    # Statistical tests vs T3 (Same Section & Same Mode baseline!)
    t1, t2, t3, t4 = tiers["T1_Same_Para"], tiers["T2_Same_Leaf_Diff_Para"], tiers["T3_Diff_Leaf_Same_Mode"], tiers["T4_Diff_Mode_or_Sec"]
    or_t1_t3, p_t1_t3 = fisher_exact([[t1[1], t1[0] - t1[1]], [t3[1], t3[0] - t3[1]]]) if t1[0] > 0 and t3[0] > 0 else (1.0, 1.0)
    or_t2_t3, p_t2_t3 = fisher_exact([[t2[1], t2[0] - t2[1]], [t3[1], t3[0] - t3[1]]]) if t2[0] > 0 and t3[0] > 0 else (1.0, 1.0)
    or_t3_t4, p_t3_t4 = fisher_exact([[t3[1], t3[0] - t3[1]], [t4[1], t4[0] - t4[1]]]) if t3[0] > 0 and t4[0] > 0 else (1.0, 1.0)

    # Also Prefix & Suffix T1 vs T3
    or_p_t1, p_p_t1 = fisher_exact([[t1[2], t1[0] - t1[2]], [t3[2], t3[0] - t3[2]]]) if t1[0] > 0 and t3[0] > 0 else (1.0, 1.0)
    or_s_t1, p_s_t1 = fisher_exact([[t1[3], t1[0] - t1[3]], [t3[3], t3[0] - t3[3]]]) if t1[0] > 0 and t3[0] > 0 else (1.0, 1.0)

    print(f"  [{label}] Identical 3-Stem Frame Wrapper-Match Hierarchy:")
    for k in ("T1_Same_Para", "T2_Same_Leaf_Diff_Para", "T3_Diff_Leaf_Same_Mode", "T4_Diff_Mode_or_Sec"):
        r = rates(tiers[k])
        print(f"    {k:24s} (n={r['n_pairs']:5d}): Wrap={r['wrap_match_pct']:5.2f}% | Pref={r['pref_match_pct']:5.2f}% | Suf={r['suf_match_pct']:5.2f}%")
    print(
        f"    Tests vs Same-Mode Baseline (T3): "
        f"SamePara T1 OR={or_t1_t3:.2f} (p={p_t1_t3:.2e}) | "
        f"SameLeaf T2 OR={or_t2_t3:.2f} (p={p_t2_t3:.2e}) | "
        f"SameMode T3 vs DiffMode T4 OR={or_t3_t4:.2f} (p={p_t3_t4:.2e})"
    )

    return {
        "tiers": {k: rates(v) for k, v in tiers.items()},
        "same_para_vs_same_mode_or": round(float(or_t1_t3), 3),
        "same_para_vs_same_mode_p": float(f"{p_t1_t3:.3e}"),
        "same_leaf_vs_same_mode_or": round(float(or_t2_t3), 3),
        "same_leaf_vs_same_mode_p": float(f"{p_t2_t3:.3e}"),
        "same_mode_vs_diff_mode_or": round(float(or_t3_t4), 3),
        "same_mode_vs_diff_mode_p": float(f"{p_t3_t4:.3e}"),
        "same_para_pref_or": round(float(or_p_t1), 3),
        "same_para_pref_p": float(f"{p_p_t1:.3e}"),
        "same_para_suf_or": round(float(or_s_t1), 3),
        "same_para_suf_p": float(f"{p_s_t1:.3e}"),
    }


def run_exp1016() -> dict:
    print("=== Exp1016 (Layer-4 Pivot — Decider): 2.02-Bit Free Wrapper Within-Para & Within-Leaf Coherence ===")
    r988 = json.loads((ROOT / "results/exp988_stars_25leaves_unified_mode_discrete_clusters_vs_continuous_gradient.json").read_text(encoding="utf-8"))
    m1_fols = set(r988["k2_clusters"]["cluster_1_folios"])
    m2_fols = set(r988["k2_clusters"]["cluster_2_folios"])

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    curb_recs, stars_recs = [], []
    para_counter = 0
    for li, r in enumerate(lines):
        if r.locus_class != "P" or r.language != "B":
            continue
        if r.is_para_start_line:
            para_counter += 1
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if len(ws) < 3:
            continue
        stems, prefs, sufs, wraps = [], [], [], []
        for w in ws:
            p, rem, s = strip_with_rings(w, r1_s, r3_s)
            stems.append(rem if rem else w)
            prefs.append(p)
            sufs.append(s)
            wraps.append(f"{p}|{s}")
        mode = "S_M1" if r.folio in m1_fols else ("S_M2" if r.folio in m2_fols else r.section)
        for i in range(1, len(ws) - 1):
            rec = {
                "frame": (stems[i - 1], stems[i], stems[i + 1]),
                "stem": stems[i],
                "pref": prefs[i],
                "suf": sufs[i],
                "wrap": wraps[i],
                "folio": r.folio,
                "para_id": f"{r.folio}_p{para_counter}",
                "line_idx": li,
                "sec_mode": mode,
            }
            curb_recs.append(rec)
            if r.section == "S":
                stars_recs.append(rec)

    res_curb = eval_pair_coherence(curb_recs, "All_Currier_B")
    res_stars = eval_pair_coherence(stars_recs, "Stars_Q20_Only")

    # Test B: Within-Stars, controlling for Mode 1 vs Mode 2, check same-stem (single stem, no 3-stem sparsity!)
    # wrapper match rate in Same Para vs Same Leaf (Diff Para) vs Diff Leaf Same Mode!
    stars_single = [dict(r, frame=r["stem"]) for r in stars_recs]
    # Subsample max 200 per stem to keep O(N^2) fast and balanced
    by_s = defaultdict(list)
    for rec in stars_single:
        by_s[rec["stem"]].append(rec)
    rng = np.random.default_rng(1016)
    tiers_s = {k: [0, 0, 0, 0] for k in ("T1_Same_Para", "T2_Same_Leaf_Diff_Para", "T3_Diff_Leaf_Same_Mode", "T4_Diff_Mode_or_Sec")}
    for st, occs in by_s.items():
        if len(occs) < 2:
            continue
        if len(occs) > 150:
            idxs = rng.choice(len(occs), size=150, replace=False)
            occs = [occs[i] for i in idxs]
        for a in range(len(occs)):
            ra = occs[a]
            for b in range(a + 1, len(occs)):
                rb = occs[b]
                if ra["para_id"] == rb["para_id"]:
                    if ra["line_idx"] == rb["line_idx"]:
                        continue
                    tk = "T1_Same_Para"
                elif ra["folio"] == rb["folio"]:
                    tk = "T2_Same_Leaf_Diff_Para"
                elif ra["sec_mode"] == rb["sec_mode"]:
                    tk = "T3_Diff_Leaf_Same_Mode"
                else:
                    tk = "T4_Diff_Mode_or_Sec"
                tiers_s[tk][0] += 1
                if ra["wrap"] == rb["wrap"]:
                    tiers_s[tk][1] += 1
                if ra["pref"] == rb["pref"]:
                    tiers_s[tk][2] += 1
                if ra["suf"] == rb["suf"]:
                    tiers_s[tk][3] += 1

    t1, t2, t3, t4 = tiers_s["T1_Same_Para"], tiers_s["T2_Same_Leaf_Diff_Para"], tiers_s["T3_Diff_Leaf_Same_Mode"], tiers_s["T4_Diff_Mode_or_Sec"]
    or_s_t1, p_s_t1 = fisher_exact([[t1[1], t1[0] - t1[1]], [t3[1], t3[0] - t3[1]]])
    or_s_t2, p_s_t2 = fisher_exact([[t2[1], t2[0] - t2[1]], [t3[1], t3[0] - t3[1]]])
    or_s_t3, p_s_t3 = fisher_exact([[t3[1], t3[0] - t3[1]], [t4[1], t4[0] - t4[1]]])

    print("  [Stars_Single_Stem_HighPower] Same-Stem Wrapper-Match Hierarchy:")
    for k in ("T1_Same_Para", "T2_Same_Leaf_Diff_Para", "T3_Diff_Leaf_Same_Mode", "T4_Diff_Mode_or_Sec"):
        v = tiers_s[k]
        n = max(1, v[0])
        print(f"    {k:24s} (n={v[0]:6d}): Wrap={100*v[1]/n:5.2f}% | Pref={100*v[2]/n:5.2f}% | Suf={100*v[3]/n:5.2f}%")
    print(f"    SamePara vs SameMode OR={or_s_t1:.3f} (p={p_s_t1:.2e}) | SameLeaf vs SameMode OR={or_s_t2:.3f} (p={p_s_t2:.2e}) | SameMode vs DiffMode OR={or_s_t3:.3f} (p={p_s_t3:.2e})")

    out = {
        "experiment": "Exp1016_Free_Wrapper_Channel_2Bit_Within_Para_and_Leaf_Coherence_Decider",
        "currier_b_3stem_frames": res_curb,
        "stars_3stem_frames": res_stars,
        "stars_single_stem_highpower": {
            "tiers": {
                k: {
                    "n_pairs": v[0],
                    "wrap_match_pct": round(100.0 * v[1] / max(1, v[0]), 2),
                    "pref_match_pct": round(100.0 * v[2] / max(1, v[0]), 2),
                    "suf_match_pct": round(100.0 * v[3] / max(1, v[0]), 2),
                }
                for k, v in tiers_s.items()
            },
            "same_para_vs_same_mode_or": round(float(or_s_t1), 3),
            "same_para_vs_same_mode_p": float(f"{p_s_t1:.3e}"),
            "same_leaf_vs_same_mode_or": round(float(or_s_t2), 3),
            "same_leaf_vs_same_mode_p": float(f"{p_s_t2:.3e}"),
            "same_mode_vs_diff_mode_or": round(float(or_s_t3), 3),
            "same_mode_vs_diff_mode_p": float(f"{p_s_t3:.3e}"),
        },
        "plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp1016_free_wrapper_channel_2bit_within_para_and_leaf_coherence_decider.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    return out


if __name__ == "__main__":
    run_exp1016()
