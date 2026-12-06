#!/usr/bin/env python3
"""
Exp589 (External Physical-Diagram Geometry Probe / 勝負手):
Outer vs Inner Concentric Ring Dissection of MS 408's Dual Zodiac Solstice Anchor (`V:e` x `-edy`)
Across All 12 Single-Scribe-4 Zodiac Folios (`f70v2`–`f73v`).

Prior-check context (src/check_prior_experiments.py):
  - Attacks W3 (pinpointing WHERE inside the physical concentric Zodiac wheels the dual solstice
    anchor lives: Outer Ring vs Inner Ring nymphs & circular prose bands).
  - Exp583 proved the Dual Zodiac Solstice Anchor (`V:e` + `-edy`) locks at r=+0.888 and classifies
    11/12 (91.7%) Zodiac folios blind, while Exp586 proved it is SPECIFIC to the 12-month Zodiac.

Tests on all 12 Zodiac folios (`f70v2`–`f73v`, each structured as concentric `@Cc` prose rings
alternating with `@Lz`/`&Lz` nymph rings from outermost to innermost):
  1. Concentric Nymph Rings (`OUTER_NYMPHS` = first `@Lz` group vs `INNER_NYMPHS` = subsequent `@Lz` groups):
     Test Pre vs Post Solstice jump in BOTH `V:e%` (Anchor 1) AND `-edy%` (Anchor 2) independently
     in Outer Nymphs and Inner Nymphs!
  2. Concentric Circular Prose Rings (`OUTER_RING` = first `@Cc` vs `INNER_RINGS` = subsequent `@Cc`):
     Test Pre vs Post Solstice jump in `-edy%` (and `V:e%`) independently in Outer vs Inner rings!
  3. Physical Diagram Counts Pre vs Post Solstice (nymph count, ring count, outer/inner ring word counts).
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import ROT_PREFS, CLOSE_SUFS, _peel

OUT_JSON = ROOT / "results" / "exp589_zodiac_outer_vs_inner_concentric_ring_dual_solstice_anchor.json"
SUFS6 = ["edy", "ey", "in", "or", "ol", "y"]
ZODIAC_12 = [
    (1, "f70v2", "Pisces", "Pre"), (2, "f70v1", "Aries1", "Pre"),
    (3, "f71r", "Aries2", "Pre"), (4, "f71v", "Taurus1", "Pre"),
    (5, "f72r1", "Taurus2", "Pre"), (6, "f72r2", "Gemini", "Pre"),
    (7, "f72r3", "Cancer", "Post"), (8, "f72v3", "Leo", "Post"),
    (9, "f72v2", "Virgo", "Post"), (10, "f72v1", "Libra", "Post"),
    (11, "f73r", "Scorpio", "Post"), (12, "f73v", "Sagittarius", "Post"),
]
ZMAP = {f: (m, sg, ph) for m, f, sg, ph in ZODIAC_12}


def _suf6(w: str) -> str:
    for s in CLOSE_SUFS:
        if w.endswith(s) and len(w) > len(s) + 1:
            return s if s in SUFS6 else ""
    return ""


def _ae_core(w: str) -> str:
    st = _peel(w, ROT_PREFS, CLOSE_SUFS)
    ha, he = "a" in st, "e" in st
    if ha and not he:
        return "a"
    if he and not ha:
        return "e"
    return ""


def run_exp589() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    by_fol = defaultdict(list)
    for ln in lines_obj:
        if ln.folio in ZMAP:
            by_fol[ln.folio].append(ln)

    buckets = {k: {"Pre": [], "Post": []} for k in ("OUTER_NYMPHS", "INNER_NYMPHS", "OUTER_RING", "INNER_RINGS")}
    phys_counts = {"Pre": [], "Post": []}

    for m, fol, sign, ph in ZODIAC_12:
        lns = by_fol[fol]
        cc_idx = 0
        lz_grp = 0
        n_nymph_lines = 0
        outer_r_w, inner_r_w = 0, 0
        for ln in lns:
            lt = str(ln.locus_type or "")
            words = [t.word for t in ln.tokens]
            if lt == "@Cc":
                cc_idx += 1
                if cc_idx == 1:
                    buckets["OUTER_RING"][ph].extend(words)
                    outer_r_w += len(words)
                else:
                    buckets["INNER_RINGS"][ph].extend(words)
                    inner_r_w += len(words)
            elif lt == "@Lz":
                lz_grp += 1
                n_nymph_lines += 1
                bkey = "OUTER_NYMPHS" if lz_grp == 1 else "INNER_NYMPHS"
                buckets[bkey][ph].extend(words)
            elif lt == "&Lz":
                n_nymph_lines += 1
                bkey = "OUTER_NYMPHS" if lz_grp <= 1 else "INNER_NYMPHS"
                buckets[bkey][ph].extend(words)
        phys_counts[ph].append({
            "folio": fol, "n_nymphs": n_nymph_lines, "n_cc_rings": cc_idx,
            "outer_ring_w": outer_r_w, "inner_ring_w": inner_r_w,
        })

    def _eval_bucket(pre_w: list[str], post_w: list[str]) -> dict:
        pre_s6 = [_suf6(w) for w in pre_w if _suf6(w)]
        post_s6 = [_suf6(w) for w in post_w if _suf6(w)]
        pre_e, pre_n = sum(1 for s in pre_s6 if s == "edy"), len(pre_s6)
        post_e, post_n = sum(1 for s in post_s6 if s == "edy"), len(post_s6)
        or_edy, p_edy = fisher_exact([[post_e, post_n - post_e], [pre_e, pre_n - pre_e]])

        pre_ae = [_ae_core(w) for w in pre_w if _ae_core(w)]
        post_ae = [_ae_core(w) for w in post_w if _ae_core(w)]
        pre_ve, pre_na = sum(1 for c in pre_ae if c == "e"), len(pre_ae)
        post_ve, post_na = sum(1 for c in post_ae if c == "e"), len(post_ae)
        or_ve, p_ve = fisher_exact([[post_ve, post_na - post_ve], [pre_ve, pre_na - pre_ve]])
        return {
            "pre_n6": pre_n, "post_n6": post_n,
            "edy_pre_pct": round(100.0 * pre_e / max(pre_n, 1), 2),
            "edy_post_pct": round(100.0 * post_e / max(post_n, 1), 2),
            "edy_or": round(float(or_edy), 3) if or_edy != float("inf") else "inf",
            "edy_p": float(f"{p_edy:.3e}"),
            "ve_pre_pct": round(100.0 * pre_ve / max(pre_na, 1), 2),
            "ve_post_pct": round(100.0 * post_ve / max(post_na, 1), 2),
            "ve_or": round(float(or_ve), 3) if or_ve != float("inf") else "inf",
            "ve_p": float(f"{p_ve:.3e}"),
        }

    res_buckets = {k: _eval_bucket(v["Pre"], v["Post"]) for k, v in buckets.items()}

    # Physical diagram structure Pre vs Post
    phys_stats = {}
    for metric in ("n_nymphs", "n_cc_rings", "outer_ring_w", "inner_ring_w"):
        a = [x[metric] for x in phys_counts["Pre"]]
        b = [x[metric] for x in phys_counts["Post"]]
        _, pv = mannwhitneyu(a, b)
        phys_stats[metric] = {
            "pre_mean": round(float(np.mean(a)), 2),
            "post_mean": round(float(np.mean(b)), 2),
            "mwu_p": float(f"{pv:.3e}"),
        }

    out = {
        "experiment": "Exp589: Outer vs Inner Concentric Ring Dissection of Zodiac Dual Solstice Anchor",
        "concentric_layers": res_buckets,
        "physical_diagram_counts_pre_vs_post": phys_stats,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Exp589 Concentric Zodiac Wheel Layers (Pre vs Post Solstice):")
    for k, d in res_buckets.items():
        print(f"  {k:13s}: -edy {d['edy_pre_pct']:5.1f}%->{d['edy_post_pct']:5.1f}% (OR={d['edy_or']}, p={d['edy_p']:.2e}) | "
              f"V:e {d['ve_pre_pct']:5.1f}%->{d['ve_post_pct']:5.1f}% (OR={d['ve_or']}, p={d['ve_p']:.2e})")
    print("Exp589 Physical Diagram Counts:", {k: (v["pre_mean"], v["post_mean"], v["mwu_p"]) for k, v in phys_stats.items()})
    return out


if __name__ == "__main__":
    run_exp589()
