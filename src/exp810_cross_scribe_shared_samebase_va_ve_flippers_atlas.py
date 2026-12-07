#!/usr/bin/env python3
"""
Exp810 (Solid 2 — Track A): Cross-Scribe Shared Same-Base V:a <-> V:e Flippers
Atlas (Hand 1, Hand 3 & Hand 4 Zodiac) + Exact Suffix-Pair Decomposition
==============================================================================
Exp807 proved that holding BOTH scribe AND vowel-neutral base constant,
Hand 1 (@Lf/@Lc vs Herbal_A: CMH OR=59.46, 15/16) and Hand 3 (f58r/v vs Q20:
OR=5.87, 55/67; Herbal_B vs Q20: OR=2.75, 29/42) flip the EXACT SAME bases
between V:a (Dry/Summer) and V:e (Wet/Winter).

Here we test whether a SHARED MANUSCRIPT-WIDE CORE of vowel-neutral bases
flips consistently across scribes:
  1. Cross-Contrast Correlation of Per-Base Delta-V:a:
       - H3 (f58r/v vs Q20) vs H3 (Herbal_B vs Q20)
       - H1 (@Lf/@Lc vs Herbal_A) vs H3 (f58r/v vs Q20)
       - H4 (Zodiac Summer vs Winter @Lz) vs H3 (f58r/v vs Q20)
  2. Universal Flipper Core Atlas: Rank the Top-12 vowel-neutral bases that
     flip positively across multiple scribes/contrasts.
  3. Exact V:a vs V:e Ending Decomposition: Inside the flipping shared bases,
     which specific V:a sub-endings (-al, -ar, -aiin, -ain) surge and which
     specific V:e sub-endings (-edy, -ey, -ee) drop?
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section
from exp807_same_stem_within_scribe_d1_va_ve_flip_audit_h1_to_h4 import classify_va_ve, vowel_neutral_base


def sub_ending(w: str) -> str:
    for pat in ("aiin", "ain", "al", "ar", "edy", "ee", "ey"):
        if pat in w:
            return pat
    return "other"


def run_exp810() -> dict:
    print("=== Exp810 (Solid 2 — Track A): Cross-Scribe Shared Same-Base V:a <-> V:e Flippers Atlas ===")
    lines, _, meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    buckets = defaultdict(list)
    summer_zod = {"f70v1", "f71r", "f71v", "f72r1", "f72r2", "f72r3"}
    winter_zod = {"f72v3", "f72v2", "f72v1", "f73r", "f73v", "f70v2"}

    for r in lines:
        if not r.tokens:
            continue
        h = meta.get(r.folio, {}).get("H", "?")
        sec = map_section(r.section, r.language)
        ws = [t.word for t in r.tokens]
        lc = re.sub(r'^[@+*=~&]+', '', r.locus_type)
        if h == "1":
            if r.locus_class == "L" and lc in ("Lf", "Lc"):
                buckets["H1_Dry"].extend(ws)
            elif r.locus_class == "P" and sec == "Herbal_A":
                buckets["H1_Wet"].extend(ws)
        elif h == "3":
            if r.locus_class == "P" and r.folio in ("f58r", "f58v"):
                buckets["H3_f58_Dry"].extend(ws)
            elif r.locus_class == "P" and sec == "Herbal_B":
                buckets["H3_HB_Dry"].extend(ws)
            elif r.locus_class == "P" and sec == "Stars" and r.folio not in ("f58r", "f58v"):
                buckets["H3_Q20_Wet"].extend(ws)
        elif h == "4":
            if r.locus_type.endswith("Lz") and r.folio in summer_zod:
                buckets["H4_Sum_Dry"].extend(ws)
            elif r.locus_type.endswith("Lz") and r.folio in winter_zod:
                buckets["H4_Win_Wet"].extend(ws)

    def base_deltas(k_dry: str, k_wet: str) -> tuple[dict[str, float], dict[str, int], dict]:
        dc = defaultdict(lambda: [0, 0])
        wc = defaultdict(lambda: [0, 0])
        d_sub, w_sub = Counter(), Counter()
        for w in buckets[k_dry]:
            c = classify_va_ve(w)
            if c:
                b = vowel_neutral_base(w)
                dc[b][0 if c == "A" else 1] += 1
        for w in buckets[k_wet]:
            c = classify_va_ve(w)
            if c:
                b = vowel_neutral_base(w)
                wc[b][0 if c == "A" else 1] += 1
        shared = set(dc.keys()) & set(wc.keys())
        deltas = {}
        tots = {}
        for b in shared:
            da, de = dc[b]
            wa, we = wc[b]
            deltas[b] = round(100.0 * da / (da + de) - 100.0 * wa / (wa + we), 2)
            tots[b] = da + de + wa + we
        for w in buckets[k_dry]:
            if classify_va_ve(w) and vowel_neutral_base(w) in shared:
                d_sub[sub_ending(w)] += 1
        for w in buckets[k_wet]:
            if classify_va_ve(w) and vowel_neutral_base(w) in shared:
                w_sub[sub_ending(w)] += 1
        dt = max(sum(d_sub.values()), 1)
        wt = max(sum(w_sub.values()), 1)
        sub_shift = {
            e: round(100.0 * d_sub[e] / dt - 100.0 * w_sub[e] / wt, 1)
            for e in ("al", "ar", "aiin", "ain", "edy", "ey", "ee")
        }
        return deltas, tots, sub_shift

    c_h1, t_h1, s_h1 = base_deltas("H1_Dry", "H1_Wet")
    c_h3f, t_h3f, s_h3f = base_deltas("H3_f58_Dry", "H3_Q20_Wet")
    c_h3h, t_h3h, s_h3h = base_deltas("H3_HB_Dry", "H3_Q20_Wet")
    c_h4, t_h4, s_h4 = base_deltas("H4_Sum_Dry", "H4_Win_Wet")

    def corr_pair(name: str, d1: dict, d2: dict) -> dict:
        sh = sorted(set(d1.keys()) & set(d2.keys()))
        if len(sh) < 5:
            return {"n_shared": len(sh), "r": 0.0, "p": 1.0, "both_pos": 0}
        v1 = [d1[b] for b in sh]
        v2 = [d2[b] for b in sh]
        r, p = spearmanr(v1, v2)
        bp = sum(1 for a, b in zip(v1, v2) if a > 0 and b > 0)
        print(f"  [{name:32s}] n={len(sh):2d} | Spearman r={r:+.4f} (p={p:.4f}) | both_pos={bp}/{len(sh)}")
        return {"n_shared": len(sh), "r": round(float(r), 4), "p": float(p), "both_pos": bp}

    print("  1. Cross-Contrast Per-Base Delta-V:a Correlations:")
    corrs = {
        "H3_f58_vs_H3_HB": corr_pair("H3(f58/Q20) vs H3(HB/Q20)", c_h3f, c_h3h),
        "H1_vs_H3_f58": corr_pair("H1(@Lf/HA) vs H3(f58/Q20)", c_h1, c_h3f),
        "H1_vs_H3_HB": corr_pair("H1(@Lf/HA) vs H3(HB/Q20)", c_h1, c_h3h),
        "H4_Zod_vs_H3_f58": corr_pair("H4(Zod) vs H3(f58/Q20)", c_h4, c_h3f),
    }

    # 2. Universal Flipper Core Atlas (bases flipping positively in >=2 independent contrasts)
    all_bases = set(c_h1) | set(c_h3f) | set(c_h3h) | set(c_h4)
    atlas = []
    for b in all_bases:
        ds = {k: m[b] for k, m in (("H1", c_h1), ("H3_f58", c_h3f), ("H3_HB", c_h3h), ("H4_Zod", c_h4)) if b in m}
        n_pos = sum(1 for v in ds.values() if v > 0)
        tot_n = sum(m.get(b, 0) for m in (t_h1, t_h3f, t_h3h, t_h4))
        if n_pos >= 2:
            atlas.append({
                "base": b,
                "n_contrasts_pos": n_pos,
                "n_contrasts_present": len(ds),
                "total_tokens": tot_n,
                "mean_delta_pp": round(sum(ds.values()) / len(ds), 1),
                "deltas": ds,
            })
    atlas.sort(key=lambda x: (-x["n_contrasts_pos"], -x["total_tokens"]))
    print(f"  2. Universal Flipper Core Atlas ({len(atlas)} bases flipping >0 in >=2 contrasts; Top 10):")
    for x in atlas[:10]:
        print(f"     {x['base']:10s}: pos={x['n_contrasts_pos']}/{x['n_contrasts_present']} | mean={x['mean_delta_pp']:+5.1f}pp | tok={x['total_tokens']:4d} | {x['deltas']}")

    print("  3. Exact Sub-Ending Shift (Dry - Wet, pp) Inside Shared Bases:")
    for nm, sh in (("H1_@Lf_vs_HA", s_h1), ("H3_f58_vs_Q20", s_h3f), ("H3_HB_vs_Q20", s_h3h), ("H4_Zod_Sum_Win", s_h4)):
        print(f"     [{nm:14s}] {sh}")

    res = {
        "experiment": "Exp810_Cross_Scribe_Shared_SameBase_Va_Ve_Flippers_Atlas",
        "cross_contrast_correlations": corrs,
        "n_universal_flippers_ge2": len(atlas),
        "top15_universal_flippers": atlas[:15],
        "sub_ending_shifts_pp": {
            "H1_@Lf_vs_HA": s_h1,
            "H3_f58_vs_Q20": s_h3f,
            "H3_HB_vs_Q20": s_h3h,
            "H4_Zod_Sum_Win": s_h4,
        },
    }
    out_p = ROOT / "results/exp810_cross_scribe_shared_samebase_va_ve_flippers_atlas.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp810()
