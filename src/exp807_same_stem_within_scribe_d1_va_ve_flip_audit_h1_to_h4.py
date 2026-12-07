#!/usr/bin/env python3
"""
Exp807 (Solid 2 — Track A): Same-Base Within-Scribe D1(V:a <-> V:e) Flip Audit
Across All 4 Major Scribes (H1, H2, H3, H4)
==============================================================================
Exp804 proved that the Dry/Summer (high V:a) vs Wet/Winter (high V:e) polarity
survives strictly WITHIN all 4 major scribes (4/5 contrasts at p < 5e-6).

CRITICAL MECHANISTIC QUESTION:
Is this within-scribe V:a shift merely a TOPIC-VOCABULARY shift (different
words used in dry vs wet sections), OR do the EXACT SAME vowel-neutral bases
(same-base minimal pairs, holding both scribe AND base stem 100% constant!)
flip from V:a to V:e inside every scribe?

For each of the 4 within-scribe contrasts from Exp804 (plus H3 f58r/v vs Q20):
  1. Extract vowel-neutral bases (stripping a/e vowels from D1 tokens).
  2. Restrict strictly to SHARED bases present in BOTH Dry/Summer and Wet/Winter
     within the SAME scribe.
  3. Compute:
       - Cochran-Mantel-Haenszel (CMH) common odds ratio across shared bases
       - Paired Wilcoxon signed-rank test on per-base V:a% shift (Dry - Wet)
       - % of shared bases shifting in the Dry/Summer > Wet/Winter direction.
Zero historical plaintext words are claimed.
"""
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import norm, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section


def classify_va_ve(w: str) -> str | None:
    is_a = ("al" in w or "ar" in w or "aiin" in w or "ain" in w)
    is_e = ("ey" in w or "ee" in w or "edy" in w)
    if is_a and not is_e:
        return "A"
    if is_e and not is_a:
        return "E"
    return None


def vowel_neutral_base(w: str) -> str:
    """Map V:a/V:e words onto a shared vowel-neutral consonantal skeleton base."""
    # Collapse a/e vocalic nuclei and terminal y/in/r/l variations to isolate the core consonant frame
    b = re.sub(r'(aiin|ain|edy|ee|ey|al|ar)', 'V', w)
    return b


def cmh_test(tables: list[tuple[int, int, int, int]]) -> tuple[float, float]:
    """Cochran-Mantel-Haenszel common OR and two-sided p-value over 2x2 tables (a, b, c, d)."""
    num_or = den_or = 0.0
    num_z = var_z = 0.0
    for a, b, c, d in tables:
        n = a + b + c + d
        if n <= 1:
            continue
        num_or += (a * d) / n
        den_or += (b * c) / n
        r1 = a + b
        r2 = c + d
        c1 = a + c
        c2 = b + d
        num_z += a - (r1 * c1) / n
        var_z += (r1 * r2 * c1 * c2) / (n * n * (n - 1))
    cmh_or = num_or / den_or if den_or > 0 else float("inf")
    if var_z <= 0:
        return cmh_or, 1.0
    z = (abs(num_z) - 0.5) / math.sqrt(var_z) if abs(num_z) > 0.5 else 0.0
    p = float(2.0 * (1.0 - norm.cdf(z)))
    return cmh_or, p


def run_exp807() -> dict:
    print("=== Exp807 (Solid 2 — Track A): Same-Base Within-Scribe D1(V:a <-> V:e) Flip Audit (H1..H4) ===")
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
                buckets["H1_Pharma_Labels"].extend(ws)
            elif r.locus_class == "P" and sec == "Herbal_A":
                buckets["H1_HerbalA_Prose"].extend(ws)
        elif h == "2":
            if r.locus_class == "P" and sec == "Herbal_B":
                buckets["H2_HerbalB"].extend(ws)
            elif r.locus_class == "P" and sec == "Balneo":
                buckets["H2_Balneo_Prose"].extend(ws)
        elif h == "3":
            if r.locus_class == "P" and sec == "Herbal_B":
                buckets["H3_HerbalB"].extend(ws)
            elif r.locus_class == "P" and r.folio in ("f58r", "f58v"):
                buckets["H3_f58rv"].extend(ws)
            elif r.locus_class == "P" and sec == "Stars" and r.folio not in ("f58r", "f58v"):
                buckets["H3_Q20_Stars"].extend(ws)
        elif h == "4":
            if r.locus_type.endswith("Lz") and r.folio in summer_zod:
                buckets["H4_Zodiac_Summer"].extend(ws)
            elif r.locus_type.endswith("Lz") and r.folio in winter_zod:
                buckets["H4_Zodiac_Winter"].extend(ws)

    def analyze_same_base(label: str, k_dry: str, k_wet: str) -> dict:
        dry_cnt = defaultdict(lambda: [0, 0])
        wet_cnt = defaultdict(lambda: [0, 0])
        for w in buckets[k_dry]:
            cls = classify_va_ve(w)
            if cls:
                b = vowel_neutral_base(w)
                dry_cnt[b][0 if cls == "A" else 1] += 1
        for w in buckets[k_wet]:
            cls = classify_va_ve(w)
            if cls:
                b = vowel_neutral_base(w)
                wet_cnt[b][0 if cls == "A" else 1] += 1

        shared = sorted(set(dry_cnt.keys()) & set(wet_cnt.keys()))
        tables = []
        diffs = []
        n_pos = n_nz = 0
        for b in shared:
            da, de = dry_cnt[b]
            wa, we = wet_cnt[b]
            tables.append((da, de, wa, we))
            p_d = 100.0 * da / (da + de)
            p_w = 100.0 * wa / (wa + we)
            diff = p_d - p_w
            diffs.append(diff)
            if abs(diff) > 1e-9:
                n_nz += 1
                if diff > 0:
                    n_pos += 1

        cmh_or, cmh_p = cmh_test(tables)
        nz_diffs = [d for d in diffs if abs(d) > 1e-9]
        if len(nz_diffs) >= 5:
            _, wilc_p = wilcoxon(nz_diffs, alternative="greater")
        else:
            wilc_p = 1.0
        mean_diff = float(np.mean(diffs)) if diffs else 0.0
        pos_pct = 100.0 * n_pos / max(n_nz, 1)
        passed = bool(cmh_or > 1.0 and cmh_p < 0.05)
        print(
            f"  [{label:30s}] shared_bases={len(shared):3d} | mean_dVa={mean_diff:+6.2f}pp | "
            f"pos={n_pos}/{n_nz} ({pos_pct:5.1f}%) | CMH OR={cmh_or:5.2f} (p={cmh_p:.2e}) | Wilc p={wilc_p:.2e}"
        )
        return {
            "dry_bucket": k_dry, "wet_bucket": k_wet,
            "n_shared_bases": len(shared),
            "n_nonzero_bases": n_nz,
            "n_pos_bases": n_pos,
            "pos_pct": round(pos_pct, 1),
            "mean_delta_va_pp": round(mean_diff, 2),
            "cmh_or": round(float(cmh_or), 3),
            "cmh_p": float(cmh_p),
            "wilcoxon_p_greater": float(wilc_p),
            "passes_same_base_cmh": passed,
        }

    contrasts = {
        "H1_PharmaLabels_vs_HerbalA": analyze_same_base("H1: @Lf/@Lc vs Herbal_A", "H1_Pharma_Labels", "H1_HerbalA_Prose"),
        "H2_HerbalB_vs_Balneo": analyze_same_base("H2: Herbal_B vs Balneo", "H2_HerbalB", "H2_Balneo_Prose"),
        "H3_HerbalB_vs_Q20Stars": analyze_same_base("H3: Herbal_B vs Q20 Stars", "H3_HerbalB", "H3_Q20_Stars"),
        "H3_f58rv_vs_Q20Stars": analyze_same_base("H3: f58r/v vs Q20 Stars", "H3_f58rv", "H3_Q20_Stars"),
        "H4_Zodiac_Summer_vs_Winter": analyze_same_base("H4: Zodiac Sum vs Win @Lz", "H4_Zodiac_Summer", "H4_Zodiac_Winter"),
    }

    n_pass = sum(1 for v in contrasts.values() if v["passes_same_base_cmh"])
    print(f"  Same-Base Within-Scribe Scorecard: {n_pass}/5 PASS CMH (p < 0.05)")

    res = {
        "experiment": "Exp807_Same_Stem_Within_Scribe_D1_Va_Ve_Flip_Audit_H1_to_H4",
        "contrasts": contrasts,
        "summary": {"n_pass_cmh_of_5": n_pass},
    }
    out_p = ROOT / "results/exp807_same_stem_within_scribe_d1_va_ve_flip_audit_h1_to_h4.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp807()
