#!/usr/bin/env python3
"""
Exp818 (Solid 1 — Track A): Cross-Scribe Audit of the 2nd Productive Same-Stem
Prefix Dial (ok-X <-> ot-X) Inside Hand 2, Hand 3 & Hand 4
==============================================================================
Exp815 discovered that strictly inside Hand 1, 27/31 (87.1%) of shared X stems
flip from ot-X (Herbal_A) to ok-X (Pharma) (CMH OR=4.09, p=5.31e-10).
Exp816 also showed that Herbal_B (written by Hand 2 & Hand 3) surges ok- (17.5%,
62.5% of ok+ot) just like Pharma (78.6% ok-).

Here we test strictly WITHIN every major scribe (holding BOTH scribe AND exact
remaining stem X 100% constant):
  1. Hand 1: Pharma Prose vs Herbal_A (reference from Exp815)
  2. Hand 2: Herbal_B vs Balneo Prose
  3. Hand 3: Herbal_B vs Quire-20 Stars
  4. Hand 3: f58r/f58v vs Quire-20 Stars
  5. Hand 4: Zodiac Summer @Lz vs Winter @Lz
Does ok-X <-> ot-X operate as a CROSS-SCRIBE 2nd productive thematic dial
(parallel to D1 V:a <-> V:e), or is it specific to Hand 1 / Herbal_B?
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section
from exp807_same_stem_within_scribe_d1_va_ve_flip_audit_h1_to_h4 import cmh_test


def run_exp818() -> dict:
    print("=== Exp818 (Solid 1 — Track A): Cross-Scribe Same-Stem ok-X <-> ot-X Audit (H1..H4) ===")
    lines, _, meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    buckets = defaultdict(lambda: defaultdict(lambda: [0, 0]))  # bucket -> X -> [n_ok, n_ot]
    summer_zod = {"f70v1", "f71r", "f71v", "f72r1", "f72r2", "f72r3"}
    winter_zod = {"f72v3", "f72v2", "f72v1", "f73r", "f73v", "f70v2"}

    for r in lines:
        if not r.tokens:
            continue
        h = meta.get(r.folio, {}).get("H", "?")
        sec = map_section(r.section, r.language)
        for t in r.tokens:
            w = t.word
            if w.startswith("ok") and len(w) >= 3:
                idx, x = 0, w[2:]
            elif w.startswith("ot") and len(w) >= 3:
                idx, x = 1, w[2:]
            else:
                continue

            if h == "1" and r.locus_class == "P":
                if sec == "Pharma":
                    buckets["H1_Pharma"][x][idx] += 1
                elif sec == "Herbal_A":
                    buckets["H1_HerbalA"][x][idx] += 1
            elif h == "2" and r.locus_class == "P":
                if sec == "Herbal_B":
                    buckets["H2_HerbalB"][x][idx] += 1
                elif sec == "Balneo":
                    buckets["H2_Balneo"][x][idx] += 1
            elif h == "3" and r.locus_class == "P":
                if sec == "Herbal_B":
                    buckets["H3_HerbalB"][x][idx] += 1
                elif r.folio in ("f58r", "f58v"):
                    buckets["H3_f58rv"][x][idx] += 1
                elif sec == "Stars" and r.folio not in ("f58r", "f58v"):
                    buckets["H3_Q20Stars"][x][idx] += 1
            elif h == "4" and r.locus_type.endswith("Lz"):
                if r.folio in summer_zod:
                    buckets["H4_ZodSum"][x][idx] += 1
                elif r.folio in winter_zod:
                    buckets["H4_ZodWin"][x][idx] += 1

    def test_contrast(name: str, k1: str, k2: str) -> dict:
        b1, b2 = buckets[k1], buckets[k2]
        p1_ok = sum(v[0] for v in b1.values())
        p1_ot = sum(v[1] for v in b1.values())
        p2_ok = sum(v[0] for v in b2.values())
        p2_ot = sum(v[1] for v in b2.values())
        or_pool, p_pool = fisher_exact([[p1_ok, p1_ot], [p2_ok, p2_ot]])

        sh = sorted(set(b1.keys()) & set(b2.keys()))
        tables, diffs = [], []
        n_pos = n_nz = 0
        for x in sh:
            a, b = b1[x]
            c, d = b2[x]
            tables.append((a, b, c, d))
            df = 100.0 * a / (a + b) - 100.0 * c / (c + d)
            diffs.append(df)
            if abs(df) > 1e-9:
                n_nz += 1
                if df > 0:
                    n_pos += 1
        cmh_or, cmh_p = cmh_test(tables)
        nz = [d for d in diffs if abs(d) > 1e-9]
        _, wilc_p = wilcoxon(nz, alternative="greater") if len(nz) >= 5 else (0.0, 1.0)
        passed = bool(cmh_or > 1.0 and cmh_p < 0.05)
        print(
            f"  [{name:28s}] Pool ok-: {100*p1_ok/max(p1_ok+p1_ot,1):4.1f}% vs {100*p2_ok/max(p2_ok+p2_ot,1):4.1f}% (OR={or_pool:4.2f}, p={p_pool:.1e}) | "
            f"SameX(n={len(sh):2d}): {n_pos}/{n_nz} ({100*n_pos/max(n_nz,1):4.1f}%) CMH OR={cmh_or:4.2f} (p={cmh_p:.1e})"
        )
        return {
            "pool_k1_ok_pct": round(100.0 * p1_ok / max(p1_ok + p1_ot, 1), 1),
            "pool_k2_ok_pct": round(100.0 * p2_ok / max(p2_ok + p2_ot, 1), 1),
            "pool_or": round(float(or_pool), 3),
            "pool_p": float(p_pool),
            "n_shared_x": len(sh),
            "n_pos": n_pos,
            "n_nz": n_nz,
            "pos_pct": round(100.0 * n_pos / max(n_nz, 1), 1),
            "mean_delta_ok_pp": round(float(np.mean(diffs)) if diffs else 0.0, 2),
            "cmh_or": round(float(cmh_or), 3),
            "cmh_p": float(cmh_p),
            "wilcoxon_p": float(wilc_p),
            "passes_cmh": passed,
        }

    contrasts = {
        "H1_Pharma_vs_HerbalA": test_contrast("H1: Pharma vs Herbal_A", "H1_Pharma", "H1_HerbalA"),
        "H2_HerbalB_vs_Balneo": test_contrast("H2: Herbal_B vs Balneo", "H2_HerbalB", "H2_Balneo"),
        "H3_HerbalB_vs_Q20Stars": test_contrast("H3: Herbal_B vs Q20 Stars", "H3_HerbalB", "H3_Q20Stars"),
        "H3_f58rv_vs_Q20Stars": test_contrast("H3: f58r/v vs Q20 Stars", "H3_f58rv", "H3_Q20Stars"),
        "H4_Zodiac_Sum_vs_Win": test_contrast("H4: Zodiac Sum vs Win", "H4_ZodSum", "H4_ZodWin"),
    }

    n_pass = sum(1 for v in contrasts.values() if v["passes_cmh"])
    print(f"  Cross-Scribe Same-Stem ok-X <-> ot-X Scorecard: {n_pass}/5 PASS CMH (p < 0.05)")

    res = {
        "experiment": "Exp818_Cross_Scribe_ok_vs_ot_Same_Stem_Dial_Hand2_and_Hand3",
        "contrasts": contrasts,
        "summary": {"n_pass_cmh_of_5": n_pass},
    }
    out_p = ROOT / "results/exp818_cross_scribe_ok_vs_ot_same_stem_dial_hand2_and_hand3.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp818()
