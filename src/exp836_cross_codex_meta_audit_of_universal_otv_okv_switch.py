#!/usr/bin/env python3
"""
Exp836 (Solid 1 — Track A): Cross-Codex Meta-Audit of the Universal otV / okV
V:a <-> V:e Switch Across All 5 Independent Within-Scribe & Diagram Contrasts
=============================================================================
Across Exp807, Exp810, Exp813, and Exp834, the exact same two vowel-neutral
bases — otV and okV — emerged as the #1 and #2 universal V:a <-> V:e flippers
across Hand 1, Hand 3, Hand 4 (Zodiac), and Astro f67-f70.

Here we run a single unified 5-stratum meta-analysis of otV and okV across:
  1. Hand 1: Pharma @Lf/@Lc vs Herbal_A
  2. Hand 3: f58r/f58v vs Q20 Stars
  3. Hand 3: Herbal_B vs Q20 Stars
  4. Hand 4: Zodiac Summer @Lz vs Winter @Lz
  5. Astro f67-f70: Astro Labels vs Astro Rings
Computing:
  - Exact 5-stratum CMH Meta-OR & p for otV alone, okV alone, and otV+okV combined
  - Parallel suffix-conversion profile (-ar, -al, -aiin, -ain vs -edy, -ey, -ee, -y)
    testing whether otV and okV shift suffixes in exact lockstep (Spearman r, p).
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from scipy.stats import fisher_exact, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section
from exp807_same_stem_within_scribe_d1_va_ve_flip_audit_h1_to_h4 import cmh_test
from exp822_2x2_orthogonal_d1_d2_plane_vs_medieval_knowledge_taxonomies import classify_d1


def run_exp836() -> dict:
    print("=== Exp836 (Solid 1 — Track A): Cross-Codex 5-Stratum Meta-Audit of Universal otV & okV ===")
    lines, _, meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    summer_zod = {"f70v1", "f71r", "f71v", "f72r1", "f72r2", "f72r3"}
    winter_zod = {"f72v3", "f72v2", "f72v1", "f73r", "f73v", "f70v2"}

    # stratum -> prefix ('ot'/'ok') -> side ('hi'/'lo') -> [va, ve]
    counts = defaultdict(lambda: {"ot": {"hi": [0, 0], "lo": [0, 0]}, "ok": {"hi": [0, 0], "lo": [0, 0]}})
    # Track exact suffix shifts (hi vs lo) across all 5 strata for ot- and ok-
    sufs = ("ar", "al", "aiin", "ain", "or", "ol", "edy", "ey", "ee", "y")
    suf_counts = {p: {"hi": Counter(), "lo": Counter()} for p in ("ot", "ok")}

    def get_suf(w: str) -> str:
        for s in ("aiin", "ain", "edy", "ar", "al", "or", "ol", "ey", "ee", "y"):
            if w.endswith(s):
                return s
        return "other"

    for r in lines:
        if not r.tokens:
            continue
        h = meta.get(r.folio, {}).get("H", "?")
        sec = map_section(r.section, r.language)
        strata_hits = []
        if h == "1":
            if r.locus_class == "L" and r.locus_type.endswith(("Lf", "Lc")):
                strata_hits.append(("1_H1_PhLbl_vs_HA", "hi"))
            elif r.locus_class == "P" and sec == "Herbal_A":
                strata_hits.append(("1_H1_PhLbl_vs_HA", "lo"))
        if h == "3" and r.locus_class == "P":
            if r.folio in ("f58r", "f58v"):
                strata_hits.append(("2_H3_f58rv_vs_Q20", "hi"))
            elif sec == "Herbal_B":
                strata_hits.append(("3_H3_HB_vs_Q20", "hi"))
            elif sec == "Stars" and r.folio not in ("f58r", "f58v"):
                strata_hits.append(("2_H3_f58rv_vs_Q20", "lo"))
                strata_hits.append(("3_H3_HB_vs_Q20", "lo"))
        if h == "4" and r.locus_type.endswith("Lz"):
            if r.folio in summer_zod:
                strata_hits.append(("4_H4_ZodSum_vs_Win", "hi"))
            elif r.folio in winter_zod:
                strata_hits.append(("4_H4_ZodSum_vs_Win", "lo"))
        if r.section == "A":
            if r.locus_class == "L":
                strata_hits.append(("5_Astro_Lbl_vs_Rng", "hi"))
            else:
                strata_hits.append(("5_Astro_Lbl_vs_Rng", "lo"))

        if not strata_hits:
            continue
        for t in r.tokens:
            w = t.word
            if w.startswith("ot") and len(w) >= 3:
                pre = "ot"
            elif w.startswith("ok") and len(w) >= 3:
                pre = "ok"
            else:
                continue
            cls = classify_d1(w)
            sf = get_suf(w)
            for st_name, side in strata_hits:
                if cls == "VA":
                    counts[st_name][pre][side][0] += 1
                elif cls == "VE":
                    counts[st_name][pre][side][1] += 1
                if st_name != "3_H3_HB_vs_Q20" or side == "hi":
                    # Avoid double-counting Q20 lo in suffix profile
                    suf_counts[pre][side][sf] += 1

    strata_order = [
        "1_H1_PhLbl_vs_HA", "2_H3_f58rv_vs_Q20", "3_H3_HB_vs_Q20",
        "4_H4_ZodSum_vs_Win", "5_Astro_Lbl_vs_Rng",
    ]
    strata_res = {}
    ot_tables, ok_tables, comb_tables = [], [], []
    for st in strata_order:
        a1, b1 = counts[st]["ot"]["hi"]
        c1, d1 = counts[st]["ot"]["lo"]
        a2, b2 = counts[st]["ok"]["hi"]
        c2, d2 = counts[st]["ok"]["lo"]
        ot_tables.append((a1, b1, c1, d1))
        ok_tables.append((a2, b2, c2, d2))
        comb_tables.append((a1 + a2, b1 + b2, c1 + c2, d1 + d2))
        or_ot, p_ot = fisher_exact([[a1, b1], [c1, d1]])
        or_ok, p_ok = fisher_exact([[a2, b2], [c2, d2]])
        strata_res[st] = {
            "ot_hi_pct": round(100.0 * a1 / max(a1 + b1, 1), 1),
            "ot_lo_pct": round(100.0 * c1 / max(c1 + d1, 1), 1),
            "ot_or": round(float(or_ot), 2) if or_ot < 999 else 999.0, "ot_p": float(p_ot),
            "ok_hi_pct": round(100.0 * a2 / max(a2 + b2, 1), 1),
            "ok_lo_pct": round(100.0 * c2 / max(c2 + d2, 1), 1),
            "ok_or": round(float(or_ok), 2) if or_ok < 999 else 999.0, "ok_p": float(p_ok),
        }
        print(
            f"  [{st:20s}] ot-: {strata_res[st]['ot_hi_pct']:5.1f}% vs {strata_res[st]['ot_lo_pct']:5.1f}% (OR={strata_res[st]['ot_or']:5.2f}, p={p_ot:.1e}) | "
            f"ok-: {strata_res[st]['ok_hi_pct']:5.1f}% vs {strata_res[st]['ok_lo_pct']:5.1f}% (OR={strata_res[st]['ok_or']:5.2f}, p={p_ok:.1e})"
        )

    cmh_ot_or, cmh_ot_p = cmh_test(ot_tables)
    cmh_ok_or, cmh_ok_p = cmh_test(ok_tables)
    cmh_cb_or, cmh_cb_p = cmh_test(comb_tables)
    print(f"  5-Stratum CMH Meta: ot- OR={cmh_ot_or:.2f} (p={cmh_ot_p:.2e}) | ok- OR={cmh_ok_or:.2f} (p={cmh_ok_p:.2e}) | Combined OR={cmh_cb_or:.2f} (p={cmh_cb_p:.2e})")

    # Suffix conversion lockstep between ot- and ok-
    ot_deltas, ok_deltas = [], []
    suf_table = {}
    ot_hi_tot = sum(suf_counts["ot"]["hi"].values())
    ot_lo_tot = sum(suf_counts["ot"]["lo"].values())
    ok_hi_tot = sum(suf_counts["ok"]["hi"].values())
    ok_lo_tot = sum(suf_counts["ok"]["lo"].values())
    for sf in sufs:
        d_ot = 100.0 * suf_counts["ot"]["hi"][sf] / max(ot_hi_tot, 1) - 100.0 * suf_counts["ot"]["lo"][sf] / max(ot_lo_tot, 1)
        d_ok = 100.0 * suf_counts["ok"]["hi"][sf] / max(ok_hi_tot, 1) - 100.0 * suf_counts["ok"]["lo"][sf] / max(ok_lo_tot, 1)
        ot_deltas.append(d_ot); ok_deltas.append(d_ok)
        suf_table[sf] = {"ot_delta_pp": round(d_ot, 2), "ok_delta_pp": round(d_ok, 2)}
    r_suf, p_suf = spearmanr(ot_deltas, ok_deltas)
    print(f"  10-Suffix Conversion Lockstep (ot- vs ok-): Spearman r={r_suf:+.4f} (p={p_suf:.4f})")

    res = {
        "experiment": "Exp836_Cross_Codex_Meta_Audit_of_Universal_otV_okV_Switch",
        "strata": strata_res,
        "meta_cmh": {
            "ot_cmh_or": round(float(cmh_ot_or), 3), "ot_cmh_p": float(cmh_ot_p),
            "ok_cmh_or": round(float(cmh_ok_or), 3), "ok_cmh_p": float(cmh_ok_p),
            "combined_cmh_or": round(float(cmh_cb_or), 3), "combined_cmh_p": float(cmh_cb_p),
            "n_strata_ot_pos": sum(1 for v in strata_res.values() if v["ot_or"] > 1.0),
            "n_strata_ok_pos": sum(1 for v in strata_res.values() if v["ok_or"] > 1.0),
        },
        "suffix_conversion_lockstep": {
            "spearman_r": round(float(r_suf), 4),
            "p": float(p_suf),
            "by_suffix": suf_table,
        },
    }
    out_p = ROOT / "results/exp836_cross_codex_meta_audit_of_universal_otv_okv_switch.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp836()
