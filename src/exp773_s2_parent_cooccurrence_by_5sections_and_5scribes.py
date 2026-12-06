#!/usr/bin/env python3
"""
Exp773 (Solid 1): Stratifying Exp772's S2 (Lev==1) Top-100 Parent Co-Occurrence
Across All 5 Prose Sections & All 4 Major Scribes (H1, H2, H3, H5)
================================================================================
Exp772 proved that MS 408's S2 (Lev==1 from Ranks 31..100) stems co-occur with
their exact 1-edit parent on the SAME FOLIO at +7.20pp above within-section
shuffle (z=+7.19, p=0.0050 — 4.1x Abjad Latin).

Here we decompose this exact effect independently across:
  - 5 Prose Sections: Herbal_A, Herbal_B, Balneo, Pharma, Stars
  - 4 Major Scribes : Hand 1, Hand 2, Hand 3, Hand 5
to test whether local Top-100 parent mutation is codex-wide or scribe-specific!
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split
from exp772_ms408_s2_levle2_parent_cooccurrence_lexicon_vs_mutation import parent_coocc_test


def run_exp773() -> dict:
    print("=== Exp773 (Solid 1): S2 (Lev==1) Parent Co-Occurrence by 5 Sections & 4 Scribes ===")
    lines, _, meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    fol_lines = defaultdict(list)
    fol_sec = {}
    fol_hand = {}
    for r in lines:
        if r.locus_class == "P" and r.tokens:
            sec = map_section(r.section, r.language)
            if sec in ("Herbal_A", "Herbal_B", "Balneo", "Pharma", "Stars"):
                fol_sec[r.folio] = sec
                fol_hand[r.folio] = meta.get(r.folio, {}).get("H", "?")
                fol_lines[r.folio].append([ms_split(t.word)[0] for t in r.tokens])

    valid_fols = [f for f in sorted(fol_lines.keys()) if sum(len(l) for l in fol_lines[f]) >= 40]

    by_section = {}
    print("  --- By 5 Prose Sections ---")
    for sec in ("Herbal_A", "Herbal_B", "Balneo", "Pharma", "Stars"):
        docs = [(sec, fol_lines[f]) for f in valid_fols if fol_sec[f] == sec]
        r = parent_coocc_test(docs, seed=42)
        by_section[sec] = {"n_folios": len(docs), **r}
        print(f"    {sec:10s} (n={len(docs):2d} fols, {r['n_s2_lev1_tokens']:4d} S2): Fol exc={r['same_folio_excess_pp']:+6.2f}pp (z={r['same_folio_z']:+5.2f}, p={r['same_folio_p']:.4f}) | Line z={r['same_line_z']:+5.2f}")

    by_scribe = {}
    print("  --- By 4 Major Prose Scribes ---")
    for h in ("1", "2", "3", "5"):
        docs = [(fol_sec[f], fol_lines[f]) for f in valid_fols if fol_hand[f] == h]
        if len(docs) < 5:
            continue
        r = parent_coocc_test(docs, seed=42)
        by_scribe[f"Hand_{h}"] = {"n_folios": len(docs), **r}
        print(f"    Hand_{h:4s} (n={len(docs):2d} fols, {r['n_s2_lev1_tokens']:4d} S2): Fol exc={r['same_folio_excess_pp']:+6.2f}pp (z={r['same_folio_z']:+5.2f}, p={r['same_folio_p']:.4f}) | Line z={r['same_line_z']:+5.2f}")

    n_sec_sig = sum(1 for v in by_section.values() if v["same_folio_p"] < 0.05)
    n_scr_sig = sum(1 for v in by_scribe.values() if v["same_folio_p"] < 0.05)

    res = {
        "experiment": "Exp773_S2_Parent_Cooccurrence_by_5Sections_and_5Scribes",
        "by_section": by_section,
        "by_scribe": by_scribe,
        "summary": {
            "n_sections_sig_of_5": n_sec_sig,
            "n_scribes_sig_of_4": n_scr_sig,
            "herbalA_z": by_section["Herbal_A"]["same_folio_z"],
            "stars_z": by_section["Stars"]["same_folio_z"],
            "balneo_z": by_section["Balneo"]["same_folio_z"],
            "hand1_z": by_scribe["Hand_1"]["same_folio_z"],
            "hand2_z": by_scribe["Hand_2"]["same_folio_z"],
            "hand3_z": by_scribe["Hand_3"]["same_folio_z"],
        },
    }
    out = ROOT / "results/exp773_s2_parent_cooccurrence_by_5sections_and_5scribes.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved -> {out.relative_to(ROOT)}")
    return res


if __name__ == "__main__":
    run_exp773()
