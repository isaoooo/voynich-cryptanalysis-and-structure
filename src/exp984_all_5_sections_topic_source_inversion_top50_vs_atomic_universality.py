#!/usr/bin/env python3
"""
Exp984 ([Hole L4-1]): Codex-Wide Universality of the Topic-Source Inversion
(All 5 MS 408 Prose Sections vs Celsus, Macer & Old Italian)
===========================================================================
Exp982 discovered a total structural inversion in MS 408 Stars:
  - Authentic Latin stores 58-70% of leaf topic MI in Pure Atomic Rare stems
  - MS 408 Stars stores 73.5% in closed Top-50 carriers & only 0.5% in Atomic Rare!

Here we test ALL 5 MS 408 prose sections (Herbal-A, Herbal-B, Pharma, Balneo,
Stars) + Old Italian on the EXACT same 3-stratum decomposition to determine
whether "Top-50 Dominant / Atomic Rare < 5%" is a 5/5 codex-wide universal law
spanning both Currier A and Currier B! Zero historical plaintext words claimed.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)
from exp977_information_capacity_and_invertibility_bound_ms408_vs_latin_recipes import (
    strip_latin_light,
)
from exp982_stars_0148bit_leaf_topic_mi_source_decomposition_top50_vs_compound_vs_atomic import (
    decompose_docs,
)


def run_exp984() -> dict:
    print("=== Exp984 ([Hole L4-1]): All 5 MS 408 Sections Topic-Source Inversion Check ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def strip_core(w: str) -> str:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        return rem if rem else w

    by_sec_fol = defaultdict(lambda: defaultdict(list))
    for r in lines:
        if r.locus_class != "P":
            continue
        sec = "Herbal_A" if (r.section == "H" and r.language == "A") else (
            "Herbal_B" if r.section == "H" else (
                "Pharma" if r.section == "P" else (
                    "Balneo" if r.section == "B" else ("Stars" if r.section == "S" else "Other")
                )
            )
        )
        if sec == "Other":
            continue
        for t in r.tokens:
            if re.match(r"^[a-z]+$", t.word):
                by_sec_fol[sec][r.folio].append(strip_core(t.word))

    results = []
    for idx, sec in enumerate(("Herbal_A", "Herbal_B", "Pharma", "Balneo", "Stars")):
        docs = [ws for f, ws in sorted(by_sec_fol[sec].items()) if len(ws) >= 40]
        res = decompose_docs(f"MS408_{sec}({len(docs)}f)", docs, 9840 + idx)
        results.append(res)

    # Add Old Italian 25 chunks as 3rd external European control
    italian = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8").lower())
    it_st = [strip_latin_light(w) for w in italian]
    step = max(400, (len(it_st) - 400) // 24)
    it_docs = [it_st[i * step : i * step + 400] for i in range(25) if i * step + 400 <= len(it_st)][:25]
    res_it = decompose_docs("Old_Italian_25ch", it_docs, 9849)
    results.append(res_it)

    ms5 = results[:5]
    n_top50_dom = sum(1 for r in ms5 if r["strata"]["1_Top50_Carrier"]["share_of_total_topic_mi_pct"] > 50.0)
    n_atomic_lt5 = sum(1 for r in ms5 if r["strata"]["3_Pure_Atomic_Rare"]["share_of_total_topic_mi_pct"] < 5.0)
    print(f"  Codex Universality: {n_top50_dom}/5 MS 408 sections have Top-50 > 50% | {n_atomic_lt5}/5 have Atomic Rare < 5% (vs Euro 58-70%!)")

    out = {
        "experiment": "Exp984_All_5_Sections_Topic_Source_Inversion_Top50_vs_Atomic_Universality",
        "ms408_5sections_top50_gt50_count": n_top50_dom,
        "ms408_5sections_atomic_lt5_count": n_atomic_lt5,
        "sections_and_controls": results,
        "plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp984_all_5_sections_topic_source_inversion_top50_vs_atomic_universality.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_path}")
    return out


if __name__ == "__main__":
    run_exp984()
