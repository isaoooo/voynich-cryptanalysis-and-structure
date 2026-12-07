#!/usr/bin/env python3
"""
Exp929 ([Hole L4-1]): Complete Inventory & Cross-Section Anatomy of Stars'
3.933x Strictly Atomic Rare Core Stems vs Top-100 Compound Rare Stems
==========================================================================
Exp926 showed that 45.9% of MS 408's Rare Lev>=2 core types are Top-100
2-part compounds (35x Latin), yet the strictly indivisible ATOMIC half
surges to 3.933x cross-paragraph cohesion in Quire 20 Stars (beating
compounds at 2.425x).

This experiment extracts the complete inventory of Stars folio-shared
Rare Lev>=2 core stems (appearing in >=2 distinct paragraphs on the same
Stars folio) and compares Atomic vs Compound on:
  1. Cross-section attestation in other prose sections (Herbal-A, Herbal-B,
     Balneo, Pharma) and in physical diagram labels (@L).
  2. Morphological profile (length, gallows k/t/p/f share, cross-paragraph
     surface inflection rate).
  3. Exact item-by-item inventory of all Stars folio-shared atomic stems.

Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)
from exp924_bimodal_core_top50_carrier_vs_rare_tail_slot_and_morphology_anatomy import (
    min_lev_to_set,
)
from exp926_rare_lev2plus_compound_decomposition_and_stars_cohesion_survival import (
    is_2part_compound,
)


def run_exp929() -> dict:
    print("=== Exp929 ([Hole L4-1]): Inventory & Cross-Section Anatomy of Stars 3.93x Atomic Rare Stems ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    all_prose_ws = [
        t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)
    ]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_prose_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def strip_core(w: str) -> str:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        return rem if rem else w

    cnt = Counter(strip_core(w) for w in all_prose_ws)
    top50 = [s for s, _ in cnt.most_common(50)]
    top50_set = set(top50)
    top100_ge2 = {s for s, _ in cnt.most_common(100) if len(s) >= 2}

    rare_l2 = {s for s in cnt if s not in top50_set and min_lev_to_set(s, top50) >= 2}
    comp_set = {s for s in rare_l2 if is_2part_compound(s, top100_ge2, allow_bridge1=True)}
    atom_set = rare_l2 - comp_set

    # Map every core stem to all sections (prose) and label classes it appears in
    stem_other_prose = defaultdict(set)
    stem_labels = defaultdict(set)
    stars_fol_para_stems = defaultdict(lambda: defaultdict(set))  # fol -> para_idx -> set(stems)
    stars_stem_forms = defaultdict(lambda: defaultdict(set))  # fol -> stem -> set(surface words)

    cur_fol = None
    para_idx = -1
    for r in lines:
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.locus_class == "L":
            for w in ws:
                stem_labels[strip_core(w)].add(r.section)
            continue
        if r.locus_class != "P":
            continue
        sec_tag = f"{r.section}_{r.language}" if r.section == "H" else r.section
        for w in ws:
            st = strip_core(w)
            if r.section != "S":
                stem_other_prose[st].add(sec_tag)
        if r.section == "S":
            if r.folio != cur_fol or r.is_para_start_line:
                para_idx += 1
                cur_fol = r.folio
            for w in ws:
                st = strip_core(w)
                stars_fol_para_stems[r.folio][para_idx].add(st)
                stars_stem_forms[r.folio][st].add(w)

    # Find Rare Lev>=2 stems shared across >=2 paragraphs on the same Stars folio
    shared_fols = defaultdict(list)
    all_stars_rare_l2 = set()
    for fol, pmap in sorted(stars_fol_para_stems.items()):
        sc = Counter()
        for pid, sset in pmap.items():
            for st in sset:
                if st in rare_l2:
                    all_stars_rare_l2.add(st)
                    sc[st] += 1
        for st, n_p in sc.items():
            if n_p >= 2:
                shared_fols[st].append((fol, n_p))

    atom_shared = sorted(st for st in shared_fols if st in atom_set)
    comp_shared = sorted(st for st in shared_fols if st in comp_set)
    atom_unshared = sorted(st for st in all_stars_rare_l2 if st in atom_set and st not in shared_fols)

    def summarize(stems: list[str], is_shared: bool = True) -> dict:
        n = len(stems)
        if n == 0:
            return {"n": 0}
        other_p = sum(1 for s in stems if len(stem_other_prose[s]) > 0)
        in_ha = sum(1 for s in stems if "H_A" in stem_other_prose[s])
        in_hb = sum(1 for s in stems if "H_B" in stem_other_prose[s])
        in_b = sum(1 for s in stems if "B" in stem_other_prose[s])
        in_lbl = sum(1 for s in stems if len(stem_labels[s]) > 0)
        has_gal = sum(1 for s in stems if any(c in s for c in "ktpf"))
        mean_len = sum(len(s) for s in stems) / n
        inflected = 0
        if is_shared:
            for s in stems:
                # inflected on at least one shared folio
                if any(len(stars_stem_forms[fol][s]) >= 2 for fol, _ in shared_fols[s]):
                    inflected += 1
        return {
            "n_stems": n,
            "other_prose_n": other_p,
            "other_prose_pct": round(other_p / n * 100.0, 1),
            "herbal_A_pct": round(in_ha / n * 100.0, 1),
            "herbal_B_pct": round(in_hb / n * 100.0, 1),
            "balneo_pct": round(in_b / n * 100.0, 1),
            "any_label_pct": round(in_lbl / n * 100.0, 1),
            "has_gallows_pct": round(has_gal / n * 100.0, 1),
            "mean_core_len": round(mean_len, 2),
            "same_folio_inflected_pct": round(inflected / n * 100.0, 1) if is_shared else None,
        }

    sum_as = summarize(atom_shared, True)
    sum_cs = summarize(comp_shared, True)
    sum_au = summarize(atom_unshared, False)

    or_other, p_other = fisher_exact(
        [
            [sum_as["other_prose_n"], sum_as["n_stems"] - sum_as["other_prose_n"]],
            [sum_au["other_prose_n"], sum_au["n_stems"] - sum_au["other_prose_n"]],
        ]
    )

    print(
        f"  Atomic Shared   (n={sum_as['n_stems']:3d}): OtherProse={sum_as['other_prose_pct']:5.1f}% "
        f"(H_A={sum_as['herbal_A_pct']}%, H_B={sum_as['herbal_B_pct']}%, B={sum_as['balneo_pct']}%) | "
        f"Labels={sum_as['any_label_pct']}% | Gallows={sum_as['has_gallows_pct']}% | "
        f"Len={sum_as['mean_core_len']}c | Inflected={sum_as['same_folio_inflected_pct']}%"
    )
    print(
        f"  Compound Shared (n={sum_cs['n_stems']:3d}): OtherProse={sum_cs['other_prose_pct']:5.1f}% "
        f"(H_A={sum_cs['herbal_A_pct']}%, H_B={sum_cs['herbal_B_pct']}%, B={sum_cs['balneo_pct']}%) | "
        f"Labels={sum_cs['any_label_pct']}% | Gallows={sum_cs['has_gallows_pct']}% | "
        f"Len={sum_cs['mean_core_len']}c | Inflected={sum_cs['same_folio_inflected_pct']}%"
    )
    print(
        f"  Atomic Unshared (n={sum_au['n_stems']:3d}): OtherProse={sum_au['other_prose_pct']:5.1f}% "
        f"-> Shared vs Unshared OR={or_other:.2f} (Fisher p={p_other:.2e})"
    )

    inventory = []
    for s in sorted(atom_shared, key=lambda x: (-len(shared_fols[x]), -cnt[x], x)):
        fols_list = [f"{f}({np}p)" for f, np in shared_fols[s]]
        forms = sorted({w for f, _ in shared_fols[s] for w in stars_stem_forms[f][s]})
        inventory.append(
            {
                "core_stem": s,
                "global_freq": cnt[s],
                "stars_shared_folios": fols_list,
                "other_prose_sections": sorted(stem_other_prose[s]),
                "label_sections": sorted(stem_labels[s]),
                "stars_surface_forms": forms[:6],
            }
        )
    print("  Top-8 Stars Folio-Shared Atomic Rare Stems:")
    for item in inventory[:8]:
        print(
            f"    {item['core_stem']:12s} f={item['global_freq']:3d} | Stars={item['stars_shared_folios']} | "
            f"Other={item['other_prose_sections']} | Forms={item['stars_surface_forms'][:4]}"
        )

    out = {
        "experiment": "Exp929_Stars_393x_Atomic_Rare_Stems_Inventory_and_CrossSection",
        "atomic_shared_summary": sum_as,
        "compound_shared_summary": sum_cs,
        "atomic_unshared_summary": sum_au,
        "atomic_shared_vs_unshared_other_prose": {"or": round(float(or_other), 3), "p": float(p_other)},
        "atomic_shared_inventory": inventory,
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp929_stars_393x_atomic_rare_stems_inventory_and_cross_section_comparison.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp929()
