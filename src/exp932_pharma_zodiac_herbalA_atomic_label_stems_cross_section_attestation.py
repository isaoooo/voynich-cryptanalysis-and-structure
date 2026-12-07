#!/usr/bin/env python3
"""
Exp932 ([Hole L4-1 / L2-1 / L2-2]): Cross-Section Attestation Audit of
Pharma @Lf/@Lc, Zodiac @Lz & Herbal-A P0_w0 Rare_Atomic Stems
======================================================================
Exp930 showed that all 4 physical diagram label domains surge 2.5-5.8x in
Rare_Atomic stems (Pharma 27.4%, Zodiac 16.0%, Herbal-A P0_w0 40.2% vs
Prose 4.7%), yet Pharma's Rare_Atomic labels had 0.0% exact hits in the
Pharma prose immediately below.

Crucial follow-up:
  Where DO Pharma's, Zodiac's, and Herbal-A P0_w0's Rare_Atomic stems appear?
  Are they attested in OTHER prose sections (e.g. Herbal-A, Herbal-B, Stars),
  in OTHER diagram labels, or are they overwhelmingly pocket-exclusive /
  single-occurrence coinages?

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
    lev,
    min_lev_to_set,
)
from exp926_rare_lev2plus_compound_decomposition_and_stars_cohesion_survival import (
    is_2part_compound,
)


def run_exp932() -> dict:
    print("=== Exp932 ([Hole L4-1/L2-1]): Cross-Section Attestation of Pharma, Zodiac & Herbal-A P0_w0 Atomic Stems ===")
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

    cnt_p = Counter(strip_core(w) for w in all_prose_ws)
    top50 = [s for s, _ in cnt_p.most_common(50)]
    top50_set = set(top50)
    top100_ge2 = {s for s, _ in cnt_p.most_common(100) if len(s) >= 2}

    cls_cache = {}

    def is_atomic(st: str) -> bool:
        if st in cls_cache:
            return cls_cache[st]
        if st in top50_set or min_lev_to_set(st, top50) == 1:
            res = False
        else:
            res = not is_2part_compound(st, top100_ge2, allow_bridge1=True)
        cls_cache[st] = res
        return res

    # Collect occurrences of every stem across pockets
    pocket_stems = defaultdict(set)
    prose_by_sec = defaultdict(set)  # sec_tag -> set of stems
    label_by_sec = defaultdict(set)  # sec_tag -> set of stems
    all_prose_stems = set()
    body_atomic_stems = set()

    for r in lines:
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.locus_class == "P":
            sec_tag = f"{r.section}_{r.language}" if r.section == "H" else r.section
            for idx, w in enumerate(ws):
                st = strip_core(w)
                all_prose_stems.add(st)
                prose_by_sec[sec_tag].add(st)
                if is_atomic(st):
                    if r.section == "H" and r.language == "A" and r.is_para_start_line and idx == 0:
                        pocket_stems["HerbalA_P0w0"].add(st)
                    elif not (r.is_para_start_line and idx == 0):
                        body_atomic_stems.add(st)
        elif r.locus_class == "L":
            lc = re.sub(r"^[@+*=~&]+", "", r.locus_type)
            for w in ws:
                st = strip_core(w)
                label_by_sec[r.section].add(st)
                if is_atomic(st):
                    if r.section == "P" and lc in ("Lf", "Lc"):
                        pocket_stems["Pharma_LfLc"].add(st)
                    elif r.section == "Z":
                        pocket_stems["Zodiac_Lz"].add(st)
                    elif r.section == "B":
                        pocket_stems["Balneo_LnLt"].add(st)

    # Also build Herbal-A body stems & Stars body stems for Lev<=1 neighbor check
    ha_prose_list = sorted(prose_by_sec["H_A"])
    stars_prose_list = sorted(prose_by_sec["S"])

    def audit_pocket(name: str, stems: set[str], excl_prose_sec: str | None, excl_lbl_sec: str | None) -> dict:
        n = len(stems)
        other_prose_pool = set()
        for sec, sset in prose_by_sec.items():
            if sec != excl_prose_sec:
                other_prose_pool |= sset
        other_lbl_pool = set()
        for sec, sset in label_by_sec.items():
            if sec != excl_lbl_sec:
                other_lbl_pool |= sset

        in_any_prose = sum(1 for s in stems if s in all_prose_stems)
        in_other_prose = sum(1 for s in stems if s in other_prose_pool)
        in_ha = sum(1 for s in stems if s in prose_by_sec["H_A"])
        in_hb = sum(1 for s in stems if s in prose_by_sec["H_B"])
        in_stars = sum(1 for s in stems if s in prose_by_sec["S"])
        in_other_lbl = sum(1 for s in stems if s in other_lbl_pool)
        pocket_only = sum(1 for s in stems if (s not in other_prose_pool) and (s not in other_lbl_pool))
        # Lev==1 neighbor in Herbal-A prose (excluding exact match)
        lev1_ha = sum(
            1
            for s in stems
            if s not in prose_by_sec["H_A"] and any(abs(len(s) - len(t)) <= 1 and lev(s, t) == 1 for t in ha_prose_list)
        )
        res = {
            "n_unique_atomic": n,
            "in_any_prose_pct": round(in_any_prose / max(n, 1) * 100.0, 1),
            "in_other_prose_pct": round(in_other_prose / max(n, 1) * 100.0, 1),
            "in_herbal_A_pct": round(in_ha / max(n, 1) * 100.0, 1),
            "in_herbal_B_pct": round(in_hb / max(n, 1) * 100.0, 1),
            "in_stars_pct": round(in_stars / max(n, 1) * 100.0, 1),
            "in_other_label_pct": round(in_other_lbl / max(n, 1) * 100.0, 1),
            "pocket_exclusive_pct": round(pocket_only / max(n, 1) * 100.0, 1),
            "lev1_neighbor_in_HA_pct": round(lev1_ha / max(n, 1) * 100.0, 1),
            "examples_in_other_prose": sorted(s for s in stems if s in other_prose_pool)[:8],
        }
        print(
            f"  [{name:15s} n={n:3d}] OtherProse={res['in_other_prose_pct']:5.1f}% "
            f"(H_A={res['in_herbal_A_pct']:4.1f}%, H_B={res['in_herbal_B_pct']:4.1f}%, S={res['in_stars_pct']:4.1f}%) | "
            f"OtherLbl={res['in_other_label_pct']:4.1f}% | Exclusive={res['pocket_exclusive_pct']:5.1f}% | "
            f"Lev1_HA={res['lev1_neighbor_in_HA_pct']:4.1f}%"
        )
        return res

    audits = {
        "Pharma_LfLc": audit_pocket("Pharma_LfLc", pocket_stems["Pharma_LfLc"], None, "P"),
        "Zodiac_Lz": audit_pocket("Zodiac_Lz", pocket_stems["Zodiac_Lz"], None, "Z"),
        "Balneo_LnLt": audit_pocket("Balneo_LnLt", pocket_stems["Balneo_LnLt"], None, "B"),
        "HerbalA_P0w0": audit_pocket("HerbalA_P0w0", pocket_stems["HerbalA_P0w0"], "H_A", None),
    }

    # Compare Pharma_LfLc vs Stars Shared Atomic (7/9 = 77.8% from Exp929)
    n_ph = audits["Pharma_LfLc"]["n_unique_atomic"]
    k_ph = round(audits["Pharma_LfLc"]["in_other_prose_pct"] / 100.0 * n_ph)
    or_vs_stars, p_vs_stars = fisher_exact([[7, 2], [k_ph, n_ph - k_ph]])
    print(f"  Stars Shared Atomic (7/9=77.8%) vs Pharma Atomic ({k_ph}/{n_ph}={audits['Pharma_LfLc']['in_other_prose_pct']}%): OR={or_vs_stars:.2f} (p={p_vs_stars:.2e})")

    out = {
        "experiment": "Exp932_Pharma_Zodiac_HerbalA_Atomic_Label_CrossSection_Attestation",
        "pocket_audits": audits,
        "stars_shared_vs_pharma_atomic_other_prose": {"or": round(float(or_vs_stars), 2), "p": float(p_vs_stars)},
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp932_pharma_zodiac_herbalA_atomic_label_stems_cross_section_attestation.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp932()
