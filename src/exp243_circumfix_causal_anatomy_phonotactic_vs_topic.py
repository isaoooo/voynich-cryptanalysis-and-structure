#!/usr/bin/env python3
"""
Exp243: Causal Anatomy of MS 408's Circumfix Coupling (`z = +63.5`) —
Is `I(Prefix; Suffix | Exact Core, Slot) = +0.1597b` Driven by Dialect, Scribe, Section/Topic,
or Is It an Intrinsic Word-Level Morpho-Cipher Frame Law Even Within a Single Folio?

Exp240 falsified a naive 1:1 Latin `Preposition x Case` mapping for MS 408's circumfixes (p=0.070).
Exp243 decomposes the exact source of `I(Prefix; Suffix)` across 6 progressively stricter
conditioning strata (each bias-corrected against 300x within-stratum permutations):
  1. Unconditional `I(P; S)`
  2. `I(P; S | Core_Len, Core_First, Core_Last)` (pure edge-character phonotactics)
  3. `I(P; S | Exact_Core, Slot)` (Exp226 baseline: +0.1597b)
  4. `I(P; S | Exact_Core, Slot, Currier_AB)` (removes Currier A/B dialect shift)
  5. `I(P; S | Exact_Core, Slot, Currier_AB, Scribe, Section)` (removes scribe + topic/section)
  6. `I(P; S | Exact_Core, Folio)` (strictly within the exact same physical page!)

This cleanly separates dialect/scribe/topic confounds from intrinsic word-internal grammar.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp224_prefix_preposition_alignment_attack import _extract_ms_prefix
from exp226_prepositional_government_prefix_suffix import _extract_ms_suffix, _cmi_given_stratum

OUT_JSON = ROOT / "results" / "exp243_circumfix_causal_anatomy_phonotactic_vs_topic.json"


def run_exp243() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    rec_uncond = []
    rec_phon = []
    rec_core_slot = []
    rec_core_slot_ab = []
    rec_core_slot_ab_sc_sec = []
    rec_core_folio = []

    for ln in lines_obj:
        if ln.locus_class != "P":
            continue
        toks = [t.word for t in ln.tokens if t.word.isalpha() and len(t.word) >= 3]
        L = len(toks)
        if L < 2:
            continue
        dial = ln.language or "U"
        scr = str(ln.hand or "U")
        sec = str(ln.section or "U")
        fol = ln.folio

        for j, w in enumerate(toks):
            p = _extract_ms_prefix(w)
            s = _extract_ms_suffix(w)
            core = _peel_voynich_core(w)
            if len(core) < 1:
                continue
            slot = min(4, int((j / max(L - 1, 1)) * 5))
            phon_key = f"{min(len(core), 6)}|{core[0]}|{core[-1]}"

            rec_uncond.append(("ALL", p, s))
            rec_phon.append((phon_key, p, s))
            rec_core_slot.append((f"{core}|{slot}", p, s))
            rec_core_slot_ab.append((f"{core}|{slot}|{dial}", p, s))
            rec_core_slot_ab_sc_sec.append((f"{core}|{slot}|{dial}|{scr}|{sec}", p, s))
            rec_core_folio.append((f"{core}|{fol}", p, s))

    strata = [
        ("S0_Unconditional", rec_uncond),
        ("S1_CoreEdge_Phonotactics", rec_phon),
        ("S2_ExactCore_Slot", rec_core_slot),
        ("S3_ExactCore_Slot_Dialect", rec_core_slot_ab),
        ("S4_ExactCore_Slot_Dialect_Scribe_Section", rec_core_slot_ab_sc_sec),
        ("S5_ExactCore_SameFolio", rec_core_folio),
    ]

    results = {}
    for name, recs in strata:
        st = _cmi_given_stratum(recs, n_perm=300, seed=42)
        results[name] = st

    base_cmi = results["S2_ExactCore_Slot"]["excess_cmi_bits"]
    s3_ret = 100.0 * results["S3_ExactCore_Slot_Dialect"]["excess_cmi_bits"] / max(base_cmi, 1e-9)
    s4_ret = 100.0 * results["S4_ExactCore_Slot_Dialect_Scribe_Section"]["excess_cmi_bits"] / max(base_cmi, 1e-9)
    s5_ret = 100.0 * results["S5_ExactCore_SameFolio"]["excess_cmi_bits"] / max(base_cmi, 1e-9)

    res = {
        "experiment": "Exp243_Circumfix_Causal_Anatomy_Phonotactic_vs_Topic",
        "strata_decomposition": results,
        "retention_vs_S2_CoreSlot_pct": {
            "S3_after_Dialect_pct": round(s3_ret, 1),
            "S4_after_Dialect_Scribe_Section_pct": round(s4_ret, 1),
            "S5_within_SameFolio_pct": round(s5_ret, 1),
        },
        "headline_metrics": {
            "s0_uncond_excess_cmi": results["S0_Unconditional"]["excess_cmi_bits"],
            "s1_phonotactic_excess_cmi": results["S1_CoreEdge_Phonotactics"]["excess_cmi_bits"],
            "s2_coreslot_excess_cmi": base_cmi,
            "s3_after_dialect_excess_cmi": results["S3_ExactCore_Slot_Dialect"]["excess_cmi_bits"],
            "s4_after_dialect_scribe_sec_excess_cmi": results["S4_ExactCore_Slot_Dialect_Scribe_Section"]["excess_cmi_bits"],
            "s4_z": results["S4_ExactCore_Slot_Dialect_Scribe_Section"]["z_score"],
            "s4_p": results["S4_ExactCore_Slot_Dialect_Scribe_Section"]["perm_p"],
            "s5_same_folio_excess_cmi": results["S5_ExactCore_SameFolio"]["excess_cmi_bits"],
            "s5_same_folio_z": results["S5_ExactCore_SameFolio"]["z_score"],
            "s5_same_folio_p": results["S5_ExactCore_SameFolio"]["perm_p"],
            "s4_retention_pct": round(s4_ret, 1),
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("Exp243 Circumfix Causal Decomposition:")
    for name, _ in strata:
        st = results[name]
        print(f"  {name:42s}: excess_CMI={st['excess_cmi_bits']:+.4f}b (z={st['z_score']:+6.1f}, p={st['perm_p']})")
    print(f"  Retention vs S2 (Core+Slot): Dialect={s3_ret:.1f}%, Dialect+Scribe+Section={s4_ret:.1f}%, Same-Folio={s5_ret:.1f}%")
    return res


if __name__ == "__main__":
    run_exp243()
