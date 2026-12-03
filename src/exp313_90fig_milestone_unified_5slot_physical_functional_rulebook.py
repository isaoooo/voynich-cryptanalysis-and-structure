#!/usr/bin/env python3
"""
Exp313: 90-Figure Milestone — Unified 22-Rule 5-Slot Physical & Functional Decoding Rulebook
+ 17th SHA-256 CSV Ledger (data/ms408_90fig_5slot_physical_functional_rulebook.csv) +
Blind Unseen Even-Quire & 100% OOV Coverage Audit.

Consolidates all empirically replicated compositional 5-slot rules from Exp281-Exp312 into a
compact, human-readable 22-rule decoding table (0 unproven historical plaintext words claimed!)
and evaluates its exact coverage & zero-shot accuracy strictly on Unseen Even Quires and
100% OOV tokens (count_odd == 0).
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _auroc, _extract_5slots, _fit_nb_logodds

OUT_JSON = ROOT / "results" / "exp313_90fig_milestone_unified_5slot_physical_functional_rulebook.json"
OUT_CSV = ROOT / "data" / "ms408_90fig_5slot_physical_functional_rulebook.csv"

# 22 empirically replicated compositional rules (Exp281-Exp312; 0 historical plaintext words claimed)
RULEBOOK_22 = [
    # Slot 1: Prefix (Block / Zone / Labelization)
    ("Prefix", "P:o", "LABEL_NOMINAL_OPERATOR", "Exp310,Exp311", "Ls=57.1%, Lz=66.9% vs Rings 30-39%; o-peel OR=2.78 in Lf", "p=9.8e-4", "REPLICATED"),
    ("Prefix", "P:qo", "PROSE_PROCESS_BLOCK0_OPENER", "Exp286,Exp287", "94.7% Block-0 coupling with -edy/-ey; depleted in Labels", "p<1e-30", "REPLICATED"),
    ("Prefix", "P:ch", "BOTANICAL_HERBAL_PREFIX", "Exp282,Exp305", "Enriched in Pharma Plant Parts Lf (11.2% vs 5.0%, log2OR=+1.28)", "q<0.05", "REPLICATED"),
    ("Prefix", "P:sh", "PROSE_MEDIAL_OPERATIONAL", "Exp282,Exp286", "Block-0 operational prefix paired with -edy/-ey", "p<1e-20", "REPLICATED"),
    ("Prefix", "P:d", "BLOCK1_PRE_OPERATOR_AND_BALNEO_LN", "Exp286,Exp305", "Block-1 coupling with -aiin/-ar; enriched in Balneo Ln (21.9%)", "q<0.05", "REPLICATED"),
    ("Prefix", "P:NONE", "LINE_MEDIAL_OR_BARE_OPERATOR", "Exp286,Exp287", "Pairs strongly with Block-1 -aiin/-ar/-al", "p<1e-20", "REPLICATED"),
    # Slot 2: Gallows (Macro-Domain / Vessel / Opener)
    ("Gallows", "G:k", "APOTHECARY_JAR_AND_BALNEO_CORE", "Exp294,Exp303", "Surges on Pharma Jars Lc (47.2% vs Plants 26.3%); k vs t chi2=288.5", "p=0.002", "REPLICATED"),
    ("Gallows", "G:t", "HERBAL_BOTANICAL_CONTRAST_GALLOWS", "Exp294", "Domain-complementary to G:k (Odd->Even 28-cell r=+0.8845)", "p<1e-20", "REPLICATED"),
    ("Gallows", "G:p", "PARAGRAPH_INITIAL_OPENER", "Exp22,Exp294", "Strong paragraph-line-1 opener marker", "p<1e-30", "REPLICATED"),
    ("Gallows", "G:f", "PARAGRAPH_INITIAL_OPENER_ALT", "Exp22,Exp294", "Strong paragraph-line-1 opener marker", "p<1e-20", "REPLICATED"),
    # Slot 3: Core Vowel (Domain & Celestial Subclass)
    ("Vowel", "V:e", "PROCESS_ZODIAC_AND_NON_HERBAL", "Exp296,Exp305,Exp310", "Identical-skeleton e vs o Herbal -23.8pp (p=1.35e-8); Lz Zodiac 32.6%", "p=1.4e-8", "REPLICATED"),
    ("Vowel", "V:o", "BOTANICAL_HERBAL_AND_BALNEO_TUBES", "Exp296,Exp305", "Herbal +23.8pp over e; Balneo Tubes Lt 66.1% (log2OR=+1.24)", "q<0.05", "REPLICATED"),
    ("Vowel", "V:a", "ZODIAC_NYMPH_VS_ASTRO_STAR", "Exp305,Exp310", "Zodiac Lz 23.5% vs Astro Stars Ls 5.9% (Hand-4 controlled)", "p=0.008", "REPLICATED"),
    ("Vowel", "V:NONE", "ASTRO_STAR_SPECIFIC_MARKER", "Exp305,Exp310", "Double dissociation in Hand 4: Ls Stars 25.0% vs A_Ring 13.8% & Lz 9.0%", "p=0.014", "REPLICATED"),
    # Slot 4: Root-Final Classifier (Taxonomic Sub-Domain)
    ("RootFinal", "RF:h", "ASTRO_STAR_AND_BOTANICAL_FINAL", "Exp297,Exp305,Exp310", "Hand-4 double dissociation: Ls Stars 19.1% vs A_Ring 10.0% & Lz 6.7%", "p=0.024", "REPLICATED"),
    ("RootFinal", "RF:k", "BALNEO_PROCESS_ROOT_FINAL", "Exp293,Exp297", "70-cell Odd->Even r=+0.9358; Currier B root-final z=+7.71", "p<1e-20", "REPLICATED"),
    ("RootFinal", "RF:t", "HERBAL_PHARMA_ROOT_FINAL", "Exp293,Exp297", "Currier A root-final topic coherence z=+10.22 (vs Latin +1.72 NS)", "p<1e-10", "REPLICATED"),
    # Slot 5: Suffix (Object/Label vs Process/Prose & Operator)
    ("Suffix", "S:edy", "PROCESS_PROSE_CHAIN_VERB", "Exp283,Exp284,Exp312", "Currier B suffix z=+14.65; chains with -edy (21.8%), repels Lf_top (p=4.2e-20)", "p=4.2e-20", "REPLICATED"),
    ("Suffix", "S:aiin", "BLOCK1_PRE_PROCESS_OPERATOR", "Exp285,Exp287", "7.3x right-attaching pre-process operator; precedes Balneo Ln (17.2%)", "p<1e-20", "REPLICATED"),
    ("Suffix", "S:ol", "BOTANICAL_PLANT_NON_JAR_OBJECT", "Exp284,Exp303", "Object/Label classifier; 10.2% on Plant Parts Lf vs 0/36 on Jars Lc", "p=0.002", "REPLICATED"),
    ("Suffix", "S:or", "BOTANICAL_PLANT_NON_JAR_OBJECT", "Exp284,Exp303,Exp305", "Enriched on Plant Parts Lf (8.8%, log2OR=+1.86) vs 0/36 on Jars Lc", "q<0.05", "REPLICATED"),
    ("Suffix", "S:m", "LINE_FINAL_RECORD_CLOSER", "Exp30,Exp284", "Sharp L-1 line-final closer step across all scribes", "p<1e-30", "REPLICATED"),
]


def _is_even_quire(q: str) -> bool:
    """Deterministic Even-Quire split matching the suite's Odd/Even holdout convention."""
    # Map quire letter A..T (or numeric) to index
    s = str(q or "").strip()
    if s.isdigit():
        return (int(s) % 2) == 0
    if len(s) == 1 and s.isalpha():
        return ((ord(s.upper()) - ord("A") + 1) % 2) == 0
    return False


def run_exp313() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Write 17th SHA-256 CSV ledger
    with OUT_CSV.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["rule_id", "slot", "feature", "physical_or_functional_tag", "source_experiments", "replicated_evidence", "replicated_p", "epistemic_status"])
        for idx, row in enumerate(RULEBOOK_22, 1):
            w.writerow([f"R{idx:02d}", *row])

    rule_feats = {r[1] for r in RULEBOOK_22}

    # Build Odd-Quire vocabulary + Odd-Quire training sets restricted STRICTLY to RULEBOOK_22 features
    odd_vocab = set()
    odd_a1, odd_a2, odd_a3 = [], [], []
    even_records = []  # (word, feats, is_oov, is_label, is_line_start, is_line_end, section)

    for ln in lines_obj:
        ev = _is_even_quire(ln.quire)
        lt = str(ln.locus_type or "")
        is_lbl = ("L" in lt)
        ws = [t.word for t in ln.tokens]
        L = len(ws)
        if not ev:
            for i, w in enumerate(ws):
                odd_vocab.add(w)
                ft22 = [f for f in _extract_5slots(w, sub_map) if f in rule_feats]
                is_li, is_le = (i == 0), (i == L - 1)
                if (is_li ^ is_le) and not is_lbl:
                    odd_a1.append((ft22, 1 if is_li else 0))
                odd_a2.append((ft22, 1 if is_lbl else 0))
                if ln.section in ("S", "B", "H") and not is_lbl:
                    odd_a3.append((ft22, 1 if ln.section in ("S", "B") else 0))

    for ln in lines_obj:
        if not _is_even_quire(ln.quire):
            continue
        lt = str(ln.locus_type or "")
        is_lbl = ("L" in lt)
        ws = [t.word for t in ln.tokens]
        L = len(ws)
        for i, w in enumerate(ws):
            feats = set(_extract_5slots(w, sub_map))
            even_records.append((w, feats, w not in odd_vocab, is_lbl, i == 0, i == L - 1, ln.section))

    # 1. Coverage of the 22-Rule Table on Blind Even Quires (All & 100% OOV)
    def _cov_stats(recs):
        n = max(1, len(recs))
        c1 = sum(1 for r in recs if len(r[1] & rule_feats) >= 1)
        c2 = sum(1 for r in recs if len(r[1] & rule_feats) >= 2)
        c3 = sum(1 for r in recs if len(r[1] & rule_feats) >= 3)
        mean_tags = sum(len(r[1] & rule_feats) for r in recs) / n
        return {
            "n_tokens": len(recs),
            "pct_ge1_tag": round(100.0 * c1 / n, 2),
            "pct_ge2_tags": round(100.0 * c2 / n, 2),
            "pct_ge3_tags": round(100.0 * c3 / n, 2),
            "mean_tags_per_token": round(mean_tags, 3),
        }

    even_oov = [r for r in even_records if r[2]]
    cov_all = _cov_stats(even_records)
    cov_oov = _cov_stats(even_oov)

    # 2. Compact 22-Rule-Only Blind Zero-Shot OOV Evaluation on Even Quires
    w_a1 = _fit_nb_logodds(odd_a1)
    w_a2 = _fit_nb_logodds(odd_a2)
    w_a3 = _fit_nb_logodds(odd_a3)

    a1_sc, a1_y = [], []
    a2_sc, a2_y = [], []
    a3_sc, a3_y = [], []

    for w, ft, is_oov, is_lbl, is_li, is_le, sec in even_oov:
        ft22 = [f for f in ft if f in rule_feats]
        if (is_li ^ is_le) and not is_lbl:
            a1_sc.append(sum(w_a1.get(f, 0.0) for f in ft22))
            a1_y.append(1 if is_li else 0)
        a2_sc.append(sum(w_a2.get(f, 0.0) for f in ft22))
        a2_y.append(1 if is_lbl else 0)
        if sec in ("S", "H") and not is_lbl:
            a3_sc.append(sum(w_a3.get(f, 0.0) for f in ft22))
            a3_y.append(1 if sec == "S" else 0)

    auroc_a1 = round(float(_auroc(a1_sc, a1_y)), 4) if len(set(a1_y)) == 2 else 0.5
    auroc_a2 = round(float(_auroc(a2_sc, a2_y)), 4) if len(set(a2_y)) == 2 else 0.5
    auroc_a3 = round(float(_auroc(a3_sc, a3_y)), 4) if len(set(a3_y)) == 2 else 0.5

    out = {
        "experiment": "Exp313_90Fig_Milestone_Unified_5Slot_Physical_Functional_Rulebook",
        "n_rules_in_ledger": len(RULEBOOK_22),
        "csv_ledger_path": "data/ms408_90fig_5slot_physical_functional_rulebook.csv",
        "claimed_historical_plaintext_words": 0,
        "blind_even_quire_coverage_all": cov_all,
        "blind_even_quire_coverage_oov_only": cov_oov,
        "rulebook22_blind_even_oov_auroc": {
            "axis1_line_start_vs_end_oov_auroc": auroc_a1,
            "axis1_n_oov": len(a1_y),
            "axis2_label_vs_prose_oov_auroc": auroc_a2,
            "axis2_n_oov": len(a2_y),
            "axis3_recipes_S_vs_herbal_H_oov_auroc": auroc_a3,
            "axis3_n_oov": len(a3_y),
        },
    }

    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp313 DONE -> {OUT_JSON.name} + {OUT_CSV.name} ({len(RULEBOOK_22)} rules)")
    print(f"  Blind Even Quires ALL (n={cov_all['n_tokens']}): >=1 tag={cov_all['pct_ge1_tag']}%, >=2 tags={cov_all['pct_ge2_tags']}%, >=3 tags={cov_all['pct_ge3_tags']}% (mean={cov_all['mean_tags_per_token']:.2f} tags/tok)")
    print(f"  Blind Even Quires OOV (n={cov_oov['n_tokens']}): >=1 tag={cov_oov['pct_ge1_tag']}%, >=2 tags={cov_oov['pct_ge2_tags']}%, >=3 tags={cov_oov['pct_ge3_tags']}% (mean={cov_oov['mean_tags_per_token']:.2f} tags/tok)")
    print(f"  22-Rule-Only Blind Even OOV AUROC: LineStart/End={auroc_a1:.4f} (n={len(a1_y)}) | Label/Prose={auroc_a2:.4f} (n={len(a2_y)}) | Recipes(S)/Herbal(H)={auroc_a3:.4f} (n={len(a3_y)})")
    return out


if __name__ == "__main__":
    run_exp313()
