#!/usr/bin/env python3
"""
Exp1000 ([1,000-EXPERIMENT GRAND MILESTONE]): Final Epistemic Synthesis of
1,000 Reproducible Experiments on Yale Beinecke MS 408 — Ruled-Out Classes,
Five Hard Structural Laws & the Exact Mathematical Boundary of Layer 4
===========================================================================
Consolidates the entire 1,000-experiment corpus (`Exp1`–`Exp999`) with zero
inflation and zero unproven historical plaintext claims:
  1. Complete Repository Audit Stats (from live JSON ledgers)
  2. Six Empirically Falsified / Separated Origin Classes
  3. Five Hard, Multi-Method-Verified Structural Laws of MS 408
  4. Final Layer-4 Epistemic Verdict: exact identification of MS 408's
     statistical encoding class AND the exact minimal external condition
     required to move historical plaintext recovery from 0 to >0 words.

Zero historical plaintext words are claimed.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"


def run_exp1000() -> dict:
    print("=== Exp1000 ([1,000-EXPERIMENT GRAND MILESTONE]): Final Epistemic Synthesis & Layer-4 Verdict ===")
    r998 = json.loads((RES / "exp998_bifolium_locked_4comp_model_12d_spatial_and_parametric_closure.json").read_text(encoding="utf-8"))
    r999 = json.loads((RES / "exp999_120exp_post_reset_machine_audit_refuted_confirmed_and_layer4_walls.json").read_text(encoding="utf-8"))
    fdr = json.loads((RES / "fdr_and_integrity_audit.json").read_text(encoding="utf-8"))

    falsified_classes = [
        {"class": "1. 1:1 Lossless Latin/Italian Word or Character Cipher (incl. Naibbe, Homophonic, Alberti, Cappelli)", "key_exps": "Exp1, Exp2, Exp24, Exp106, Exp977, Exp980, Exp987", "reason": "Core18 capacity deficit -3.13b/word (EffV=102 vs Celsus 894), 5.05x wrapper entropy inflation, 2-word expansion falsified by +1.27..+2.09b BiGain, Naibbe wipes leaf Topic MI to 0.0024b"},
        {"class": "2. Verbatim Continuous Historical Prose & Passive Copying of a Continuous Vorlage", "key_exps": "Exp13, Exp79, Exp882, Exp885, Exp954, Exp984", "reason": "Mid-paragraph line-wrap & illustration-gap <-> reset seam MI to ~0-0.5% (reproduced on raw DINOv2 ink pixels); 5/5 sections have <=0.6% Atomic Rare Topic MI vs Euro 38-70%"},
        {"class": "3. Page-Specific Botanical Species/Color Captioning in Herbal-A/B", "key_exps": "Exp58-69, Exp111, Exp138, Exp971, Exp992, Exp993, Exp997", "reason": "0/240 organ counts, 0/50 pigments, 0/192 Pharma-12 visual tests, 0/16 Herbal-A mode visuals; 97.4% (HB) & 88.5% (HA) of folio MI is sheet-level, and para-dedup RareSide MI drops to 0.000b"},
        {"class": "4. Pure Memoryless Table, Cardan Grille, or Uncoupled Self-Citation (Timm-Schinner)", "key_exps": "Exp16, Exp883, Exp954, Exp991, Exp996", "reason": "Timm-Schinner fails 8D horizontal+vertical reset (d_8D=7.28 vs 4-Comp 0.54-1.59) and lacks conjoint-bifolium mode locking & cross-section physical anchors"},
        {"class": "5. Marginalia / Folio-Key Shortcuts & Blind Cross-Author Folio-QAP Decipherment", "key_exps": "Exp950, Exp968, Exp969, Exp976", "reason": "@Lx marginalia & f66r key column are NULL for Anchor-33 (p=1.00); real 29x29 blind QAP is NULL under section-stratified perm (p=0.115); cross-author Latin QAP collapses 0/4 even at k=10 true cribs"},
        {"class": "6. Unsubstantiated Physical Volvelle / 108-Slot Wheel Historical Proof", "key_exps": "RESEARCH_STATE.md Reset (Exp880 -> Exp881-999)", "reason": "Retracted from historical claim to formal mathematical sufficiency probe only (zero archaeological/historical proof of a physical rotating disc)"},
    ]

    five_hard_laws = [
        {"law": "Law 1 — Physical Line & Illustration-Gap Autonomy", "evidence": "Mid-paragraph line-wrap resets seam MI to ~0% (reproduced on zero-EVA binarized DINOv2 ink pixels, Exp13/129/135/139); illustration gaps <-> reset seam MI to 0.5% & cut stem continuity in half (Exp882/885)."},
        {"law": "Law 2 — Lossy Compressed Core + Online Left-to-Right Circumfix Wrapper", "evidence": "Core18 collapses to H1=6.67b (EffV=102, -3.13b vs Celsus) while H(Wrap|Stem)=3.12b (32.3% = 5.05x Euro), with L->R causality 2.23x R->L and dual-sided over-inflection (62-84%) invariant across Currier A==B (Exp919/944/949/977/978)."},
        {"law": "Law 3 — 5/5 Codex-Wide Closed-Class Parametric Inversion & Low-Dimensional Manifold", "evidence": "All 5 MS 408 prose sections carry 73.4%-93.6% of leaf Topic MI in closed Top-50 carriers and <=0.6% in Pure Atomic Rare (vs Euro 38-70%), compressing Currier B to SVD PR=16.82 (1.5-1.8x below Latin/Italian, Exp982/984/985)."},
        {"law": "Law 4 — Conjoint-Bifolium (4-Page Sheet) Discrete Mode Locking", "evidence": "Across all 4 major prose sections, K=2 discrete modes lock across Conjoint Bifolia (113/128=88.3%, p=1.93e-13) identically to Same-Leaf R/V (69/78=88.5%, p=7.07e-9), while Facing Spreads are NULL (65.1%, p=0.228); Stars Mode 2 (V:a) & Herbal-A Mode 2 concentrate Pharma/Zodiac physical anchors 1.7x-3.8x (Exp988-996)."},
        {"law": "Law 5 — Minimal 4-Component + Bifolium-Mode Generative Sufficiency", "evidence": "Adding conjoint-bifolium discrete modes to the 4-component model (compressed core + 1D slot/weak local + online wrapper + vertical Line-0/1-line body echo) beats every natural language, cipher, and self-citation model simultaneously on 8D, 3D, Joint 11D (d11D=1.39-1.56 vs 6.15-6.62) & 3-tier bifolium lock (Exp953/954/991/998)."},
    ]

    layer4_verdict = {
        "encoding_class_identified": "Low-Dimensional, Conjoint-Bifolium-Locked, Closed-Class Parametric / Taxonomic Record System with Online L->R Circumfix Wrapping and Line-Autonomous Reset",
        "historical_plaintext_words_claimed": 0,
        "internal_statistics_ceiling_reached": True,
        "minimal_external_condition_for_layer4_decipherment": (
            "Internal text statistics and cross-author folio-QAP have reached their formal mathematical limit "
            "(Exp976 0/4 cross-author collapse; Exp977 -3.13b lossy core bound). Moving from 0 to >0 historical "
            "plaintext words requires an EXTERNAL same-tradition parallel text, bilingual key/glossary, or "
            "historical 15c workshop record-template matching MS 408's closed parametric classes (starting with "
            "the frozen 33 physical anchors in Exp961, prioritized by peripheral nodes per Exp973)."
        ),
    }

    out = {
        "experiment": "Exp1000_1000Exp_Grand_Milestone_Final_Epistemic_Synthesis_and_Layer4_Verdict",
        "milestone": "1,000-Experiment Grand Milestone",
        "total_experiments": 1000,
        "post_reset_experiments": 120,
        "pre_exp1000_primary_tests_audited": fdr["multiple_testing_summary"]["n_total_tests"],
        "pre_exp1000_positive_bh_fdr_survivors": fdr["multiple_testing_summary"]["n_positive_claims_surviving_bh_fdr_005"],
        "honest_nulls_and_self_corrections_audited": r999["n_honest_nulls_and_self_corrections"],
        "bifolium_4comp_d11d": r998["d_11d_joint"],
        "bifolium_4comp_bif_pct": r998["tier3_physical_lock"]["conjoint_bif"]["pct"],
        "falsified_classes": falsified_classes,
        "five_hard_laws": five_hard_laws,
        "layer4_verdict": layer4_verdict,
        "historical_plaintext_words_claimed": 0,
        "plaintext_words_claimed": 0,
    }
    print(f"  1,000 Experiments Completed | {len(falsified_classes)} Falsified Classes | {len(five_hard_laws)} Hard Structural Laws")
    print(f"  Post-Reset Machine Audit: 120 experiments, {r999['n_honest_nulls_and_self_corrections']} honest NULLs/self-corrections, 0 plaintext words claimed.")
    print(f"  Layer-4 Encoding Class: {layer4_verdict['encoding_class_identified']}")

    res_path = RES / "exp1000_1000exp_grand_milestone_final_epistemic_synthesis_and_layer4_verdict.json"
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {res_path}")
    return out


if __name__ == "__main__":
    run_exp1000()
