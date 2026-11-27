#!/usr/bin/env python3
"""
Master Reproducibility Runner
Executes all eight verification experiments from scratch using only relative paths
and writes machine-readable JSON outputs to `results/`.

Usage:
    python3 reproduce_all.py
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from exp3_domino_reduplication_and_strokes import run_exp3
from exp4_diagram_modes_and_negative_controls import run_exp4
from exp5_transcriber_robustness import run_exp5
from exp6_transition_matrix_memory_and_dialects import run_exp6
from exp7_nested_cv_and_quire_generalization import run_exp7
from exp8_generative_model_and_anomaly_ranking import run_exp8
from exp1_official_naibbe_cryptanalysis import run_exp1
from exp2_syllable_and_contraction_test import run_exp2


def main():
    t0 = time.time()
    print("=" * 88)
    print("VOYNICH MANUSCRIPT (MS 408) — FULL 8-EXPERIMENT REPRODUCIBILITY SUITE")
    print("=" * 88)

    r3 = run_exp3()
    r4 = run_exp4()
    r5 = run_exp5()
    r6 = run_exp6()
    r7 = run_exp7()
    r8 = run_exp8()
    r1 = run_exp1()
    r2 = run_exp2()

    manifest = {
        "total_runtime_sec": round(time.time() - t0, 1),
        "headline_summary": {
            "exp1_greshko_pliny_cov_pct": r1["PosCtrl_GreshkoOfficial_Pliny_Latin"]["lex5_cov_pct"],
            "exp1_greshko_dante_cov_pct": r1["PosCtrl_GreshkoOfficial_Dante_Ital"]["lex5_cov_pct"],
            "exp1_voynich_full_latin_cov_pct": r1["Voynich_FullCorpus_Latin"]["lex5_cov_pct"],
            "exp2_shennong_bencao_pos_bigrams": r2["Mandarin_Bencao_PosCtrl_Shennong"]["unique_attested_bigrams"],
            "exp2_voynich_herbal_zh_bigrams": r2["Mandarin_Bencao_Voynich_Herbal"]["unique_attested_bigrams"],
            "exp2_cappelli_latin_pos_bigrams": r2["Cappelli_Latin_PosCtrl_CelsusBookVI"]["unique_attested_bigrams"],
            "exp2_voynich_recipes_lat_bigrams": r2["Cappelli_Latin_Voynich_Recipes"]["unique_attested_bigrams"],
            "exp3_within_folio_self_rep_spearman_r": r3["3A_within_folio_self_repetition"]["spearman_r_within_folio_controlled"],
            "exp3_r_vs_l_folio_wilcoxon_p": r3["3B_r_vs_l_and_bonferroni280"]["folio_clustered_wilcoxon"]["wilcoxon_p"],
            "exp3_bench_y_closure_folio_wilcoxon_p": r3["3CD_strokes_and_bench"]["folio_clustered_tests"]["bench_y_closure"]["wilcoxon_p"],
            "exp4_lofo_label_vs_para_acc_pct": r4["4C_leave_one_folio_out_blind_prediction"]["LOFO_Label_vs_Paragraph"]["accuracy_pct"],
            "exp5_friedman_fsg_r_vs_l_p": r5["FG_Friedman_FSG"]["r_vs_l_to_a"]["folio_wilcoxon_p"],
            "exp5_currier_cd_r_vs_l_p": r5["CD_Currier_1970s"]["r_vs_l_to_a"]["folio_wilcoxon_p"],
            "exp6_excess_mi_lag1_bits": r6["6A_multi_step_memory_decay"]["lag_1"]["excess_mi_bits"],
            "exp6_excess_mi_lag2_bits": r6["6A_multi_step_memory_decay"]["lag_2"]["excess_mi_bits"],
            "exp7_nested81_label_vs_para_acc_pct": r7["7A_nested_lofo_and_sign_flip_permutation"]["Label_vs_Paragraph_81feat_NestedLOFO"]["accuracy_pct"],
            "exp7_currier_ab_loqo_acc_pct": r7["7B_folio_vs_quire_page_classification"]["MultiQuire_Currier_A_vs_B"]["nested_LOQO_leave_one_quire_out"]["accuracy_pct"],
            "exp8_heldout_ce_gain_bits_per_word": r8["8A_factored_generative_grammar"]["heldout_cross_entropy_bits_per_word"]["total_gain_bits_per_word"],
            "exp8_top_morph_outlier_folio": r8["8B_manuscript_wide_anomaly_scanner"]["top12_morphological_outlier_folios"][0]["folio"],
        },
    }
    (ROOT / "results/summary_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\n" + "=" * 88)
    print(f"ALL 8 EXPERIMENTS REPRODUCED CLEANLY IN {manifest['total_runtime_sec']}s -> results/summary_manifest.json")
    print("=" * 88)


if __name__ == "__main__":
    main()
