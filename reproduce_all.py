#!/usr/bin/env python3
"""
Master Reproducibility Runner
Executes all four verification experiments from scratch using only relative paths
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
from exp1_official_naibbe_cryptanalysis import run_exp1
from exp2_syllable_and_contraction_test import run_exp2


def main():
    t0 = time.time()
    print("=" * 88)
    print("VOYNICH MANUSCRIPT (MS 408) — FULL REPRODUCIBILITY SUITE")
    print("=" * 88)

    r3 = run_exp3()
    r4 = run_exp4()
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
            "exp3_within_folio_self_rep_p": r3["3A_within_folio_self_repetition"]["spearman_p"],
            "exp3_r_vs_l_folio_wilcoxon_p": r3["3B_r_vs_l_and_bonferroni280"]["folio_clustered_wilcoxon"]["wilcoxon_p"],
            "exp3_bench_y_closure_folio_wilcoxon_p": r3["3CD_strokes_and_bench"]["folio_clustered_tests"]["bench_y_closure"]["wilcoxon_p"],
            "exp4_lofo_label_vs_para_acc_pct": r4["4C_leave_one_folio_out_blind_prediction"]["LOFO_Label_vs_Paragraph"]["accuracy_pct"],
            "exp4_lofo_balneo_top_bot_acc_pct": r4["4C_leave_one_folio_out_blind_prediction"]["LOFO_Balneo_TopInflow_vs_BottomPool"]["accuracy_pct"],
            "exp4_lofo_pharma_lc_lf_acc_pct": r4["4C_leave_one_folio_out_blind_prediction"]["LOFO_Pharma_JarLc_vs_HerbLf"]["accuracy_pct"],
        },
    }
    (ROOT / "results/summary_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\n" + "=" * 88)
    print(f"ALL 4 EXPERIMENTS REPRODUCED CLEANLY IN {manifest['total_runtime_sec']}s -> results/summary_manifest.json")
    print("=" * 88)


if __name__ == "__main__":
    main()
