#!/usr/bin/env python3
"""
Exp194: Adversarial "Serious Forgery" (2,000-Step Context-Conditioned 4-Layer Causal
Transformer, T=1.00) vs. Real MS 408 on LOCKED_TEST_Q.

Consumes `data/ms408_colab_gpu_v820_forgery.json` and evaluates whether a high-capacity
neural forgery conditioned on the real previous line can simultaneously satisfy MS 408's
5 hardest structural gates (1D-CNN AUROC, wrap-MI reset, cross-line d=1 priming, OOV
morphological slot predictability, and 5-gram ECC), pinpointing any surviving residual.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp182_external_research_integration_audit import _eval_5gram_ecc, _line_metrics
from exp193_timm_plus_reset_adversarial_duel import _cross_line_d1_priming, _oov_morph_slot_r

DATA_JSON = ROOT / "data" / "ms408_colab_gpu_v820_forgery.json"
OUT_JSON = ROOT / "results" / "exp194_adversarial_forgery_audit.json"


def run_exp194() -> dict:
    raw = json.loads(DATA_JSON.read_text(encoding="utf-8"))
    forged = raw["forged_lines"]
    real = raw["locked_test_real_lines"]

    def profile(lines):
        lm = _line_metrics(lines)
        ecc = _eval_5gram_ecc(lines, seed=42, trials=300)
        d1 = _cross_line_d1_priming(lines, seed=42)
        oov = _oov_morph_slot_r(lines, seed=42)
        return {
            "n_lines": len(lines),
            "wrap_mi_retention_pct": lm["wrap_mi_retention_pct"],
            "line_final_m_ary_enrich": lm["line_final_m_ary_enrich"],
            "cross_line_d1_ratio": d1["adj_over_distant_ratio"],
            "oov_morph_slot_r": oov,
            "ecc_5gram_correct_pct": ecc["blind_sub_correct_pct"],
            "directed_3word_cycles": lm["directed_3word_cycles"],
        }

    p_real = profile(real)
    p_forged = profile(forged)
    auroc = raw["cnn_critic_auroc_locked_test"]

    out = {
        "experiment": "Exp194_Adversarial_2000Step_Neural_Forgery_vs_MS408",
        "gpu_device": raw["gpu_device"],
        "train_steps": raw["train_steps"],
        "final_train_ce_loss": raw["final_train_ce_loss"],
        "cnn_critic_auroc_locked_test": auroc,
        "MS408_Locked_Test_Real": p_real,
        "Adversarial_2000Step_Forgery": p_forged,
        "residuals_forged_minus_real": {
            "wrap_retention_diff_pp": round(p_forged["wrap_mi_retention_pct"] - p_real["wrap_mi_retention_pct"], 2),
            "cross_line_d1_diff": round(p_forged["cross_line_d1_ratio"] - p_real["cross_line_d1_ratio"], 3),
            "oov_slot_r_diff": round(p_forged["oov_morph_slot_r"] - p_real["oov_morph_slot_r"], 4),
            "ecc_5gram_diff_pp": round(p_forged["ecc_5gram_correct_pct"] - p_real["ecc_5gram_correct_pct"], 2),
            "line_final_m_diff": round(p_forged["line_final_m_ary_enrich"] - p_real["line_final_m_ary_enrich"], 3),
        },
        "headline_metrics": {
            "cnn_critic_auroc": auroc,
            "forged_wrap_retention_pct": p_forged["wrap_mi_retention_pct"],
            "real_wrap_retention_pct": p_real["wrap_mi_retention_pct"],
            "forged_cross_line_d1_ratio": p_forged["cross_line_d1_ratio"],
            "real_cross_line_d1_ratio": p_real["cross_line_d1_ratio"],
            "forged_oov_slot_r": p_forged["oov_morph_slot_r"],
            "real_oov_slot_r": p_real["oov_morph_slot_r"],
            "forged_ecc_pct": p_forged["ecc_5gram_correct_pct"],
            "real_ecc_pct": p_real["ecc_5gram_correct_pct"],
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Exp194 saved ->", OUT_JSON.name)
    print(json.dumps(out["headline_metrics"], indent=2))
    return out


if __name__ == "__main__":
    run_exp194()
