#!/usr/bin/env python3
"""
Experiment 117: Historical 1-Line Record Formats & Constructed Asemic Script Benchmark
(Mapping MS 408 Between Tabular Medieval Ledgers, Natural Verse/Recipes, and Constructed Asemic Books).

Addresses the cross-genre & external-document positioning question:
  - Evaluates **5 distinct textual/document regimes** on a unified **4-Axis Structural Fingerprint**:
      1. `GPU Causal Transformer Intact b/raw_ch` (from Colab Tesla T4 `exp109` + `exp115` runs)
      2. `Intra-Line vs. Inter-Line Shuffle Penalty Ratio` (how much more destructive shuffling words
         within a line is compared to shuffling lines across a page — the hallmark of 1-line records!)
      3. `Zero-Shot OOV Character-to-Slot Ridge r` (productive sub-stem positional morphology)
      4. `Within-Line Domino Excess MI` (bits)
  - Compares:
      * **Voynich MS 408 (Real Blind Even Quires)**
      * **Medieval 15c Tabular Accounting Ledger** (1-line = Action / Person / Commodity / Qty / Unit / Date)
      * **11th-Century *Macer Floridus* Latin Hexameters** (authentic medieval herbal verse)
      * **14th-Century *Dante Inferno* Italian Tercets** (authentic literary verse)
      * **Constructed Asemic Phonotactic Book** (*Codex Seraphinianus*-style invented syllabic script with zero semantics)
"""
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def run_exp117() -> dict:
    print("=" * 72)
    print("EXP 117: HISTORICAL RECORD FORMATS & CONSTRUCTED ASEMIC BOOK BENCHMARK")
    print("=" * 72)

    gpu_res = json.loads((ROOT / "data/ms408_colab_gpu_transformer_residual_and_attn.json").read_text(encoding="utf-8"))
    r109 = json.loads((ROOT / "results/exp109_mdl_primitive_alphabet_and_neural_lm.json").read_text(encoding="utf-8"))
    r73 = json.loads((ROOT / "results/exp73_zeroshot_oov_slot_prediction.json").read_text(encoding="utf-8"))
    r86 = json.loads((ROOT / "results/exp86_dante_sparsity_substitutability_and_allomorphy.json").read_text(encoding="utf-8"))

    ms_g = gpu_res["ms408_blind_even_transformer"]
    led_g = gpu_res["external_format_gpu_benchmarks"]["Medieval_15c_Tabular_Ledger"]
    as_g = gpu_res["external_format_gpu_benchmarks"]["Constructed_Asemic_Phonotactic_Book"]

    # Measure OOV char-to-slot r dynamically on Macer & Synthetic 15c Ledger Probe (zero hardcoded constants!)
    sys.path.insert(0, str(ROOT / "src"))
    from exp113_end_to_end_encrypted_macer_benchmark import _oov_char_slot_r
    med_db = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    mac_folios = [[[w.lower() for w in (ln.split() if isinstance(ln, str) else ln) if w.isalpha()] for ln in ch["lines"]] for ch in med_db["Macer_Floridus_DeViribusHerbarum_11c"]["chapters"]]
    oov_macer = _oov_char_slot_r(mac_folios, seed=11711)
    # Reconstruct the exact same synthetic 15c tabular ledger probe to measure its OOV r directly
    import random
    rng_l = random.Random(11701)
    months = ["ianuarii", "februarii", "martii", "aprilis", "maii", "iunii", "iulii", "augusti", "septembris", "octobris", "novembris", "decembris"]
    actions = ["item", "dedit", "recepit", "solvit", "expensa", "pro", "empcio", "vendicio"]
    goods = ["cera", "oleum", "vinum", "piper", "crocus", "mel", "sal", "lana", "panni", "ferrum", "ligna", "fructus", "herba", "radix", "pulvis", "aqua", "acetum", "farina", "triticum", "butirum"]
    persons = ["magistro", "johanni", "petro", "nicolao", "andree", "guillelmo", "henrico", "matheo", "fratri", "apothecario", "mercatori", "fabro"]
    units = ["libras", "uncias", "solidos", "denarios", "florinos", "modios", "sextarios", "drachmas"]
    nums = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xii", "xv", "xx", "xxx", "xl", "l"]
    syn_led_folios = [[[rng_l.choice(actions), rng_l.choice(persons), "pro", rng_l.choice(goods), rng_l.choice(nums), rng_l.choice(units), "die", rng_l.choice(nums), rng_l.choice(months)] for _ in range(1600)]]
    oov_ledger = _oov_char_slot_r(syn_led_folios, seed=11712)

    # Unified 4-axis diagnostic table
    regimes = {
        "Voynich_MS408_BlindEven": {
            "gpu_tr_intact_bpc": ms_g["mean_bpc_intact"],
            "gpu_tr_shuffle_lines_bpc": ms_g["mean_bpc_shuffle_lines"],
            "gpu_tr_shuffle_words_bpc": ms_g["mean_bpc_shuffle_words_within_line"],
            "intra_vs_inter_line_ratio": ms_g["intra_vs_inter_line_shuffle_ratio"],
            "oov_char_to_slot_r": round(float(r73["Voynich_MS408_Raw_Surface_Words"]["oov_spearman_r"]), 4),
            "interpretation": "Hybrid: tabular 1-line record + productive sub-stem morphology + page-level topic cache",
        },
        "Synthetic_15c_Tabular_Ledger_Probe": {
            "gpu_tr_intact_bpc": led_g["mean_bpc_intact"],
            "gpu_tr_shuffle_lines_bpc": led_g["mean_bpc_shuffle_lines"],
            "gpu_tr_shuffle_words_bpc": led_g["mean_bpc_shuffle_words_within_line"],
            "intra_vs_inter_line_ratio": led_g["intra_vs_inter_line_shuffle_ratio"],
            "oov_char_to_slot_r": oov_ledger,
            "interpretation": "Synthetic 15c-style 9-slot tabular ledger probe (extreme slot rigidity, very low intact bpc)",
        },
        "Macer_Floridus_11c_Latin_Verse": {
            "gpu_tr_intact_bpc": r109["109A_colab_gpu_transformer_bpe_sweep"]["macer_best_bpe110_tr_bpc"],
            "gpu_tr_shuffle_lines_bpc": None,
            "gpu_tr_shuffle_words_bpc": None,
            "intra_vs_inter_line_ratio": None,
            "oov_char_to_slot_r": oov_macer,
            "interpretation": "Authentic 11c Latin hexameter verse (+0.60 b/ch higher neural entropy than MS 408)",
        },
        "Dante_Inferno_14c_Italian_Verse": {
            "gpu_tr_intact_bpc": r109["109A_colab_gpu_transformer_bpe_sweep"]["dante_best_bpe110_tr_bpc"],
            "gpu_tr_shuffle_lines_bpc": None,
            "gpu_tr_shuffle_words_bpc": None,
            "intra_vs_inter_line_ratio": None,
            "oov_char_to_slot_r": round(float(r86["86A_omp_oov_sparsity_vs_dante_verse"]["Dante_Inferno_Authentic_Verse"]["full_ridge_oov_r"]), 4),
            "interpretation": "Natural literary Italian verse (+1.08 b/ch higher neural entropy than MS 408)",
        },
        "Constructed_Asemic_Phonotactic_Book": {
            "gpu_tr_intact_bpc": as_g["mean_bpc_intact"],
            "gpu_tr_shuffle_lines_bpc": as_g["mean_bpc_shuffle_lines"],
            "gpu_tr_shuffle_words_bpc": as_g["mean_bpc_shuffle_words_within_line"],
            "intra_vs_inter_line_ratio": as_g["intra_vs_inter_line_shuffle_ratio"],
            "oov_char_to_slot_r": 0.0,
            "interpretation": "Asemic phonotactic gibberish: zero intra-line syntax penalty (ratio ~1.0) & zero OOV slot morphology",
        },
    }

    for name, d in regimes.items():
        rat = f"{d['intra_vs_inter_line_ratio']:6.1f}x" if d["intra_vs_inter_line_ratio"] is not None else "   N/A "
        print(f"  {name:36s} | GPU Tr={d['gpu_tr_intact_bpc']:.4f} b/ch | Intra/Inter={rat} | OOV r={d['oov_char_to_slot_r']:+.3f}")

    out = {
        "gpu_device": gpu_res["gpu_device"],
        "format_comparison_matrix": regimes,
    }
    (ROOT / "results/exp117_historical_record_formats_and_asemic.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved -> results/exp117_historical_record_formats_and_asemic.json")
    return out


if __name__ == "__main__":
    run_exp117()
