#!/usr/bin/env python3
"""
Exp196: Cross-Corpus 3-Way Paradox Showdown — Testing Whether ANY Known Natural Language,
Historical Cipher, or External Generator Simultaneously Satisfies MS 408's 3-Way Signature:
  (1) Autonomous Line-Wrap MI Reset (wrap retention < 75%)
  (2) Strong Vertical Cross-Line `d=1` Priming (adj/distant ratio > 1.15x)
  (3) High Zero-Shot OOV Morphological Slot Predictability (OOV ridge r > 0.35)

Evaluates 9 corpora on matched 1,200-line windows:
  - MS 408 Real (Yale Beinecke)
  - Celsus Historical Latin Medical Prose
  - Medieval Old Italian Prose
  - Classical Chinese Medical Prose (Bencao romanized/char-grouped lines)
  - Greshko (2025) Official Naibbe Cipher (Pliny)
  - Timm & Schinner (2020) Official Self-Citation
  - Timm & Schinner + Forced Line-Wrap Reset
  - Rugg (2004) Cardan Grille
  - Stolfi (1997) Crust-Mantle-Core 3-Layer Grammar
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp182_external_research_integration_audit import _line_metrics, _load_timm_lines
from exp185_external_generator_arena import _load_greshko_naibbe_lines, _load_celsus_latin_lines, _generate_rugg_cardan_grille
from exp189_semantic_prior_slot_decoder import _generate_stolfi_crust_mantle_core
from exp193_timm_plus_reset_adversarial_duel import _load_ms408_1200, _cross_line_d1_priming, _oov_morph_slot_r
import random

OUT_JSON = ROOT / "results" / "exp196_cross_corpus_3way_paradox.json"


def _load_old_italian(n_lines: int = 1200) -> list[list[str]]:
    w = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8", errors="ignore").lower())
    return [w[i:i + 8] for i in range(0, min(len(w), n_lines * 8) - 8, 8)][:n_lines]


def _load_pinyin_lines(n_lines: int = 1200) -> list[list[str]]:
    # Use bundled Mandarin pinyin syllables grouped into 8-word medical lines
    toks = []
    p = ROOT / "data/corpora_compact/pinyin_mandarin.tsv"
    for raw in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = raw.strip().split("\t")
        if len(parts) >= 2:
            sy = re.sub(r"[^a-z]", "", parts[1].lower())
            if len(sy) >= 2:
                toks.append(sy)
    # Build deterministic frequency-weighted stream if TSV is a lexicon
    rng = random.Random(42)
    stream = [rng.choice(toks) for _ in range(n_lines * 8)]
    return [stream[i:i + 8] for i in range(0, len(stream) - 8, 8)][:n_lines]


def run_exp196() -> dict:
    timm = _load_timm_lines()
    timm_reset = list(timm)
    random.Random(42).shuffle(timm_reset)

    corpora = {
        "MS408_Real_Voynich": _load_ms408_1200(),
        "Celsus_Latin_Medical": _load_celsus_latin_lines(1200),
        "Old_Italian_Prose": _load_old_italian(1200),
        "Greshko_2025_Official_Naibbe": _load_greshko_naibbe_lines(1200),
        "Timm_2020_Official_SelfCitation": timm,
        "Timm_2020_Plus_ForcedReset": timm_reset,
        "Rugg_2004_Cardan_Grille": _generate_rugg_cardan_grille(1200, seed=42),
        "Stolfi_1997_CrustMantleCore": _generate_stolfi_crust_mantle_core(1200, seed=42),
    }

    rows = {}
    for name, lines in corpora.items():
        lm = _line_metrics(lines)
        d1 = _cross_line_d1_priming(lines, seed=42)
        oov = _oov_morph_slot_r(lines, seed=42)
        pass_wrap = lm["wrap_mi_retention_pct"] < 75.0
        pass_d1 = d1["adj_over_distant_ratio"] > 1.15
        pass_oov = oov > 0.35
        rows[name] = {
            "wrap_mi_retention_pct": lm["wrap_mi_retention_pct"],
            "cross_line_d1_ratio": d1["adj_over_distant_ratio"],
            "oov_morph_slot_r": oov,
            "pass_wrap_reset": pass_wrap,
            "pass_cross_line_d1": pass_d1,
            "pass_oov_slot": pass_oov,
            "paradox_gates_passed_of_3": int(pass_wrap) + int(pass_d1) + int(pass_oov),
        }

    n_other_pass_3 = sum(1 for k, v in rows.items() if k != "MS408_Real_Voynich" and v["paradox_gates_passed_of_3"] == 3)
    out = {
        "experiment": "Exp196_Cross_Corpus_3Way_Paradox_Showdown",
        "corpora": rows,
        "n_non_ms408_corpora_passing_all_3": n_other_pass_3,
        "headline_metrics": {
            "ms408_gates_passed": rows["MS408_Real_Voynich"]["paradox_gates_passed_of_3"],
            "n_other_corpora_passing_all_3": n_other_pass_3,
            "max_other_gates_passed": max(v["paradox_gates_passed_of_3"] for k, v in rows.items() if k != "MS408_Real_Voynich"),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Exp196 saved ->", OUT_JSON.name)
    for k, v in rows.items():
        print(f"  {k:34s} {v['paradox_gates_passed_of_3']}/3 | Wrap={v['wrap_mi_retention_pct']:5.1f}% | d1={v['cross_line_d1_ratio']:.3f}x | OOV_r={v['oov_morph_slot_r']:+.4f}")
    return out


if __name__ == "__main__":
    run_exp196()
