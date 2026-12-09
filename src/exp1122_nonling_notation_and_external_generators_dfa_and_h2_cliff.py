#!/usr/bin/env python3
"""
Exp1122: Real Non-Linguistic Notation/Code Corpora & Official External Generators
(Timm-Schinner Official, Greshko Naibbe Official) on Exact Exp1119 Minimal DFA
(Raw + Paleo 1-Glyph) & Exp1120 Core-vs-Hapax h2 Cliff (W=10,291)
=================================================================================
Provenance Audit Note:
  Real Nottingham ABC Music (`sha256_16=63bf6e94fcdf6f1d`) and Real SMILES Chemical
  Notation (`sha256_16=9b69e8e7d54c73fc`) evaluated in Exp157/162 exist in this
  repository ONLY as Colab GPU summary metrics (`data/ms408_colab_gpu_v710_phase8_suite.json`),
  NOT as raw token files in `data/` or `local_data/`. Rather than fabricating or
  approximating them, Exp1122 logs their exact missing-raw-file status and evaluates
  EVERY physically present external generator and real non-linguistic notation/code
  corpus on disk under identical Exp1119 & Exp1120 protocols:
    1. External Official Generators (EVA + Exp935 Paleographic 1-Glyph):
       - Timm-Schinner Official Self-Citation (`data/external_benchmarks/timm_schinner_official_generated_text.txt`)
       - Greshko Naibbe Official Pliny Ciphertext (`data/greshko_naibbe/nathist_output_ciphertext_respaced.txt`)
    2. Real Non-Linguistic Notation / Code Corpora Physically on Disk:
       - Real Python Procedural Code (`src/*.py` identifier/keyword stream)
       - Real Unihan Structured Reading Notation (`local_data/corpora_full/Unihan_Readings.txt`)
       - Real LaTeX/BibTeX Markup Notation (`paper/main.tex`, `paper/numbers.tex`, `paper/references.bib`)
       - Structured Calendar/Ephemeris Computus Probe (deterministic tabular notation)
    3. Reference Anchors:
       - MS 408 Stars Q20 Real (Raw EVA & Paleo 1-Glyph)
       - UD_Latin_Medieval & ZH_Bencao_Pinyin_1to2Char

Zero historical plaintext words are claimed.
"""
from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp935_paleographic_1glyph_collapse_of_623_atomic_lev1_giant_web import to_paleo_1glyph
from exp1115_ms408_hapax_h2_pinning_3factor_anatomy import analyze_3factor_h2_anatomy
from exp1119_ms408_core_minimal_dfa_dawg_mdl_vs_natural_languages import (
    compute_minimal_dfa_mdl,
    match_length_histogram,
)
from exp1121_paleo_1glyph_and_non_eva_minimal_dfa_topology_audit import (
    analyze_minimal_dfa_topology,
    load_natlang_counters,
    COMPLETE_11_Q20,
)

OUT_JSON = ROOT / "results/exp1122_nonling_notation_and_external_generators_dfa_and_h2_cliff.json"
W_TARGET = 10291


def load_timm_schinner_tokens() -> list[str]:
    p = ROOT / "data/external_benchmarks/timm_schinner_official_generated_text.txt"
    toks = []
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        for w in re.findall(r"[a-z]+", line.lower()):
            if w:
                toks.append(w)
    return toks


def load_naibbe_official_tokens() -> list[str]:
    p = ROOT / "data/greshko_naibbe/nathist_output_ciphertext_respaced.txt"
    return re.findall(r"[a-z]+", p.read_text(encoding="utf-8", errors="ignore").lower())


def load_real_python_code_tokens() -> list[str]:
    toks = []
    for pyf in sorted((ROOT / "src").glob("exp1*.py"))[:30]:
        txt = pyf.read_text(encoding="utf-8", errors="ignore")
        for m in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", txt):
            w = m.lower().strip("_")
            if 1 <= len(w) <= 12 and w.isalpha():
                toks.append(w)
        if len(toks) >= 80000:
            break
    return toks


def load_real_unihan_notation_tokens() -> list[str]:
    p = ROOT / "local_data/corpora_full/Unihan_Readings.txt"
    toks = []
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) >= 3:
            # Structured notation tokens: tag + phonetic/reading codes (alphanumeric lowercase)
            tag = re.sub(r"[^a-z]", "", parts[1].lower())
            if tag:
                toks.append(tag[:10])
            for tk in re.findall(r"[a-z0-9]+", parts[2].lower()):
                if 1 <= len(tk) <= 10:
                    toks.append(tk)
        if len(toks) >= 80000:
            break
    return toks


def load_real_latex_notation_tokens() -> list[str]:
    toks = []
    for rel in ("paper/numbers.tex", "paper/main.tex", "paper/references.bib"):
        p = ROOT / rel
        if p.exists():
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for tk in re.findall(r"[a-zA-Z]+", txt):
                w = tk.lower()
                if 1 <= len(w) <= 12:
                    toks.append(w)
    return toks


def gen_structured_ephemeris_computus(n_tokens: int = 25000) -> list[str]:
    """Deterministic astronomical/calendar ephemeris tabular notation stream."""
    rng = np.random.default_rng(1122)
    signs = ["ari", "tau", "gem", "can", "leo", "vir", "lib", "sco", "sag", "cap", "aqu", "pis"]
    planets = ["sol", "lun", "mer", "ven", "mar", "iup", "sat"]
    ops = ["deg", "min", "sec", "con", "opp", "tri", "qua", "sex", "asc", "des", "nod", "apg"]
    vals = [f"v{a}{b}" for a in "abcdefgh" for b in "iklmnopr"]
    toks = []
    for day in range(n_tokens // 6 + 10):
        sg = signs[(day // 30) % 12]
        pl = planets[day % 7]
        op = ops[(day // 7) % len(ops)]
        v1 = vals[(day * 3) % len(vals)]
        v2 = vals[(day * 5 + 7) % len(vals)]
        # Occasional rare compound ephemeris code
        if rng.random() < 0.18:
            rare = f"{pl}{sg[:2]}{chr(97 + int(rng.integers(0, 12)))}"
        else:
            rare = f"{sg}{op[:2]}"
        toks.extend([sg, pl, op, v1, v2, rare])
    return toks[:n_tokens]


def run_exp1122() -> dict:
    print("=== Exp1122: Real Non-Linguistic Notation/Code & Official External Generators on Minimal DFA + h2 Cliff ===")

    # 0. Honest provenance check for ABC Music & SMILES Chemical
    gpu_p8 = json.loads((ROOT / "data/ms408_colab_gpu_v710_phase8_suite.json").read_text(encoding="utf-8"))
    missing_raw_audit = {}
    for k in ("Real_Nottingham_ABC_Music", "Real_SMILES_Chemical_Notation"):
        v = gpu_p8["GPU_157_authentic_real_notation_corpora"][k]
        missing_raw_audit[k] = {
            "raw_file_on_disk": False,
            "summary_only_source": "data/ms408_colab_gpu_v710_phase8_suite.json",
            "sha256_16": v["sha256_16"],
            "n_chars": v["n_chars"],
            "exp157_bpc": v["bpc"],
            "exp157_eff_rank": v["effective_rank"],
        }
    print("  [Provenance Audit] ABC Music & SMILES Chemical: raw text NOT on disk (Colab GPU summary JSON only); NOT fabricated.")

    # 1. Load MS 408 Q20 ground truth (Raw EVA + Paleo 1-Glyph)
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    q20_ws = [
        t.word
        for r in lines
        if r.locus_class == "P" and r.section == "S" and r.quire == "T" and r.folio[:-1] in COMPLETE_11_Q20
        for t in r.tokens
        if re.match(r"^[a-z]+$", t.word)
    ]
    q20_paleo_ws = [to_paleo_1glyph(w) for w in q20_ws]
    q20_core = [w for w, f in Counter(q20_ws).most_common() if f >= 5]
    q20_paleo_core = sorted(set(to_paleo_1glyph(w) for w in q20_core))
    ref_hist_eva = Counter(len(w) for w in q20_core)
    ref_hist_paleo = Counter(len(w) for w in q20_paleo_core)

    # 2. Load all physically present external generators & non-linguistic notation/code corpora
    timm_ws = load_timm_schinner_tokens()
    naibbe_ws = load_naibbe_official_tokens()
    py_ws = load_real_python_code_tokens()
    unihan_ws = load_real_unihan_notation_tokens()
    latex_ws = load_real_latex_notation_tokens()
    ephem_ws = gen_structured_ephemeris_computus(25000)

    nat_counters = load_natlang_counters()

    # --- PART 1: Minimal DFA (n=332 Exact Length-Histogram Matched) ---
    print("\n--- PART 1A: EXACT LENGTH-HISTOGRAM MATCHED MINIMAL DFA (RAW EVA hist n=332, ch=1662) ---")
    part1_eva = {}
    eva_corpora = [
        ("MS408_StarsQ20_Real", "MS408_GroundTruth", q20_ws, q20_core),
        ("ExtGen_TimmSchinner_Official", "External_Generator", timm_ws, None),
        ("ExtGen_Greshko_Naibbe_Pliny", "External_Generator", naibbe_ws, None),
        ("Real_Python_Code_Notation", "Real_NonLing_Notation", py_ws, None),
        ("Real_Unihan_Phonetic_Notation", "Real_NonLing_Notation", unihan_ws, None),
        ("Real_LaTeX_Markup_Notation", "Real_NonLing_Notation", latex_ws, None),
        ("Synth_Alfonsine_Ephemeris", "Synthetic_Notation", ephem_ws, None),
    ]
    for name, cls, toks, fixed_core in eva_corpora:
        if fixed_core is not None:
            sel, ex_ok = fixed_core, True
        else:
            sel, ex_ok = match_length_histogram(Counter(toks), ref_hist_eva)
        res = analyze_minimal_dfa_topology(sel)
        res["source_class"] = cls
        res["exact_hist_match"] = ex_ok
        res["total_corpus_tokens"] = len(toks)
        part1_eva[name] = res
        print(
            f"  {name:30s}: n={res['n_types']:3d} ex={str(ex_ok)[0]} |Sig|={res['alphabet_size']:2d} | "
            f"DFA |Q|={res['min_dfa_states']:3d} |E|={res['min_dfa_edges']:3d} Comp={res['trie_to_dfa_compression']:4.2f}x "
            f"MDL={res['mdl_bits_per_type']:4.1f}b/t | Top3Bot={res['top3_interior_path_share_sum']:.2f} Suf/Pref={res['suffix_to_prefix_merge_ratio']:.2f}"
        )

    print("\n--- PART 1B: PALEOGRAPHIC 1-GLYPH MINIMAL DFA (PALEO hist n=332, ch=1413) ---")
    part1_paleo = {}
    for name, cls, toks, fixed_core in [
        ("MS408_Q20_Paleo1Glyph", "MS408_GroundTruth", q20_paleo_ws, q20_paleo_core),
        ("ExtGen_TimmSchinner_Paleo1G", "External_Generator", [to_paleo_1glyph(w) for w in timm_ws], None),
        ("ExtGen_Naibbe_Pliny_Paleo1G", "External_Generator", [to_paleo_1glyph(w) for w in naibbe_ws], None),
    ]:
        if fixed_core is not None:
            sel, ex_ok = fixed_core, True
        else:
            sel, ex_ok = match_length_histogram(Counter(toks), ref_hist_paleo)
        res = analyze_minimal_dfa_topology(sel)
        res["source_class"] = cls
        res["exact_hist_match"] = ex_ok
        part1_paleo[name] = res
        print(
            f"  {name:30s}: n={res['n_types']:3d} ex={str(ex_ok)[0]} |Sig|={res['alphabet_size']:2d} | "
            f"DFA |Q|={res['min_dfa_states']:3d} |E|={res['min_dfa_edges']:3d} Comp={res['trie_to_dfa_compression']:4.2f}x "
            f"MDL={res['mdl_bits_per_type']:4.1f}b/t | Top3Bot={res['top3_interior_path_share_sum']:.2f} Suf/Pref={res['suffix_to_prefix_merge_ratio']:.2f}"
        )

    # --- PART 2: Unified W=10,291 Core vs Hapax h2 Cliff & C3 Closure ---
    print(f"\n--- PART 2: CORE vs HAPAX h2 CLIFF & C3 CLOSURE (UNIFIED W={W_TARGET}) ---")
    part2_cliff = {}
    for name, cls, toks in [
        ("MS408_StarsQ20_Real", "MS408_GroundTruth", q20_ws),
        ("MS408_Q20_Paleo1Glyph", "MS408_GroundTruth_Paleo", q20_paleo_ws),
        ("ExtGen_TimmSchinner_Official", "External_Generator", timm_ws),
        ("ExtGen_TimmSchinner_Paleo1G", "External_Generator_Paleo", [to_paleo_1glyph(w) for w in timm_ws]),
        ("ExtGen_Greshko_Naibbe_Pliny", "External_Generator", naibbe_ws),
        ("ExtGen_Naibbe_Pliny_Paleo1G", "External_Generator_Paleo", [to_paleo_1glyph(w) for w in naibbe_ws]),
        ("Real_Python_Code_Notation", "Real_NonLing_Notation", py_ws),
        ("Real_Unihan_Phonetic_Notation", "Real_NonLing_Notation", unihan_ws),
        ("Real_LaTeX_Markup_Notation", "Real_NonLing_Notation", latex_ws),
        ("Synth_Alfonsine_Ephemeris", "Synthetic_Notation", ephem_ws),
    ]:
        w_slice = toks[:W_TARGET]
        an = analyze_3factor_h2_anatomy(w_slice, ref_len_weights=None)
        f1 = an["factor1_band_and_length"]
        f2 = an["factor2_core_ngram_closure"]
        raw_gap = round(f1["h2_hapax_self"] - f1["h2_core_self"], 3)
        lm_gap = round(f1["len_matched_hapax_h2"] - f1["len_matched_core_h2"], 3)
        gs_gap = round(f1["global_surp_hapax"] - f1["global_surp_core"], 3)
        m = {
            "source_class": cls,
            "n_tokens_eval": len(w_slice),
            "h2_all": f1["h2_all"],
            "h2_core": f1["h2_core_self"],
            "h2_hapax": f1["h2_hapax_self"],
            "raw_gap_hapax_minus_core": raw_gap,
            "lm_h2_core": f1["len_matched_core_h2"],
            "lm_h2_hapax": f1["len_matched_hapax_h2"],
            "lm_gap": lm_gap,
            "gs_core": f1["global_surp_core"],
            "gs_hapax": f1["global_surp_hapax"],
            "gs_gap": gs_gap,
            "hapax_core3gram_closure_pct": f2["char3_core_closure_pct"],
            "hapax_type_pct": an["fp8"]["hapax_type_pct"],
            "heaps_beta": an["fp8"]["heaps_beta"],
            "n_novel_core3grams": f2["novel_hapax_char3_count"],
        }
        part2_cliff[name] = m
        print(
            f"  {name:30s}: h2={m['h2_all']:.2f} (C={m['h2_core']:.2f},H={m['h2_hapax']:.2f},d={m['raw_gap_hapax_minus_core']:+.2f}) | "
            f"LM(C={m['lm_h2_core']:.2f},H={m['lm_h2_hapax']:.2f},d={m['lm_gap']:+.2f}) | "
            f"GS(d={m['gs_gap']:+.2f}) | C3={m['hapax_core3gram_closure_pct']:5.1f}% B={m['heaps_beta']:.3f} Hpx={m['hapax_type_pct']:5.1f}% NovC3={m['n_novel_core3grams']:4d}"
        )

    summary = {
        "abc_smiles_raw_on_disk": False,
        "ms408_eva_dfa_states": part1_eva["MS408_StarsQ20_Real"]["min_dfa_states"],
        "timm_eva_dfa_states": part1_eva["ExtGen_TimmSchinner_Official"]["min_dfa_states"],
        "naibbe_eva_dfa_states": part1_eva["ExtGen_Greshko_Naibbe_Pliny"]["min_dfa_states"],
        "python_dfa_states": part1_eva["Real_Python_Code_Notation"]["min_dfa_states"],
        "unihan_dfa_states": part1_eva["Real_Unihan_Phonetic_Notation"]["min_dfa_states"],
        "latex_dfa_states": part1_eva["Real_LaTeX_Markup_Notation"]["min_dfa_states"],
        "ms408_paleo_dfa_states": part1_paleo["MS408_Q20_Paleo1Glyph"]["min_dfa_states"],
        "timm_paleo_dfa_states": part1_paleo["ExtGen_TimmSchinner_Paleo1G"]["min_dfa_states"],
        "naibbe_paleo_dfa_states": part1_paleo["ExtGen_Naibbe_Pliny_Paleo1G"]["min_dfa_states"],
        "ms408_h2_core_hapax": [
            part2_cliff["MS408_StarsQ20_Real"]["h2_all"],
            part2_cliff["MS408_StarsQ20_Real"]["h2_core"],
            part2_cliff["MS408_StarsQ20_Real"]["h2_hapax"],
        ],
        "timm_h2_core_hapax": [
            part2_cliff["ExtGen_TimmSchinner_Official"]["h2_all"],
            part2_cliff["ExtGen_TimmSchinner_Official"]["h2_core"],
            part2_cliff["ExtGen_TimmSchinner_Official"]["h2_hapax"],
        ],
        "naibbe_h2_core_hapax": [
            part2_cliff["ExtGen_Greshko_Naibbe_Pliny"]["h2_all"],
            part2_cliff["ExtGen_Greshko_Naibbe_Pliny"]["h2_core"],
            part2_cliff["ExtGen_Greshko_Naibbe_Pliny"]["h2_hapax"],
        ],
    }

    out = {
        "experiment": "Exp1122",
        "title": "Real Non-Linguistic Notation/Code & Official External Generators (Timm-Schinner, Greshko Naibbe) on Minimal DFA (Raw + Paleo 1-Glyph) & Core-vs-Hapax h2 Cliff",
        "provenance_audit_missing_raw_files": missing_raw_audit,
        "part1a_raw_eva_hist_minimal_dfa": part1_eva,
        "part1b_paleo_1glyph_hist_minimal_dfa": part1_paleo,
        "part2_w10291_core_vs_hapax_h2_cliff": part2_cliff,
        "summary": summary,
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_JSON.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp1122()
