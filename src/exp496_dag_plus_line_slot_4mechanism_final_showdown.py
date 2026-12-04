#!/usr/bin/env python3
"""
Exp496: 4-Gate Mechanism Showdown — Which Historical or Constructive Mechanism
Can Simultaneously Match MS 408 Core's Strict Word-Internal DAG + 1-Line Slot Grammar?

Evaluates 5 streams (matched N=20,000 words) against 4 simultaneous quantitative gates:
  Gate 1: Word-internal blind forward DAG compliance >= 75.0%
  Gate 2: Within-stem char bigram directional asymmetry KL >= 2.50 bits
  Gate 3: Top-50 stem line-position specialization std >= 0.075
  Gate 4: 100-word block lexical burstiness Fano >= 1.20

Tested mechanisms:
  1. MS408_DualPeeled_Core (Real Target)
  2. M1_Old_Italian_Abjad_Wrapped (natural consonantal abjad, wrapped prose)
  3. M2_Mandarin_Pinyin_Wrapped (authentic strict phonological DAG, wrapped prose)
  4. M3_Apicius_1Line_Recipe_Abjad (authentic 1-line Latin recipe records -> Abjad)
  5. M4_Constructive_DAG_Slot_Notation (formal sufficiency probe: 1-line 4-slot
     template + strict character DAG vocabulary + folio-level Zipfian topic burstiness)
"""
import json
import re
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel,
)
from exp489_compact_13to25_symbol_encoding_mechanisms_showdown import (
    _load_words, _load_pinyin, _abjad,
)
from exp493_150fig_milestone_abjad_vs_collapsed_syllabary_3gate_showdown import (
    _eval_3gates, _wrap_lines,
)
from exp494_core_stem_strict_char_dag_topological_order_audit import _eval_blind_dag

OUT_JSON = ROOT / "results" / "exp496_dag_plus_line_slot_4mechanism_final_showdown.json"


def _load_apicius_1line_abjad(n_target: int = 20000) -> list[list[list[str]]]:
    """Load authentic Apicius Latin recipes split into 1-line clauses and converted to Abjad."""
    data = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    words = data["corpora"]["Apicius_DeReCoquinaria_LibriI_III"]["words"]
    # Chunk into 9-word pseudo-recipe lines (each starting with recipe cadence)
    abj = _abjad(words)
    lines = _wrap_lines(abj, width=9)
    out = []
    tot = 0
    while tot < n_target:
        for ln in lines:
            out.append(ln)
            tot += len(ln)
            if tot >= n_target:
                break
    return out


def _generate_m4_dag_slot_notation(n_target: int = 20000, seed: int = 496) -> list[list[list[str]]]:
    """Formal sufficiency probe: 1-line 4-slot record + strict DAG words + folio topic burstiness."""
    rng = np.random.default_rng(seed)
    # 4 disjoint-bias vocabularies obeying one strict global char DAG: q < c < s < k < t < o < a < e < r < l < d < n
    dag = list("qcsktoaerldn")

    def _make_dag_vocab(n_words: int, char_weights: list[float]) -> list[list[str]]:
        p = np.array(char_weights, dtype=float)
        p /= p.sum()
        vocab = set()
        while len(vocab) < n_words:
            L = int(rng.choice([2, 3, 4], p=[0.48, 0.38, 0.14]))
            idxs = sorted(rng.choice(len(dag), size=L, replace=False, p=p))
            vocab.add(tuple(dag[i] for i in idxs))
        return [list(v) for v in sorted(vocab)]

    # 4 role pools with distinct character preferences (all obeying the SAME global DAG!)
    v_slot0 = _make_dag_vocab(90, [5, 4, 4, 3, 2, 4, 2, 3, 1, 1, 1, 1])  # early-line pool
    v_slot1 = _make_dag_vocab(160, [2, 3, 2, 4, 4, 4, 3, 4, 2, 2, 2, 1])  # mid-early pool
    v_slot2 = _make_dag_vocab(160, [1, 2, 2, 3, 3, 2, 4, 3, 4, 3, 3, 2])  # mid-late pool
    v_slot3 = _make_dag_vocab(90, [1, 1, 1, 2, 2, 1, 5, 2, 5, 5, 5, 4])   # late-line pool
    pools = [v_slot0, v_slot1, v_slot2, v_slot3]

    # Precompute Zipfian base probs per pool
    base_ps = []
    for pool in pools:
        rk = np.arange(1, len(pool) + 1, dtype=float)
        pr = rk ** -1.25
        base_ps.append(pr / pr.sum())

    lines = []
    tot = 0
    # Generate in 180-word "folios" where each folio boosts 12 topic stems (creating Fano burstiness!)
    while tot < n_target:
        # Folio-specific topic boost
        fol_ps = []
        for pid, pr in enumerate(base_ps):
            fp = pr.copy()
            boost_idx = rng.choice(len(fp), size=min(12, len(fp)), replace=False)
            fp[boost_idx] *= 5.5
            fp /= fp.sum()
            fol_ps.append(fp)
        for _ in range(20):  # ~20 lines per folio
            L = int(rng.choice([7, 8, 9, 10, 11], p=[0.15, 0.25, 0.30, 0.20, 0.10]))
            row = []
            for j in range(L):
                rel = j / (L - 1)
                slot = 0 if rel < 0.22 else (1 if rel < 0.50 else (2 if rel < 0.78 else 3))
                w_idx = int(rng.choice(len(pools[slot]), p=fol_ps[slot]))
                row.append(pools[slot][w_idx])
            lines.append(row)
            tot += L
            if tot >= n_target:
                break
    return lines


def _eval_4gates(lines: list[list[list[str]]], name: str) -> dict:
    g3 = _eval_3gates(lines, name)
    flat = [s for ln in lines for s in ln]
    mid = len(flat) // 2
    dag = _eval_blind_dag(flat[:mid], flat[mid:], name, n_perm=500)

    pass_g1 = dag["blind_forward_dag_pct"] >= 75.0
    pass_g2 = g3["gate3_char_bigram_asym_kl_bits"] >= 2.50
    pass_g3 = g3["gate1_top50_pos_std"] >= 0.075
    pass_g4 = g3["gate2_med_fano_burstiness"] >= 1.20
    n_pass = int(pass_g1) + int(pass_g2) + int(pass_g3) + int(pass_g4)

    return {
        "mechanism": name,
        "gate1_blind_dag_pct": dag["blind_forward_dag_pct"],
        "gate2_char_kl_asym_bits": g3["gate3_char_bigram_asym_kl_bits"],
        "gate3_top50_pos_std": g3["gate1_top50_pos_std"],
        "gate4_med_fano": g3["gate2_med_fano_burstiness"],
        "gates_passed": {
            "G1_DAG_ge_75pct": pass_g1,
            "G2_KL_ge_2_50b": pass_g2,
            "G3_PosStd_ge_0_075": pass_g3,
            "G4_Fano_ge_1_20": pass_g4,
        },
        "n_gates_passed_of_4": n_pass,
    }


def run_exp496() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_lines = []
    n_tok = 0
    N = 20000
    for ln in lines_obj:
        if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3:
            row = [list(_peel(t.word, ROT_PREFS, CLOSE_SUFS)) for t in ln.tokens]
            ms_lines.append(row)
            n_tok += len(row)
            if n_tok >= N:
                break

    ita = _load_words(ROOT / "data/corpora_compact/italian_old_words.txt", N)
    pin = _load_pinyin(ROOT / "data/corpora_compact/pinyin_mandarin.tsv", N)

    res = [
        _eval_4gates(ms_lines, "MS408_DualPeeled_Core"),
        _eval_4gates(_wrap_lines(_abjad(ita)), "M1_Old_Italian_Abjad_Wrapped"),
        _eval_4gates(_wrap_lines([list(w) for w in pin]), "M2_Mandarin_Pinyin_Wrapped"),
        _eval_4gates(_load_apicius_1line_abjad(N), "M3_Apicius_1Line_Recipe_Abjad"),
        _eval_4gates(_generate_m4_dag_slot_notation(N), "M4_Constructive_DAG_Slot_Notation"),
    ]

    out = {
        "experiment": "Exp496",
        "matched_N_words": N,
        "mechanisms": {r["mechanism"]: r for r in res},
        "summary_table": res,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp496 (4-Gate DAG + Line-Slot Showdown) saved to {OUT_JSON}")
    for r in res:
        print(f"  {r['mechanism']:34s}: {r['n_gates_passed_of_4']}/4 | DAG={r['gate1_blind_dag_pct']:5.1f}% | KL={r['gate2_char_kl_asym_bits']:.2f}b | PosStd={r['gate3_top50_pos_std']:.4f} | Fano={r['gate4_med_fano']:.3f}")
    return out


if __name__ == "__main__":
    run_exp496()
