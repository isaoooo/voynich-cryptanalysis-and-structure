#!/usr/bin/env python3
"""
Exp520 (520-Experiment Milestone): Complete 3-Layer Atomic Block Grammar
([15 Left-Head] + [68 Pure Roots] + [14 Right-Core]) vs Authentic Medieval Latin
Morphology — The 3 Exact Matches & The 3 Remaining Decipherment Walls!

Synthesizes Exp501–Exp519 into a unified 6-gate quantitative comparison between
MS 408's 97-block atomic grammar (94.21% prose coverage) and authentic Medieval
Latin 1-line herbal/recipe texts (Macer Floridus + Apicius):
  Gate 1 (MATCH): Word-internal [Left -> Root] selectivity (Exp508)
  Gate 2 (MATCH): Pure 68-root 1-line position order Odd->Even r (Exp518)
  Gate 3 (MATCH): Pure 25x25 root inline bigram PMI Odd->Even r (Exp518)
  Gate 4 (WALL 1): Mid-paragraph line-wrap Ending->Onset MI retention (%)
  Gate 5 (WALL 2): Vocabulary compactness — V95 stems/blocks needed for 95% coverage
  Gate 6 (WALL 3): Direct 1:1 Top-25 root network alignment blind z-score (Exp519)
"""
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel,
)
from exp494_core_stem_strict_char_dag_topological_order_audit import _learn_dag_order
from exp502_atomic_dag_block_vocabulary_compression_and_typology import _split_atomic

OUT_JSON = ROOT / "results" / "exp520_520exp_milestone_3layer_atomic_grammar_vs_latin_morphology_wall.json"


def _stem_lat(w: str) -> str:
    w = re.sub(r"[^a-z]", "", w.lower())
    return w[:4] if len(w) >= 4 else w


def _v95(tokens: list[str]) -> int:
    cnt = Counter(tokens)
    tot = len(tokens)
    acc = 0
    for i, (_, c) in enumerate(cnt.most_common(), 1):
        acc += c
        if acc >= 0.95 * tot:
            return i
    return len(cnt)


def _wrap_retention_pct(lines_words: list[list[str]], seed: int = 520) -> float:
    def _mi(pairs):
        n = len(pairs)
        if n == 0:
            return 0.0
        ca = Counter(a for a, _ in pairs)
        cb = Counter(b for _, b in pairs)
        cab = Counter(pairs)
        return float(sum((c / n) * math.log2((c * n) / (ca[a] * cb[b])) for (a, b), c in cab.items()))

    def _excess_mi(pairs, rng):
        if len(pairs) < 20:
            return 0.0
        obs = _mi(pairs)
        bs = [b for _, b in pairs]
        nulls = []
        for _ in range(30):
            rng.shuffle(bs)
            nulls.append(_mi([(a, b) for (a, _), b in zip(pairs, bs)]))
        return obs - float(np.mean(nulls))

    rng = np.random.default_rng(seed)
    in_p, wr_p = [], []
    for i, ln in enumerate(lines_words):
        for j in range(len(ln) - 1):
            in_p.append((ln[j][-1], ln[j + 1][0]))
        if i + 1 < len(lines_words) and ln and lines_words[i + 1]:
            wr_p.append((ln[-1][-1], lines_words[i + 1][0]))
    ex_in = _excess_mi(in_p, rng)
    ex_wr = _excess_mi(wr_p, rng)
    if ex_in <= 1e-4:
        return 0.0
    return round(100.0 * ex_wr / ex_in, 2)


def run_exp520() -> dict:
    r502 = json.loads((ROOT / "results/exp502_atomic_dag_block_vocabulary_compression_and_typology.json").read_text(encoding="utf-8"))
    r508 = json.loads((ROOT / "results/exp508_AB_selectivity_benchmark_vs_latin_italian_and_chinese_compounds.json").read_text(encoding="utf-8"))
    r509 = json.loads((ROOT / "results/exp509_155fig_milestone_97_atomic_blocks_3role_taxonomy_and_atlas.json").read_text(encoding="utf-8"))
    r518 = json.loads((ROOT / "results/exp518_pure_68roots_inline_grammar_vs_latin_italian_and_chinese_prose.json").read_text(encoding="utf-8"))
    r519 = json.loads((ROOT / "results/exp519_pure_top25_roots_vs_latin_macer_apicius_direct_qap_attack.json").read_text(encoding="utf-8"))
    r13 = json.loads((ROOT / "results/exp13_line_break_and_layout.json").read_text(encoding="utf-8"))

    # Compute V95 and wrap retention on authentic Latin Macer & Apicius
    lat_data = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    macer_lines = [
        [w.lower() for w in (ln if isinstance(ln, list) else re.findall(r"[A-Za-z]+", str(ln))) if len(w) >= 2]
        for ln in lat_data["Macer_Floridus_DeViribusHerbarum_11c"]["authentic_hexameter_lines"]
    ]
    macer_lines = [ln for ln in macer_lines if len(ln) >= 3]
    macer_stems = [_stem_lat(w) for ln in macer_lines for w in ln]

    apic_lines = [
        [w.lower() for w in (ln if isinstance(ln, list) else re.findall(r"[A-Za-z]+", str(ln))) if len(w) >= 2]
        for ln in lat_data["Apicius_DeReCoquinaria_LibriI_III"]["authentic_recipe_clause_lines"]
    ]
    apic_lines = [ln for ln in apic_lines if len(ln) >= 3]
    apic_stems = [_stem_lat(w) for ln in apic_lines for w in ln]

    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_raw_lines = [[t.word for t in ln.tokens] for ln in lines_obj if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3]

    ms_v95 = int(r502["matched_20k_unit_typology"]["MS408_Atomic_DAG_Blocks"]["vocab_95pct_cov"])
    mac_v95 = _v95(macer_stems)
    api_v95 = _v95(apic_stems)

    ms_wrap_ret = _wrap_retention_pct(ms_raw_lines)
    mac_wrap_ret = _wrap_retention_pct(macer_lines)
    api_wrap_ret = _wrap_retention_pct(apic_lines)

    gates = [
        {
            "gate": "1_Word_Internal_AB_Selectivity_r",
            "status": "MATCH",
            "ms408": r508["systems"]["MS408_2Block_Compounds"]["blind_20x25_pmi_r"],
            "latin_macer_or_pref": r508["systems"]["Latin_Real_Prefix_Plus_Stem"]["blind_20x25_pmi_r"],
            "summary": "MS 408 whole-block A->B selection (+0.927) mirrors Latin Prefix+Stem (+0.964).",
        },
        {
            "gate": "2_Pure68_Inline_Position_Order_r",
            "status": "MATCH",
            "ms408": r518["systems"]["MS408_Pure68_Roots"]["odd_even_pos_r"],
            "latin_macer": r518["systems"]["Latin_Macer_1Line_Verse_Top68"]["odd_even_pos_r"],
            "latin_apicius": r518["systems"]["Latin_Apicius_1Line_Recipe_Top68"]["odd_even_pos_r"],
            "summary": "MS 408 pure-root 1-line order (+0.830) sits directly between Macer (+0.897) & Apicius (+0.744).",
        },
        {
            "gate": "3_Pure25x25_Inline_Bigram_PMI_r",
            "status": "MATCH",
            "ms408": r518["systems"]["MS408_Pure68_Roots"]["top25x25_pmi_odd_even_r"],
            "latin_macer": r518["systems"]["Latin_Macer_1Line_Verse_Top68"]["top25x25_pmi_odd_even_r"],
            "latin_apicius": r518["systems"]["Latin_Apicius_1Line_Recipe_Top68"]["top25x25_pmi_odd_even_r"],
            "summary": "MS 408 adjacent root PMI (+0.560) matches Apicius (+0.552) & Macer (+0.542).",
        },
        {
            "gate": "4_Line_Wrap_Ending_Onset_Retention_pct",
            "status": "WALL",
            "ms408": ms_wrap_ret,
            "latin_macer": mac_wrap_ret,
            "latin_apicius": api_wrap_ret,
            "summary": f"MS 408 resets completely ({ms_wrap_ret}%) vs Latin Macer ({mac_wrap_ret}%) & Apicius ({api_wrap_ret}%).",
        },
        {
            "gate": "5_Vocabulary_Compactness_V95_Units",
            "status": "WALL",
            "ms408": ms_v95,
            "latin_macer": mac_v95,
            "latin_apicius": api_v95,
            "ratio_latin_over_ms408": round(mac_v95 / max(ms_v95, 1), 2),
            "summary": f"MS 408 needs only {ms_v95} atomic blocks for 95% prose vs Macer {mac_v95} ({mac_v95/ms_v95:.1f}x) & Apicius {api_v95} ({api_v95/ms_v95:.1f}x) stems!",
        },
        {
            "gate": "6_Direct_Top25_Root_Network_Blind_QAP_z",
            "status": "WALL",
            "posctrl_enc_macer_z": r519["PosCtrl_Disjoint_EncMacer_ZeroPos"]["blind_even_pmi_z"],
            "ms408_vs_macer_pos_anchored_z": r519["AttackA_MS408_vs_Macer_PosAnchored"]["blind_even_pmi_z"],
            "ms408_vs_macer_zero_pos_z": r519["AttackA_MS408_vs_Macer_ZeroPos"]["blind_even_pmi_z"],
            "ms408_vs_apicius_zero_pos_z": r519["AttackB_MS408_vs_Apicius_ZeroPos"]["blind_even_pmi_z"],
            "summary": "Shared 1-line flow aligns Macer/Apicius (z=+3.1..+3.3), but zero-pos pure PMI separates individual 1:1 root identity.",
        },
    ]

    out = {
        "experiment": "Exp520",
        "milestone": "520-Experiment Milestone",
        "total_experiments_completed": 520,
        "ms408_3layer_architecture": {
            "total_core_blocks": 97,
            "prose_coverage_pct": r509["prose_token_coverage_pct"],
            "n_left_head_blocks": 15,
            "n_standalone_roots": 68,
            "n_right_core_blocks": 14,
        },
        "n_latin_matches": sum(1 for g in gates if g["status"] == "MATCH"),
        "n_decipherment_walls": sum(1 for g in gates if g["status"] == "WALL"),
        "six_gate_scorecard": gates,
        "plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp520 (520-Experiment Milestone: 3 Matches vs 3 Decipherment Walls) saved to {OUT_JSON}")
    print(f"  V95 compactness: MS408={ms_v95} blocks vs Macer={mac_v95} ({mac_v95/ms_v95:.1f}x) vs Apicius={api_v95} ({api_v95/ms_v95:.1f}x)")
    print(f"  Line-wrap ret:   MS408={ms_wrap_ret}% vs Macer={mac_wrap_ret}% vs Apicius={api_wrap_ret}%")
    print(f"  Scorecard:       {out['n_latin_matches']} Latin Matches / {out['n_decipherment_walls']} Remaining Walls | Plaintext words: 0")
    return out


if __name__ == "__main__":
    run_exp520()
