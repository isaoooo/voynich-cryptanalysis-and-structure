#!/usr/bin/env python3
"""
Exp344: 100-FIGURE MILESTONE (`Fig. 100`, `v13.0.0`) — Full-Manuscript 21-Rule Unified
5-Slot Meaning Atlas Blind Odd->Even Consistency & Zero-Dictionary OOV Benchmark!

Evaluates Exp341's frozen 21-rule Unified 5-Slot Meaning Atlas
(`data/ms408_340exp_verified_5slot_meaning_atlas.csv`) across ALL 36,000+ tokens of MS 408:
  1. Part A — Blind Odd->Even Quire Replication Matrix (21 Atlas Rules x 5 Prose Sections = 105 cells):
     Computes exact Spearman r & p-value between Odd-Quire and blind Even-Quire rates across
     all 105 (rule x section) cells!
  2. Part B — Full-Manuscript 8-Section Structural Fingerprint Table:
     Summarizes every manuscript section (H_A, H_B, B, P, S, Z, A, C) on the 6 verified
     macro-meaning axes: Entity-Label (P:o), Fluid-Process (P:qo+S:edy), Pre-Solstice Warm (V:a),
     Post-Solstice Cold (V:e), Root-Heavy (G:t+RF:t), and Closer (S:m).
  3. Part C — Blind Even-Quire 100% OOV Token-Level Decoding Benchmark (trained strictly on Odd):
     Using ONLY the 21 verified atlas features (zero word dictionary!), measures blind Even-Quire
     OOV AUROC on:
       (i)  Line-Start vs. Line-End,
       (ii) Diagram Label (@L*) vs. Body Prose (@P),
       (iii) Currier-A Herbal vs. Currier-B Balneo/Recipes domain!
"""
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp344_100fig_milestone_full_manuscript_5slot_decoder_audit.json"


def _auroc(y_true: list[int], scores: list[float]) -> float:
    pairs = sorted(zip(scores, y_true), key=lambda x: x[0])
    n1 = sum(y_true)
    n0 = len(y_true) - n1
    if n1 == 0 or n0 == 0:
        return 0.5
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            if pairs[k][1] == 1:
                rank_sum += avg_rank
        i = j
    return float((rank_sum - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def run_exp344() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    with (ROOT / "data/ms408_340exp_verified_5slot_meaning_atlas.csv").open(encoding="utf-8") as f:
        atlas_feats = [row["feature_id"] for row in csv.DictReader(f)]
    af_set = set(atlas_feats)
    even_quires = {"B", "D", "F", "H", "J", "L", "N", "P", "R", "T"}

    # Collect Odd vs Even prose section x 21-rule counts + all-section profiles
    odd_sec_cnt = defaultdict(Counter)
    even_sec_cnt = defaultdict(Counter)
    odd_sec_n = Counter()
    even_sec_n = Counter()
    all_sec_cnt = defaultdict(Counter)
    all_sec_n = Counter()

    odd_vocab = set()
    # For blind OOV NB tasks
    # Task 1: Line-Start vs Line-End; Task 2: Label vs Prose; Task 3: H_A vs B+S
    t_odd = {1: {0: Counter(), 1: Counter()}, 2: {0: Counter(), 1: Counter()}, 3: {0: Counter(), 1: Counter()}}
    t_odd_n = {1: {0: 0, 1: 0}, 2: {0: 0, 1: 0}, 3: {0: 0, 1: 0}}
    even_tokens_for_oov = []

    for ln in lines_obj:
        m = fmeta.get(ln.folio, {})
        sec = m.get("I", "?")
        lang = m.get("L", "?")
        lt = str(ln.locus_type or "")
        is_even = str(ln.quire) in even_quires
        is_prose = "P" in lt
        is_label = "L" in lt
        skey = "H_A" if (sec == "H" and lang == "A") else ("H_B" if (sec == "H" and lang == "B") else sec)
        ws = [t.word for t in ln.tokens]
        L = len(ws)
        for j, w in enumerate(ws):
            fts = [ft for ft in _extract_5slots(w, sub_map) if ft in af_set]
            all_sec_n[skey] += 1
            for ft in fts:
                all_sec_cnt[skey][ft] += 1
            if is_prose and skey in ("H_A", "H_B", "B", "P", "S"):
                if is_even:
                    even_sec_n[skey] += 1
                    for ft in fts:
                        even_sec_cnt[skey][ft] += 1
                else:
                    odd_sec_n[skey] += 1
                    for ft in fts:
                        odd_sec_cnt[skey][ft] += 1
            if not is_even:
                odd_vocab.add(w)
                if is_prose and L >= 3 and (j == 0 or j == L - 1):
                    y1 = 1 if j == L - 1 else 0
                    t_odd_n[1][y1] += 1
                    for ft in fts:
                        t_odd[1][y1][ft] += 1
                if is_label or is_prose:
                    y2 = 1 if is_label else 0
                    t_odd_n[2][y2] += 1
                    for ft in fts:
                        t_odd[2][y2][ft] += 1
                if is_prose and skey in ("H_A", "B", "S"):
                    y3 = 1 if skey == "H_A" else 0
                    t_odd_n[3][y3] += 1
                    for ft in fts:
                        t_odd[3][y3][ft] += 1
            else:
                even_tokens_for_oov.append((w, fts, is_prose, is_label, skey, j, L))

    # Part A: Blind Odd->Even 105-cell (21 rules x 5 prose sections) correlation
    prose_secs = [s for s in ("H_A", "H_B", "B", "P", "S") if odd_sec_n[s] >= 50 and even_sec_n[s] >= 50]
    odd_vec, even_vec = [], []
    for s in prose_secs:
        for ft in atlas_feats:
            odd_vec.append(odd_sec_cnt[s][ft] / odd_sec_n[s])
            even_vec.append(even_sec_cnt[s][ft] / even_sec_n[s])
    r_oe, p_oe = spearmanr(odd_vec, even_vec)

    # Part B: 8-Section Structural Fingerprint Table
    sec_fingerprints = {}
    for sk in ("H_A", "H_B", "B", "P", "S", "Z", "A", "C"):
        n_s = max(1, all_sec_n[sk])
        c = all_sec_cnt[sk]
        sec_fingerprints[sk] = {
            "n_tokens": all_sec_n[sk],
            "entity_label_Po_pct": round(100.0 * c["P:o"] / n_s, 1),
            "fluid_proc_qo_edy_pct": round(100.0 * (c["P:qo"] + c["S:edy"]) / n_s, 1),
            "warm_Va_pct": round(100.0 * c["V:a"] / n_s, 1),
            "cold_Ve_pct": round(100.0 * c["V:e"] / n_s, 1),
            "root_heavy_t_pct": round(100.0 * (c["G:t"] + c["RF:t"]) / n_s, 1),
            "closer_Sm_pct": round(100.0 * c["S:m"] / n_s, 1),
        }

    # Part C: Blind Even-Quire 100% OOV NB AUROC using ONLY the 21 verified atlas features
    def _nb_score(task_id: int, fts: list[str]) -> float:
        s = 0.0
        n0 = t_odd_n[task_id][0] + 2.0
        n1 = t_odd_n[task_id][1] + 2.0
        for ft in fts:
            p1 = (t_odd[task_id][1][ft] + 1.0) / n1
            p0 = (t_odd[task_id][0][ft] + 1.0) / n0
            s += math.log(p1 / p0)
        return s

    y_oov = {1: [], 2: [], 3: []}
    s_oov = {1: [], 2: [], 3: []}
    for w, fts, is_prose, is_label, skey, j, L in even_tokens_for_oov:
        if w in odd_vocab:
            continue
        if is_prose and L >= 3 and (j == 0 or j == L - 1):
            y_oov[1].append(1 if j == L - 1 else 0)
            s_oov[1].append(_nb_score(1, fts))
        if is_label or is_prose:
            y_oov[2].append(1 if is_label else 0)
            s_oov[2].append(_nb_score(2, fts))
        if is_prose and skey in ("H_A", "B", "S"):
            y_oov[3].append(1 if skey == "H_A" else 0)
            s_oov[3].append(_nb_score(3, fts))

    oov_bench = {
        "task1_line_start_vs_end_oov": {"n_oov": len(y_oov[1]), "auroc": round(_auroc(y_oov[1], s_oov[1]), 4)},
        "task2_label_vs_prose_oov": {"n_oov": len(y_oov[2]), "auroc": round(_auroc(y_oov[2], s_oov[2]), 4)},
        "task3_herbalA_vs_currierB_oov": {"n_oov": len(y_oov[3]), "auroc": round(_auroc(y_oov[3], s_oov[3]), 4)},
    }

    out = {
        "experiment": "Exp344_100Fig_Milestone_Full_Manuscript_5Slot_Decoder_Audit",
        "n_atlas_rules": len(atlas_feats),
        "partA_blind_odd_to_even_replication": {
            "prose_sections_tested": prose_secs,
            "n_cells": len(odd_vec),
            "spearman_r": round(float(r_oe), 4),
            "p": float(p_oe),
        },
        "partB_8section_structural_fingerprints": sec_fingerprints,
        "partC_blind_even_100pct_oov_benchmark": oov_bench,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON.relative_to(ROOT)}")
    print(f"\n=== PART A: BLIND ODD->EVEN REPLICATION ({len(odd_vec)} cells across {prose_secs}) ===")
    print(f"  Spearman r = {r_oe:+.4f} (p = {p_oe:.2e})")
    print("\n=== PART B: 8-SECTION 5-SLOT STRUCTURAL FINGERPRINTS ===")
    for sk, v in sec_fingerprints.items():
        print(f"  {sk:3s} (n={v['n_tokens']:5d}): Label(o)={v['entity_label_Po_pct']:4.1f}% | Fluid(qo+edy)={v['fluid_proc_qo_edy_pct']:4.1f}% | Warm(a)={v['warm_Va_pct']:4.1f}% | Cold(e)={v['cold_Ve_pct']:4.1f}% | Root(t)={v['root_heavy_t_pct']:4.1f}% | Closer(m)={v['closer_Sm_pct']:3.1f}%")
    print("\n=== PART C: BLIND EVEN-QUIRE 100% OOV DECODING (21 ATLAS FEATURES ONLY) ===")
    for k, v in oov_bench.items():
        print(f"  {k:32s} (n={v['n_oov']:4d}): AUROC = {v['auroc']:.4f}")
    return out


if __name__ == "__main__":
    run_exp344()
