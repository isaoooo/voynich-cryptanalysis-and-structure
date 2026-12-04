#!/usr/bin/env python3
"""
Exp436: Line-Level Rhythm & Clause Structure — Is a Q20 / Balneo Line a Periodic Repeating List
or a Free-Form Prose Sentence? (Direct Benchmark vs. Authentic Latin Apicius & Macer Floridus).

Measures across physical lines of Q20 Recipes (f103r-f116r) and Balneo (f75r-f84v) vs.
line-length-matched authentic Latin recipes (Apicius) & Latin herbal verse (Macer Floridus):
  1. Inter-event spacing CV (std / mean gap) for P:qo, S:edy, and MAT inside lines:
       - CV < 1.0 : rhythmic / anti-clustered / evenly spaced (structured list or alternating slots)
       - CV ~ 1.0 : random Poisson / memoryless
       - CV > 1.0 : bursty / clustered (runs of same class)
     Tested against 1,000x within-line shuffled null!
  2. Within-line lag-1..lag-4 autocorrelation of P:qo and S:edy (does P:qo oscillate every 2 or 3 words,
     or clump at lag-1?).
"""
import json
import random
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots
from exp433_q20_microsyntax_vs_medieval_latin_apicius_word_order import _lat_role

OUT_JSON = ROOT / "results" / "exp436_q20_line_clause_repetition_list_vs_prose_vs_latin.json"


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _spacing_and_lags(bin_lines: list[list[int]]) -> dict:
    gaps = []
    lag_num = [0.0] * 4
    lag_den = [0] * 4
    for seq in bin_lines:
        pos = [i for i, v in enumerate(seq) if v == 1]
        for i in range(len(pos) - 1):
            gaps.append(pos[i + 1] - pos[i])
        L = len(seq)
        for lag in range(1, 5):
            if L > lag:
                for i in range(L - lag):
                    lag_num[lag - 1] += seq[i] * seq[i + lag]
                    lag_den[lag - 1] += 1
    p_base = sum(sum(s) for s in bin_lines) / max(sum(len(s) for s in bin_lines), 1)
    mean_g = float(np.mean(gaps)) if gaps else 0.0
    cv_g = float(np.std(gaps) / mean_g) if mean_g > 1e-9 else 0.0
    # Normalized lag lift: P(x_i=1 & x_{i+k}=1) / p_base^2
    lifts = [round((lag_num[k] / max(lag_den[k], 1)) / max(p_base * p_base, 1e-9), 3) for k in range(4)]
    return {"rate": round(p_base, 4), "mean_gap": round(mean_g, 3), "gap_cv": round(cv_g, 4), "lag1_to_4_lift": lifts}


def _eval_stream(bin_lines: list[list[int]], seed: int) -> dict:
    obs = _spacing_and_lags(bin_lines)
    rng = random.Random(seed)
    null_cv = []
    null_l1 = []
    null_l2 = []
    for _ in range(1000):
        sh = []
        for s in bin_lines:
            s2 = list(s)
            rng.shuffle(s2)
            sh.append(s2)
        st = _spacing_and_lags(sh)
        null_cv.append(st["gap_cv"])
        null_l1.append(st["lag1_to_4_lift"][0])
        null_l2.append(st["lag1_to_4_lift"][1])
    p_cv_gt = (1 + sum(x >= obs["gap_cv"] - 1e-12 for x in null_cv)) / 1001.0
    p_cv_lt = (1 + sum(x <= obs["gap_cv"] + 1e-12 for x in null_cv)) / 1001.0
    p_l1_gt = (1 + sum(x >= obs["lag1_to_4_lift"][0] - 1e-12 for x in null_l1)) / 1001.0
    p_l2_gt = (1 + sum(x >= obs["lag1_to_4_lift"][1] - 1e-12 for x in null_l2)) / 1001.0
    obs["null_gap_cv"] = round(float(np.mean(null_cv)), 4)
    obs["cv_perm_p_gt_clustered"] = round(float(p_cv_gt), 4)
    obs["cv_perm_p_lt_rhythmic"] = round(float(p_cv_lt), 4)
    obs["lag1_null_lift"] = round(float(np.mean(null_l1)), 3)
    obs["lag1_perm_p_gt"] = round(float(p_l1_gt), 4)
    obs["lag2_null_lift"] = round(float(np.mean(null_l2)), 3)
    obs["lag2_perm_p_gt"] = round(float(p_l2_gt), 4)
    return obs


def run_exp436() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    lf_set = set()
    q20_ws, bal_ws = [], []
    for ln in lines_obj:
        fn = _fnum(ln.folio)
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        if 88 <= fn <= 102 and "Lf" in lt:
            lf_set.update(ws)
        elif "P" in lt and len(ws) >= 6:
            if 103 <= fn <= 116:
                q20_ws.append(ws)
            elif 75 <= fn <= 84:
                bal_ws.append(ws)

    def _mk_bin(wlines: list[list[str]], target: str) -> list[list[int]]:
        out = []
        for ws in wlines:
            row = []
            for w in ws:
                p, g, v, rf, s = _extract_5slots(w, sub_map)
                if target == "QO":
                    row.append(1 if p == "P:qo" else 0)
                elif target == "EDY":
                    row.append(1 if (p != "P:qo" and s == "S:edy") else 0)
                elif target == "MAT":
                    row.append(1 if (p != "P:qo" and s not in ("S:edy", "S:ey") and ((w in lf_set) or s in ("S:ar", "S:al"))) else 0)
            out.append(row)
        return out

    # Authentic Latin Apicius positive control (10-word lines)
    lat_db = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    apic_w = [w.lower() for w in lat_db["corpora"]["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha()]
    apic_lines = [apic_w[i:i + 10] for i in range(0, len(apic_w) - 9, 10)]
    apic_noun = [[1 if _lat_role(w) == 3 else 0 for w in ws] for ws in apic_lines]
    apic_verb = [[1 if _lat_role(w) == 1 else 0 for w in ws] for ws in apic_lines]
    apic_prep = [[1 if _lat_role(w) == 0 else 0 for w in ws] for ws in apic_lines]

    res = {
        "experiment": "Exp436",
        "Q20_P_qo": _eval_stream(_mk_bin(q20_ws, "QO"), seed=4361),
        "Q20_S_edy": _eval_stream(_mk_bin(q20_ws, "EDY"), seed=4362),
        "Q20_MAT": _eval_stream(_mk_bin(q20_ws, "MAT"), seed=4363),
        "Balneo_P_qo": _eval_stream(_mk_bin(bal_ws, "QO"), seed=4364),
        "Balneo_S_edy": _eval_stream(_mk_bin(bal_ws, "EDY"), seed=4365),
        "Apicius_NOUN": _eval_stream(apic_noun, seed=4366),
        "Apicius_VERB": _eval_stream(apic_verb, seed=4367),
        "Apicius_PREP": _eval_stream(apic_prep, seed=4368),
    }
    OUT_JSON.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp436 (Line Rhythm & Autocorrelation: List vs Prose vs Latin Apicius) saved to {OUT_JSON}")
    for k, v in res.items():
        if k == "experiment":
            continue
        print(f"  {k:14s}: gap={v['mean_gap']:.2f} | CV={v['gap_cv']:.3f} vs null {v['null_gap_cv']:.3f} (p_clust={v['cv_perm_p_gt_clustered']:.4f}, p_rhy={v['cv_perm_p_lt_rhythmic']:.4f}) | lag1..4={v['lag1_to_4_lift']} (L1 p={v['lag1_perm_p_gt']:.4f}, L2 p={v['lag2_perm_p_gt']:.4f})")
    return res


if __name__ == "__main__":
    run_exp436()
