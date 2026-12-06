#!/usr/bin/env python3
"""
Exp616 (External Decipherment Confrontation / 勝負手):
3D `(Antisymmetry %, r_S, r_A)` Convergence Showdown — Authentic Latin `Apicius` Recipes &
`Celsus` Prose Under Controlled `1 -> 2` Random Homophonic vs Locally Sticky Register-Allomorph
Splitting vs MS 408 Currier-B.

Prior-check context (src/check_prior_experiments.py):
  - Directly tests the mechanistic hypothesis from Exp613 (where `#1 Latin Apicius Recipes`
    ranked closest to MS 408 at dist=0.704 with A=43.8%, r_S=0.61 > r_A=0.47, and `Greshko
    Naibbe` homophonic cipher matched A=39.5% but had weaker r_S=0.45).
  - Applies two distinct 1->2 splitting mechanisms to the Top-k words (k=5, 10, 15) of authentic
    `Latin Apicius` and `Latin Celsus` (10 seeds each):
      * Mode A (`Random_Homophonic_50_50`): independent coin flip per token (Naibbe-like)
      * Mode B (`Sticky_Register_Allomorph`, stay_prob=0.85): locally persistent variant choice
        within a folio/passage (scribal/register allomorphy like `qokeedy/qokedy`!).
  - Evaluates exact 3D Euclidean convergence onto MS 408 Currier-B `(A=38.21%, r_S=0.693, r_A=0.589)`.
"""
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp604_external_top15_function_word_transition_network_qap_showdown import (
    _build_top15_pmi_matrix,
    _chunk_words,
)
from exp610_external_pure_antisymmetric_directed_flow_qap_showdown import _decompose

OUT_JSON = ROOT / "results" / "exp616_external_apicius_celsus_homophonic_split_3d_convergence_showdown.json"


def _metrics(lines: list[list[str]]) -> tuple[float, float, float]:
    vocab = [w for w, _ in Counter(w for ws in lines for w in ws).most_common(15)]
    _, _, fa = _decompose(_build_top15_pmi_matrix(lines, vocab))
    odd, even = lines[0::2], lines[1::2]
    So, Ao, _ = _decompose(_build_top15_pmi_matrix(odd, vocab))
    Se, Ae, _ = _decompose(_build_top15_pmi_matrix(even, vocab))
    iu = np.triu_indices(len(vocab), k=1)
    r_s = float(pearsonr(So[iu], Se[iu])[0])
    r_a = float(pearsonr(Ao[iu], Ae[iu])[0])
    return 100.0 * fa, r_s, r_a


def _split_corpus(lines: list[list[str]], top_k: int, sticky_p: float, seed: int) -> list[list[str]]:
    if top_k == 0:
        return lines
    rng = random.Random(seed)
    targets = {w for w, _ in Counter(w for ws in lines for w in ws).most_common(top_k)}
    state = {w: rng.randint(0, 1) for w in targets}
    out = []
    for ws in lines:
        nws = []
        for w in ws:
            if w in targets:
                if sticky_p <= 0.5:
                    st = rng.randint(0, 1)
                else:
                    if rng.random() > sticky_p:
                        state[w] = 1 - state[w]
                    st = state[w]
                nws.append(f"{w}_{st}")
            else:
                nws.append(w)
        out.append(nws)
    return out


def _dist3d(a: float, rs: float, ra: float, ref: tuple[float, float, float]) -> float:
    return float(np.sqrt(((a - ref[0]) / 10.0) ** 2 + ((rs - ref[1]) / 0.2) ** 2 + ((ra - ref[2]) / 0.2) ** 2))


def run_exp616() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_b = [[t.word for t in ln.tokens] for ln in lines_obj if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and str(ln.language) == "B"][:2200]
    ms_ref = _metrics(ms_b)

    lat_data = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text())["corpora"]
    ap_l = _chunk_words([w.lower() for w in lat_data["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha()], 9)
    ce_w = [w.lower() for w in re.findall(r"[A-Za-z]+", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text())]
    ce_l = _chunk_words(ce_w, 9)[:2200]

    rows = []
    for cname, clines in [("Latin_Apicius_Recipes", ap_l), ("Latin_Celsus_Prose", ce_l)]:
        for mode, sp in [("Baseline_Raw", 0.0), ("Random_Homophonic_50_50", 0.5), ("Sticky_Register_Allomorph_085", 0.85)]:
            ks = [0] if mode == "Baseline_Raw" else [5, 10, 15]
            for k in ks:
                n_seeds = 1 if k == 0 else 10
                vals = [_metrics(_split_corpus(clines, k, sp, seed=100 + s)) for s in range(n_seeds)]
                ma = float(np.mean([v[0] for v in vals]))
                mrs = float(np.mean([v[1] for v in vals]))
                mra = float(np.mean([v[2] for v in vals]))
                d3 = _dist3d(ma, mrs, mra, ms_ref)
                rows.append({
                    "corpus": cname,
                    "mode": mode,
                    "top_k_split": k,
                    "mean_antisym_pct": round(ma, 2),
                    "mean_odd_even_S_r": round(mrs, 4),
                    "mean_odd_even_A_r": round(mra, 4),
                    "dist_3d_to_ms408": round(d3, 3),
                })

    ranked = sorted(rows, key=lambda x: x["dist_3d_to_ms408"])
    out = {
        "experiment": "Exp616 (External Decipherment Confrontation): 3D Convergence of Latin Apicius & Celsus Under Random Homophonic vs Sticky Register-Allomorph Splitting",
        "ms408_currier_b_target": {
            "antisym_var_pct": round(ms_ref[0], 2),
            "odd_even_S_r": round(ms_ref[1], 4),
            "odd_even_A_r": round(ms_ref[2], 4),
        },
        "all_conditions": rows,
        "top5_closest_to_ms408_3d": ranked[:5],
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp616()
