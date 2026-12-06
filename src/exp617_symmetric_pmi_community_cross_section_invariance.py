#!/usr/bin/env python3
"""
Exp617: Symmetric Co-Occurrence Network `S` Community Structure & Cross-Section Invariance
Across MS 408 Currier-B (Balneo S2 vs Q20 Recipes S3 vs Herbal-B), with Blind Odd->Even
Spectral Bisection Validation.

Prior-check context (src/check_prior_experiments.py):
  - Directly follows Exp611 & Exp614, which proved MS 408 Currier-B's dominant symmetric PMI
    matrix S (63.8% of variance, Odd->Even r_S=+0.736) is intrinsic even after full allomorph collapse.
  - Tests whether S is:
      * a UNIVERSAL cross-section grammatical co-occurrence network (shared across Balneo S2,
        Q20 Recipes S3, and Herbal-B), OR
      * a section-specific topic bundle.
  - Fits a 2-community spectral bisection strictly on Odd folios (`v1` of `S_odd`), freezes
    the communities, and evaluates within-vs-between community `S` separation blindly on
    Even folios, Balneo, and Q20 (1,000x node-label permutation p-value).
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp604_external_top15_function_word_transition_network_qap_showdown import _build_top15_pmi_matrix
from exp610_external_pure_antisymmetric_directed_flow_qap_showdown import _decompose

OUT_JSON = ROOT / "results" / "exp617_symmetric_pmi_community_cross_section_invariance.json"


def _comm_gap(S: np.ndarray, labels: list[int]) -> float:
    k = S.shape[0]
    within, between = [], []
    for i in range(k):
        for j in range(i + 1, k):
            if labels[i] == labels[j]:
                within.append(S[i, j])
            else:
                between.append(S[i, j])
    return float(np.mean(within) - np.mean(between))


def _eval_frozen_comms(S: np.ndarray, labels: list[int], seed: int = 42) -> dict:
    obs = _comm_gap(S, labels)
    rng = random.Random(seed)
    nulls = []
    for _ in range(1000):
        lp = labels[:]
        rng.shuffle(lp)
        nulls.append(_comm_gap(S, lp))
    arr = np.array(nulls)
    z = (obs - arr.mean()) / max(arr.std(), 1e-9)
    p = (int(np.sum(arr >= obs)) + 1) / 1001.0
    return {
        "within_minus_between_S": round(obs, 4),
        "perm_z": round(float(z), 2),
        "perm_p_1000x": round(float(p), 4),
    }


def run_exp617() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_b = [[t.word for t in ln.tokens] for ln in lines_obj if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and str(ln.language) == "B"]
    ms_bal = [[t.word for t in ln.tokens] for ln in lines_obj if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and str(ln.language) == "B" and ln.section == "B"]
    ms_q20 = [[t.word for t in ln.tokens] for ln in lines_obj if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and str(ln.language) == "B" and ln.section == "S"]
    ms_hb = [[t.word for t in ln.tokens] for ln in lines_obj if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and str(ln.language) == "B" and ln.section == "H"]

    v15 = [w for w, _ in Counter(w for ws in ms_b for w in ws).most_common(15)]
    S_odd, A_odd, _ = _decompose(_build_top15_pmi_matrix(ms_b[0::2], v15))
    S_even, A_even, _ = _decompose(_build_top15_pmi_matrix(ms_b[1::2], v15))
    S_bal, A_bal, _ = _decompose(_build_top15_pmi_matrix(ms_bal, v15))
    S_q20, A_q20, _ = _decompose(_build_top15_pmi_matrix(ms_q20, v15))
    S_hb, A_hb, _ = _decompose(_build_top15_pmi_matrix(ms_hb, v15))

    iu = np.triu_indices(15, k=1)

    def _pair_corr(X: np.ndarray, Y: np.ndarray) -> dict:
        r, p = pearsonr(X[iu], Y[iu])
        return {"pearson_r": round(float(r), 4), "p": float(f"{p:.3e}")}

    cross_sec = {
        "Balneo_vs_Q20_S": _pair_corr(S_bal, S_q20),
        "Balneo_vs_Q20_A": _pair_corr(A_bal, A_q20),
        "Balneo_vs_HerbalB_S": _pair_corr(S_bal, S_hb),
        "Q20_vs_HerbalB_S": _pair_corr(S_q20, S_hb),
        "Odd_vs_Even_S": _pair_corr(S_odd, S_even),
        "Odd_vs_Even_A": _pair_corr(A_odd, A_even),
    }

    # Spectral bisection strictly on S_odd (top eigenvector)
    eigvals, eigvecs = np.linalg.eigh(S_odd)
    v1 = eigvecs[:, -1]
    labels = [1 if x >= 0 else 0 for x in v1]
    comm_plus = [v15[i] for i in range(15) if labels[i] == 1]
    comm_minus = [v15[i] for i in range(15) if labels[i] == 0]

    # Shuffled negative control for S_even
    rng = random.Random(42)
    ms_shuf_even = [rng.sample(ws, len(ws)) for ws in ms_b[1::2]]
    S_shuf, _, _ = _decompose(_build_top15_pmi_matrix(ms_shuf_even, v15))

    out = {
        "experiment": "Exp617: Symmetric Co-Occurrence Network `S` Community Structure & Cross-Section Invariance (Balneo S2 vs Q20 S3 vs Herbal-B)",
        "top15_vocab": v15,
        "cross_section_matrix_correlations": cross_sec,
        "odd_trained_spectral_communities": {
            "top_eigenvalue_S_odd": round(float(eigvals[-1]), 3),
            "community_A_pos": comm_plus,
            "community_B_neg": comm_minus,
        },
        "blind_community_separation_tests": {
            "Blind_Even_Currier_B": _eval_frozen_comms(S_even, labels, seed=11),
            "Balneo_Scribe2_Only": _eval_frozen_comms(S_bal, labels, seed=12),
            "Q20_Recipes_Scribe3_Only": _eval_frozen_comms(S_q20, labels, seed=13),
            "HerbalB_Only": _eval_frozen_comms(S_hb, labels, seed=14),
            "NegCtrl_Shuffled_Even": _eval_frozen_comms(S_shuf, labels, seed=15),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp617()
