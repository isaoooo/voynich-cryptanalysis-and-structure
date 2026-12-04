#!/usr/bin/env python3
"""
Exp482: Torture-Testing Exp480's Abjad-Latin QAP Signal (z=+3.22, p=0.002) —
Does It Survive Zero-Diagonal, Double-Centering (Removing All Hub/Degree Marginals!),
and Pure Directional Order (Skew-Symmetric M - M^T)?

Evaluates BOTH Positive Control (4-quarter disjoint Encrypted Abjad Latin) AND
Real MS 408 Core Stems vs. Consonantal Abjad Latin Celsus under 4 matrix transforms:
  1. Raw_Standardized_PMI (reproducing Exp480)
  2. Zero_Diagonal_PMI (eliminates all self-repetition diagonal bias)
  3. Double_Centered_Zero_Diag (eliminates ALL row/col degree/hub marginals + diagonal!)
  4. Skew_Symmetric_Directional (M - M^T: tests ONLY pure left-to-right word order!)
"""
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp480_480exp_milestone_abjad_latin_vs_ms408_core_stems_qap_attack import (
    _abjad, _pmi_matrix, _eval_holdout_qap,
)

OUT_JSON = ROOT / "results" / "exp482_abjad_latin_qap_double_centered_zero_diagonal_torture_test.json"


def _transform(M: np.ndarray, mode: str) -> np.ndarray:
    A = M.copy()
    if mode == "Raw_Standardized_PMI":
        pass
    elif mode == "Zero_Diagonal_PMI":
        np.fill_diagonal(A, 0.0)
    elif mode == "Double_Centered_Zero_Diag":
        np.fill_diagonal(A, 0.0)
        A = A - A.mean(axis=1, keepdims=True) - A.mean(axis=0, keepdims=True) + A.mean()
        np.fill_diagonal(A, 0.0)
    elif mode == "Skew_Symmetric_Directional":
        A = A - A.T
        np.fill_diagonal(A, 0.0)
    std = float(A.std())
    return (A - float(A.mean())) / (std if std > 1e-9 else 1.0)


def run_exp482() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_odd, ms_even = [], []
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3:
            continue
        ps = [_peel(t.word, ROT_PREFS, CLOSE_SUFS) for t in ln.tokens]
        if _fnum(ln.folio) % 2 == 1:
            ms_odd.extend(ps)
        else:
            ms_even.extend(ps)
    ms_top30 = [w for w, _ in Counter(ms_odd + ms_even).most_common(30)]
    M_ms_odd = _pmi_matrix(ms_odd, ms_top30)
    M_ms_even = _pmi_matrix(ms_even, ms_top30)

    celsus_raw = [w.lower() for w in re.findall(r"[A-Za-z]{2,}", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8", errors="ignore"))][:24000]
    abj_all = [_abjad(w) for w in celsus_raw]
    abj_top30 = [w for w, _ in Counter(abj_all).most_common(30)]
    M_abj_h1 = _pmi_matrix(abj_all[:12000], abj_top30)
    M_abj_h2 = _pmi_matrix(abj_all[12000:], abj_top30)

    # 4 disjoint quarters for Positive Control
    M_q1 = _pmi_matrix(abj_all[:6000], abj_top30)
    M_q2 = _pmi_matrix(abj_all[6000:12000], abj_top30)
    M_q3 = _pmi_matrix(abj_all[12000:18000], abj_top30)
    M_q4 = _pmi_matrix(abj_all[18000:24000], abj_top30)
    rng_sc = random.Random(4820)
    secret = list(range(30))
    rng_sc.shuffle(secret)

    modes = ["Raw_Standardized_PMI", "Zero_Diagonal_PMI", "Double_Centered_Zero_Diag", "Skew_Symmetric_Directional"]
    pos_out = {}
    real_out = {}
    for idx, mode in enumerate(modes):
        A_p1 = _transform(M_q1, mode)[np.ix_(secret, secret)]
        A_p3 = _transform(M_q3, mode)[np.ix_(secret, secret)]
        B_p2 = _transform(M_q2, mode)
        B_p4 = _transform(M_q4, mode)
        pos_out[mode] = _eval_holdout_qap(A_p1, A_p3, B_p2, B_p4, seed=4821 + idx, true_perm=secret)

        real_out[mode] = _eval_holdout_qap(
            _transform(M_ms_odd, mode),
            _transform(M_ms_even, mode),
            _transform(M_abj_h1, mode),
            _transform(M_abj_h2, mode),
            seed=4831 + idx,
        )

    result = {
        "experiment": "Exp482",
        "PosCtrl_Encrypted_Abjad_Latin": pos_out,
        "Real_MS408_Core_vs_Abjad_Latin": real_out,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp482 (Torture Test of Abjad-Latin QAP Signal) saved to {OUT_JSON}")
    for mode in modes:
        p = pos_out[mode]
        r = real_out[mode]
        print(f"  {mode:28s} | PosCtrl: z={p['holdout_z']:+5.2f} (p={p['holdout_perm_p']:.4f}, Top1={p['exact_top1_recovery_pct']:4.1f}%) | MS408: r={r['blind_holdout_corr']:+.4f} (z={r['holdout_z']:+5.2f}, p={r['holdout_perm_p']:.4f})")
    return result


if __name__ == "__main__":
    run_exp482()
