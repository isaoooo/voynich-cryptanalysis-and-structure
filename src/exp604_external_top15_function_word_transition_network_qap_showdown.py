#!/usr/bin/env python3
"""
Exp604 (External Decipherment Confrontation / 勝負手):
Top-15 Closed-Class Function-Word Directed Transition Network QAP Showdown —
MS 408 Currier-B vs Authentic Medieval Latin (Celsus, Apicius, Macer) & Old Italian
with Strict Exp568A Safeguard Controls (Encrypted-Latin Positive Control + Shuffled Negative Controls).

Prior-check context (src/check_prior_experiments.py):
  - Implements 100% of Exp568A's methodological safeguards:
      1. 15x15 directed bigram log-PMI matrix (210 off-diagonal cells — 7x larger than Exp565's 6x6!)
      2. Strict zero-diagonal + iterative double-centering (removes all marginal row/column frequency
         hierarchies that caused Exp565's 6x6 mirage!)
      3. Strict Blind Odd->Even protocol: QAP node bijection is optimized strictly on Odd halves
         (simulated annealing / 2-opt, 15 restarts), frozen, and evaluated on BLIND EVEN halves
         with 1,000x random node permutation p-value.
      4. Mandatory Positive Control (`Encrypted_Celsus` vs `Celsus`: MUST PASS!) AND Mandatory
         Shuffled Negative Controls (`MS408` vs `Shuffled_OldItalian` and `Shuffled_MS408` vs
         `Latin_Celsus`: MUST FAIL / stay near 0!).
"""
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff

OUT_JSON = ROOT / "results" / "exp604_external_top15_function_word_transition_network_qap_showdown.json"


def _chunk_words(words: list[str], line_len: int = 9) -> list[list[str]]:
    return [words[i:i + line_len] for i in range(0, len(words) - line_len + 1, line_len)]


def _double_center_zero_diag(M: np.ndarray, n_iter: int = 12) -> np.ndarray:
    A = M.copy().astype(float)
    np.fill_diagonal(A, 0.0)
    k = A.shape[0]
    mask = ~np.eye(k, dtype=bool)
    for _ in range(n_iter):
        # Row mean over off-diagonal
        rm = A.sum(axis=1, keepdims=True) / (k - 1)
        A = np.where(mask, A - rm, 0.0)
        cm = A.sum(axis=0, keepdims=True) / (k - 1)
        A = np.where(mask, A - cm, 0.0)
    # Standardize off-diagonal entries to mean 0, std 1
    vals = A[mask]
    sd = vals.std()
    if sd > 1e-9:
        A = np.where(mask, (A - vals.mean()) / sd, 0.0)
    return A


def _build_top15_pmi_matrix(lines: list[list[str]], vocab15: list[str]) -> np.ndarray:
    idx = {w: i for i, w in enumerate(vocab15)}
    k = len(vocab15)
    C = np.zeros((k, k), dtype=float)
    uni = np.zeros(k, dtype=float)
    tot_bg = 0.0
    tot_uni = 0.0
    for ws in lines:
        for i, w in enumerate(ws):
            tot_uni += 1.0
            if w in idx:
                uni[idx[w]] += 1.0
            if i + 1 < len(ws):
                tot_bg += 1.0
                if w in idx and ws[i + 1] in idx:
                    C[idx[w], idx[ws[i + 1]]] += 1.0
    # Smooth lightly with 0.5 and compute log2 PMI
    M = np.zeros((k, k), dtype=float)
    for i in range(k):
        for j in range(k):
            if i == j:
                continue
            p_ij = (C[i, j] + 0.5) / (tot_bg + 0.5 * k * k)
            p_i = (uni[i] + 0.5) / (tot_uni + 0.5 * k)
            p_j = (uni[j] + 0.5) / (tot_uni + 0.5 * k)
            M[i, j] = math.log2(p_ij / max(p_i * p_j, 1e-12))
    return _double_center_zero_diag(M)


def _offdiag_corr(A: np.ndarray, B: np.ndarray, perm: list[int]) -> float:
    Bp = B[np.ix_(perm, perm)]
    k = A.shape[0]
    mask = ~np.eye(k, dtype=bool)
    a = A[mask]
    b = Bp[mask]
    if a.std() < 1e-9 or b.std() < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (len(a) * a.std() * b.std()))


def _qap_2opt(A: np.ndarray, B: np.ndarray, n_restarts: int = 18, seed: int = 42) -> tuple[list[int], float]:
    rng = random.Random(seed)
    k = A.shape[0]
    best_p = list(range(k))
    best_s = -1e9
    for _ in range(n_restarts):
        p = list(range(k))
        rng.shuffle(p)
        cur = _offdiag_corr(A, B, p)
        improved = True
        while improved:
            improved = False
            for i in range(k):
                for j in range(i + 1, k):
                    p[i], p[j] = p[j], p[i]
                    sc = _offdiag_corr(A, B, p)
                    if sc > cur + 1e-6:
                        cur = sc
                        improved = True
                    else:
                        p[i], p[j] = p[j], p[i]
        if cur > best_s:
            best_s = cur
            best_p = p[:]
    return best_p, best_s


def _eval_pair(src_odd, src_even, tgt_odd, tgt_even, v_src, v_tgt, label: str, n_perm: int = 1000, seed: int = 42) -> dict:
    Ao = _build_top15_pmi_matrix(src_odd, v_src)
    Ae = _build_top15_pmi_matrix(src_even, v_src)
    Bo = _build_top15_pmi_matrix(tgt_odd, v_tgt)
    Be = _build_top15_pmi_matrix(tgt_even, v_tgt)

    # Self-consistency of source and target (Odd vs Even, identity perm)
    ident = list(range(len(v_src)))
    src_self_r = _offdiag_corr(Ao, Ae, ident)
    tgt_self_r = _offdiag_corr(Bo, Be, ident)

    # Fit QAP strictly on Odd halves
    best_perm, odd_r = _qap_2opt(Ao, Bo, n_restarts=18, seed=seed)
    # Evaluate strictly on BLIND EVEN halves
    even_r = _offdiag_corr(Ae, Be, best_perm)

    rng = random.Random(seed + 100)
    nulls = []
    p = list(range(len(v_src)))
    for _ in range(n_perm):
        rng.shuffle(p)
        nulls.append(_offdiag_corr(Ae, Be, p))
    null_mu = float(np.mean(nulls))
    null_sd = float(np.std(nulls))
    z_even = (even_r - null_mu) / max(null_sd, 1e-9)
    p_even = (sum(1 for x in nulls if x >= even_r) + 1) / (n_perm + 1)

    return {
        "label": label,
        "src_odd_even_self_r": round(src_self_r, 4),
        "tgt_odd_even_self_r": round(tgt_self_r, 4),
        "odd_fit_qap_r": round(odd_r, 4),
        "blind_even_qap_r": round(even_r, 4),
        "blind_even_z": round(z_even, 2),
        "blind_even_perm_p": round(float(p_even), 4),
        "top5_aligned_pairs": [[v_src[i], v_tgt[best_perm[i]]] for i in range(5)],
    }


def run_exp604() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_b = [
        [t.word for t in ln.tokens]
        for ln in lines_obj
        if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and str(ln.language) == "B"
    ]
    ms_odd, ms_even = ms_b[0::2], ms_b[1::2]
    v_ms = [w for w, _ in Counter(w for ws in ms_b for w in ws).most_common(15)]

    rng = random.Random(42)
    ms_shuf = [rng.sample(ws, len(ws)) for ws in ms_b]
    ms_shuf_o, ms_shuf_e = ms_shuf[0::2], ms_shuf[1::2]

    lat_data = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text())
    ap_w = [w.lower() for w in lat_data["corpora"]["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha()]
    mc_w = [w.lower() for w in lat_data["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha()]
    ce_w = [w.lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text().split() if w.isalpha()]
    it_w = [w.lower() for w in (ROOT / "data/corpora_compact/italian_old_words.txt").read_text().split() if w.isalpha()]

    ce_l = _chunk_words(ce_w, 9)
    ap_l = _chunk_words(ap_w, 9)
    mc_l = _chunk_words(mc_w, 7)
    it_l = _chunk_words(it_w, 9)
    it_shuf = [rng.sample(ws, len(ws)) for ws in it_l]

    v_ce = [w for w, _ in Counter(ce_w).most_common(15)]
    v_ap = [w for w, _ in Counter(ap_w).most_common(15)]
    v_mc = [w for w, _ in Counter(mc_w).most_common(15)]
    v_it = [w for w, _ in Counter(it_w).most_common(15)]

    # Positive Control: Bijective-encrypted Celsus (first half vs second half, with secret permutation!)
    # Split Celsus into 4 interleaved quarters: Q0/Q2 = "encrypted source" Odd/Even; Q1/Q3 = "target" Odd/Even
    ce_q0, ce_q1, ce_q2, ce_q3 = ce_l[0::4], ce_l[1::4], ce_l[2::4], ce_l[3::4]
    enc_perm = list(range(15))
    rng.shuffle(enc_perm)
    v_ce_enc = [v_ce[i] for i in enc_perm]

    results = [
        _eval_pair(ce_q0, ce_q2, ce_q1, ce_q3, v_ce_enc, v_ce, "PosCtrl_Encrypted_Celsus_vs_Celsus", seed=1),
        _eval_pair(ms_odd, ms_even, ce_l[0::2], ce_l[1::2], v_ms, v_ce, "MS408_CurrierB_vs_Latin_Celsus", seed=2),
        _eval_pair(ms_odd, ms_even, ap_l[0::2], ap_l[1::2], v_ms, v_ap, "MS408_CurrierB_vs_Latin_Apicius", seed=3),
        _eval_pair(ms_odd, ms_even, mc_l[0::2], mc_l[1::2], v_ms, v_mc, "MS408_CurrierB_vs_Latin_Macer", seed=4),
        _eval_pair(ms_odd, ms_even, it_l[0::2], it_l[1::2], v_ms, v_it, "MS408_CurrierB_vs_Old_Italian", seed=5),
        _eval_pair(ms_odd, ms_even, it_shuf[0::2], it_shuf[1::2], v_ms, v_it, "NegCtrl1_MS408_vs_Shuffled_OldItalian", seed=6),
        _eval_pair(ms_shuf_o, ms_shuf_e, ce_l[0::2], ce_l[1::2], v_ms, v_ce, "NegCtrl2_Shuffled_MS408_vs_Latin_Celsus", seed=7),
    ]

    out = {
        "experiment": "Exp604 (External Decipherment Confrontation): Top-15 Function-Word Directed Transition Network QAP Showdown (Exp568A-Hardened)",
        "ms408_top15": v_ms,
        "comparisons": results,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp604()
