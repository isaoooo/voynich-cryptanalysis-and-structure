#!/usr/bin/env python3
"""
Exp480 (480-Experiment Milestone): Zero-Leakage QAP Graph-Isomorphism Attack on
MS 408's Top-30 Dual-Peeled Core Stems vs. Consonantal Abjad Latin & Stemmed Old Italian!

Because Exp476 ranked Consonantal Abjad Latin #1 closest (dist5D=2.003) and Stemmed Old
Italian #2 (2.561) to MS 408's 1,852 dual-peeled core stems, we now run a strict
Zero-Leakage Holdout QAP Attack (fit bijection on ODD folios / half-1, evaluate BLIND on
EVEN folios / half-2 against 1,000x random permutation null!):
  1. Positive Control: Encrypted Abjad Latin Celsus (Half 1 -> Blind Half 2)
  2. Internal Ceiling: MS 408 Dual-Peeled Core Stems (Odd -> Blind Even)
  3. Real Attack A: MS 408 Dual-Peeled Core Stems vs Consonantal Abjad Latin Celsus
  4. Real Attack B: MS 408 Dual-Peeled Core Stems vs Stemmed Old Italian
"""
import json
import math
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

OUT_JSON = ROOT / "results" / "exp480_480exp_milestone_abjad_latin_vs_ms408_core_stems_qap_attack.json"
IT_PREFS = ("con", "per", "dis", "in", "ri", "di", "ra")
IT_SUFS = ("mente", "zione", "ando", "endo", "ato", "ata", "ati", "ate", "are", "ere", "ire", "ono", "ano", "to", "ta", "ti", "te", "no", "re", "o", "a", "i", "e")


def _abjad(w: str) -> str:
    c = "".join(ch for ch in w if ch not in "aeiou")
    return c if len(c) >= 1 else w


def _pmi_matrix(tokens: list[str], topk: list[str], window: int = 2) -> np.ndarray:
    k = len(topk)
    idx = {w: i for i, w in enumerate(topk)}
    uni = np.zeros(k, dtype=float)
    co = np.zeros((k, k), dtype=float)
    n = len(tokens)
    for i, w in enumerate(tokens):
        if w not in idx:
            continue
        ui = idx[w]
        uni[ui] += 1.0
        for d in range(1, window + 1):
            if i + d < n and tokens[i + d] in idx:
                vj = idx[tokens[i + d]]
                co[ui, vj] += 1.0
    tot_u = max(uni.sum(), 1.0)
    tot_c = max(co.sum(), 1.0)
    M = np.zeros((k, k), dtype=float)
    for i in range(k):
        for j in range(k):
            if co[i, j] > 0:
                p_ij = co[i, j] / tot_c
                p_i = max(uni[i] / tot_u, 1e-9)
                p_j = max(uni[j] / tot_u, 1e-9)
                M[i, j] = math.log2(p_ij / (p_i * p_j))
    # Standardize matrix
    std = float(M.std())
    return (M - float(M.mean())) / (std if std > 1e-9 else 1.0)


def _solve_qap_2opt(A: np.ndarray, B: np.ndarray, n_restarts: int = 30, seed: int = 480) -> list[int]:
    """Find permutation p maximizing <A, B[p, p]> via multi-restart 2-opt."""
    k = A.shape[0]
    rng = random.Random(seed)
    best_p = list(range(k))
    best_score = float(np.sum(A * B))

    for _ in range(n_restarts):
        p = list(range(k))
        rng.shuffle(p)
        cur = float(np.sum(A * B[np.ix_(p, p)]))
        improved = True
        while improved:
            improved = False
            for i in range(k):
                for j in range(i + 1, k):
                    p[i], p[j] = p[j], p[i]
                    sc = float(np.sum(A * B[np.ix_(p, p)]))
                    if sc > cur + 1e-9:
                        cur = sc
                        improved = True
                    else:
                        p[i], p[j] = p[j], p[i]
        if cur > best_score:
            best_score = cur
            best_p = list(p)
    return best_p


def _eval_holdout_qap(A_tr: np.ndarray, A_te: np.ndarray, B_tr: np.ndarray, B_te: np.ndarray, seed: int, true_perm: list[int] = None) -> dict:
    p_hat = _solve_qap_2opt(A_tr, B_tr, n_restarts=30, seed=seed)
    k = A_tr.shape[0]
    tr_r = float(np.sum(A_tr * B_tr[np.ix_(p_hat, p_hat)]) / (k * k))
    te_r = float(np.sum(A_te * B_te[np.ix_(p_hat, p_hat)]) / (k * k))

    # 1000x random permutation null on BLIND holdout matrices
    rng = random.Random(seed + 999)
    nulls = []
    q = list(range(k))
    for _ in range(1000):
        rng.shuffle(q)
        nulls.append(float(np.sum(A_te * B_te[np.ix_(q, q)]) / (k * k)))
    arr = np.array(nulls)
    z = (te_r - float(arr.mean())) / max(float(arr.std()), 1e-9)
    p_gt = (1 + sum(x >= te_r - 1e-12 for x in arr)) / 1001.0

    out = {
        "train_fit_corr": round(tr_r, 4),
        "blind_holdout_corr": round(te_r, 4),
        "holdout_null_mean": round(float(arr.mean()), 4),
        "holdout_z": round(float(z), 2),
        "holdout_perm_p": round(float(p_gt), 4),
    }
    if true_perm is not None:
        acc = sum(1 for a, b in zip(p_hat, true_perm) if a == b) / k
        out["exact_top1_recovery_pct"] = round(acc * 100.0, 1)
    return out


def run_exp480() -> dict:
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

    # Consonantal Abjad Latin Celsus (split half 1 / half 2)
    celsus_raw = [w.lower() for w in re.findall(r"[A-Za-z]{2,}", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8", errors="ignore"))][:24000]
    abj_all = [_abjad(w) for w in celsus_raw]
    abj_h1, abj_h2 = abj_all[:12000], abj_all[12000:]
    abj_top30 = [w for w, _ in Counter(abj_all).most_common(30)]
    M_abj_h1 = _pmi_matrix(abj_h1, abj_top30)
    M_abj_h2 = _pmi_matrix(abj_h2, abj_top30)

    # Stemmed Old Italian (split half 1 / half 2)
    it_raw = [w.lower() for w in re.findall(r"[A-Za-z]{2,}", (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8", errors="ignore"))][:24000]
    it_all = [_peel(w, IT_PREFS, IT_SUFS) for w in it_raw]
    it_h1, it_h2 = it_all[:12000], it_all[12000:]
    it_top30 = [w for w, _ in Counter(it_all).most_common(30)]
    M_it_h1 = _pmi_matrix(it_h1, it_top30)
    M_it_h2 = _pmi_matrix(it_h2, it_top30)

    # Strictly disjoint 4-quarter split for Positive Control & Internal Ceiling (ZERO matrix overlap!)
    abj_q1, abj_q2, abj_q3, abj_q4 = abj_all[:6000], abj_all[6000:12000], abj_all[12000:18000], abj_all[18000:24000]
    M_abj_q1 = _pmi_matrix(abj_q1, abj_top30)
    M_abj_q2 = _pmi_matrix(abj_q2, abj_top30)
    M_abj_q3 = _pmi_matrix(abj_q3, abj_top30)
    M_abj_q4 = _pmi_matrix(abj_q4, abj_top30)

    ms_q = [[], [], [], []]
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3:
            continue
        ps = [_peel(t.word, ROT_PREFS, CLOSE_SUFS) for t in ln.tokens]
        ms_q[_fnum(ln.folio) % 4].extend(ps)
    M_ms_q = [_pmi_matrix(ms_q[i], ms_top30) for i in range(4)]

    # Positive Control: secretly scramble Abjad Latin Q1 & Q3, train Q1_scr vs Q2, blind test Q3_scr vs Q4!
    rng_sc = random.Random(4800)
    secret = list(range(30))
    rng_sc.shuffle(secret)
    M_abj_q1_scr = M_abj_q1[np.ix_(secret, secret)]
    M_abj_q3_scr = M_abj_q3[np.ix_(secret, secret)]

    result = {
        "experiment": "Exp480",
        "k_top_stems": 30,
        "PosCtrl_Encrypted_Abjad_Latin": _eval_holdout_qap(M_abj_q1_scr, M_abj_q3_scr, M_abj_q2, M_abj_q4, seed=4801, true_perm=secret),
        "Internal_MS408_4Quarter_Ceiling": _eval_holdout_qap(M_ms_q[0], M_ms_q[2], M_ms_q[1], M_ms_q[3], seed=4802, true_perm=list(range(30))),
        "AttackA_MS408_Core_vs_Abjad_Latin": _eval_holdout_qap(M_ms_odd, M_ms_even, M_abj_h1, M_abj_h2, seed=4803),
        "AttackB_MS408_Core_vs_Stemmed_Italian": _eval_holdout_qap(M_ms_odd, M_ms_even, M_it_h1, M_it_h2, seed=4804),
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp480 (480-Exp Milestone: Zero-Leakage QAP Attack vs Abjad Latin & Italian) saved to {OUT_JSON}")
    for k_name in ("PosCtrl_Encrypted_Abjad_Latin", "Internal_MS408_4Quarter_Ceiling", "AttackA_MS408_Core_vs_Abjad_Latin", "AttackB_MS408_Core_vs_Stemmed_Italian"):
        d = result[k_name]
        rec = f" | Top1={d['exact_top1_recovery_pct']}%" if "exact_top1_recovery_pct" in d else ""
        print(f"  {k_name:38s}: train={d['train_fit_corr']:+.3f} -> BLIND holdout={d['blind_holdout_corr']:+.4f} (z={d['holdout_z']:+5.2f}, p={d['holdout_perm_p']:.4f}){rec}")
    return result


if __name__ == "__main__":
    run_exp480()
