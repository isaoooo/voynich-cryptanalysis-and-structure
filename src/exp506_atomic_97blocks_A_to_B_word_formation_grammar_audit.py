#!/usr/bin/env python3
"""
Exp506: Internal [Block A -> Block B] Word-Formation Grammar Audit!

Exp501-503 proved that MS 408's 2-block compounds split cleanly at the Odd-learned
DAG seam into [Left Grammar Block A] + [Right Content Block B].
Now we test whether Block A and Block B combine FREELY or obey a strict internal
word-formation grammar across the Top-20 Block A x Top-25 Block B (500-cell) matrix:
  1. Normalized Selectivity U = I(A ; B) / min(H(A), H(B)) vs 1,000x shuffled
     (A, B) pairing null!
  2. Blind Odd -> Even replication of the 500-cell A->B PMI matrix (Spearman r, p).
  3. Currier A vs Currier B replication of the 500-cell A->B word-formation matrix.
  4. Top-10 strongest permitted A->B combinations & Top-10 forbidden (obs=0) pairs.
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp494_core_stem_strict_char_dag_topological_order_audit import _learn_dag_order

OUT_JSON = ROOT / "results" / "exp506_atomic_97blocks_A_to_B_word_formation_grammar_audit.json"


def _mi_selectivity(pairs: list[tuple[str, str]]) -> tuple[float, float]:
    n = max(len(pairs), 1)
    ca = Counter(a for a, _ in pairs)
    cb = Counter(b for _, b in pairs)
    cab = Counter(pairs)
    ha = -sum((c / n) * math.log2(c / n) for c in ca.values())
    hb = -sum((c / n) * math.log2(c / n) for c in cb.values())
    mi = sum((c / n) * math.log2((c * n) / (ca[a] * cb[b])) for (a, b), c in cab.items())
    u = mi / max(min(ha, hb), 1e-9)
    return float(mi), float(u)


def _pmi_mat(pairs: list[tuple[str, str]], vA: list[str], vB: list[str]) -> tuple[np.ndarray, np.ndarray]:
    iA = {w: i for i, w in enumerate(vA)}
    iB = {w: i for i, w in enumerate(vB)}
    mat = np.zeros((len(vA), len(vB)), dtype=float)
    for a, b in pairs:
        if a in iA and b in iB:
            mat[iA[a], iB[b]] += 1.0
    tot = max(mat.sum(), 1.0)
    pa = mat.sum(axis=1, keepdims=True) / tot
    pb = mat.sum(axis=0, keepdims=True) / tot
    pab = (mat + 0.5) / (tot + 0.5 * mat.size)
    pmi = np.log2(pab / np.maximum(pa @ pb, 1e-12))
    return pmi, mat


def run_exp506() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    odd_core = []
    for ln in lines_obj:
        if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and _fnum(ln.folio) % 2 == 1:
            for t in ln.tokens:
                odd_core.append(_peel(t.word, ROT_PREFS, CLOSE_SUFS))
    order = _learn_dag_order([list(w) for w in odd_core], max_chars=16)
    pos = {c: i for i, c in enumerate(order)}
    cset = set(order)

    all_pairs, odd_pairs, even_pairs = [], [], []
    curA_pairs, curB_pairs = [], []

    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3:
            continue
        fn = _fnum(ln.folio)
        lang = str(ln.language)
        for t in ln.tokens:
            pl = _peel(t.word, ROT_PREFS, CLOSE_SUFS)
            if len(pl) < 4:
                continue
            seam_idx = None
            for i in range(len(pl) - 1):
                a, b = pl[i], pl[i + 1]
                if a != b and a in cset and b in cset and pos[a] > pos[b]:
                    seam_idx = i + 1
                    break
            if seam_idx is None:
                continue
            pair = (pl[:seam_idx], pl[seam_idx:])
            all_pairs.append(pair)
            if fn % 2 == 1:
                odd_pairs.append(pair)
            else:
                even_pairs.append(pair)
            if lang == "A":
                curA_pairs.append(pair)
            elif lang == "B":
                curB_pairs.append(pair)

    # 1. Selectivity vs 1,000x shuffled null on Blind Even compounds
    obs_mi, obs_u = _mi_selectivity(even_pairs)
    rng = np.random.default_rng(506)
    eA = [a for a, _ in even_pairs]
    eB = [b for _, b in even_pairs]
    null_mis = np.empty(1000, dtype=float)
    for k in range(1000):
        rng.shuffle(eB)
        null_mis[k], _ = _mi_selectivity(list(zip(eA, eB)))
    perm_p = float((np.sum(null_mis >= obs_mi) + 1) / 1001)
    excess_mi = obs_mi - float(null_mis.mean())

    # 2. 20x25 (500-cell) PMI replication: Odd -> Even & Currier A vs B
    topA = [w for w, _ in Counter(a for a, _ in all_pairs).most_common(20)]
    topB = [w for w, _ in Counter(b for _, b in all_pairs).most_common(25)]

    pmi_o, _ = _pmi_mat(odd_pairs, topA, topB)
    pmi_e, _ = _pmi_mat(even_pairs, topA, topB)
    pmi_a, _ = _pmi_mat(curA_pairs, topA, topB)
    pmi_b, _ = _pmi_mat(curB_pairs, topA, topB)
    pmi_all, cnt_all = _pmi_mat(all_pairs, topA, topB)

    r_oe, p_oe = spearmanr(pmi_o.ravel(), pmi_e.ravel())
    r_ab, p_ab = spearmanr(pmi_a.ravel(), pmi_b.ravel())

    # 3. Top-10 permitted & Top-10 forbidden (obs=0, highest expected)
    tot = max(cnt_all.sum(), 1.0)
    ra = cnt_all.sum(axis=1)
    cb = cnt_all.sum(axis=0)
    permitted, forbidden = [], []
    for i, a in enumerate(topA):
        for j, b in enumerate(topB):
            obs = int(cnt_all[i, j])
            exp = float(ra[i] * cb[j] / tot)
            if obs >= 15:
                permitted.append((float(pmi_all[i, j]), obs, round(exp, 1), f"{a} + {b}"))
            elif obs == 0 and exp >= 1.5:
                forbidden.append((exp, f"{a} x {b}"))
    permitted.sort(reverse=True)
    forbidden.sort(reverse=True)

    out = {
        "experiment": "Exp506",
        "n_total_2block_compounds": len(all_pairs),
        "blind_even_selectivity": {
            "n_even_compounds": len(even_pairs),
            "obs_MI_bits": round(obs_mi, 4),
            "null_MI_mean_bits": round(float(null_mis.mean()), 4),
            "excess_MI_bits": round(excess_mi, 4),
            "normalized_selectivity_U": round(obs_u, 4),
            "perm_p_1000x": round(perm_p, 5),
        },
        "matrix_20x25_replication": {
            "n_cells": 500,
            "blind_odd_even_r": round(float(r_oe), 4),
            "blind_odd_even_p": float(f"{p_oe:.3e}") if p_oe < 1e-4 else round(float(p_oe), 5),
            "currier_ab_r": round(float(r_ab), 4),
            "currier_ab_p": float(f"{p_ab:.3e}") if p_ab < 1e-4 else round(float(p_ab), 5),
        },
        "top10_permitted_rules": [
            {"rule": r, "pmi_bits": round(pmi, 3), "obs": obs, "exp": exp}
            for pmi, obs, exp, r in permitted[:10]
        ],
        "top10_forbidden_pairs": [
            {"pair": p, "expected_if_free": round(exp, 2), "obs": 0}
            for exp, p in forbidden[:10]
        ],
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp506 (A->B Word-Formation Grammar, n={len(all_pairs)}) saved to {OUT_JSON}")
    print(f"  Blind Even Selectivity: MI={obs_mi:.3f}b vs Null={null_mis.mean():.3f}b (excess={excess_mi:+.3f}b, U={obs_u:.3f}, p={perm_p})")
    print(f"  20x25 PMI: Odd->Even r={r_oe:+.4f} (p={p_oe:.2e}) | Currier A vs B r={r_ab:+.4f} (p={p_ab:.2e})")
    print(f"  Top3 Permitted: {[x['rule'] for x in out['top10_permitted_rules'][:3]]} | Top3 Forbidden: {[x['pair'] for x in out['top10_forbidden_pairs'][:3]]}")
    return out


if __name__ == "__main__":
    run_exp506()
