#!/usr/bin/env python3
"""
Exp479: 4x4 Inline Transition Grammar of MS 408's 4 Unsupervised Core-Stem Classes
(C0 Procedural, C1 Botanical, C2 Line-Initial, C3 Line-Final) vs. Stemmed Latin Celsus
and Stemmed Old Italian!

Tests:
  1. Blind Odd -> Even replication of MS 408's 4x4 class-to-class transition probability
     matrix (16 cells, Spearman r).
  2. Currier A vs. Currier B 4x4 class transition alignment.
  3. Direct Best-of-24 Bijection Showdown against 4 unsupervised contextual classes
     discovered identically on Stemmed Latin Celsus and Stemmed Old Italian (plus
     line-positional variance comparison showing how much sharper MS 408's C2->Body->C3
     line bracket is than wrapped natural prose!).
"""
import itertools
import json
import re
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, LAT_PREFS, LAT_SUFS, _peel, _build_context_matrix, _kmeans_det, _fnum,
)

OUT_JSON = ROOT / "results" / "exp479_4class_pos_inline_transition_grammar_vs_latin_and_italian.json"
IT_PREFS = ("con", "per", "dis", "in", "ri", "di", "ra")
IT_SUFS = ("mente", "zione", "ando", "endo", "ato", "ata", "ati", "ate", "are", "ere", "ire", "ono", "ano", "to", "ta", "ti", "te", "no", "re", "o", "a", "i", "e")


def _trans_4x4(seqs: list[list[str]], stem_to_cls: dict[str, int]) -> np.ndarray:
    M = np.zeros((4, 4), dtype=float)
    for seq in seqs:
        cs = [stem_to_cls[s] for s in seq if s in stem_to_cls]
        for i in range(len(cs) - 1):
            M[cs[i], cs[i + 1]] += 1.0
    rs = M.sum(axis=1, keepdims=True)
    return np.where(rs > 0, M / rs, 0.0)


def _best24_align(M_target: np.ndarray, M_ref: np.ndarray) -> dict:
    best_r = -2.0
    best_p = 1.0
    best_perm = None
    all_rs = []
    t_flat = M_target.flatten()
    for perm in itertools.permutations(range(4)):
        idx = list(perm)
        Mp = M_ref[np.ix_(idx, idx)]
        r, p = spearmanr(t_flat, Mp.flatten())
        if np.isnan(r):
            r, p = 0.0, 1.0
        all_rs.append(float(r))
        if r > best_r:
            best_r, best_p, best_perm = float(r), float(p), perm
    return {
        "best_of_24_spearman_r": round(best_r, 4),
        "best_of_24_raw_p": float(best_p),
        "bonferroni_24x_p": round(min(best_p * 24.0, 1.0), 4),
        "median_of_24_r": round(float(np.median(all_rs)), 4),
        "best_perm": list(best_perm),
    }


def _natural_4class_matrix(words: list[str]) -> tuple[np.ndarray, float]:
    seqs = [words[i:i + 8] for i in range(0, len(words) - 8, 8)]
    cnt = Counter(words)
    top100 = [s for s, _ in cnt.most_common(100)]
    M_ctx = _build_context_matrix(seqs, top100, top100[:30])
    U, S, _ = np.linalg.svd(M_ctx - M_ctx.mean(axis=0), full_matrices=False)
    Z = U[:, :6] * S[:6]
    labels = _kmeans_det(Z, k=4, seed=479)
    s2c = {top100[i]: int(labels[i]) for i in range(100)}
    # Mean rel_pos spread (max - min class mean_pos)
    pos_by_c = {c: [] for c in range(4)}
    for seq in seqs:
        L = len(seq)
        for i, s in enumerate(seq):
            if s in s2c:
                pos_by_c[s2c[s]].append(i / max(L - 1, 1))
    means = [float(np.mean(pos_by_c[c])) if pos_by_c[c] else 0.5 for c in range(4)]
    spread = max(means) - min(means)
    return _trans_4x4(seqs, s2c), float(spread)


def run_exp479() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    odd_seqs, even_seqs, seqs_A, seqs_B = [], [], [], []
    all_cnt = Counter()

    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if "P" not in lt or len(ws) < 4:
            continue
        ps = [_peel(w, ROT_PREFS, CLOSE_SUFS) for w in ws]
        all_cnt.update(ps)
        if _fnum(ln.folio) % 2 == 1:
            odd_seqs.append(ps)
        else:
            even_seqs.append(ps)
        if str(ln.language) == "A":
            seqs_A.append(ps)
        elif str(ln.language) == "B":
            seqs_B.append(ps)

    top100 = [s for s, _ in all_cnt.most_common(100)]
    M_odd_ctx = _build_context_matrix(odd_seqs, top100, top100[:30])
    U, S, _ = np.linalg.svd(M_odd_ctx - M_odd_ctx.mean(axis=0), full_matrices=False)
    labels = _kmeans_det(U[:, :6] * S[:6], k=4, seed=478)
    s2c = {top100[i]: int(labels[i]) for i in range(100)}

    # MS 408 line-position spread across the 4 classes on Blind Even
    pos_by_c = {c: [] for c in range(4)}
    for seq in even_seqs:
        L = len(seq)
        for i, s in enumerate(seq):
            if s in s2c:
                pos_by_c[s2c[s]].append(i / max(L - 1, 1))
    ms_spread = max(float(np.mean(pos_by_c[c])) for c in range(4)) - min(float(np.mean(pos_by_c[c])) for c in range(4))

    T_odd = _trans_4x4(odd_seqs, s2c)
    T_even = _trans_4x4(even_seqs, s2c)
    T_A = _trans_4x4(seqs_A, s2c)
    T_B = _trans_4x4(seqs_B, s2c)

    r_oe, p_oe = spearmanr(T_odd.flatten(), T_even.flatten())
    r_ab, p_ab = spearmanr(T_A.flatten(), T_B.flatten())

    # Authentic Stemmed Latin Celsus & Stemmed Old Italian
    celsus_w = [_peel(w.lower(), LAT_PREFS, LAT_SUFS) for w in re.findall(r"[A-Za-z]{2,}", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8", errors="ignore"))][:20000]
    ital_w = [_peel(w.lower(), IT_PREFS, IT_SUFS) for w in re.findall(r"[A-Za-z]{2,}", (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8", errors="ignore"))][:20000]

    T_lat, lat_spread = _natural_4class_matrix(celsus_w)
    T_it, it_spread = _natural_4class_matrix(ital_w)

    result = {
        "experiment": "Exp479",
        "ms408_blind_odd_even_4x4_transition": {
            "spearman_r": round(float(r_oe), 4),
            "p_value": float(p_oe),
            "even_4x4_matrix": [[round(float(x), 3) for x in row] for row in T_even],
        },
        "ms408_currier_a_vs_b_4x4_transition": {
            "spearman_r": round(float(r_ab), 4),
            "p_value": float(p_ab),
        },
        "line_position_spread_max_minus_min_class": {
            "MS408_Blind_Even": round(ms_spread, 4),
            "Stemmed_Latin_Celsus": round(lat_spread, 4),
            "Stemmed_Old_Italian": round(it_spread, 4),
            "ratio_ms408_over_latin": round(ms_spread / max(lat_spread, 1e-9), 2),
        },
        "ms408_vs_stemmed_latin_best24": _best24_align(T_even, T_lat),
        "ms408_vs_stemmed_italian_best24": _best24_align(T_even, T_it),
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp479 (4x4 Core-Stem POS Grammar vs Latin & Italian) saved to {OUT_JSON}")
    print(f"  MS408 Odd->Even 4x4: r={r_oe:+.4f} (p={p_oe:.3e}) | Currier A vs B: r={r_ab:+.4f} (p={p_ab:.3e})")
    sp = result["line_position_spread_max_minus_min_class"]
    print(f"  Line-Pos Spread (max-min class): MS408={sp['MS408_Blind_Even']:.3f} vs Latin={sp['Stemmed_Latin_Celsus']:.3f} ({sp['ratio_ms408_over_latin']}x!) vs Italian={sp['Stemmed_Old_Italian']:.3f}")
    print(f"  MS408 vs Stemmed Latin (best-of-24):   r={result['ms408_vs_stemmed_latin_best24']['best_of_24_spearman_r']:+.4f} (Bonf p={result['ms408_vs_stemmed_latin_best24']['bonferroni_24x_p']})")
    print(f"  MS408 vs Stemmed Italian (best-of-24): r={result['ms408_vs_stemmed_italian_best24']['best_of_24_spearman_r']:+.4f} (Bonf p={result['ms408_vs_stemmed_italian_best24']['bonferroni_24x_p']})")
    return result


if __name__ == "__main__":
    run_exp479()
