#!/usr/bin/env python3
"""
Exp484: Character-Level 1:1 Cipher Consistency Acid Test on Exp480's Top-30
(MS408_Core_Stem <-> Abjad_Latin_Stem) QAP Mapping!

Tests whether the 30 paired stems discovered by Exp480's QAP solver exhibit ANY
consistent character-level substitution mapping (EVA_char -> Latin_consonant):
  1. Positive Control: Real monoalphabetic cipher applied to Abjad Latin Celsus
     -> QAP recovers pairs -> measures character-pair Mutual Information I(Cipher;Plain)
     vs 1000x random shuffles of the 30 pairs.
  2. Real MS 408: Takes Exp480's exact 30 (MS408_stem <-> Abjad_Latin_stem) pairs
     and measures:
       - Character-pair Mutual Information I(EVA_char ; Latin_char) vs 1000x pair shuffles
       - Length correlation (Spearman r of len(MS408_stem) vs len(Abjad_Latin_stem))
       - Frequency-rank correlation (Spearman r of rank(MS408_stem) vs rank(Abjad_Latin_stem))
"""
import json
import math
import random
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
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp480_480exp_milestone_abjad_latin_vs_ms408_core_stems_qap_attack import (
    _abjad, _pmi_matrix, _solve_qap_2opt,
)

OUT_JSON = ROOT / "results" / "exp484_abjad_latin_30pair_character_level_1to1_consistency_test.json"


def _char_mi_from_pairs(pairs: list[tuple[str, str]]) -> float:
    ch_pairs = []
    for a, b in pairs:
        L = min(len(a), len(b))
        for i in range(L):
            ch_pairs.append((a[i], b[i]))
    n = len(ch_pairs)
    if n == 0:
        return 0.0
    cx = Counter(x for x, _ in ch_pairs)
    cy = Counter(y for _, y in ch_pairs)
    cxy = Counter(ch_pairs)
    return float(sum((c / n) * math.log2((c / n) / ((cx[x] / n) * (cy[y] / n))) for (x, y), c in cxy.items()))


def _eval_char_consistency(stems_A: list[str], stems_B: list[str], perm: list[int], seed: int) -> dict:
    paired = [(stems_A[i], stems_B[perm[i]]) for i in range(len(stems_A))]
    obs_mi = _char_mi_from_pairs(paired)
    rng = random.Random(seed)
    nulls = []
    b_list = [stems_B[perm[i]] for i in range(len(stems_A))]
    for _ in range(1000):
        b2 = list(b_list)
        rng.shuffle(b2)
        nulls.append(_char_mi_from_pairs(list(zip(stems_A, b2))))
    nm = float(np.mean(nulls))
    p_gt = (1 + sum(x >= obs_mi - 1e-12 for x in nulls)) / 1001.0

    len_r, len_p = spearmanr([len(a) for a, _ in paired], [len(b) for _, b in paired])
    rank_r, rank_p = spearmanr(list(range(len(stems_A))), perm)
    return {
        "char_pair_MI_bits": round(obs_mi, 4),
        "shuffled_pair_null_MI_bits": round(nm, 4),
        "excess_MI_bits": round(obs_mi - nm, 4),
        "perm_p_char_consistency": round(float(p_gt), 4),
        "stem_length_spearman_r": round(float(len_r), 4),
        "stem_length_p": round(float(len_p), 4),
        "freq_rank_spearman_r": round(float(rank_r), 4),
        "freq_rank_p": round(float(rank_p), 4),
        "top12_proposed_pairs": [f"{a}<->{b}" for a, b in paired[:12]],
    }


def run_exp484() -> dict:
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

    celsus_raw = [w.lower() for w in re.findall(r"[A-Za-z]{2,}", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8", errors="ignore"))][:24000]
    abj_all = [_abjad(w) for w in celsus_raw]
    abj_top30 = [w for w, _ in Counter(abj_all).most_common(30)]
    M_abj_h1 = _pmi_matrix(abj_all[:12000], abj_top30)

    # Real MS 408 QAP mapping
    p_ms = _solve_qap_2opt(M_ms_odd, M_abj_h1, n_restarts=30, seed=4803)
    real_res = _eval_char_consistency(ms_top30, abj_top30, p_ms, seed=4841)

    # Positive Control: real monoalphabetic cipher on Abjad Latin Q1 vs Q2
    alpha = sorted({ch for w in abj_top30 for ch in w})
    rng_c = random.Random(4840)
    sh_alpha = list(alpha)
    rng_c.shuffle(sh_alpha)
    cmap = dict(zip(alpha, sh_alpha))
    enc_top30 = ["".join(cmap.get(ch, ch) for ch in w) for w in abj_top30]
    M_q1 = _pmi_matrix(abj_all[:6000], abj_top30)
    M_q2 = _pmi_matrix(abj_all[6000:12000], abj_top30)
    secret = list(range(30))
    rng_c.shuffle(secret)
    enc_scr = [enc_top30[i] for i in secret]
    p_pos = _solve_qap_2opt(M_q1[np.ix_(secret, secret)], M_q2, n_restarts=30, seed=4842)
    pos_res = _eval_char_consistency(enc_scr, abj_top30, p_pos, seed=4843)

    result = {
        "experiment": "Exp484",
        "PosCtrl_Monoalphabetic_Abjad_Latin": pos_res,
        "Real_MS408_Core_vs_Abjad_Latin": real_res,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp484 (Character-Level 1:1 Consistency Acid Test) saved to {OUT_JSON}")
    print(f"  PosCtrl Monoalphabetic Abjad: excess_MI={pos_res['excess_MI_bits']:+.4f}b (p={pos_res['perm_p_char_consistency']:.4f}) | len_r={pos_res['stem_length_spearman_r']:+.3f} | rank_r={pos_res['freq_rank_spearman_r']:+.3f}")
    print(f"  Real MS408 vs Abjad Latin   : excess_MI={real_res['excess_MI_bits']:+.4f}b (p={real_res['perm_p_char_consistency']:.4f}) | len_r={real_res['stem_length_spearman_r']:+.3f} (p={real_res['stem_length_p']:.3f}) | rank_r={real_res['freq_rank_spearman_r']:+.3f} (p={real_res['freq_rank_p']:.3f})")
    print(f"  Top-10 pairs: {real_res['top12_proposed_pairs'][:10]}")
    return result


if __name__ == "__main__":
    run_exp484()
