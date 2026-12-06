#!/usr/bin/env python3
"""
Exp614: Progressive Allomorph-Collapse Antisymmetry Recovery Test on MS 408 Currier-B —
Does Merging Ultra-Symmetric Near-Twin Pairs (`qokeedy/qokedy`, `ar/al`, `aiin/ain`, `ch/sh`)
Restore Natural-Language 50-60% Antisymmetry, or Is Low Antisymmetry Intrinsic?

Prior-check context (src/check_prior_experiments.py):
  - Directly follows Exp611, which proved MS 408 Currier-B's 36.2% Top-15 antisymmetry is
    -7.26 SD below token-matched Latin Celsus (p=0.005) and driven by ultra-symmetric
    bidirectional clusters (`ar<->al S=+1.95`, `qokeedy<->qokedy S=+1.73, A=+0.02`).
  - Applies 5 progressive morphological collapse levels + a 50x Random-Pair-Merge Negative
    Control to test whether collapsing near-twins restores natural-language 50-60% directedness!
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
from exp604_external_top15_function_word_transition_network_qap_showdown import _build_top15_pmi_matrix
from exp610_external_pure_antisymmetric_directed_flow_qap_showdown import _decompose

OUT_JSON = ROOT / "results" / "exp614_allomorph_collapse_antisymmetry_recovery_test.json"


def _eval_lines(lines: list[list[str]], k: int = 15) -> dict:
    vocab = [w for w, _ in Counter(w for ws in lines for w in ws).most_common(k)]
    M = _build_top15_pmi_matrix(lines, vocab)
    S, A, fa = _decompose(M)
    odd, even = lines[0::2], lines[1::2]
    So, Ao, _ = _decompose(_build_top15_pmi_matrix(odd, vocab))
    Se, Ae, _ = _decompose(_build_top15_pmi_matrix(even, vocab))
    iu = np.triu_indices(len(vocab), k=1)
    r_s, p_s = pearsonr(So[iu], Se[iu])
    r_a, p_a = pearsonr(Ao[iu], Ae[iu])
    rs_p, ra_p = max(float(r_s), 0.0), max(float(r_a), 0.0)
    return {
        "top15_vocab": vocab,
        "antisym_var_pct": round(100.0 * fa, 2),
        "odd_even_S_r": round(float(r_s), 4),
        "odd_even_S_p": float(f"{p_s:.3e}"),
        "odd_even_A_r": round(float(r_a), 4),
        "odd_even_A_p": float(f"{p_a:.3e}"),
        "signal_A_share_pct": round(100.0 * (ra_p ** 2) / max(rs_p ** 2 + ra_p ** 2, 1e-9), 1),
    }


def _norm_l1(w: str) -> str:
    return re.sub(r"e+", "e", w)


def _norm_l2(w: str) -> str:
    w = re.sub(r"e+", "e", w)
    w = re.sub(r"i+", "i", w)
    w = w.replace("sh", "ch")
    return w


def _norm_l3(w: str) -> str:
    w = _norm_l2(w)
    if w in ("ar", "al"):
        return "AL"
    if w in ("or", "ol"):
        return "OL"
    return w


def _peel_core(w: str) -> str:
    s = w
    for p in ("qo", "ch", "sh", "ot", "ok", "da", "ol", "or"):
        if s.startswith(p) and len(s) > len(p) + 1:
            s = s[len(p):]
            break
    for suf in ("eedy", "edy", "eey", "ey", "aiin", "ain", "dy", "in", "ol", "or", "al", "ar", "y"):
        if s.endswith(suf) and len(s) > len(suf) + 1:
            s = s[:-len(suf)]
            break
    return s


def run_exp614() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_b = [[t.word for t in ln.tokens] for ln in lines_obj if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and str(ln.language) == "B"]

    levels = {
        "L0_Raw_Currier_B": _eval_lines(ms_b),
        "L1_Collapse_ee_to_e": _eval_lines([[_norm_l1(w) for w in ws] for ws in ms_b]),
        "L2_Collapse_ee_ii_chsh": _eval_lines([[_norm_l2(w) for w in ws] for ws in ms_b]),
        "L3_Collapse_L2_plus_aral_orol": _eval_lines([[_norm_l3(w) for w in ws] for ws in ms_b]),
        "L4_Dual_Peeled_Core_Stems": _eval_lines([[_peel_core(w) for w in ws] for ws in ms_b]),
    }

    # Negative Control: 50x random merging of 6 arbitrary pairs among Top-30 words
    top30 = [w for w, _ in Counter(w for ws in ms_b for w in ws).most_common(30)]
    rng = random.Random(42)
    rand_fas = []
    for _ in range(50):
        picks = rng.sample(top30, 12)
        mp = {picks[2 * i + 1]: picks[2 * i] for i in range(6)}
        mlines = [[mp.get(w, w) for w in ws] for ws in ms_b]
        v = [w for w, _ in Counter(w for ws in mlines for w in ws).most_common(15)]
        _, _, fa = _decompose(_build_top15_pmi_matrix(mlines, v))
        rand_fas.append(100.0 * fa)
    arr = np.array(rand_fas)
    l3_fa = levels["L3_Collapse_L2_plus_aral_orol"]["antisym_var_pct"]
    z_l3 = (l3_fa - arr.mean()) / max(arr.std(), 1e-9)
    p_l3 = (int(np.sum(arr >= l3_fa)) + 1) / 51.0

    out = {
        "experiment": "Exp614: Progressive Allomorph-Collapse Antisymmetry Recovery Test on MS 408 Currier-B",
        "collapse_levels": levels,
        "random_6pair_merge_negctrl_50x": {
            "mean_antisym_pct": round(float(arr.mean()), 2),
            "sd_antisym_pct": round(float(arr.std()), 2),
            "L3_allomorph_collapse_z_vs_random_merge": round(float(z_l3), 2),
            "empirical_p_L3_gt_random_merge": round(float(p_l3), 4),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp614()
