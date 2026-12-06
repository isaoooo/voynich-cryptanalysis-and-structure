#!/usr/bin/env python3
"""
Exp620 (620-Experiment Milestone): Within-Line Shuffle Subtraction Control (`M_pure = M_obs - M_shuf_mean`) —
Does Removing Line-Level 2-Register Co-Occurrence Restore Natural-Language 50-65% Antisymmetry
in MS 408 Currier-B?

Prior-check context (src/check_prior_experiments.py):
  - Directly resolves the Exp610-Exp617 arc: Exp617 proved MS 408 Currier-B's symmetric S
    network (63.8% of variance) survives within-line word shuffling (z=+3.34, p=0.002),
    showing line-level 2-register segregation inflates S.
  - Subtracts the exact within-line shuffled expected PMI matrix (averaged over 50 independent
    within-line shuffles) from M_obs across MS 408 Currier-B (Full, Balneo S2, Q20 S3),
    Latin Celsus, Latin Apicius, Old Italian, Classical Chinese Bencao, and Shuffled-MS408 NegCtrl.
  - Evaluates raw M_obs vs line-subtracted pure word-order M_pure on antisymmetry `%`,
    blind Odd->Even r_S, and blind Odd->Even r_A!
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
    _double_center_zero_diag,
)
from exp610_external_pure_antisymmetric_directed_flow_qap_showdown import _decompose

OUT_JSON = ROOT / "results" / "exp620_620exp_milestone_within_line_shuffle_subtraction_pure_wordorder_pmi.json"


def _pure_wordorder_matrix(lines: list[list[str]], vocab: list[str], n_shuf: int = 50, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    M_obs = _build_top15_pmi_matrix(lines, vocab)
    rng = random.Random(seed)
    acc = np.zeros_like(M_obs)
    for _ in range(n_shuf):
        sl = [rng.sample(ws, len(ws)) for ws in lines]
        acc += _build_top15_pmi_matrix(sl, vocab)
    M_shuf = acc / n_shuf
    M_pure = _double_center_zero_diag(M_obs - M_shuf)
    return M_obs, M_pure


def _eval_corpus(label: str, lines: list[list[str]], n_shuf: int = 40) -> dict:
    vocab = [w for w, _ in Counter(w for ws in lines for w in ws).most_common(15)]
    M_obs, M_pure = _pure_wordorder_matrix(lines, vocab, n_shuf=n_shuf, seed=42)
    _, _, fa_raw = _decompose(M_obs)
    _, _, fa_pure = _decompose(M_pure)

    odd, even = lines[0::2], lines[1::2]
    Mo_obs, Mo_pure = _pure_wordorder_matrix(odd, vocab, n_shuf=25, seed=101)
    Me_obs, Me_pure = _pure_wordorder_matrix(even, vocab, n_shuf=25, seed=202)
    iu = np.triu_indices(len(vocab), k=1)

    So_r, Ao_r, _ = _decompose(Mo_obs)
    Se_r, Ae_r, _ = _decompose(Me_obs)
    So_p, Ao_p, _ = _decompose(Mo_pure)
    Se_p, Ae_p, _ = _decompose(Me_pure)

    rs_raw = float(pearsonr(So_r[iu], Se_r[iu])[0])
    ra_raw = float(pearsonr(Ao_r[iu], Ae_r[iu])[0])
    rs_pure, ps_pure = pearsonr(So_p[iu], Se_p[iu])
    ra_pure, pa_pure = pearsonr(Ao_p[iu], Ae_p[iu])

    return {
        "label": label,
        "n_lines": len(lines),
        "raw_M_obs": {
            "antisym_var_pct": round(100.0 * fa_raw, 2),
            "odd_even_S_r": round(rs_raw, 4),
            "odd_even_A_r": round(ra_raw, 4),
        },
        "pure_wordorder_M_obs_minus_M_shuf": {
            "antisym_var_pct": round(100.0 * fa_pure, 2),
            "delta_antisym_pp": round(100.0 * (fa_pure - fa_raw), 2),
            "odd_even_S_r": round(float(rs_pure), 4),
            "odd_even_S_p": float(f"{ps_pure:.3e}"),
            "odd_even_A_r": round(float(ra_pure), 4),
            "odd_even_A_p": float(f"{pa_pure:.3e}"),
        },
    }


def run_exp620() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_b = [[t.word for t in ln.tokens] for ln in lines_obj if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and str(ln.language) == "B"]
    ms_bal = [[t.word for t in ln.tokens] for ln in lines_obj if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and str(ln.language) == "B" and ln.section == "B"]
    ms_q20 = [[t.word for t in ln.tokens] for ln in lines_obj if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and str(ln.language) == "B" and ln.section == "S"]

    rng = random.Random(999)
    ms_shuf = [rng.sample(ws, len(ws)) for ws in ms_b]

    lat_data = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text())["corpora"]
    ap_l = _chunk_words([w.lower() for w in lat_data["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha()], 9)
    ce_w = [w.lower() for w in re.findall(r"[A-Za-z]+", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text())]
    it_w = [w.lower() for w in re.findall(r"[A-Za-z]+", (ROOT / "data/corpora_compact/italian_old_words.txt").read_text())]
    bc_c = [ch for ch in (ROOT / "data/corpora_compact/bencao_train.txt").read_text(encoding="utf-8")[:60000] if "\u4e00" <= ch <= "\u9fff"]

    results = [
        _eval_corpus("MS408_Currier_B_Full", ms_b),
        _eval_corpus("MS408_Currier_B_Balneo_S2", ms_bal),
        _eval_corpus("MS408_Currier_B_Q20_S3", ms_q20),
        _eval_corpus("Latin_Celsus_Matched", _chunk_words(ce_w, 9)[:len(ms_b)]),
        _eval_corpus("Latin_Apicius_Recipes", ap_l),
        _eval_corpus("Old_Italian_Matched", _chunk_words(it_w, 9)[:len(ms_b)]),
        _eval_corpus("Chinese_Bencao_Matched", _chunk_words(bc_c, 9)[:len(ms_b)]),
        _eval_corpus("NegCtrl_Shuffled_MS408", ms_shuf),
    ]

    out = {
        "experiment": "Exp620 (620-Experiment Milestone): Within-Line Shuffle Subtraction Control (`M_pure = M_obs - M_shuf_mean`) on MS 408 vs Natural Languages",
        "corpora": results,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp620()
