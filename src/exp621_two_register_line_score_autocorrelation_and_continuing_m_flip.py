#!/usr/bin/env python3
"""
Exp621: 2-Register Line Score (`Comm A [-edy/qo-]` vs `Comm B [ol/ar/al/aiin/-ey]`) —
Within-Paragraph Lag-1/2/3 Autocorrelation and Continuing `-m` Next-Line Register-Flip Test.

Prior-check context (src/check_prior_experiments.py):
  - Connects Exp617's 2-register split (`Comm A = {chedy, shedy, qokeedy, qokain, qokedy, qokeey}`
    vs `Comm B = {ol, aiin, daiin, ar, or, chey, qokaiin, shey, al}`) directly to Exp618's
    continuing `-m` 3-word oscillating cross-line switch (`W_0..W_2`).
  - Measures:
      1. Within-paragraph Lag-1, Lag-2, Lag-3 autocorrelation of line-level register score `R`
         (vs 200x within-folio line-shuffle null): do register lines cluster in blocks or alternate?
      2. Continuing `-m` register-flip test: what is the register score of `-m` lines themselves,
         and how strongly does continuing `-m` shift the NEXT line's `W_0..W_2` opening register
         score AND full-line register score (All, Length-Matched 8..12, Odd & Even folios)?
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, pearsonr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import _fnum

OUT_JSON = ROOT / "results" / "exp621_two_register_line_score_autocorrelation_and_continuing_m_flip.json"


def _reg_score_morph(ws: list[str]) -> float:
    # Broad morphological version of Exp617's Comm A (-edy | qo-) vs Comm B (ol/ar/al/or/aiin/-ey)
    a = 0
    b = 0
    for w in ws:
        if w.startswith("qo") or w.endswith("edy"):
            a += 1
        elif w.endswith(("aiin", "ain", "in", "ol", "al", "or", "ar", "ey")):
            b += 1
    return (a - b) / max(a + b, 1)


def _lag_corr(paras: list[list[float]], lag: int) -> float:
    xs, ys = [], []
    for p in paras:
        for i in range(len(p) - lag):
            xs.append(p[i])
            ys.append(p[i + lag])
    if len(xs) < 10:
        return 0.0
    return float(pearsonr(xs, ys)[0])


def run_exp621() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    fol_items = defaultdict(list)
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3 or str(ln.language) != "B":
            continue
        is_start = bool(getattr(ln, "is_para_start_line", False))
        fol_items[ln.folio].append(([t.word for t in ln.tokens], is_start))

    # Build paragraphs of register scores
    paras_scores = []
    fol_paras = defaultdict(list)
    cont_pairs = []  # (fnum, len_k, reg_k, is_m, reg_next_w02, reg_next_full)

    for fol, items in fol_items.items():
        fn = _fnum(fol)
        cur = []
        for idx, (ws, is_start) in enumerate(items):
            sc = _reg_score_morph(ws)
            if is_start and cur:
                paras_scores.append(cur)
                fol_paras[fol].append(cur)
                cur = []
            cur.append(sc)
            if idx + 1 < len(items):
                ws_n, nxt_start = items[idx + 1]
                if not nxt_start:
                    cont_pairs.append((
                        fn,
                        len(ws),
                        sc,
                        ws[-1].endswith("m"),
                        _reg_score_morph(ws_n[:3]),
                        _reg_score_morph(ws_n),
                    ))
        if cur:
            paras_scores.append(cur)
            fol_paras[fol].append(cur)

    # 1. Within-paragraph Lag 1, 2, 3 autocorrelation vs 200x within-paragraph line shuffle
    rng = random.Random(42)
    lags = {}
    for lg in (1, 2, 3):
        obs = _lag_corr(paras_scores, lg)
        nulls = []
        for _ in range(200):
            sp = [rng.sample(p, len(p)) for p in paras_scores]
            nulls.append(_lag_corr(sp, lg))
        arr = np.array(nulls)
        z = (obs - arr.mean()) / max(arr.std(), 1e-9)
        p = (int(np.sum(arr >= obs)) + 1) / 201.0
        lags[f"lag_{lg}"] = {
            "obs_r": round(obs, 4),
            "within_para_shuf_null_mean_r": round(float(arr.mean()), 4),
            "perm_z": round(float(z), 2),
            "perm_p_200x": round(float(p), 4),
        }

    # 2. Continuing -m register-flip tests
    def _eval_flip(sub: list[tuple]) -> dict:
        m_cur = [x[2] for x in sub if x[3]]
        nm_cur = [x[2] for x in sub if not x[3]]
        m_w02 = [x[4] for x in sub if x[3]]
        nm_w02 = [x[4] for x in sub if not x[3]]
        m_full = [x[5] for x in sub if x[3]]
        nm_full = [x[5] for x in sub if not x[3]]
        return {
            "n_m": len(m_cur),
            "n_non_m": len(nm_cur),
            "current_line_reg": {
                "m_mean": round(float(np.mean(m_cur)), 4),
                "non_m_mean": round(float(np.mean(nm_cur)), 4),
                "mwu_p": float(f"{mannwhitneyu(m_cur, nm_cur, alternative='two-sided').pvalue:.3e}"),
            },
            "next_line_W0_to_W2_reg": {
                "m_mean": round(float(np.mean(m_w02)), 4),
                "non_m_mean": round(float(np.mean(nm_w02)), 4),
                "delta_m_minus_non_m": round(float(np.mean(m_w02) - np.mean(nm_w02)), 4),
                "mwu_p": float(f"{mannwhitneyu(m_w02, nm_w02, alternative='two-sided').pvalue:.3e}"),
            },
            "next_line_full_reg": {
                "m_mean": round(float(np.mean(m_full)), 4),
                "non_m_mean": round(float(np.mean(nm_full)), 4),
                "delta_m_minus_non_m": round(float(np.mean(m_full) - np.mean(nm_full)), 4),
                "mwu_p": float(f"{mannwhitneyu(m_full, nm_full, alternative='two-sided').pvalue:.3e}"),
            },
        }

    out = {
        "experiment": "Exp621: 2-Register Line Score (`Comm A [-edy/qo-]` vs `Comm B [ol/ar/aiin/-ey]`) Autocorrelation & Continuing `-m` Register-Flip Test",
        "within_paragraph_register_autocorrelation": lags,
        "continuing_m_register_flip": {
            "all_continuing": _eval_flip(cont_pairs),
            "length_matched_8_to_12": _eval_flip([x for x in cont_pairs if 8 <= x[1] <= 12]),
            "odd_folios": _eval_flip([x for x in cont_pairs if x[0] % 2 == 1]),
            "even_folios": _eval_flip([x for x in cont_pairs if x[0] % 2 == 0]),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp621()
