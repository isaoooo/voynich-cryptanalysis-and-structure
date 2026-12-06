#!/usr/bin/env python3
"""
Exp696: Dual-Debiased MS 408 Re-Diagnosis — Removing BOTH Narrow Comma `,` Splits AND
Multi-Stroke EVA Ligatures (BPE-35 & Paleo-L2) Simultaneously
=====================================================================================
Two major transcription biases have now been identified:
  1. Multi-stroke EVA glyph decomposition (Exp688/690)
  2. Narrow/uncertain comma `,` splits inside single words (Exp693: OR=28.35 on BARE->BARE)

This experiment removes BOTH biases simultaneously (`ZL3b_CommaFused` + `BPE-35` / `Paleo-L2`)
and re-measures 8 core invariants against Normal Latin, Normal Old Italian, and Abjad Latin:
  [mean_len, len_cv, len_skewness, h2_bits, inline_mi, wrap_ret%, k1000_merge%, adj_len_r].
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import skew, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp683_syllable_split_natural_language_6fingerprint_showdown import calc_mi
from exp687_mechanism_class_7fingerprint_showdown import k1000_pmi_merge_pct
from exp688_eva_multistroke_glyph_collapse_entropy_and_len_audit import calc_h1_h2_tokens, tokenize_paleo
from exp690_690exp_milestone_bpe35_collapsed_ms408_rediagnosis import apply_bpe_k
from exp695_comma_fusion_and_it2a_adj_len_r_survival_test import parse_zl_with_seps

VOWELS = set("aeiouy")


def eval_dual_profile(name: str, lines_seqs: list[list[list[str]]], lines_str: list[list[str]], seed: int = 696) -> dict:
    all_seqs = [s for ln in lines_seqs for s in ln if s]
    lens = np.array([len(s) for s in all_seqs], dtype=float)
    m_len = float(np.mean(lens))
    cv_len = float(np.std(lens) / m_len) if m_len > 0 else 0.0
    sk_len = float(skew(lens))
    _, h2 = calc_h1_h2_tokens(all_seqs)

    # Inline vs Wrap MI on boundary symbols
    in_p, wr_p = [], []
    l1, l2 = [], []
    for idx, ln in enumerate(lines_seqs):
        if len(ln) < 2:
            continue
        for j in range(len(ln) - 1):
            in_p.append((ln[j][-1], ln[j + 1][0]))
            l1.append(len(ln[j])); l2.append(len(ln[j + 1]))
        if idx + 1 < len(lines_seqs) and lines_seqs[idx + 1]:
            wr_p.append((ln[-1][-1], lines_seqs[idx + 1][0][0]))

    rng = np.random.default_rng(seed)
    def ex_mi(pairs):
        raw = calc_mi(pairs)
        xs = [x for x, _ in pairs]
        ys = [y for _, y in pairs]
        ns = []
        for _ in range(25):
            yp = ys.copy(); rng.shuffle(yp)
            ns.append(calc_mi(list(zip(xs, yp))))
        return raw - float(np.mean(ns))

    in_mi = ex_mi(in_p)
    wr_mi = ex_mi(wr_p)
    wrap_ret = (100.0 * wr_mi / in_mi) if in_mi > 1e-4 else 0.0
    r_adj, p_adj = spearmanr(l1, l2)
    r_adj = 0.0 if np.isnan(r_adj) else float(r_adj)
    m_pct = k1000_pmi_merge_pct(lines_str, K=1000)

    return {
        "stream": name,
        "mean_len": round(m_len, 2),
        "len_cv": round(cv_len, 3),
        "len_skewness": round(sk_len, 3),
        "h2_bits": round(h2, 3),
        "inline_mi": round(in_mi, 4),
        "wrap_ret_pct": round(wrap_ret, 1),
        "k1000_merge_pct": m_pct,
        "adj_len_r": round(r_adj, 4),
        "adj_len_p": float(f"{p_adj:.3e}"),
    }


def run_exp696() -> dict:
    zl_parsed = parse_zl_with_seps(ROOT / "data/ZL3b-n.txt")
    raw_lines = [toks for _, toks, _ in zl_parsed]
    fused_lines = []
    for _, toks, seps in zl_parsed:
        fl = [toks[0]]
        for j, sep in enumerate(seps):
            if sep == ",":
                fl[-1] = fl[-1] + toks[j + 1]
            else:
                fl.append(toks[j + 1])
        if len(fl) >= 2:
            fused_lines.append(fl)

    lat_words = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").lower())[:34800]
    ita_words = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8").lower())[:34800]
    lat_lines = [lat_words[i:i + 8] for i in range(0, len(lat_words) - 8, 8)]
    ita_lines = [ita_words[i:i + 8] for i in range(0, len(ita_words) - 8, 8)]
    abj_lat_lines = [["".join(c for c in w if c not in VOWELS) or w[0] for w in ln] for ln in lat_lines]

    ms_raw_seqs = [[list(w) for w in ln] for ln in raw_lines]
    ms_fused_seqs = [[list(w) for w in ln] for ln in fused_lines]
    ms_fused_p2 = [[tokenize_paleo(w, 2) for w in ln] for ln in fused_lines]
    ms_fused_b35 = apply_bpe_k(fused_lines, 35)

    profiles = [
        eval_dual_profile("MS408_Raw_ZL3b", ms_raw_seqs, raw_lines, seed=6961),
        eval_dual_profile("MS408_CommaFused_EVA", ms_fused_seqs, fused_lines, seed=6962),
        eval_dual_profile("MS408_CommaFused_PaleoL2", ms_fused_p2, fused_lines, seed=6963),
        eval_dual_profile("MS408_CommaFused_BPE35", ms_fused_b35, fused_lines, seed=6964),
        eval_dual_profile("Normal_Latin_Celsus", [[list(w) for w in ln] for ln in lat_lines], lat_lines, seed=6965),
        eval_dual_profile("Normal_Old_Italian", [[list(w) for w in ln] for ln in ita_lines], ita_lines, seed=6966),
        eval_dual_profile("Abjad_Latin_Celsus", [[list(w) for w in ln] for ln in abj_lat_lines], abj_lat_lines, seed=6967),
    ]

    out = {
        "experiment": "Exp696: Dual-Debiased MS 408 Re-Diagnosis (100% Comma-Fused + BPE-35 / Paleo-L2 Collapse)",
        "profiles": profiles,
        "summary": {
            "raw_mean_len": profiles[0]["mean_len"],
            "fused_mean_len": profiles[1]["mean_len"],
            "fused_k1000_merge_pct": profiles[1]["k1000_merge_pct"],
            "fused_wrap_ret_pct": profiles[1]["wrap_ret_pct"],
            "fused_bpe35_h2": profiles[3]["h2_bits"],
            "fused_bpe35_skew": profiles[3]["len_skewness"],
            "fused_bpe35_adj_len_r": profiles[3]["adj_len_r"],
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp696_dual_debiased_comma_fused_bpe35_rediagnosis.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=" * 104)
    print("EXP696 — DUAL-DEBIASED MS 408 (100% COMMA-FUSED + BPE-35 / PALEO-L2)")
    print("=" * 104)
    print(f"{'Stream':25s} | {'Len':>4s} | {'CV':>5s} | {'Skew':>6s} | {'h2':>5s} | {'inMI':>6s} | {'Wrap%':>5s} | {'Mrg%':>5s} | {'adj_r':>7s}")
    print("-" * 104)
    for p in profiles:
        print(f"{p['stream']:25s} | {p['mean_len']:4.2f} | {p['len_cv']:5.3f} | {p['len_skewness']:+6.3f} | {p['h2_bits']:5.3f} | {p['inline_mi']:6.4f} | {p['wrap_ret_pct']:5.1f} | {p['k1000_merge_pct']:5.2f} | {p['adj_len_r']:+7.4f}")
    return out


if __name__ == "__main__":
    run_exp696()
