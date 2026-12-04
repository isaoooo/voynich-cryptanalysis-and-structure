#!/usr/bin/env python3
"""
Exp493 (150-Figure Milestone): 3-Gate Showdown Between Exp489's Compact Winners —
Old Italian Abjad vs. Latin Abjad vs. Collapsed 16-Class Syllabary vs. MS 408 Core!

Exp489 showed that Old Italian Abjad (dist7D=1.403) and Collapsed 16-Class Syllabary
(dist7D=2.332) come closest to MS 408's Dual-Peeled Core in 7D symbol statistics.
Now we test whether ANY of them survive 3 deeper structural gates (matched N=20,000,
wrapped into matched 9-word lines & 200-word pseudo-folios):
  Gate 1 — Line-Position Specialization:
           Std of mean relative line position across Top-50 most frequent stems
           (MS 408's core has massive positional lock; wrapped natural text is ~flat).
  Gate 2 — Within-Block Lexical Burstiness:
           Mean Fano dispersion (var/mean) across 100-word blocks for medium-frequency
           stems (count 10..200).
  Gate 3 — Character Bigram Directional Asymmetry (Arrow of Time Inside Stems):
           KL(P(c1, c2) || P(c2, c1)) in bits for within-stem character bigrams.
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel,
)
from exp489_compact_13to25_symbol_encoding_mechanisms_showdown import (
    _load_words, _abjad, _collapsed_16class_syllabary,
)

OUT_JSON = ROOT / "results" / "exp493_150fig_milestone_abjad_vs_collapsed_syllabary_3gate_showdown.json"


def _eval_3gates(lines_of_syms: list[list[list[str]]], name: str) -> dict:
    # Flatten for counts & block burstiness
    flat_stems = ["".join(s) for ln in lines_of_syms for s in ln]
    flat_syms = [s for ln in lines_of_syms for s in ln]
    cnt = Counter(flat_stems)

    # Gate 1: Line-position specialization across Top-50 stems
    top50 = [w for w, _ in cnt.most_common(50)]
    pos_map = defaultdict(list)
    for ln in lines_of_syms:
        n = len(ln)
        if n < 3:
            continue
        for j, s in enumerate(ln):
            w = "".join(s)
            if w in pos_map or w in top50:
                pos_map[w].append(j / (n - 1))
    top50_means = [float(np.mean(pos_map[w])) for w in top50 if len(pos_map[w]) >= 10]
    g1_pos_std = float(np.std(top50_means)) if top50_means else 0.0
    g1_pos_range = float(max(top50_means) - min(top50_means)) if top50_means else 0.0

    # Gate 2: 100-word block Fano burstiness for medium-freq stems (10..200)
    n_blocks = len(flat_stems) // 100
    med_vocab = [w for w, c in cnt.items() if 10 <= c <= 200]
    block_cnts = [Counter(flat_stems[b * 100:(b + 1) * 100]) for b in range(n_blocks)]
    fanos = []
    for w in med_vocab:
        arr = np.array([bc[w] for bc in block_cnts], dtype=float)
        m = arr.mean()
        if m > 0:
            fanos.append(float(arr.var() / m))
    g2_fano = float(np.mean(fanos)) if fanos else 1.0

    # Gate 3: Within-stem character bigram directional asymmetry KL(P(a,b) || P(b,a))
    bi = Counter()
    for s in flat_syms:
        for i in range(len(s) - 1):
            bi[(s[i], s[i + 1])] += 1
    tot_bi = max(sum(bi.values()), 1)
    # Smoothed symmetric support
    all_pairs = set(bi.keys()) | {(b, a) for (a, b) in bi.keys()}
    eps = 0.5
    denom = tot_bi + eps * len(all_pairs)
    kl_asym = 0.0
    for (a, b) in all_pairs:
        p_ab = (bi[(a, b)] + eps) / denom
        p_ba = (bi[(b, a)] + eps) / denom
        kl_asym += p_ab * math.log2(p_ab / p_ba)

    # Gate pass thresholds calibrated to MS 408 Core
    return {
        "stream": name,
        "n_tokens": len(flat_stems),
        "gate1_top50_pos_std": round(g1_pos_std, 4),
        "gate1_top50_pos_range": round(g1_pos_range, 4),
        "gate2_med_fano_burstiness": round(g2_fano, 4),
        "gate3_char_bigram_asym_kl_bits": round(kl_asym, 4),
    }


def _wrap_lines(word_syms: list[list[str]], width: int = 9) -> list[list[list[str]]]:
    return [word_syms[i:i + width] for i in range(0, len(word_syms) - width + 1, width)]


def run_exp493() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_lines = []
    n_tok = 0
    N = 20000
    for ln in lines_obj:
        if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3:
            row = [list(_peel(t.word, ROT_PREFS, CLOSE_SUFS)) for t in ln.tokens]
            ms_lines.append(row)
            n_tok += len(row)
            if n_tok >= N:
                break

    lat = _load_words(ROOT / "data/corpora_compact/celsus_latin_words.txt", N)
    ita = _load_words(ROOT / "data/corpora_compact/italian_old_words.txt", N)

    res_ms = _eval_3gates(ms_lines, "MS408_DualPeeled_Core")
    res_ita_abj = _eval_3gates(_wrap_lines(_abjad(ita)), "Old_Italian_Abjad_Consonants")
    res_lat_abj = _eval_3gates(_wrap_lines(_abjad(lat)), "Latin_Abjad_Consonants")
    res_lat_syl = _eval_3gates(_wrap_lines(_collapsed_16class_syllabary(lat)), "Latin_Collapsed_16Class_Syllabary")

    # Also test MS 408 with within-line shuffled word order as a negative control for Gate 1!
    rng = np.random.default_rng(493)
    ms_shuf_lines = []
    for ln in ms_lines:
        cp = list(ln)
        rng.shuffle(cp)
        ms_shuf_lines.append(cp)
    res_ms_shuf = _eval_3gates(ms_shuf_lines, "MS408_Core_LineShuffled_NegCtrl")

    streams = {
        r["stream"]: r for r in [res_ms, res_ita_abj, res_lat_abj, res_lat_syl, res_ms_shuf]
    }
    ratios = {
        "ms408_over_italian_abjad_pos_std": round(res_ms["gate1_top50_pos_std"] / max(res_ita_abj["gate1_top50_pos_std"], 1e-6), 2),
        "ms408_over_latin_abjad_pos_std": round(res_ms["gate1_top50_pos_std"] / max(res_lat_abj["gate1_top50_pos_std"], 1e-6), 2),
        "ms408_over_italian_abjad_asym_kl": round(res_ms["gate3_char_bigram_asym_kl_bits"] / max(res_ita_abj["gate3_char_bigram_asym_kl_bits"], 1e-6), 2),
        "ms408_over_latin_16syl_asym_kl": round(res_ms["gate3_char_bigram_asym_kl_bits"] / max(res_lat_syl["gate3_char_bigram_asym_kl_bits"], 1e-6), 2),
    }

    out = {
        "experiment": "Exp493_150Fig_Milestone",
        "matched_N_words": N,
        "streams": streams,
        "key_ratios": ratios,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp493 (150-Fig Milestone: 3-Gate Compact Showdown) saved to {OUT_JSON}")
    for r in [res_ms, res_ita_abj, res_lat_abj, res_lat_syl, res_ms_shuf]:
        print(f"  {r['stream']:34s}: G1_pos_std={r['gate1_top50_pos_std']:.4f} (rng={r['gate1_top50_pos_range']:.3f}) | G2_Fano={r['gate2_med_fano_burstiness']:.3f} | G3_KL_asym={r['gate3_char_bigram_asym_kl_bits']:.3f}b")
    print(f"  Ratios: {ratios}")
    return out


if __name__ == "__main__":
    run_exp493()
