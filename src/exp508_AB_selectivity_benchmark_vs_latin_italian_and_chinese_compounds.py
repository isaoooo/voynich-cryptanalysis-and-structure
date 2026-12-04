#!/usr/bin/env python3
"""
Exp508: Benchmarking MS 408's [Block A -> Block B] Word-Formation Selectivity (U=0.608,
r=+0.933) Directly Against 4 Authentic Natural-Language 2-Part Compound Systems!

Matched sample size (n = 4,489 compound pairs each, split 50/50 Half1 -> Half2):
  1. MS408_2Block_Compounds (Real Target, Odd -> Even)
  2. Latin_Celsus_2Syl_Words (first syllable + remainder)
  3. Old_Italian_2Syl_Words (first syllable + remainder)
  4. Mandarin_Bencao_2Char_Words (authentic Shennong/Bencao adjacent Pinyin pairs)
  5. Latin_Real_Prefix_Plus_Stem (Celsus words with real prefixes in-/con-/ad-/ex-/de-/re-/per-/pro-/sub-/ab-)

Metrics:
  - Blind Half-2 normalized selectivity U = I(A;B) / min(H(A), H(B))
  - Excess MI above 500x shuffled pairing null (bits)
  - Blind Half-1 -> Half-2 20x25 PMI replication (Spearman r)
"""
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
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp486_syllabary_1char_per_syllable_latin_italian_compression_test import _syllabify
from exp489_compact_13to25_symbol_encoding_mechanisms_showdown import _load_words
from exp494_core_stem_strict_char_dag_topological_order_audit import _learn_dag_order
from exp497_authentic_shennong_bencao_pinyin_1line_herbal_4gate_test import _load_pinyin_map
from exp506_atomic_97blocks_A_to_B_word_formation_grammar_audit import _mi_selectivity, _pmi_mat

OUT_JSON = ROOT / "results" / "exp508_AB_selectivity_benchmark_vs_latin_italian_and_chinese_compounds.json"
LAT_PREFS = ("con", "per", "pro", "sub", "in", "ad", "ex", "de", "re", "ab")


def _eval_compound_system(pairs: list[tuple[str, str]], name: str, seed: int = 508) -> dict:
    n = len(pairs)
    mid = n // 2
    h1, h2 = pairs[:mid], pairs[mid:]

    obs_mi, obs_u = _mi_selectivity(h2)
    rng = np.random.default_rng(seed)
    a2 = [a for a, _ in h2]
    b2 = [b for _, b in h2]
    nulls = np.empty(500, dtype=float)
    for k in range(500):
        rng.shuffle(b2)
        nulls[k], _ = _mi_selectivity(list(zip(a2, b2)))
    ex_mi = obs_mi - float(nulls.mean())

    topA = [w for w, _ in Counter(a for a, _ in pairs).most_common(20)]
    topB = [w for w, _ in Counter(b for _, b in pairs).most_common(25)]
    pmi1, _ = _pmi_mat(h1, topA, topB)
    pmi2, _ = _pmi_mat(h2, topA, topB)
    r_rep, p_rep = spearmanr(pmi1.ravel(), pmi2.ravel())

    return {
        "system": name,
        "n_pairs": n,
        "V_A_half2": len(set(a2)),
        "V_B_half2": len(set(b2)),
        "obs_MI_bits": round(obs_mi, 3),
        "excess_MI_bits": round(ex_mi, 3),
        "normalized_selectivity_U": round(obs_u, 4),
        "blind_20x25_pmi_r": round(float(r_rep), 4),
        "blind_20x25_pmi_p": float(f"{p_rep:.3e}") if p_rep < 1e-4 else round(float(p_rep), 5),
    }


def run_exp508() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    odd_core = []
    for ln in lines_obj:
        if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and _fnum(ln.folio) % 2 == 1:
            for t in ln.tokens:
                odd_core.append(_peel(t.word, ROT_PREFS, CLOSE_SUFS))
    order = _learn_dag_order([list(w) for w in odd_core], max_chars=16)
    pos = {c: i for i, c in enumerate(order)}
    cset = set(order)

    ms_odd, ms_even = [], []
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3:
            continue
        fn = _fnum(ln.folio)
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
            if seam_idx is not None:
                if fn % 2 == 1:
                    ms_odd.append((pl[:seam_idx], pl[seam_idx:]))
                else:
                    ms_even.append((pl[:seam_idx], pl[seam_idx:]))
    ms_pairs = ms_odd + ms_even
    N = len(ms_pairs)

    # 2 & 3. Latin & Old Italian 2-syllable splits
    lat = _load_words(ROOT / "data/corpora_compact/celsus_latin_words.txt", 25000)
    ita = _load_words(ROOT / "data/corpora_compact/italian_old_words.txt", 25000)
    lat_2syl = []
    for w in lat:
        sy = _syllabify(w)
        if len(sy) >= 2:
            lat_2syl.append((sy[0], "".join(sy[1:])))
        if len(lat_2syl) >= N:
            break
    ita_2syl = []
    for w in ita:
        sy = _syllabify(w)
        if len(sy) >= 2:
            ita_2syl.append((sy[0], "".join(sy[1:])))
        if len(ita_2syl) >= N:
            break

    # 4. Mandarin Bencao 2-char Pinyin pairs
    pmap = _load_pinyin_map()
    txt_zh = (ROOT / "data/corpora_compact/shennong_test.txt").read_text(encoding="utf-8", errors="ignore")
    zh_syls = [pmap[c] for c in txt_zh if c in pmap]
    zh_2char = [(zh_syls[i], zh_syls[i + 1]) for i in range(0, len(zh_syls) - 1, 2)][:N]

    # 5. Latin Real Prefix + Stem
    lat_pref = []
    for w in lat:
        for pr in LAT_PREFS:
            if w.startswith(pr) and len(w) - len(pr) >= 3:
                lat_pref.append((pr, w[len(pr):]))
                break
        if len(lat_pref) >= N:
            break
    while len(lat_pref) < N:
        lat_pref.extend(lat_pref[:N - len(lat_pref)])

    res = [
        _eval_compound_system(ms_pairs, "MS408_2Block_Compounds", seed=508),
        _eval_compound_system(lat_2syl, "Latin_Celsus_2Syl_Words", seed=509),
        _eval_compound_system(ita_2syl, "Old_Italian_2Syl_Words", seed=510),
        _eval_compound_system(zh_2char, "Mandarin_Bencao_2Char_Words", seed=511),
        _eval_compound_system(lat_pref, "Latin_Real_Prefix_Plus_Stem", seed=512),
    ]

    out = {
        "experiment": "Exp508",
        "matched_n_pairs": N,
        "systems": {r["system"]: r for r in res},
        "summary_table": res,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp508 (A->B Selectivity Benchmark vs Natural Languages, n={N}) saved to {OUT_JSON}")
    for r in res:
        print(f"  {r['system']:28s}: U={r['normalized_selectivity_U']:.3f} | exMI={r['excess_MI_bits']:+.3f}b | 20x25 r={r['blind_20x25_pmi_r']:+.4f} | V_A={r['V_A_half2']:3d} V_B={r['V_B_half2']:4d}")
    return out


if __name__ == "__main__":
    run_exp508()
