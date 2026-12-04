#!/usr/bin/env python3
"""
Exp486: Direct Syllabary / 1-Glyph-Per-Syllable Test — Does MS 408 Match a
Latin or Old-Italian Syllabary (1 EVA Glyph = 1 Syllable, or 1 Multi-Char Block = 1 Syllable)?

Syllabifies authentic Latin Celsus and Old Italian (N = 20,000 words each) into exact
phonological syllables (each distinct syllable = 1 symbol) and compares 5 invariants
against MS 408 (EVA characters, EVA multi-char blocks, and Dual-Peeled Core):
  1. mean_symbols_per_word
  2. word_len_CV (tightness of word-length distribution)
  3. alphabet_size_95pct_cov (distinct symbols covering 95% of text)
  4. symbol_H1 (unigram symbol entropy in bits)
  5. symbol_H2 (conditional bigram symbol entropy in bits)
"""
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel,
)

OUT_JSON = ROOT / "results" / "exp486_syllabary_1char_per_syllable_latin_italian_compression_test.json"
VOWELS = set("aeiouy")
EVA_BLOCKS = ("aiin", "iin", "ain", "edy", "ch", "sh", "qo", "ee", "ckh", "cth", "cph", "cfh", "dy", "ey", "ol", "or", "al", "ar")


def _syllabify(word: str) -> list[str]:
    """Simple phonological vowel-nucleus syllabifier for Latin/Italian."""
    w = word.lower()
    syls = []
    cur = ""
    has_v = False
    for i, ch in enumerate(w):
        is_v = ch in VOWELS
        if has_v and not is_v:
            # Look ahead: if next char is vowel, start new syllable with this consonant (CV)
            if i + 1 < len(w) and w[i + 1] in VOWELS:
                syls.append(cur)
                cur = ch
                has_v = False
            else:
                cur += ch
        else:
            cur += ch
            if is_v:
                has_v = True
    if cur:
        if syls and not any(c in VOWELS for c in cur):
            syls[-1] += cur
        else:
            syls.append(cur)
    return syls if syls else [w]


def _tokenize_eva_blocks(word: str) -> list[str]:
    out = []
    i = 0
    while i < len(word):
        matched = False
        for blk in EVA_BLOCKS:
            if word.startswith(blk, i):
                out.append(blk)
                i += len(blk)
                matched = True
                break
        if not matched:
            out.append(word[i])
            i += 1
    return out


def _symbol_stats(word_sym_lists: list[list[str]]) -> dict:
    lens = np.array([len(s) for s in word_sym_lists], dtype=float)
    mean_l = float(lens.mean())
    cv_l = float(lens.std() / max(mean_l, 1e-9))

    uni = Counter(sym for s in word_sym_lists for sym in s)
    tot = max(sum(uni.values()), 1)
    # Alphabet size covering 95% of all symbol tokens
    cum = 0
    alpha95 = 0
    for _, c in uni.most_common():
        cum += c
        alpha95 += 1
        if cum / tot >= 0.95:
            break

    h1 = -sum((c / tot) * math.log2(c / tot) for c in uni.values())

    # Conditional bigram H2 inside words
    bg_u = Counter()
    bg = Counter()
    for s in word_sym_lists:
        seq = ["^"] + s + ["$"]
        for i in range(len(seq) - 1):
            bg_u[seq[i]] += 1
            bg[(seq[i], seq[i + 1])] += 1
    tot_bg = max(sum(bg.values()), 1)
    h2 = -sum((c / tot_bg) * math.log2(c / bg_u[a]) for (a, _), c in bg.items())

    return {
        "n_words": len(word_sym_lists),
        "mean_symbols_per_word": round(mean_l, 3),
        "word_len_CV": round(cv_l, 3),
        "alphabet_total": len(uni),
        "alphabet_size_95pct_cov": alpha95,
        "symbol_H1_bits": round(float(h1), 3),
        "symbol_H2_bits": round(float(h2), 3),
    }


def run_exp486() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_words = [t.word for ln in lines_obj if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 for t in ln.tokens][:20000]
    N = len(ms_words)

    celsus_w = [w.lower() for w in re.findall(r"[A-Za-z]{2,}", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8", errors="ignore"))][:N]
    ital_w = [w.lower() for w in re.findall(r"[A-Za-z]{2,}", (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8", errors="ignore"))][:N]

    systems = {
        "MS408_Raw_EVA_Chars": _symbol_stats([list(w) for w in ms_words]),
        "MS408_MultiChar_Blocks": _symbol_stats([_tokenize_eva_blocks(w) for w in ms_words]),
        "MS408_DualPeeled_Chars": _symbol_stats([list(_peel(w, ROT_PREFS, CLOSE_SUFS)) for w in ms_words]),
        "Latin_Celsus_Syllabary": _symbol_stats([_syllabify(w) for w in celsus_w]),
        "Old_Italian_Syllabary": _symbol_stats([_syllabify(w) for w in ital_w]),
        "Latin_Celsus_Letters": _symbol_stats([list(w) for w in celsus_w]),
    }

    result = {
        "experiment": "Exp486",
        "matched_N_words": N,
        "systems": systems,
        "key_verdict_ratios": {
            "latin_syllabary_alpha95_over_ms408_eva": round(systems["Latin_Celsus_Syllabary"]["alphabet_size_95pct_cov"] / max(systems["MS408_Raw_EVA_Chars"]["alphabet_size_95pct_cov"], 1), 2),
            "latin_syllabary_alpha95_over_ms408_blocks": round(systems["Latin_Celsus_Syllabary"]["alphabet_size_95pct_cov"] / max(systems["MS408_MultiChar_Blocks"]["alphabet_size_95pct_cov"], 1), 2),
            "latin_syllabary_H1_minus_ms408_blocks_bits": round(systems["Latin_Celsus_Syllabary"]["symbol_H1_bits"] - systems["MS408_MultiChar_Blocks"]["symbol_H1_bits"], 3),
        },
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp486 (Syllabary / 1-Glyph-Per-Syllable Direct Test, N={N}) saved to {OUT_JSON}")
    for name, d in systems.items():
        print(f"  {name:24s}: syms/w={d['mean_symbols_per_word']:4.2f} (CV={d['word_len_CV']:.2f}) | alpha95={d['alphabet_size_95pct_cov']:3d} | H1={d['symbol_H1_bits']:.2f}b | H2={d['symbol_H2_bits']:.2f}b")
    print(f"  Verdict ratios: {result['key_verdict_ratios']}")
    return result


if __name__ == "__main__":
    run_exp486()
