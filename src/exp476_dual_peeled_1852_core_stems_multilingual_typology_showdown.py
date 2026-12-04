#!/usr/bin/env python3
"""
Exp476: Multilingual Typological Showdown of MS 408's 1,852 Dual-Peeled Core Stems
Against 6 Authentic Language Benchmarks (Stemmed Latin, Stemmed Italian, Abjad Latin,
Mandarin Pinyin, Raw Latin, Raw Old Italian) at Matched N = 20,000!

Compares on a 5D Typological Fingerprint:
  1. mean_stem_len (characters per stem)
  2. char_H1 (unigram character entropy in bits)
  3. char_H2 (conditional bigram character entropy H(c_i|c_{i-1}) in bits)
  4. ttr_20k (Type-Token Ratio at matched N = 20,000)
  5. zipf_alpha (Zipf slope on ranks 10..500)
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

OUT_JSON = ROOT / "results" / "exp476_dual_peeled_1852_core_stems_multilingual_typology_showdown.json"
ROT_PREFS = ("qo", "ch", "sh", "o", "d")
CLOSE_SUFS = ("aiin", "edy", "ain", "iin", "ey", "dy", "ol", "or", "al", "ar", "in", "am", "om", "ym", "m", "g", "y", "r", "l", "n", "s")
LAT_PREFS = ("con", "per", "sub", "pro", "dis", "in", "ad", "ex", "de", "re")
LAT_SUFS = ("orum", "arum", "ibus", "tur", "ntur", "mus", "tis", "us", "um", "is", "em", "ae", "am", "as", "os", "es", "er", "or", "ur", "it", "at", "et", "nt", "re", "a", "e", "i", "o", "u")
IT_PREFS = ("con", "per", "dis", "in", "ri", "di", "ra")
IT_SUFS = ("mente", "zione", "ando", "endo", "ato", "ata", "ati", "ate", "are", "ere", "ire", "ono", "ano", "to", "ta", "ti", "te", "no", "re", "o", "a", "i", "e")


def _peel_generic(w: str, prefs: tuple, sufs: tuple) -> str:
    s = w
    for p in prefs:
        if s.startswith(p) and len(s) > len(p) + 2:
            s = s[len(p):]
            break
    for sf in sufs:
        if s.endswith(sf) and len(s) > len(sf) + 1:
            s = s[:-len(sf)]
            break
    return s


def _abjad_strip(w: str) -> str:
    c = "".join(ch for ch in w if ch not in "aeiou")
    return c if len(c) >= 1 else w


def _fingerprint_5d(tokens: list[str]) -> dict:
    n = len(tokens)
    cnt = Counter(tokens)
    V = len(cnt)
    ttr = V / max(n, 1)
    mean_len = float(np.mean([len(w) for w in tokens]))

    # Character H1 and conditional H2 inside tokens (with boundary markers)
    uni = Counter()
    bg = Counter()
    for w in tokens:
        s = "^" + w + "$"
        for i in range(len(s) - 1):
            uni[s[i]] += 1
            bg[(s[i], s[i + 1])] += 1
    ch_uni = Counter(ch for w in tokens for ch in w)
    tot_ch = max(sum(ch_uni.values()), 1)
    h1 = -sum((c / tot_ch) * math.log2(c / tot_ch) for c in ch_uni.values())
    tot_bg = max(sum(bg.values()), 1)
    h2 = -sum((c / tot_bg) * math.log2(c / uni[a]) for (a, _), c in bg.items())

    # Zipf slope on ranks 10..min(500, V)
    freqs = [c for _, c in cnt.most_common(min(500, V))]
    r_lo = 10
    r_hi = len(freqs)
    if r_hi > r_lo + 5:
        xs = np.log(np.arange(r_lo, r_hi + 1, dtype=float))
        ys = np.log(np.array(freqs[r_lo - 1:r_hi], dtype=float))
        zipf_a = float(-np.polyfit(xs, ys, 1)[0])
    else:
        zipf_a = 0.0

    return {
        "n_tokens": n,
        "vocab_V": V,
        "mean_stem_len": round(mean_len, 3),
        "char_H1": round(float(h1), 4),
        "char_H2": round(float(h2), 4),
        "ttr_20k": round(float(ttr), 4),
        "zipf_alpha": round(float(zipf_a), 4),
    }


def run_exp476() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_dp = []
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3:
            continue
        for t in ln.tokens:
            ms_dp.append(_peel_generic(t.word, ROT_PREFS, CLOSE_SUFS))

    N = min(20000, len(ms_dp))
    celsus_w = [w.lower() for w in re.findall(r"[A-Za-z]{2,}", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8", errors="ignore"))][:N]
    ital_w = [w.lower() for w in re.findall(r"[A-Za-z]{2,}", (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8", errors="ignore"))][:N]

    # Mandarin Pinyin tokens
    pin_lines = (ROOT / "data/corpora_compact/pinyin_mandarin.tsv").read_text(encoding="utf-8", errors="ignore").splitlines()
    pin_w = []
    for ln in pin_lines:
        for tok in re.findall(r"[a-z]{2,}", ln.lower()):
            pin_w.append(tok)
            if len(pin_w) >= N:
                break
        if len(pin_w) >= N:
            break
    if len(pin_w) < N and pin_w:
        pin_w = (pin_w * ((N // len(pin_w)) + 1))[:N]

    corpora = {
        "MS408_Dual_Peeled_Core": _fingerprint_5d(ms_dp[:N]),
        "Latin_Celsus_Dual_Peeled": _fingerprint_5d([_peel_generic(w, LAT_PREFS, LAT_SUFS) for w in celsus_w]),
        "Old_Italian_Dual_Peeled": _fingerprint_5d([_peel_generic(w, IT_PREFS, IT_SUFS) for w in ital_w]),
        "Latin_Abjad_Consonantal": _fingerprint_5d([_abjad_strip(w) for w in celsus_w]),
        "Mandarin_Pinyin_Syllables": _fingerprint_5d(pin_w[:N]),
        "Latin_Celsus_Raw": _fingerprint_5d(celsus_w),
        "Old_Italian_Raw": _fingerprint_5d(ital_w),
    }

    # Compute standardized 5D Euclidean distance from MS408_Dual_Peeled_Core
    keys5 = ["mean_stem_len", "char_H1", "char_H2", "ttr_20k", "zipf_alpha"]
    names = list(corpora.keys())
    mat = np.array([[corpora[nm][k] for k in keys5] for nm in names], dtype=float)
    zmat = (mat - mat.mean(axis=0)) / np.where(mat.std(axis=0) > 0, mat.std(axis=0), 1.0)
    ms_z = zmat[0]

    ranked = []
    for i in range(1, len(names)):
        dist = float(np.linalg.norm(zmat[i] - ms_z))
        ranked.append({"corpus": names[i], "std_5d_dist": round(dist, 3), **corpora[names[i]]})
    ranked.sort(key=lambda d: d["std_5d_dist"])

    result = {
        "experiment": "Exp476",
        "matched_N_tokens": N,
        "ms408_dual_peeled_core": corpora["MS408_Dual_Peeled_Core"],
        "ranked_closest_benchmarks": ranked,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp476 (1,852 Core Stems 5D Multilingual Showdown, N={N}) saved to {OUT_JSON}")
    m = result["ms408_dual_peeled_core"]
    print(f"  TARGET MS408_Dual_Peeled  : len={m['mean_stem_len']:.2f} | H1={m['char_H1']:.3f} | H2={m['char_H2']:.3f} | TTR={m['ttr_20k']:.4f} | Zipf={m['zipf_alpha']:.3f}")
    for d in ranked:
        print(f"    {d['corpus']:26s}: dist5D={d['std_5d_dist']:5.3f} | len={d['mean_stem_len']:.2f} | H1={d['char_H1']:.3f} | H2={d['char_H2']:.3f} | TTR={d['ttr_20k']:.4f} | Zipf={d['zipf_alpha']:.3f}")
    return result


if __name__ == "__main__":
    run_exp476()
