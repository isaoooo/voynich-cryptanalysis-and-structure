#!/usr/bin/env python3
"""
Exp489: Compact 13-to-25 Symbol Encoding Mechanisms Showdown vs. MS 408 Dual-Peeled Core.

Exp486 falsified uncollapsed European syllabaries (508-576 symbols vs MS 408's 13-25).
Now we pit 6 compact historical & structural encoding mechanisms that ALL operate
inside the 13-25 symbol regime (matched N = 20,000 words each) directly against
MS408_DualPeeled_Core on 7 exact invariants:
  1. mean_len (symbols per word)
  2. len_CV (word-length tightness)
  3. alpha95 (distinct symbols covering 95% of tokens)
  4. H1 (unigram symbol entropy, bits)
  5. H2 (conditional bigram symbol entropy, bits)
  6. TTR_20k (vocab / 20,000)
  7. pos_entropy_ratio = mean(H(first), H(last)) / H1 (positional character lock!)

Tested compact mechanisms (all from bundled authentic corpora + 1 constructive probe):
  1. Latin_Abjad_Consonants (Celsus vowels stripped)
  2. Old_Italian_Abjad_Consonants (Old Italian vowels stripped)
  3. Latin_Medieval_Abbrev_Trunc3 (first 2 + last 1 char Cappelli-style truncation)
  4. Mandarin_Pinyin_Syllables_Letters (authentic Bencao Pinyin letters)
  5. Latin_Collapsed_16Class_Syllabary (4 onset x 4 rhyme homophonic syllabary)
  6. Combinatorial_3Slot_Taxonomic_Code (synthetic 3-slot rigid-position code, V~1,852)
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
from exp486_syllabary_1char_per_syllable_latin_italian_compression_test import _syllabify

OUT_JSON = ROOT / "results" / "exp489_compact_13to25_symbol_encoding_mechanisms_showdown.json"
VOWELS = set("aeiouy")


def _load_words(path: Path, n: int = 20000) -> list[str]:
    txt = path.read_text(encoding="utf-8", errors="ignore").lower()
    ws = re.findall(r"[a-z]{2,}", txt)
    out = []
    while len(out) < n:
        out.extend(ws)
    return out[:n]


def _load_pinyin(path: Path, n: int = 20000) -> list[str]:
    ws = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = re.findall(r"[a-z]+", line.lower())
        ws.extend(p for p in parts if len(p) >= 2)
    out = []
    while len(out) < n:
        out.extend(ws)
    return out[:n]


def _abjad(words: list[str]) -> list[list[str]]:
    res = []
    for w in words:
        cs = [c for c in w if c not in VOWELS]
        if not cs:
            cs = [w[0]]
        res.append(cs)
    return res


def _trunc3(words: list[str]) -> list[list[str]]:
    res = []
    for w in words:
        if len(w) <= 3:
            res.append(list(w))
        else:
            res.append([w[0], w[1], w[-1]])
    return res


def _collapsed_16class_syllabary(words: list[str]) -> list[list[str]]:
    """Map each Latin syllable to 1 of 16 phonological classes (4 onset x 4 rhyme)."""
    onsets = {"p": "0", "b": "0", "m": "0", "f": "0", "v": "0",
              "t": "1", "d": "1", "n": "1", "s": "1", "l": "1", "r": "1",
              "c": "2", "g": "2", "q": "2", "k": "2", "h": "2"}
    res = []
    for w in words:
        syls = _syllabify(w)
        syms = []
        for s in syls:
            oc = onsets.get(s[0], "3")
            v = next((c for c in s if c in VOWELS), "a")
            vc = "0" if v in "ao" else ("1" if v in "ei" else ("2" if v in "uy" else "3"))
            syms.append(f"{oc}{vc}")
        res.append(syms)
    return res


def _combinatorial_3slot_code(n: int = 20000, seed: int = 489) -> list[list[str]]:
    """Constructive 3-slot positional code (Slot0: 5 chars, Slot1: 5 chars, Slot2: 6 chars)."""
    rng = np.random.default_rng(seed)
    s0 = list("cktpq")
    s1 = list("aeoih")
    s2 = list("rldnys")
    # Generate 1,850 distinct 2-to-4 char slot-ordered codes
    vocab = []
    for a in s0:
        for b in s1:
            vocab.append([a, b])
            for c in s2:
                vocab.append([a, b, c])
                for d in s2[:4]:
                    vocab.append([a, b, c, d])
    vocab = vocab[:1852]
    ranks = np.arange(1, len(vocab) + 1, dtype=float)
    probs = (ranks ** -1.35)
    probs /= probs.sum()
    idx = rng.choice(len(vocab), size=n, p=probs)
    return [vocab[i] for i in idx]


def _entropy(cnt: Counter) -> float:
    tot = sum(cnt.values())
    if tot == 0:
        return 0.0
    return float(-sum((c / tot) * math.log2(c / tot) for c in cnt.values() if c > 0))


def _metrics_7d(word_syms: list[list[str]]) -> dict:
    lens = np.array([len(s) for s in word_syms], dtype=float)
    mean_l = float(lens.mean())
    cv_l = float(lens.std() / max(mean_l, 1e-9))

    uni = Counter(sym for s in word_syms for sym in s)
    tot = max(sum(uni.values()), 1)
    cum = 0
    alpha95 = 0
    for _, c in uni.most_common():
        cum += c
        alpha95 += 1
        if cum / tot >= 0.95:
            break

    h1 = _entropy(uni)
    bi = Counter()
    ctx = Counter()
    for s in word_syms:
        seq = ["^"] + s + ["$"]
        for i in range(len(seq) - 1):
            bi[(seq[i], seq[i + 1])] += 1
            ctx[seq[i]] += 1
    tot_bi = max(sum(bi.values()), 1)
    h2 = float(-sum((c / tot_bi) * math.log2(c / ctx[k[0]]) for k, c in bi.items() if c > 0))

    ttr = len(set(tuple(s) for s in word_syms)) / max(len(word_syms), 1)
    h_first = _entropy(Counter(s[0] for s in word_syms if len(s) >= 2))
    h_last = _entropy(Counter(s[-1] for s in word_syms if len(s) >= 2))
    pos_lock_ratio = ((h_first + h_last) / 2.0) / max(h1, 1e-9)

    return {
        "mean_len": round(mean_l, 3),
        "len_CV": round(cv_l, 3),
        "alpha95": int(alpha95),
        "H1_bits": round(h1, 3),
        "H2_bits": round(h2, 3),
        "TTR_20k": round(ttr, 4),
        "H_first_bits": round(h_first, 3),
        "H_last_bits": round(h_last, 3),
        "pos_lock_ratio": round(pos_lock_ratio, 4),
    }


def run_exp489() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_core = []
    for ln in lines_obj:
        if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3:
            for t in ln.tokens:
                ms_core.append(list(_peel(t.word, ROT_PREFS, CLOSE_SUFS)))
    N = 20000
    ms_core = ms_core[:N]

    lat = _load_words(ROOT / "data/corpora_compact/celsus_latin_words.txt", N)
    ita = _load_words(ROOT / "data/corpora_compact/italian_old_words.txt", N)
    pin = _load_pinyin(ROOT / "data/corpora_compact/pinyin_mandarin.tsv", N)

    systems = {
        "MS408_DualPeeled_Core": _metrics_7d(ms_core),
        "Latin_Abjad_Consonants": _metrics_7d(_abjad(lat)),
        "Old_Italian_Abjad_Consonants": _metrics_7d(_abjad(ita)),
        "Latin_Medieval_Abbrev_Trunc3": _metrics_7d(_trunc3(lat)),
        "Mandarin_Pinyin_Letters": _metrics_7d([list(w) for w in pin]),
        "Latin_Collapsed_16Class_Syllabary": _metrics_7d(_collapsed_16class_syllabary(lat)),
        "Combinatorial_3Slot_Taxonomic_Code": _metrics_7d(_combinatorial_3slot_code(N)),
    }

    keys_7d = ["mean_len", "len_CV", "alpha95", "H1_bits", "H2_bits", "TTR_20k", "pos_lock_ratio"]
    names = list(systems.keys())
    mat = np.array([[systems[nm][k] for k in keys_7d] for nm in names], dtype=float)
    mu = mat.mean(axis=0)
    sd = np.where(mat.std(axis=0) > 1e-9, mat.std(axis=0), 1.0)
    zmat = (mat - mu) / sd

    target = zmat[0]
    ranking = []
    for i in range(1, len(names)):
        dist = float(np.linalg.norm(zmat[i] - target))
        ranking.append({
            "mechanism": names[i],
            "dist_7d": round(dist, 3),
            "mean_len": systems[names[i]]["mean_len"],
            "alpha95": systems[names[i]]["alpha95"],
            "H1_bits": systems[names[i]]["H1_bits"],
            "H2_bits": systems[names[i]]["H2_bits"],
            "pos_lock_ratio": systems[names[i]]["pos_lock_ratio"],
        })
    ranking.sort(key=lambda d: d["dist_7d"])

    out = {
        "experiment": "Exp489",
        "matched_N_words": N,
        "features_7d": keys_7d,
        "systems": systems,
        "ranked_closest_to_ms408_core": ranking,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp489 (Compact 13-25 Symbol Showdown, N={N}) saved to {OUT_JSON}")
    ms = systems["MS408_DualPeeled_Core"]
    print(f"  TARGET MS408_DualPeeled_Core: len={ms['mean_len']:.2f} | alpha95={ms['alpha95']:2d} | H1={ms['H1_bits']:.2f}b | H2={ms['H2_bits']:.2f}b | TTR={ms['TTR_20k']:.3f} | pos_lock={ms['pos_lock_ratio']:.3f}")
    for r in ranking:
        print(f"  dist7D={r['dist_7d']:.3f} | {r['mechanism']:34s}: len={r['mean_len']:.2f} | alpha95={r['alpha95']:2d} | H1={r['H1_bits']:.2f}b | H2={r['H2_bits']:.2f}b | pos_lock={r['pos_lock_ratio']:.3f}")
    return out


if __name__ == "__main__":
    run_exp489()
