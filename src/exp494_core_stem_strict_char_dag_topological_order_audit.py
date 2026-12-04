#!/usr/bin/env python3
"""
Exp494: Strict Word-Internal Character Order (DAG) Audit — Blind Odd -> Even
Topological Forward Compliance vs. Natural Languages, Abjads & Mandarin Pinyin!

Exp493 revealed that MS 408's 2.58-char dual-peeled core has 3.965 bits of
character-bigram directional asymmetry (2.6x-4.9x higher than Italian/Latin Abjads).
Here we learn the optimal 1D topological character order (maximizing forward
c1 -> c2 bigram mass via greedy + pairwise-swap hill climbing) strictly on Half 1
(Odd folios for MS 408), then evaluate strictly BLIND on Half 2 (Even folios):
  - % of all non-self adjacent character bigrams (c1 != c2) that flow strictly
    LEFT -> RIGHT in the frozen Half-1 topological order!
  - Compared directly against:
      1. MS408_DualPeeled_Core (Odd -> Blind Even)
      2. MS408_Raw_Words (Odd -> Blind Even)
      3. Mandarin_Pinyin_Syllables (authentic strict Onset->Glide->Vowel->Coda DAG!)
      4. Old_Italian_Abjad_Consonants
      5. Latin_Abjad_Consonants
      6. Latin_Celsus_Full_Words
"""
import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp489_compact_13to25_symbol_encoding_mechanisms_showdown import (
    _load_words, _load_pinyin, _abjad,
)

OUT_JSON = ROOT / "results" / "exp494_core_stem_strict_char_dag_topological_order_audit.json"


def _learn_dag_order(words: list[list[str]], max_chars: int = 16) -> list[str]:
    """Learn optimal 1D topological order of top characters maximizing forward c1->c2 count."""
    uni = Counter(c for w in words for c in w)
    chars = [c for c, _ in uni.most_common(max_chars)]
    cset = set(chars)
    bi = Counter()
    for w in words:
        for i in range(len(w) - 1):
            a, b = w[i], w[i + 1]
            if a != b and a in cset and b in cset:
                bi[(a, b)] += 1

    # Initialize by net out-degree ratio
    out_d = Counter()
    in_d = Counter()
    for (a, b), c in bi.items():
        out_d[a] += c
        in_d[b] += c
    order = sorted(chars, key=lambda ch: -(out_d[ch] - in_d[ch]) / max(out_d[ch] + in_d[ch], 1))

    # Pairwise adjacent & full swap hill climbing until local optimum
    def _score(ord_list: list[str]) -> int:
        pos = {ch: idx for idx, ch in enumerate(ord_list)}
        return sum(c for (a, b), c in bi.items() if pos[a] < pos[b])

    best_sc = _score(order)
    improved = True
    while improved:
        improved = False
        for i in range(len(order)):
            for j in range(i + 1, len(order)):
                order[i], order[j] = order[j], order[i]
                sc = _score(order)
                if sc > best_sc:
                    best_sc = sc
                    improved = True
                else:
                    order[i], order[j] = order[j], order[i]
    return order


def _eval_blind_dag(train_words: list[list[str]], test_words: list[list[str]], name: str, n_perm: int = 1000) -> dict:
    order = _learn_dag_order(train_words, max_chars=16)
    pos = {ch: idx for idx, ch in enumerate(order)}
    cset = set(order)

    bi_test = Counter()
    for w in test_words:
        for i in range(len(w) - 1):
            a, b = w[i], w[i + 1]
            if a != b and a in cset and b in cset:
                bi_test[(a, b)] += 1

    tot = max(sum(bi_test.values()), 1)
    fwd = sum(c for (a, b), c in bi_test.items() if pos[a] < pos[b])
    fwd_pct = fwd / tot * 100.0

    # Permutation test of frozen order on test bigrams
    rng = np.random.default_rng(494)
    nulls = np.empty(n_perm, dtype=float)
    base_ord = list(order)
    for k in range(n_perm):
        rng.shuffle(base_ord)
        p_map = {ch: idx for idx, ch in enumerate(base_ord)}
        nulls[k] = sum(c for (a, b), c in bi_test.items() if p_map[a] < p_map[b]) / tot * 100.0

    perm_p = float((np.sum(nulls >= fwd_pct) + 1) / (n_perm + 1))
    z_sc = float((fwd_pct - nulls.mean()) / max(nulls.std(), 1e-6))

    return {
        "stream": name,
        "n_test_bigrams": int(tot),
        "blind_forward_dag_pct": round(fwd_pct, 2),
        "null_mean_pct": round(float(nulls.mean()), 2),
        "z_score": round(z_sc, 2),
        "perm_p": round(perm_p, 5),
        "frozen_train_order": "".join(order),
    }


def run_exp494() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_core_odd, ms_core_even = [], []
    ms_raw_odd, ms_raw_even = [], []

    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3:
            continue
        fn = _fnum(ln.folio)
        for t in ln.tokens:
            pl = list(_peel(t.word, ROT_PREFS, CLOSE_SUFS))
            rw = list(t.word)
            if fn % 2 == 1:
                ms_core_odd.append(pl)
                ms_raw_odd.append(rw)
            else:
                ms_core_even.append(pl)
                ms_raw_even.append(rw)

    N = 20000
    lat = _load_words(ROOT / "data/corpora_compact/celsus_latin_words.txt", N)
    ita = _load_words(ROOT / "data/corpora_compact/italian_old_words.txt", N)
    pin = _load_pinyin(ROOT / "data/corpora_compact/pinyin_mandarin.tsv", N)

    lat_abj = _abjad(lat)
    ita_abj = _abjad(ita)
    lat_full = [list(w) for w in lat]
    pin_full = [list(w) for w in pin]

    results = [
        _eval_blind_dag(ms_core_odd, ms_core_even, "MS408_DualPeeled_Core"),
        _eval_blind_dag(ms_raw_odd, ms_raw_even, "MS408_Raw_Words"),
        _eval_blind_dag(pin_full[:10000], pin_full[10000:], "Mandarin_Pinyin_Syllables"),
        _eval_blind_dag(ita_abj[:10000], ita_abj[10000:], "Old_Italian_Abjad_Consonants"),
        _eval_blind_dag(lat_abj[:10000], lat_abj[10000:], "Latin_Abjad_Consonants"),
        _eval_blind_dag(lat_full[:10000], lat_full[10000:], "Latin_Celsus_Full_Words"),
    ]
    results.sort(key=lambda d: -d["blind_forward_dag_pct"])

    out = {
        "experiment": "Exp494",
        "ranked_by_blind_forward_dag_pct": results,
        "by_stream": {r["stream"]: r for r in results},
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp494 (Blind Word-Internal Character DAG Audit) saved to {OUT_JSON}")
    for r in results:
        print(f"  {r['stream']:30s}: Blind Fwd DAG = {r['blind_forward_dag_pct']:5.2f}% (z={r['z_score']:+5.2f}, p={r['perm_p']}) | order={r['frozen_train_order']}")
    return out


if __name__ == "__main__":
    run_exp494()
