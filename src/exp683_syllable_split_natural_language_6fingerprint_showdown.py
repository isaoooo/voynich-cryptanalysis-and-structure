#!/usr/bin/env python3
"""
Exp683 (ブレイクスルー1・仮説破壊テスト): Could Voynich Spaces Be Syllable/Morpheme Breaks Inside
Natural-Language Words? Direct 6-Fingerprint Showdown vs Syllable-Split Latin & Old Italian
==================================================================================================
Hypothesis under test:
  If a natural language (Latin Celsus, Old Italian) has its words split into syllables separated by
  spaces — while line breaks remain strictly at TRUE word boundaries — does it reproduce MS 408's
  6 signature paradoxes simultaneously?
    1. Within-Line Ending->Onset Excess MI (`+0.186b`)
    2. Line-Wrap Reset Retention (`~0%`, complete reset!)
    3. Mean Token Length (`~5.1 ch`)
    4. Character Conditional Entropy `h2` (`H(c_t | c_{t-2}, c_{t-1})`)
    5. Line-Final `W_last` Ending Lock (`max W_last OR`)
    6. Within-Line Adjacent Token-Length Correlation `r(len_i, len_{i+1})`!

Tested against: MS 408 (Actual), Syllable-Split Latin (Celsus), Syllable-Split Old Italian,
Normal Latin (Celsus), Normal Old Italian, and Mandarin Pinyin!
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff

VOWELS = set("aeiouy")


def syllabify_word(w: str) -> list[str]:
    """Deterministic romance/Latin CV(C) syllabifier: splits after vowel clusters when followed by CV."""
    if len(w) <= 3:
        return [w]
    syls = []
    cur = []
    n = len(w)
    i = 0
    while i < n:
        cur.append(w[i])
        if w[i] in VOWELS:
            # Consume consecutive vowels (diphthong)
            while i + 1 < n and w[i + 1] in VOWELS:
                i += 1
                cur.append(w[i])
            # Look ahead at consonants before next vowel
            j = i + 1
            while j < n and w[j] not in VOWELS:
                j += 1
            if j < n:  # there is another vowel ahead
                n_cons = j - (i + 1)
                if n_cons >= 2:
                    # Keep first consonant as coda of current syllable
                    i += 1
                    cur.append(w[i])
                syls.append("".join(cur))
                cur = []
        i += 1
    if cur:
        if syls and not any(c in VOWELS for c in cur):
            syls[-1] += "".join(cur)
        else:
            syls.append("".join(cur))
    return syls


def calc_mi(pairs: list[tuple[str, str]]) -> float:
    n = len(pairs)
    if n < 20:
        return 0.0
    c_xy = Counter(pairs)
    c_x = Counter(x for x, _ in pairs)
    c_y = Counter(y for _, y in pairs)
    mi = 0.0
    for (x, y), cnt in c_xy.items():
        p_xy = cnt / n
        mi += p_xy * np.log2(p_xy / ((c_x[x] / n) * (c_y[y] / n)))
    return float(mi)


def calc_h2(words: list[str]) -> float:
    c3 = Counter()
    c2 = Counter()
    for w in words:
        s = "^" + w + "$"
        for i in range(len(s) - 2):
            c3[s[i:i + 3]] += 1
            c2[s[i:i + 2]] += 1
    tot = sum(c3.values())
    if tot == 0:
        return 0.0
    h = 0.0
    for tri, cnt in c3.items():
        h -= (cnt / tot) * np.log2(cnt / c2[tri[:2]])
    return float(h)


def eval_stream(name: str, lines_ws: list[list[str]]) -> dict:
    in_pairs, wrap_pairs = [], []
    in_l1, in_l2 = [], []
    all_ws = []
    wl_end, int_end = Counter(), Counter()

    for idx, ws in enumerate(lines_ws):
        if len(ws) < 2:
            continue
        all_ws.extend(ws)
        for j in range(len(ws) - 1):
            a, b = ws[j], ws[j + 1]
            if a and b:
                in_pairs.append((a[-1], b[0]))
                in_l1.append(len(a))
                in_l2.append(len(b))
        for j, w in enumerate(ws):
            if len(w) >= 2:
                (wl_end if j == len(ws) - 1 else int_end)[w[-1]] += 1
        if idx + 1 < len(lines_ws) and lines_ws[idx + 1]:
            a, b = ws[-1], lines_ws[idx + 1][0]
            if a and b:
                wrap_pairs.append((a[-1], b[0]))

    # Bias-corrected Excess MI (subtract shuffled baseline)
    rng = np.random.default_rng(42)
    def excess_mi(pairs):
        obs = calc_mi(pairs)
        xs = [x for x, _ in pairs]
        ys = [y for _, y in pairs]
        nulls = [calc_mi(list(zip(xs, rng.permutation(ys)))) for _ in range(20)]
        return obs - float(np.mean(nulls))

    mi_in = excess_mi(in_pairs[:25000])
    mi_wr = excess_mi(wrap_pairs[:5000])
    ret_pct = 100.0 * mi_wr / max(1e-6, mi_in) if mi_in > 0.005 else 0.0

    # Max W_last OR among endings with freq >= 100
    tot_wl, tot_in = sum(wl_end.values()), sum(int_end.values())
    max_or = 1.0
    best_e = ""
    for ec, ci in int_end.items():
        cw = wl_end[ec]
        if (cw + ci) < 100:
            continue
        or_v, _ = fisher_exact([[cw, tot_wl - cw], [ci, tot_in - ci]])
        if or_v > max_or:
            max_or, best_e = float(or_v), ec

    r_len, p_len = spearmanr(in_l1[:25000], in_l2[:25000])
    h2 = calc_h2(all_ws[:30000])
    mean_len = float(np.mean([len(w) for w in all_ws]))

    return {
        "corpus": name,
        "n_lines": len(lines_ws),
        "mean_tok_len": round(mean_len, 2),
        "h2_bits": round(h2, 3),
        "inline_excess_mi": round(mi_in, 4),
        "wrap_excess_mi": round(mi_wr, 4),
        "wrap_retention_pct": round(ret_pct, 1),
        "max_wlast_or": round(max_or, 2),
        "max_wlast_end": best_e,
        "adj_len_r": round(float(r_len), 4),
        "adj_len_p": float(f"{p_len:.4g}"),
    }


def make_wrapped_lines(words: list[str], split_syl: bool = False, words_per_line: int = 8) -> list[list[str]]:
    lns = []
    if not split_syl:
        for i in range(0, len(words) - words_per_line, words_per_line):
            lns.append(words[i:i + words_per_line])
    else:
        # 4 true words per line -> ~9-10 syllable tokens per line, ALWAYS wrapping at true word boundary!
        for i in range(0, len(words) - 4, 4):
            toks = []
            for w in words[i:i + 4]:
                toks.extend(syllabify_word(w))
            if len(toks) >= 2:
                lns.append(toks)
    return lns


def run_exp683() -> dict:
    print("=" * 72)
    print("EXP 683 (BREAKTHROUGH 1): SYLLABLE-SPLIT LATIN/ITALIAN 6-FINGERPRINT TEST")
    print("=" * 72)

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_lines = [[t.word for t in ln.tokens] for ln in lines if ln.locus_class == "P" and len(ln.tokens) >= 2]

    celsus_ws = re.findall(r"[a-z]{2,}", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8", errors="ignore").lower())[:25000]
    ital_ws = re.findall(r"[a-z]{2,}", (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8", errors="ignore").lower())[:25000]
    pinyin_ws = re.findall(r"[a-z]{2,}", (ROOT / "data/corpora_compact/pinyin_mandarin.tsv").read_text(encoding="utf-8", errors="ignore").lower())[:25000]

    streams = [
        ("Voynich_MS408_Actual", ms_lines),
        ("SyllableSplit_Latin", make_wrapped_lines(celsus_ws, split_syl=True)),
        ("SyllableSplit_Italian", make_wrapped_lines(ital_ws, split_syl=True)),
        ("Normal_Latin_Celsus", make_wrapped_lines(celsus_ws, split_syl=False)),
        ("Normal_Old_Italian", make_wrapped_lines(ital_ws, split_syl=False)),
        ("Mandarin_Pinyin", make_wrapped_lines(pinyin_ws, split_syl=False)),
    ]

    rows = []
    print(f"  {'Corpus':22s} | {'Len':4s} | {'h2':5s} | {'InMI':6s} | {'WrMI':6s} | {'Ret%':5s} | {'WlastOR':7s} | {'AdjLen r':9s}")
    print("  " + "-" * 86)
    for nm, lns in streams:
        r = eval_stream(nm, lns)
        rows.append(r)
        print(
            f"  {r['corpus']:22s} | {r['mean_tok_len']:4.2f} | {r['h2_bits']:5.3f} | "
            f"{r['inline_excess_mi']:6.4f} | {r['wrap_excess_mi']:6.4f} | {r['wrap_retention_pct']:5.1f} | "
            f"{r['max_wlast_or']:5.2f}(-{r['max_wlast_end']}) | {r['adj_len_r']:+7.4f}"
        )

    out = {
        "experiment": "Exp683 (Breakthrough 1): Testing the Syllable-Split Natural Language Hypothesis Across 6 Simultaneous Fingerprints",
        "corpora": rows,
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp683_syllable_split_natural_language_6fingerprint_showdown.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp683()
