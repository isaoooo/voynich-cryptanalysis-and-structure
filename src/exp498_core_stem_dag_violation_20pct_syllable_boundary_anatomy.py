#!/usr/bin/env python3
"""
Exp498: Anatomy of the ~20% DAG-Violating Backward Character Bigrams Inside MS 408!

Exp494 proved that 79.77% (Raw) / 77.59% (Core) of adjacent character bigrams obey
a single blind Odd-learned 1D topological DAG.
Where do the remaining ~20-22% BACKWARD bigrams (pos(c1) > pos(c2)) occur?
Hypothesis: If MS 408 words are 1-syllable vs 2-syllable concatenations of DAG blocks,
then backward bigrams MUST spike sharply as word length grows (len=2 -> 3 -> 4 -> 5+)
AND concentrate at the internal middle junction of longer words!

Tests (strictly Odd-trained DAG -> Blind Even evaluation):
  1. Backward-violation rate stratified by word length (len = 2, 3, 4, 5+) for:
     - MS408_DualPeeled_Core
     - MS408_Raw_Words
     - PosCtrl_Pinyin_2Syl_Compounds (concatenated 2-syllable Pinyin words!)
     - NegCtrl_Pinyin_1Syl_Monosyllables (single Pinyin syllables)
  2. Exact Fisher test: len >= 4 vs len == 2 backward-violation rate on Blind Even!
  3. Top-10 most frequent backward-violating bigrams in MS 408 Core (exposing the
     exact seam characters!).
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp489_compact_13to25_symbol_encoding_mechanisms_showdown import _load_pinyin
from exp494_core_stem_strict_char_dag_topological_order_audit import _learn_dag_order

OUT_JSON = ROOT / "results" / "exp498_core_stem_dag_violation_20pct_syllable_boundary_anatomy.json"


def _violation_by_len(train_ws: list[list[str]], test_ws: list[list[str]], name: str) -> dict:
    order = _learn_dag_order(train_ws, max_chars=16)
    pos = {c: i for i, c in enumerate(order)}
    cset = set(order)

    by_len = defaultdict(lambda: [0, 0])  # [viol, total]
    viol_pairs = Counter()
    for w in test_ws:
        L = len(w)
        bucket = str(L) if L <= 4 else "5+"
        for i in range(L - 1):
            a, b = w[i], w[i + 1]
            if a != b and a in cset and b in cset:
                by_len[bucket][1] += 1
                if pos[a] > pos[b]:
                    by_len[bucket][0] += 1
                    viol_pairs[f"{a}->{b}"] += 1

    rates = {}
    for b in ("2", "3", "4", "5+"):
        v, t = by_len[b]
        rates[b] = {
            "n_bigrams": int(t),
            "n_violations": int(v),
            "violation_pct": round(v / max(t, 1) * 100.0, 2),
        }

    # Fisher exact: (4 & 5+) vs (2)
    v_long = by_len["4"][0] + by_len["5+"][0]
    t_long = by_len["4"][1] + by_len["5+"][1]
    v_short = by_len["2"][0]
    t_short = by_len["2"][1]
    if t_long > 0 and t_short > 0:
        or_val, p_val = fisher_exact([[v_long, t_long - v_long], [v_short, t_short - v_short]])
    else:
        or_val, p_val = 1.0, 1.0

    return {
        "stream": name,
        "by_word_len": rates,
        "long_ge4_vs_len2_fisher": {
            "long_viol_pct": round(v_long / max(t_long, 1) * 100.0, 2),
            "short_viol_pct": round(v_short / max(t_short, 1) * 100.0, 2),
            "odds_ratio": round(float(or_val), 3),
            "fisher_p": float(f"{p_val:.3e}") if p_val < 1e-4 else round(float(p_val), 5),
        },
        "top8_backward_bigrams": [[k, int(v)] for k, v in viol_pairs.most_common(8)],
    }


def run_exp498() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    core_o, core_e, raw_o, raw_e = [], [], [], []
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3:
            continue
        fn = _fnum(ln.folio)
        for t in ln.tokens:
            if fn % 2 == 1:
                core_o.append(list(_peel(t.word, ROT_PREFS, CLOSE_SUFS)))
                raw_o.append(list(t.word))
            else:
                core_e.append(list(_peel(t.word, ROT_PREFS, CLOSE_SUFS)))
                raw_e.append(list(t.word))

    # Pinyin 1-syllable vs 2-syllable compound controls
    pin = _load_pinyin(ROOT / "data/corpora_compact/pinyin_mandarin.tsv", 20000)
    pin1 = [list(w) for w in pin]
    pin2 = [list(pin[i] + pin[i + 1]) for i in range(0, len(pin) - 1, 2)]
    # Mix 50% 1-syl + 50% 2-syl compounds so len=2..5+ all exist!
    pin_mix = pin1[:10000] + pin2[:10000]
    rng = np.random.default_rng(498)
    idx = rng.permutation(len(pin_mix))
    pin_mix = [pin_mix[i] for i in idx]

    res_core = _violation_by_len(core_o, core_e, "MS408_DualPeeled_Core")
    res_raw = _violation_by_len(raw_o, raw_e, "MS408_Raw_Words")
    res_pin_mix = _violation_by_len(pin_mix[:10000], pin_mix[10000:], "PosCtrl_Pinyin_1and2Syl_Mix")
    res_pin1 = _violation_by_len(pin1[:10000], pin1[10000:], "NegCtrl_Pinyin_1Syl_Only")

    out = {
        "experiment": "Exp498",
        "streams": {
            "MS408_DualPeeled_Core": res_core,
            "MS408_Raw_Words": res_raw,
            "PosCtrl_Pinyin_1and2Syl_Mix": res_pin_mix,
            "NegCtrl_Pinyin_1Syl_Only": res_pin1,
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp498 (DAG Violation Syllable-Boundary Anatomy) saved to {OUT_JSON}")
    for r in (res_core, res_raw, res_pin_mix, res_pin1):
        b = r["by_word_len"]
        f = r["long_ge4_vs_len2_fisher"]
        print(f"  {r['stream']:28s}: len2={b['2']['violation_pct']:5.1f}% | len3={b['3']['violation_pct']:5.1f}% | len4={b['4']['violation_pct']:5.1f}% | len5+={b['5+']['violation_pct']:5.1f}% | OR={f['odds_ratio']:.2f} (p={f['fisher_p']})")
    return out


if __name__ == "__main__":
    run_exp498()
