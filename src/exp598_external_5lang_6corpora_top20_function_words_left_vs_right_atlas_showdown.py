#!/usr/bin/env python3
"""
Exp598 (External Decipherment Confrontation / 勝負手):
Top-20 High-Frequency Function-Word `Left vs Right JSD Asymmetry` Atlas Showdown Across
MS 408 (Currier-B & Currier-A) vs 6 Authentic Historical Corpora
(Latin Celsus, Latin Apicius, Latin Macer Hexameter, Old Italian, Classical Chinese Bencao & Shennong)
+ Within-Line Shuffled Negative Control.

Prior-check context (src/check_prior_experiments.py):
  - Directly tests the stunning typological discovery of Exp594 (Currier-B: 15/22 LEFT_TRIGGERED,
    0/22 RIGHT_GOVERNING, Odd->Even r=+0.892, 6.57x above shuffled null) and Exp596 (Currier-A)
    against authentic historical texts in Latin, Old Italian, and Classical Chinese.
  - Because `JSD_left` and `JSD_right` use the exact same context-category space within each
    corpus, `Asym = JSD_L - JSD_R` and the ratio of `LEFT_TRIGGERED` vs `RIGHT_GOVERNING`
    words among the Top-20 most frequent words is completely free of bin-count confounds!
  - Prediction:
      * Prepositional/Head-Initial European languages (Latin, Old Italian) MUST exhibit strong
        RIGHT_GOVERNING function words (prepositions, articles, conjunctions governing right NPs).
      * Classical Chinese (VO with final particles `也/者/矣/耳` + prepositions `以/于/为`)
        should exhibit a MIX of Left-Triggered final particles and Right-Governing prepositions.
      * Does ANY authentic historical corpus reproduce MS 408's extreme "Left-Triggered Dominant /
        Zero Right-Governing" asymmetry?
"""
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff

OUT_JSON = ROOT / "results" / "exp598_external_5lang_6corpora_top20_function_words_left_vs_right_atlas_showdown.json"


def _jsd_bits(c1: Counter, c2: Counter) -> float:
    keys = set(c1) | set(c2)
    t1, t2 = sum(c1.values()), sum(c2.values())
    if t1 == 0 or t2 == 0:
        return 0.0
    jsd = 0.0
    for k in keys:
        p = c1[k] / t1
        q = c2[k] / t2
        m = 0.5 * (p + q)
        if p > 0:
            jsd += 0.5 * p * math.log2(p / m)
        if q > 0:
            jsd += 0.5 * q * math.log2(q / m)
    return jsd


def _chunk_words(words: list[str], line_len: int = 9) -> list[list[str]]:
    return [words[i:i + line_len] for i in range(0, len(words) - line_len + 1, line_len)]


def _eval_corpus_top20(lines: list[list[str]], name: str, cat_fn, n_boot: int = 250, seed: int = 42, max_occ_per_word: int = 2500) -> dict:
    wc = Counter(w for ws in lines if len(ws) >= 3 for w in ws)
    top20 = [w for w, _ in wc.most_common(20)]

    bg_l, bg_r = Counter(), Counter()
    occ_by_w: dict[str, list[tuple[str, str]]] = {w: [] for w in top20}
    top20_set = set(top20)

    for ws in lines:
        L = len(ws)
        if L < 3:
            continue
        for i, w in enumerate(ws):
            lcat = "LINE_START" if i == 0 else cat_fn(ws[i - 1])
            rcat = "LINE_END" if i + 1 >= L else cat_fn(ws[i + 1])
            bg_l[lcat] += 1
            bg_r[rcat] += 1
            if w in top20_set:
                occ_by_w[w].append((lcat, rcat))

    rng = random.Random(seed)
    rows = []
    for w in top20:
        occ = occ_by_w[w]
        if len(occ) > max_occ_per_word:
            occ = rng.sample(occ, max_occ_per_word)
        n = len(occ)
        if n < 20:
            continue
        cl = Counter(o[0] for o in occ)
        cr = Counter(o[1] for o in occ)
        jl = _jsd_bits(cl, bg_l)
        jr = _jsd_bits(cr, bg_r)
        asym = jl - jr

        boots = []
        for _ in range(n_boot):
            samp = rng.choices(occ, k=n)
            bl = Counter(o[0] for o in samp)
            br = Counter(o[1] for o in samp)
            boots.append(_jsd_bits(bl, bg_l) - _jsd_bits(br, bg_r))

        p_l = float(np.mean([x <= 0.0 for x in boots]))
        p_r = float(np.mean([x >= 0.0 for x in boots]))
        if p_l < 0.05 and asym > 0.01:
            role = "LEFT_TRIGGERED"
        elif p_r < 0.05 and asym < -0.01:
            role = "RIGHT_GOVERNING"
        else:
            role = "SYMMETRIC"

        rows.append({
            "word": w,
            "n": n,
            "jsd_l": round(jl, 4),
            "jsd_r": round(jr, 4),
            "asym": round(asym, 4),
            "ratio_lr": round(jl / max(jr, 1e-4), 3),
            "boot_p_l": round(p_l, 4),
            "boot_p_r": round(p_r, 4),
            "role": role,
        })

    n_left = sum(1 for r in rows if r["role"] == "LEFT_TRIGGERED")
    n_right = sum(1 for r in rows if r["role"] == "RIGHT_GOVERNING")
    n_sym = sum(1 for r in rows if r["role"] == "SYMMETRIC")
    asyms = [r["asym"] for r in rows]
    left_share = n_left / max(n_left + n_right, 1)

    rows_sorted = sorted(rows, key=lambda x: x["asym"], reverse=True)
    return {
        "corpus": name,
        "n_evaluated": len(rows),
        "n_left_triggered": n_left,
        "n_right_governing": n_right,
        "n_symmetric": n_sym,
        "left_share_of_directional_pct": round(100.0 * left_share, 1),
        "mean_asym_bits": round(float(np.mean(asyms)), 4) if asyms else 0.0,
        "median_asym_bits": round(float(np.median(asyms)), 4) if asyms else 0.0,
        "mean_abs_asym_bits": round(float(np.mean([abs(x) for x in asyms])), 4) if asyms else 0.0,
        "top3_left_triggered": [f"{r['word']}({r['asym']:+.3f})" for r in rows_sorted[:3]],
        "top3_right_governing": [f"{r['word']}({r['asym']:+.3f})" for r in rows_sorted[-3:][::-1]],
    }


def run_exp598() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_b = [
        [t.word for t in ln.tokens]
        for ln in lines_obj
        if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and str(ln.language) == "B"
    ]
    ms_a = [
        [t.word for t in ln.tokens]
        for ln in lines_obj
        if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and str(ln.language) == "A"
    ]
    rng = random.Random(42)
    ms_b_shuf = [rng.sample(ws, len(ws)) for ws in ms_b]

    lat_data = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text())
    apicius_w = [w.lower() for w in lat_data["corpora"]["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha()]
    macer_w = [w.lower() for w in lat_data["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha()]
    celsus_w = [w.lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text().split() if w.isalpha()]
    ital_w = [w.lower() for w in (ROOT / "data/corpora_compact/italian_old_words.txt").read_text().split() if w.isalpha()]

    # Classical Chinese: take first 60,000 chars of Bencao + full Shennong
    bc_txt = (ROOT / "data/corpora_compact/bencao_train.txt").read_text(encoding="utf-8")[:60000]
    bc_chars = [ch for ch in bc_txt if "\u4e00" <= ch <= "\u9fff"]
    sn_txt = (ROOT / "data/corpora_compact/shennong_test.txt").read_text(encoding="utf-8")
    sn_chars = [ch for ch in sn_txt if "\u4e00" <= ch <= "\u9fff"]

    end2 = lambda w: w[-2:] if len(w) >= 2 else w

    # For Classical Chinese, map top-60 chars to themselves and rest to OTHER (comparable to ~60 2-char ending bins)
    bc_top60 = {c for c, _ in Counter(bc_chars).most_common(60)}
    sn_top60 = {c for c, _ in Counter(sn_chars).most_common(60)}
    cat_bc = lambda ch: ch if ch in bc_top60 else "OTHER"
    cat_sn = lambda ch: ch if ch in sn_top60 else "OTHER"

    results = [
        _eval_corpus_top20(ms_b, "MS408_CurrierB_Top20", end2),
        _eval_corpus_top20(ms_a, "MS408_CurrierA_Top20", end2),
        _eval_corpus_top20(ms_b_shuf, "MS408_CurrierB_Shuffled_NegCtrl", end2),
        _eval_corpus_top20(_chunk_words(celsus_w, 9), "Latin_Celsus_Prose_Top20", end2),
        _eval_corpus_top20(_chunk_words(apicius_w, 9), "Latin_Apicius_Recipes_Top20", end2),
        _eval_corpus_top20(_chunk_words(macer_w, 7), "Latin_Macer_Hexameter_Top20", end2),
        _eval_corpus_top20(_chunk_words(ital_w, 9), "Old_Italian_Prose_Top20", end2),
        _eval_corpus_top20(_chunk_words(bc_chars, 9), "Classical_Chinese_Bencao_Top20", cat_bc),
        _eval_corpus_top20(_chunk_words(sn_chars, 9), "Classical_Chinese_Shennong_Top20", cat_sn),
    ]

    out = {
        "experiment": "Exp598 (External Decipherment Confrontation): Top-20 Function-Word Left vs Right JSD Atlas Across MS 408 & 6 Authentic Historical Corpora",
        "corpora": results,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp598()
