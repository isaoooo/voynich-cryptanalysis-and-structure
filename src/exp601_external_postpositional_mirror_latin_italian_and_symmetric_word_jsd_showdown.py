#!/usr/bin/env python3
"""
Exp601 (External Decipherment Confrontation / 勝負手):
Symmetric Whole-Word & Near-Seam Top-20 Directional Asymmetry Showdown —
MS 408 (Currier-B & A) vs Forward & Mirror-Reversed (Postpositional) Latin/Italian
& Classical Chinese!

Prior-check context (src/check_prior_experiments.py):
  - Directly pairs with Exp600's seam-controlled decomposition (Whole-Word Top-60 symmetric
    AND Near-Seam Left_End vs Right_Onset) to eliminate any ending-vs-onset measurement bias
    across ALL external historical corpora!
  - Tests:
      1. MS408_CurrierB & MS408_CurrierA (+ Shuffled NegCtrl)
      2. Forward European Prepositional Corpora: Latin Celsus, Latin Apicius, Latin Macer, Old Italian
      3. Mirror-Reversed (Word-Order Reversed = Exact Theoretical Postpositional / Head-Final
         Positive Control!) Latin Celsus, Latin Apicius, Old Italian
      4. Classical Chinese (Bencao & Shennong)
  - On BOTH 100%-symmetric `WholeWord_Top60` AND `NearSeam (Left_End vs Right_Onset)`!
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

OUT_JSON = ROOT / "results" / "exp601_external_postpositional_mirror_latin_italian_and_symmetric_word_jsd_showdown.json"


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


def _eval_corpus_metrics(lines: list[list[str]], name: str, is_char_lang: bool = False, n_boot: int = 200, seed: int = 42, max_occ: int = 2500) -> dict:
    wc = Counter(w for ws in lines if len(ws) >= 3 for w in ws)
    top20 = [w for w, _ in wc.most_common(20)]
    top60 = {w for w, _ in wc.most_common(60)}
    w60 = lambda w: w if w in top60 else "OTHER"
    end2 = (lambda w: w) if is_char_lang else (lambda w: w[-2:] if len(w) >= 2 else w)
    ons2 = (lambda w: w) if is_char_lang else (lambda w: w[:2] if len(w) >= 2 else w)

    def _run(l_fn, r_fn) -> dict:
        bg_l, bg_r = Counter(), Counter()
        occ_by_w = {w: [] for w in top20}
        tset = set(top20)
        for ws in lines:
            L = len(ws)
            if L < 3:
                continue
            for i, w in enumerate(ws):
                lc = "LINE_START" if i == 0 else l_fn(ws[i - 1])
                rc = "LINE_END" if i + 1 >= L else r_fn(ws[i + 1])
                bg_l[lc] += 1
                bg_r[rc] += 1
                if w in tset:
                    occ_by_w[w].append((lc, rc))

        rng = random.Random(seed)
        n_l = n_r = n_s = 0
        asyms, jls, jrs = [], [], []
        for w in top20:
            occ = occ_by_w[w]
            if len(occ) > max_occ:
                occ = rng.sample(occ, max_occ)
            n = len(occ)
            if n < 20:
                continue
            jl = _jsd_bits(Counter(o[0] for o in occ), bg_l)
            jr = _jsd_bits(Counter(o[1] for o in occ), bg_r)
            asym = jl - jr
            boots = [
                _jsd_bits(Counter(o[0] for o in s), bg_l) - _jsd_bits(Counter(o[1] for o in s), bg_r)
                for s in (rng.choices(occ, k=n) for _ in range(n_boot))
            ]
            pl = float(np.mean([x <= 0.0 for x in boots]))
            pr = float(np.mean([x >= 0.0 for x in boots]))
            if pl < 0.05 and asym > 0.01:
                n_l += 1
            elif pr < 0.05 and asym < -0.01:
                n_r += 1
            else:
                n_s += 1
            asyms.append(asym)
            jls.append(jl)
            jrs.append(jr)

        return {
            "n_left": n_l,
            "n_right": n_r,
            "n_sym": n_s,
            "mean_jsd_l": round(float(np.mean(jls)), 4) if jls else 0.0,
            "mean_jsd_r": round(float(np.mean(jrs)), 4) if jrs else 0.0,
            "mean_asym": round(float(np.mean(asyms)), 4) if asyms else 0.0,
        }

    return {
        "corpus": name,
        "whole_word_symmetric": _run(w60, w60),
        "near_seam_symmetric": _run(end2, ons2) if not is_char_lang else _run(w60, w60),
    }


def run_exp601() -> dict:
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

    bc_txt = (ROOT / "data/corpora_compact/bencao_train.txt").read_text(encoding="utf-8")[:60000]
    bc_chars = [ch for ch in bc_txt if "\u4e00" <= ch <= "\u9fff"]

    ce_l = _chunk_words(celsus_w, 9)
    ap_l = _chunk_words(apicius_w, 9)
    mc_l = _chunk_words(macer_w, 7)
    it_l = _chunk_words(ital_w, 9)

    # Mirror-reversed (exact word-order reversed = theoretical Postpositional / Head-Final positive control!)
    ce_rev = [ws[::-1] for ws in ce_l]
    ap_rev = [ws[::-1] for ws in ap_l]
    it_rev = [ws[::-1] for ws in it_l]

    results = [
        _eval_corpus_metrics(ms_b, "MS408_CurrierB"),
        _eval_corpus_metrics(ms_a, "MS408_CurrierA"),
        _eval_corpus_metrics(ms_b_shuf, "MS408_CurrierB_Shuffled_NegCtrl"),
        _eval_corpus_metrics(ce_l, "Latin_Celsus_Forward"),
        _eval_corpus_metrics(ce_rev, "Latin_Celsus_MirrorReversed_PostPos"),
        _eval_corpus_metrics(ap_l, "Latin_Apicius_Forward"),
        _eval_corpus_metrics(ap_rev, "Latin_Apicius_MirrorReversed_PostPos"),
        _eval_corpus_metrics(mc_l, "Latin_Macer_Forward"),
        _eval_corpus_metrics(it_l, "Old_Italian_Forward"),
        _eval_corpus_metrics(it_rev, "Old_Italian_MirrorReversed_PostPos"),
        _eval_corpus_metrics(_chunk_words(bc_chars, 9), "Classical_Chinese_Bencao", is_char_lang=True),
    ]

    out = {
        "experiment": "Exp601 (External Decipherment Confrontation): Symmetric Whole-Word & Near-Seam Directional Asymmetry vs Forward & Mirror-Reversed Corpora",
        "corpora": results,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp601()
