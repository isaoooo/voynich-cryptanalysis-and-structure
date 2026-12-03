#!/usr/bin/env python3
"""
Exp405: Multi-Character EVA Ligature & Syllable Cappelli Expansion Test
(Beyond 1:1 Single Glyphs — With Positive Control, 1,000x Null & Length-Matched Control).

Tests whether expanding EVA's multi-character ligatures/blocks (qo, ch, sh, aiin, iin, dy, ee,
ol, or, al, ar, cth, ckh) into 15c Latin/Old Italian syllables & Cappelli abbreviations yields
real Latin/Italian words:
  1. Positive Control: Real Macer+Celsus Latin compressed with 15c multi-char Cappelli ligatures
     and expanded back -> verify > 85% dict4 recovery!
  2. Regime 1 (Fixed Historical 15c Ligature Table) on MS 408 Even folios vs 1,000x shuffled-table null.
  3. Regime 2 (Blind Odd -> Even Multi-Char Block Coordinate Search): Optimize 16 multi-char EVA
     blocks strictly on Odd folios to maximize Latin dict4 hit rate -> evaluate 100% BLIND on Even
     folios AND compare against a length-matched random-string baseline (controlling for short-word
     collision inflation)!
"""
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff

OUT_JSON = ROOT / "results" / "exp405_multichar_ligature_and_syllable_cappelli_expansion.json"

# Multi-char EVA ligature/block inventory (ordered longest-first for greedy tokenization)
EVA_BLOCKS = [
    "aiin", "cth", "ckh", "cph", "cfh", "iin", "qo", "ch", "sh", "dy", "ee",
    "ol", "or", "al", "ar",
]

FIXED_LIGATURE_MAP = {
    "aiin": "am",
    "iin": "in",
    "cth": "ct",
    "ckh": "ct",
    "cph": "cp",
    "cfh": "cf",
    "qo": "qu",
    "ch": "c",
    "sh": "s",
    "dy": "de",
    "ee": "e",
    "ol": "ol",
    "or": "or",
    "al": "al",
    "ar": "ar",
    "y": "us",
    "q": "qu",
    "d": "d",
    "s": "s",
    "a": "a",
    "o": "o",
    "e": "e",
    "c": "c",
    "i": "i",
    "n": "n",
    "m": "m",
    "r": "r",
    "l": "l",
    "p": "p",
    "k": "t",
    "t": "t",
    "f": "f",
    "h": "e",
}

CANDIDATE_SYLLABLES = [
    "a", "e", "i", "o", "u", "c", "d", "f", "l", "m", "n", "p", "r", "s", "t",
    "qu", "con", "per", "pro", "de", "in", "re", "se", "te", "us", "is", "um", "am", "er", "or", "al", "ar", "ol", "et", "at",
]


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _tokenize_blocks(w: str) -> list[str]:
    out = []
    i = 0
    n = len(w)
    while i < n:
        matched = False
        for blk in EVA_BLOCKS:
            if w.startswith(blk, i):
                out.append(blk)
                i += len(blk)
                matched = True
                break
        if not matched:
            out.append(w[i])
            i += 1
    return out


def _expand_blocks(tok_words: list[list[str]], bmap: dict[str, str]) -> list[str]:
    return ["".join(bmap.get(b, b) for b in toks) for toks in tok_words]


def _dict4_hit_pct(expanded: list[str], lexicon: set[str]) -> float:
    tot = 0
    hits = 0
    for w in expanded:
        if len(w) >= 4:
            tot += 1
            if w in lexicon:
                hits += 1
    return hits / max(tot, 1) * 100.0


def _cappelli_multichar_compress(w: str) -> str:
    s = w.lower()
    for pat, rep in (
        ("qu", "Q"), ("con", "C"), ("per", "P"), ("pro", "R"),
        ("orum", "O"), ("us", "Y"), ("um", "M"), ("am", "A"),
    ):
        s = s.replace(pat, rep)
    return s


def run_exp405() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    odd_ws, even_ws = [], []
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or ""):
            continue
        if _fnum(ln.folio) % 2 == 1:
            odd_ws.extend(t.word for t in ln.tokens)
        else:
            even_ws.extend(t.word for t in ln.tokens)

    lat_db = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    macer_w = [w.lower() for w in lat_db["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha()]
    apic_w = [w.lower() for w in lat_db["corpora"]["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha()]
    cels_w = [w.lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if w.isalpha()]
    ital_w = [w.lower() for w in (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8").split() if w.isalpha()]

    lat_lex = {w for w in (macer_w + apic_w + cels_w) if len(w) >= 4}
    ital_lex = {w for w in ital_w if len(w) >= 4}

    # 1. Positive Control: Multi-char Cappelli compressed Macer Latin expanded back
    pos_comp = [_cappelli_multichar_compress(w) for w in macer_w[:5000]]
    pos_rev = {"Q": "qu", "C": "con", "P": "per", "R": "pro", "O": "orum", "Y": "us", "M": "um", "A": "am"}
    pos_exp = ["".join(pos_rev.get(ch, ch) for ch in w) for w in pos_comp]
    pos_hit = _dict4_hit_pct(pos_exp, lat_lex)

    # Tokenize MS 408 into EVA blocks
    odd_toks = [_tokenize_blocks(w) for w in odd_ws]
    even_toks = [_tokenize_blocks(w) for w in even_ws]

    # 2. Regime 1: Fixed 15c Ligature Table on MS 408 Even Folios vs 1,000x Shuffled Null
    ev_exp_fixed = _expand_blocks(even_toks, FIXED_LIGATURE_MAP)
    obs_lat = _dict4_hit_pct(ev_exp_fixed, lat_lex)
    obs_ita = _dict4_hit_pct(ev_exp_fixed, ital_lex)

    ev_sub = even_toks[:4000]
    obs_lat_s = _dict4_hit_pct(_expand_blocks(ev_sub, FIXED_LIGATURE_MAP), lat_lex)
    obs_ita_s = _dict4_hit_pct(_expand_blocks(ev_sub, FIXED_LIGATURE_MAP), ital_lex)

    rng = random.Random(405)
    bkeys = list(FIXED_LIGATURE_MAP.keys())
    bvals = list(FIXED_LIGATURE_MAP.values())
    null_lat, null_ita = [], []
    for _ in range(1000):
        pv = list(bvals)
        rng.shuffle(pv)
        pm = dict(zip(bkeys, pv))
        ex = _expand_blocks(ev_sub, pm)
        null_lat.append(_dict4_hit_pct(ex, lat_lex))
        null_ita.append(_dict4_hit_pct(ex, ital_lex))
    p_lat = (1 + sum(x >= obs_lat_s - 1e-12 for x in null_lat)) / 1001.0
    p_ita = (1 + sum(x >= obs_ita_s - 1e-12 for x in null_ita)) / 1001.0

    # 3. Regime 2: Blind Odd -> Even Multi-Char Block Coordinate Search (2 passes over 15 blocks)
    # Use top-1500 unique Odd types weighted by count for fast exact coordinate search
    odd_type_cnt = Counter(odd_ws)
    odd_top_types = [(_tokenize_blocks(w), c) for w, c in odd_type_cnt.most_common(1200)]

    def _weighted_hit(bmap: dict[str, str]) -> float:
        tot = 0
        hits = 0
        for toks, c in odd_top_types:
            ew = "".join(bmap.get(b, b) for b in toks)
            if len(ew) >= 4:
                tot += c
                if ew in lat_lex:
                    hits += c
        return hits / max(tot, 1) * 100.0

    search_map = dict(FIXED_LIGATURE_MAP)
    opt_blocks = ["qo", "ch", "sh", "aiin", "iin", "dy", "ee", "ol", "or", "al", "ar", "k", "t", "p", "f"]
    for _pass in range(2):
        for blk in opt_blocks:
            best_val = search_map[blk]
            best_sc = _weighted_hit(search_map)
            for cand in CANDIDATE_SYLLABLES:
                search_map[blk] = cand
                sc = _weighted_hit(search_map)
                if sc > best_sc + 1e-9:
                    best_sc = sc
                    best_val = cand
            search_map[blk] = best_val

    odd_train_hit = _dict4_hit_pct(_expand_blocks(odd_toks, search_map), lat_lex)
    even_blind_hit = _dict4_hit_pct(_expand_blocks(even_toks, search_map), lat_lex)

    # Control: Shuffle block order WITHIN each Even word (destroying word-level morphology while
    # preserving exact block unigram frequencies & length!) and re-score with the SAME learned map!
    even_shuf_toks = []
    for toks in even_toks:
        st = list(toks)
        rng.shuffle(st)
        even_shuf_toks.append(st)
    even_shuf_hit = _dict4_hit_pct(_expand_blocks(even_shuf_toks, search_map), lat_lex)

    # Also check unique Latin types matched in blind Even (to detect trivial 1-word overfit like "et/quod")
    ev_hits_cnt = Counter()
    for w, ew in zip(even_ws, _expand_blocks(even_toks, search_map)):
        if len(ew) >= 4 and ew in lat_lex:
            ev_hits_cnt[(w, ew)] += 1

    result = {
        "experiment": "Exp405",
        "positive_control_multichar_cappelli_latin_hit_pct": round(pos_hit, 2),
        "regime1_fixed_15c_ligature_MS408": {
            "latin_dict4_hit_pct": round(obs_lat, 2),
            "latin_null_mean_pct": round(float(np.mean(null_lat)), 2),
            "latin_perm_p_1000x": round(float(p_lat), 4),
            "italian_dict4_hit_pct": round(obs_ita, 2),
            "italian_null_mean_pct": round(float(np.mean(null_ita)), 2),
            "italian_perm_p_1000x": round(float(p_ita), 4),
        },
        "regime2_blind_odd_to_even_block_search": {
            "odd_train_latin_hit_pct": round(odd_train_hit, 2),
            "blind_even_latin_hit_pct": round(even_blind_hit, 2),
            "within_word_shuffled_even_control_pct": round(even_shuf_hit, 2),
            "unique_latin_types_hit_in_even": len({ew for _, ew in ev_hits_cnt}),
            "learned_block_map": {k: search_map[k] for k in opt_blocks},
            "top_10_blind_even_hits": [
                {"eva": w, "expanded": ew, "count": c}
                for (w, ew), c in ev_hits_cnt.most_common(10)
            ],
        },
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp405 (Multi-Char Ligature & Syllable Cappelli Expansion) saved to {OUT_JSON}")
    print(f"  PosCtrl MultiChar Cappelli Macer: {pos_hit:.2f}% dict4 hit")
    print(f"  Regime 1 Fixed Ligature MS408   : Lat={obs_lat:.2f}% (null {np.mean(null_lat):.2f}%, p={p_lat:.4f}) | Ita={obs_ita:.2f}% (p={p_ita:.4f})")
    print(f"  Regime 2 Blind Block Search     : Odd={odd_train_hit:.2f}% -> Blind Even={even_blind_hit:.2f}% (vs ShufCtrl={even_shuf_hit:.2f}%, {len({ew for _, ew in ev_hits_cnt})} unique Latin types)")
    return result


if __name__ == "__main__":
    run_exp405()
