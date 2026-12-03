#!/usr/bin/env python3
"""
Exp401: Direct 15c Cappelli Abbreviation Phonetic/Lexical Expansion Test on MS 408
vs Authentic Medieval Latin & Old Italian Dictionaries (With Positive Control & 1,000x Null).

Tests whether Exp396's significant paleographic Cappelli glyph-shape-to-position match
(r=+0.5028, perm p=0.0089) translates into ACTUAL Latin or Old Italian dictionary hits:
  1. Positive Control: Real Cappelli-abbreviated Macer+Celsus Latin expanded back -> Latin dict hit%
  2. Regime 1 (Fixed Visual Cappelli Map): Direct zero-tuning expansion of MS 408 prose tokens
     (len >= 4) against real Latin (Celsus+Macer+Apicius) & Old Italian dictionaries, vs
     1,000x random character-permutation nulls!
  3. Regime 2 (Anchored Odd -> Even Blind Search): Fixing the 6 iconic Cappelli anchors
     (y->us, q->qu, d->d, a->a, o->o, e->e) and optimizing remaining glyphs strictly on Odd
     folios -> evaluated 100% BLIND on Even folios!
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp396_paleographic_cappelli_glyph_shape_to_function_audit import _cappelli_abbreviate_latin

OUT_JSON = ROOT / "results" / "exp401_cappelli_direct_expansion_lexical_hit_test.json"

FIXED_CAPPELLI_EXPANSION = {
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
    "g": "g",
    "v": "u",
    "x": "x",
}


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _expand(w: str, cmap: dict[str, str]) -> str:
    return "".join(cmap.get(ch, ch) for ch in w)


def _dict_hit_rate(words: list[str], cmap: dict[str, str], lexicon: set[str]) -> float:
    hits = 0
    tot = 0
    for w in words:
        exp_w = _expand(w, cmap)
        if len(exp_w) >= 4:
            tot += 1
            if exp_w in lexicon:
                hits += 1
    return hits / max(tot, 1) * 100.0


def run_exp401() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    odd_ws, even_ws = [], []
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or ""):
            continue
        is_odd = (_fnum(ln.folio) % 2 == 1)
        for t in ln.tokens:
            if is_odd:
                odd_ws.append(t.word)
            else:
                even_ws.append(t.word)

    # Build real Latin & Old Italian dictionaries (len >= 4)
    lat_db = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    macer_w = [w.lower() for w in lat_db["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha()]
    apic_w = [w.lower() for w in lat_db["corpora"]["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha()]
    cels_w = [w.lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if w.isalpha()]
    ital_w = [w.lower() for w in (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8").split() if w.isalpha()]

    lat_lex = {w for w in (macer_w + apic_w + cels_w) if len(w) >= 4}
    ital_lex = {w for w in ital_w if len(w) >= 4}

    # Positive Control: Cappelli-abbreviated Macer Latin expanded back with 9->us, 4->qu
    pos_abbr = [_cappelli_abbreviate_latin(w) for w in macer_w[:5000]]
    pos_cmap = {ch: ch for ch in "abcdefghijklmnopqrstuvwxyz"}
    pos_cmap["9"] = "us"
    pos_cmap["4"] = "qu"
    pos_hit = _dict_hit_rate(pos_abbr, pos_cmap, lat_lex)

    # Regime 1: Fixed Visual Cappelli Expansion on MS 408 Even Folios vs 1,000x Random Perm Null
    obs_lat_hit = _dict_hit_rate(even_ws, FIXED_CAPPELLI_EXPANSION, lat_lex)
    obs_ita_hit = _dict_hit_rate(even_ws, FIXED_CAPPELLI_EXPANSION, ital_lex)

    rng = random.Random(401)
    keys = list(FIXED_CAPPELLI_EXPANSION.keys())
    vals = list(FIXED_CAPPELLI_EXPANSION.values())
    null_lat, null_ita = [], []
    # Use a 3,000-token deterministic sample of even_ws for fast exact 1,000x permutation test
    ev_sample = even_ws[:4000]
    obs_lat_s = _dict_hit_rate(ev_sample, FIXED_CAPPELLI_EXPANSION, lat_lex)
    obs_ita_s = _dict_hit_rate(ev_sample, FIXED_CAPPELLI_EXPANSION, ital_lex)
    for _ in range(1000):
        pv = list(vals)
        rng.shuffle(pv)
        pm = dict(zip(keys, pv))
        null_lat.append(_dict_hit_rate(ev_sample, pm, lat_lex))
        null_ita.append(_dict_hit_rate(ev_sample, pm, ital_lex))
    p_lat = (1 + sum(x >= obs_lat_s - 1e-12 for x in null_lat)) / 1001.0
    p_ita = (1 + sum(x >= obs_ita_s - 1e-12 for x in null_ita)) / 1001.0

    # Regime 2: Anchored Cappelli Search (fix 6 iconic anchors y,q,d,a,o,e; coordinate ascent on Odd -> BLIND Even!)
    fixed_anchors = {"y", "q", "d", "a", "o", "e"}
    free_keys = [k for k in ("s", "c", "i", "n", "m", "r", "l", "p", "k", "t", "f", "h") if k not in fixed_anchors]
    cand_vals = ["a", "e", "i", "o", "u", "c", "d", "f", "g", "l", "m", "n", "p", "r", "s", "t", "v", "er", "in", "re", "is", "um", ""]
    best_map = dict(FIXED_CAPPELLI_EXPANSION)
    odd_sample = odd_ws[:4000]
    best_odd = _dict_hit_rate(odd_sample, best_map, lat_lex)
    for _pass in range(2):
        for fk in free_keys:
            cur_v = best_map[fk]
            best_v = cur_v
            for cv in cand_vals:
                best_map[fk] = cv
                sc = _dict_hit_rate(odd_sample, best_map, lat_lex)
                if sc > best_odd + 1e-6:
                    best_odd = sc
                    best_v = cv
            best_map[fk] = best_v
    blind_even_opt_hit = _dict_hit_rate(even_ws, best_map, lat_lex)

    # Top-10 expanded MS 408 words that actually hit Latin lexicon under fixed Cappelli map
    hit_examples = Counter()
    for w in even_ws:
        ew = _expand(w, FIXED_CAPPELLI_EXPANSION)
        if len(ew) >= 4 and ew in lat_lex:
            hit_examples[(w, ew)] += 1

    result = {
        "experiment": "Exp401",
        "positive_control_cappelli_macer_latin_hit_pct": round(pos_hit, 2),
        "regime1_fixed_visual_cappelli_MS408": {
            "latin_dict4_hit_pct": round(obs_lat_hit, 2),
            "latin_null_mean_pct": round(float(np.mean(null_lat)), 2),
            "latin_perm_p_1000x": round(float(p_lat), 4),
            "italian_dict4_hit_pct": round(obs_ita_hit, 2),
            "italian_null_mean_pct": round(float(np.mean(null_ita)), 2),
            "italian_perm_p_1000x": round(float(p_ita), 4),
        },
        "regime2_anchored_odd_to_blind_even_search": {
            "odd_train_latin_hit_pct": round(best_odd, 2),
            "blind_even_latin_hit_pct": round(blind_even_opt_hit, 2),
            "learned_free_map": {k: best_map[k] for k in free_keys},
        },
        "top_10_fixed_cappelli_hits": [{"eva": k[0], "expanded": k[1], "count": v} for k, v in hit_examples.most_common(10)],
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp401 (Direct Cappelli Lexical Expansion) saved to {OUT_JSON}")
    print(f"  PosCtrl Cappelli Macer Latin: {pos_hit:.2f}% dict4 hit!")
    print(f"  Regime 1 Fixed Visual Cappelli: Latin={obs_lat_hit:.2f}% (null {np.mean(null_lat):.2f}%, p={p_lat:.4f}) | Italian={obs_ita_hit:.2f}% (null {np.mean(null_ita):.2f}%, p={p_ita:.4f})")
    print(f"  Regime 2 Anchored Odd->Even   : Odd={best_odd:.2f}% -> Blind Even={blind_even_opt_hit:.2f}%")
    return result


if __name__ == "__main__":
    run_exp401()
