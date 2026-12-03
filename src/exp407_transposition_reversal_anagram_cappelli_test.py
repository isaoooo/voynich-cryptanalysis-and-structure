#!/usr/bin/env python3
"""
Exp407: Word-Internal Transposition, Reversal, Cyclic-Shift & Exact Multiset Anagram Test
Under 15c Cappelli Visual Expansion (With Positive Controls & 1,000x Permutation Null).

Tests whether MS 408's words are reversed, cyclically shifted, or arbitrarily transposed
(anagrammed) Medieval Latin / Old Italian words written in 15c Cappelli glyph shapes:
  1. Positive Controls: Reversed Macer Latin (un-reversed -> 100%) and Anagrammed Macer Latin
     (exact multiset signature -> 100% vs random bijection null).
  2. Test A (Word Reversal): exp_w[::-1] in Latin / Old Italian dict4 vs 1,000x perm null.
  3. Test B (Cyclic Rotation): any cyclic shift of exp_w in Latin dict4 vs 1,000x perm null.
  4. Test C (Exact Multiset Anagram — tests ALL possible within-word transpositions simultaneously!):
     sorted(exp_w) in Latin / Old Italian anagram-signature dict4 vs 1,000x perm null!
"""
import json
import random
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp401_cappelli_direct_expansion_lexical_hit_test import FIXED_CAPPELLI_EXPANSION

OUT_JSON = ROOT / "results" / "exp407_transposition_reversal_anagram_cappelli_test.json"


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _expand(w: str, cmap: dict[str, str]) -> str:
    return "".join(cmap.get(ch, ch) for ch in w)


def _eval_modes(words: list[str], cmap: dict[str, str], lat_lex: set[str], lat_anag: set[str], ita_lex: set[str], ita_anag: set[str]) -> dict:
    tot = 0
    rev_lat = rev_ita = cyc_lat = anag_lat = anag_ita = 0
    for w in words:
        ew = _expand(w, cmap)
        if len(ew) < 4:
            continue
        tot += 1
        if ew[::-1] in lat_lex:
            rev_lat += 1
        if ew[::-1] in ita_lex:
            rev_ita += 1
        if any((ew[i:] + ew[:i]) in lat_lex for i in range(len(ew))):
            cyc_lat += 1
        sig = "".join(sorted(ew))
        if sig in lat_anag:
            anag_lat += 1
        if sig in ita_anag:
            anag_ita += 1
    d = max(tot, 1)
    return {
        "rev_lat": rev_lat / d * 100.0,
        "rev_ita": rev_ita / d * 100.0,
        "cyc_lat": cyc_lat / d * 100.0,
        "anag_lat": anag_lat / d * 100.0,
        "anag_ita": anag_ita / d * 100.0,
    }


def run_exp407() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    even_ws = [
        t.word for ln in lines_obj
        if "P" in str(ln.locus_type or "") and _fnum(ln.folio) % 2 == 0
        for t in ln.tokens
    ]

    lat_db = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    macer_w = [w.lower() for w in lat_db["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha()]
    apic_w = [w.lower() for w in lat_db["corpora"]["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha()]
    cels_w = [w.lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if w.isalpha()]
    ital_w = [w.lower() for w in (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8").split() if w.isalpha()]

    lat_lex = {w for w in (macer_w + apic_w + cels_w) if len(w) >= 4}
    ita_lex = {w for w in ital_w if len(w) >= 4}
    lat_anag = {"".join(sorted(w)) for w in lat_lex}
    ita_anag = {"".join(sorted(w)) for w in ita_lex}

    # Positive Controls: Reversed & Anagrammed Macer Latin
    id_map = {c: c for c in "abcdefghijklmnopqrstuvwxyz"}
    pos_rev_ws = [w[::-1] for w in macer_w[:3000] if len(w) >= 4]
    pos_rev_hit = _eval_modes(pos_rev_ws, id_map, lat_lex, lat_anag, ita_lex, ita_anag)["rev_lat"]
    pos_anag_ws = ["".join(sorted(w)) for w in macer_w[:3000] if len(w) >= 4]
    pos_anag_hit = _eval_modes(pos_anag_ws, id_map, lat_lex, lat_anag, ita_lex, ita_anag)["anag_lat"]

    # MS 408 Even Folios full evaluation
    obs_full = _eval_modes(even_ws, FIXED_CAPPELLI_EXPANSION, lat_lex, lat_anag, ita_lex, ita_anag)

    # 1,000x exact bijection permutation null on deterministic 3,000-token Even sample
    ev_sub = even_ws[:3000]
    obs_sub = _eval_modes(ev_sub, FIXED_CAPPELLI_EXPANSION, lat_lex, lat_anag, ita_lex, ita_anag)
    rng = random.Random(407)
    keys = list(FIXED_CAPPELLI_EXPANSION.keys())
    vals = list(FIXED_CAPPELLI_EXPANSION.values())
    nulls = {k: [] for k in obs_sub}
    for _ in range(1000):
        pv = list(vals)
        rng.shuffle(pv)
        pm = dict(zip(keys, pv))
        res = _eval_modes(ev_sub, pm, lat_lex, lat_anag, ita_lex, ita_anag)
        for k, v in res.items():
            nulls[k].append(v)

    summary = {}
    for k in obs_sub:
        p = (1 + sum(x >= obs_sub[k] - 1e-12 for x in nulls[k])) / 1001.0
        summary[k] = {
            "obs_full_even_pct": round(obs_full[k], 2),
            "null_mean_pct": round(float(np.mean(nulls[k])), 2),
            "perm_p_1000x": round(float(p), 4),
        }

    result = {
        "experiment": "Exp407",
        "positive_controls_macer_latin": {
            "reversed_latin_recovery_pct": round(pos_rev_hit, 2),
            "anagrammed_latin_recovery_pct": round(pos_anag_hit, 2),
        },
        "ms408_cappelli_transposition_tests": summary,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp407 (Transposition / Reversal / Anagram Cappelli Test) saved to {OUT_JSON}")
    print(f"  PosCtrls Macer : Reversed={pos_rev_hit:.2f}% | Anagram={pos_anag_hit:.2f}%")
    for k, v in summary.items():
        print(f"  {k:10s} : obs={v['obs_full_even_pct']:.2f}% vs null={v['null_mean_pct']:.2f}% (p={v['perm_p_1000x']:.4f})")
    return result


if __name__ == "__main__":
    run_exp407()
