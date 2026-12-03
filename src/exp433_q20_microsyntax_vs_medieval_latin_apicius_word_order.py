#!/usr/bin/env python3
"""
Exp433: Colliding Q20's 4-Channel Micro-Syntax ([MAT] -> [S:edy / S:ey] -> [P:qo])
Against Authentic Latin Recipes (Apicius De Re Coquinaria) Grammatical Roles!

Tests whether MS 408 Q20's 4x4 transition matrix among (PROC_QO, PROC_EDY, PROC_EY, MAT)
matches the 4x4 grammatical transition matrix of authentic Latin recipes (Apicius) among:
  - LAT_PREP_CONJ : prepositions & conjunctions (in, cum, ad, et, de, ex, ut, per, super, vel)
  - LAT_VERB_IMP  : imperative/action verbs (-es, -is, -as, -abis, -ebis, -ito, -ato, mittes, teres, coques...)
  - LAT_MOD_ADV   : modifiers / dosage / phase adverbs (bene, modice, parum, simul, aliter, diu, satis...)
  - LAT_NOUN_ING  : culinary ingredients / objects (piper, liquamen, oleum, vinum, mel, acetum, aqua, sal, cuminum...)

Evaluates ALL 4! = 24 exact 1:1 bijections between MS 408's 4 channels and Latin's 4 roles
(measuring Spearman r across the 16-cell 4x4 matrix AND comparing directional asymmetries
such as NOUN -> VERB vs VERB -> NOUN and VERB -> PREP vs PREP -> NOUN)!
"""
import json
import sys
from itertools import permutations
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp433_q20_microsyntax_vs_medieval_latin_apicius_word_order.json"

MS_LABELS = ["PROC_QO", "PROC_EDY", "PROC_EY", "MAT"]
LAT_LABELS = ["LAT_PREP_CONJ", "LAT_VERB_IMP", "LAT_MOD_ADV", "LAT_NOUN_ING"]

PREP_CONJ = {
    "in", "cum", "ad", "et", "de", "ex", "e", "ut", "per", "super", "vel", "aut", "si", "sub",
    "ab", "a", "ne", "ubi", "dum", "post", "ante", "inter", "sine", "pro", "quod", "quam", "ac", "atque",
}
MOD_ADV = {
    "bene", "modice", "parum", "simul", "aliter", "diu", "satis", "iterum", "inde", "deinde",
    "tunc", "sic", "ita", "tam", "plus", "minus", "paululum", "modicum", "quantum", "omnia",
    "totum", "simul", "calidum", "frigidum", "lento", "igni", "igne", "ferveat", "bulliat",
}
VERB_EXACT = {
    "teres", "mittes", "coques", "fundes", "suffundes", "adicies", "dabis", "pones", "facies",
    "inferes", "perfunderes", "perfundes", "temperabis", "miscebis", "agitabis", "obligabis",
    "lavabis", "purgabis", "bulliet", "ferveat", "coquatur", "teris", "mittis", "coquis",
    "infundes", "repones", "tollas", "tolles", "eximes", "sparges", "asperges", "fricabis",
    "conteres", "proicies", "addes", "sumes", "accipies", "recipe", "misce", "tere", "coque",
}


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _lat_role(w: str) -> int:
    if w in PREP_CONJ:
        return 0  # LAT_PREP_CONJ
    if w in VERB_EXACT or (len(w) >= 5 and w.endswith(("abis", "ebis", "ibis", "ato", "ito", "atur", "etur", "es", "is", "as")) and not w.endswith(("is", "es")) or w.endswith(("abis", "ebis", "ibis", "atur", "etur"))):
        # Clean morphological verb rule: exact list or clear future/imperative/passive verb endings
        if w in VERB_EXACT or w.endswith(("abis", "ebis", "ibis", "atur", "etur", "ito", "ato", "mittes", "teres", "coques", "fundes", "pones", "dabis")):
            return 1  # LAT_VERB_IMP
    if w in MOD_ADV:
        return 2  # LAT_MOD_ADV
    if len(w) >= 4:
        return 3  # LAT_NOUN_ING (content nouns/ingredients)
    return 4      # OTHER


def _trans_4x4(seqs: list[list[int]]) -> np.ndarray:
    m = np.zeros((4, 4))
    for seq in seqs:
        for i in range(len(seq) - 1):
            a, b = seq[i], seq[i + 1]
            if a < 4 and b < 4:
                m[a, b] += 1
    rs = m.sum(axis=1, keepdims=True)
    return np.divide(m, np.where(rs > 0, rs, 1.0))


def run_exp433() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    lf_set = set()
    q20_lines = []
    for ln in lines_obj:
        fn = _fnum(ln.folio)
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        if 88 <= fn <= 102 and "Lf" in lt:
            lf_set.update(ws)
        elif 103 <= fn <= 116 and "P" in lt:
            q20_lines.append(ws)

    def _ms_chan(w: str) -> int:
        p, g, v, rf, s = _extract_5slots(w, sub_map)
        if p == "P:qo":
            return 0
        if s == "S:edy":
            return 1
        if s == "S:ey":
            return 2
        if (w in lf_set) or s in ("S:ar", "S:al"):
            return 3
        return 4

    ms_seqs = [[_ms_chan(w) for w in ws] for ws in q20_lines]
    m_ms = _trans_4x4(ms_seqs)

    # Load authentic Apicius Latin recipes
    lat_db = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    apic_w = [w.lower() for w in lat_db["corpora"]["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha()]
    # Chunk into 10-word lines matching Q20 line length
    lat_lines = [apic_w[i:i + 10] for i in range(0, len(apic_w) - 9, 10)]
    lat_seqs = [[_lat_role(w) for w in ws] for ws in lat_lines]
    m_lat = _trans_4x4(lat_seqs)

    # Check key Latin directional asymmetries (SOV: NOUN->VERB vs VERB->NOUN, PREP->NOUN vs NOUN->PREP)
    def _cnt_pair(seqs: list[list[int]], a: int, b: int) -> int:
        return sum(1 for seq in seqs for i in range(len(seq) - 1) if seq[i] == a and seq[i + 1] == b)

    n_v, v_n = _cnt_pair(lat_seqs, 3, 1), _cnt_pair(lat_seqs, 1, 3)
    p_n, n_p = _cnt_pair(lat_seqs, 0, 3), _cnt_pair(lat_seqs, 3, 0)
    v_p, p_v = _cnt_pair(lat_seqs, 1, 0), _cnt_pair(lat_seqs, 0, 1)

    # Exhaustive 4! = 24 exact bijections between MS 4x4 and Latin 4x4
    bij_scores = []
    for perm in permutations(range(4)):
        m_perm = m_lat[np.ix_(perm, perm)]
        r_v, p_v_stat = spearmanr(m_ms.ravel(), m_perm.ravel())
        bij_scores.append({
            "mapping": {MS_LABELS[i]: LAT_LABELS[perm[i]] for i in range(4)},
            "spearman_r": round(float(r_v), 4),
            "p_value": round(float(p_v_stat), 5),
        })
    bij_scores.sort(key=lambda x: x["spearman_r"], reverse=True)
    best = bij_scores[0]
    rank_p = (1 + sum(x["spearman_r"] >= best["spearman_r"] - 1e-12 for x in bij_scores)) / 25.0

    # Also test specifically the "natural SOV" hypothesis: MAT=NOUN, EDY=VERB, QO=PREP_CONJ, EY=MOD_ADV
    sov_map = {"PROC_QO": "LAT_PREP_CONJ", "PROC_EDY": "LAT_VERB_IMP", "PROC_EY": "LAT_MOD_ADV", "MAT": "LAT_NOUN_ING"}
    sov_entry = next(x for x in bij_scores if x["mapping"] == sov_map)

    result = {
        "experiment": "Exp433",
        "n_apicius_words": len(apic_w),
        "apicius_word_order_signatures": {
            "NOUN_to_VERB_vs_rev": {"fwd": n_v, "rev": v_n, "ratio": round(n_v / max(v_n, 1), 2)},
            "PREP_to_NOUN_vs_rev": {"fwd": p_n, "rev": n_p, "ratio": round(p_n / max(n_p, 1), 2)},
            "VERB_to_PREP_vs_rev": {"fwd": v_p, "rev": p_v, "ratio": round(v_p / max(p_v, 1), 2)},
        },
        "ms408_4x4_matrix": [[round(float(x), 4) for x in r] for r in m_ms],
        "apicius_4x4_matrix": [[round(float(x), 4) for x in r] for r in m_lat],
        "best_of_24_bijections": best,
        "exact_24perm_rank_p": round(float(rank_p), 4),
        "pre_registered_SOV_mapping_score": sov_entry,
        "top5_bijections": bij_scores[:5],
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp433 (Q20 Micro-Syntax vs Authentic Apicius Latin Word Order) saved to {OUT_JSON}")
    print(f"  Apicius SOV signatures: NOUN->VERB={n_v}/{v_n} ({n_v/max(v_n,1):.2f}x) | PREP->NOUN={p_n}/{n_p} ({p_n/max(n_p,1):.2f}x) | VERB->PREP={v_p}/{p_v} ({v_p/max(p_v,1):.2f}x)")
    print(f"  Best of 24 bijections : r={best['spearman_r']:+.4f} (cell p={best['p_value']:.5f}) -> {best['mapping']}")
    print(f"  Pre-reg SOV mapping   : r={sov_entry['spearman_r']:+.4f} (cell p={sov_entry['p_value']:.5f}) -> {sov_entry['mapping']}")
    return result


if __name__ == "__main__":
    run_exp433()
