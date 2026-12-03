#!/usr/bin/env python3
"""
Exp397: Glyph Stroke-Complexity & Zipf's Law of Abbreviation in MS 408 vs 15c Latin Minuscule.

Using Davis (2020) paleographic stroke counts for Voynich EVA glyphs (1-stroke i/e/o/c up to
4-5-stroke gallows k/t/p/f) and standard 15c Gothic/Humanist minuscule stroke counts for Latin:
  1. Tests whether MS 408 obeys Zipf's Law of Abbreviation (stroke_count vs log(frequency))
     compared to 15c Latin.
  2. Tests whether MS 408's 5 dials show systematic stroke-complexity hierarchy (Openers/Gallows
     vs Vowels/Suffixes) via Kruskal-Wallis across tokens.
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import kruskal, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp397_glyph_stroke_complexity_zipf_ergonomics_vs_latin.json"

# Paleographic stroke counts per EVA glyph (Davis 2020 stroke anatomy)
EVA_STROKES = {
    "i": 1, "e": 1, "c": 1, "o": 1,
    "a": 2, "y": 2, "d": 2, "s": 2, "r": 2, "l": 2, "n": 2, "h": 2,
    "q": 3, "m": 3, "g": 3, "v": 2, "x": 2,
    "k": 4, "t": 4, "p": 5, "f": 5,
}

# Standard 15c Latin minuscule stroke counts
LATIN_STROKES = {
    "i": 1, "l": 1, "c": 1, "o": 1, "s": 1, "v": 1,
    "e": 2, "a": 2, "r": 2, "n": 2, "u": 2, "t": 2, "d": 2, "b": 2, "p": 2, "q": 2, "h": 2, "f": 2, "g": 2, "x": 2, "y": 2, "z": 2,
    "m": 3, "k": 3, "w": 3,
}


def run_exp397() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    eva_freq = Counter()
    dial_strokes = [[] for _ in range(5)]
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or ""):
            continue
        for t in ln.tokens:
            w = t.word
            for ch in w:
                if ch in EVA_STROKES:
                    eva_freq[ch] += 1
            tup = _extract_5slots(w, sub_map)
            for d in range(5):
                val = tup[d].split(":", 1)[1]
                if val != "NONE":
                    st = sum(EVA_STROKES.get(ch, 2) for ch in val)
                    dial_strokes[d].append(st)

    # Zipf's Law of Abbreviation: stroke count vs log(freq) in MS 408
    ms_g = [g for g in EVA_STROKES if eva_freq[g] >= 20]
    r_ms, p_ms = spearmanr([EVA_STROKES[g] for g in ms_g], [math.log(eva_freq[g]) for g in ms_g])

    # Same test on 15c Latin (Celsus + Macer)
    lat_db = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    macer_w = [w.lower() for w in lat_db["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha()]
    cels_w = [w.lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if w.isalpha()][:20000]
    lat_freq = Counter(ch for w in (macer_w + cels_w) for ch in w if ch in LATIN_STROKES)
    la_g = [g for g in LATIN_STROKES if lat_freq[g] >= 20]
    r_la, p_la = spearmanr([LATIN_STROKES[g] for g in la_g], [math.log(lat_freq[g]) for g in la_g])

    # 5-Dial mean strokes (non-NONE tokens) + Kruskal-Wallis
    dial_names = ["P_Prefix", "G_Gallows", "V_Vowel", "RF_RootFinal", "S_Suffix"]
    kw_stat, kw_p = kruskal(*dial_strokes)
    per_dial = {
        nm: {"n_non_none": len(arr), "mean_strokes": round(float(np.mean(arr)), 3)}
        for nm, arr in zip(dial_names, dial_strokes)
    }

    result = {
        "experiment": "Exp397",
        "zipf_stroke_law_MS408": {
            "n_glyphs": len(ms_g),
            "spearman_r_strokes_vs_freq": round(float(r_ms), 4),
            "p": float(p_ms),
        },
        "zipf_stroke_law_15c_Latin": {
            "n_glyphs": len(la_g),
            "spearman_r_strokes_vs_freq": round(float(r_la), 4),
            "p": float(p_la),
        },
        "five_dial_stroke_hierarchy": {
            "kruskal_stat": round(float(kw_stat), 1),
            "kruskal_p": float(kw_p),
            "by_dial": per_dial,
        },
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp397 (Stroke Complexity & Zipf Ergonomics) saved to {OUT_JSON}")
    print(f"  Zipf Stroke Law: MS408 r={r_ms:+.4f} (p={p_ms:.3e}) vs 15c Latin r={r_la:+.4f} (p={p_la:.3e})")
    print(f"  5-Dial Stroke Hierarchy (KW={kw_stat:.1f}, p={kw_p:.2e}): " + " | ".join(f"{k}={v['mean_strokes']:.2f}" for k, v in per_dial.items()))
    return result


if __name__ == "__main__":
    run_exp397()
