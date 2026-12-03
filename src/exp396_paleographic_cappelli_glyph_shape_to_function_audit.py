#!/usr/bin/env python3
"""
Exp396: Medieval Latin Paleographic Abbreviation Glyph-Shape-to-Function Audit
(15th-Century Cappelli Scribal Abbreviations vs Voynich EVA Glyphs).

Tests a hypothesis NEVER previously tested in this 395-experiment suite:
Do Voynich EVA glyphs that VISUALLY resemble 15th-century Latin minuscule & Cappelli
scribal abbreviation glyphs occupy the SAME word-positional roles (Word-Initial%,
Word-Medial%, Word-Final%) as their visual Latin counterparts?

Visual Paleographic Map (15 glyphs):
  EVA 'y' (looks like '9') -> Latin '-us/-is' (Cappelli '9')
  EVA 'q' (looks like '4') -> Latin 'qu-' / 'con-'
  EVA 'd' (looks like '8') -> Latin 'd' / 'de'
  EVA 's' (looks like '2') -> Latin 's' / '-er'
  EVA 'a, o, e, c, i, n, m, r, l, p, k' -> Latin minuscule 'a, o, e, c, i, n, m, r, l, p, t/k'

Evaluates exact 45-cell (15 glyphs x 3 word positions: Init, Med, Final) Spearman
correlation between MS 408 and Cappelli-abbreviated Celsus+Macer Latin, against a
10,000x random glyph-bijection permutation null!
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff

OUT_JSON = ROOT / "results" / "exp396_paleographic_cappelli_glyph_shape_to_function_audit.json"

# 15 visually matched (EVA glyph -> 15c Latin/Cappelli symbol) pairs
VISUAL_MAP = [
    ("y", "9"),   # Voynich 'y' looks like Cappelli '9' (-us/-is)
    ("q", "4"),   # Voynich 'q' looks like '4' (qu-/rum)
    ("d", "d"),   # Voynich 'd' looks like uncial 'd'/'8'
    ("s", "s"),   # Voynich 's' looks like '2'/final-s
    ("a", "a"),
    ("o", "o"),
    ("e", "e"),
    ("c", "c"),
    ("i", "i"),
    ("n", "n"),
    ("m", "m"),
    ("r", "r"),
    ("l", "l"),
    ("p", "p"),
    ("k", "t"),   # tall gallows vertical shaft <-> tall t/b/l ascender
]


def _cappelli_abbreviate_latin(w: str) -> str:
    s = w.lower()
    if s.startswith("qu"):
        s = "4" + s[2:]
    if s.endswith("us") and len(s) > 3:
        s = s[:-2] + "9"
    elif s.endswith("is") and len(s) > 3:
        s = s[:-2] + "9"
    elif s.endswith("rum") and len(s) > 4:
        s = s[:-3] + "4"
    return s


def _pos_profiles(words: list[str], alphabet: list[str]) -> dict[str, tuple[float, float, float]]:
    c_init, c_med, c_fin, c_tot = Counter(), Counter(), Counter(), Counter()
    for w in words:
        L = len(w)
        if L == 0:
            continue
        for i, ch in enumerate(w):
            c_tot[ch] += 1
            if i == 0:
                c_init[ch] += 1
            elif i == L - 1:
                c_fin[ch] += 1
            else:
                c_med[ch] += 1
    out = {}
    for ch in alphabet:
        n = max(c_tot[ch], 1)
        out[ch] = (c_init[ch] / n, c_med[ch] / n, c_fin[ch] / n)
    return out


def run_exp396() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_words = [t.word for ln in lines_obj if "P" in str(ln.locus_type or "") for t in ln.tokens]

    lat_db = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    macer_w = [w for w in lat_db["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha()]
    cels_w = [w for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if w.isalpha()][:20000]
    lat_abbr = [_cappelli_abbreviate_latin(w) for w in (macer_w + cels_w)]

    eva_syms = [e for e, _ in VISUAL_MAP]
    lat_syms = [l for _, l in VISUAL_MAP]

    ms_prof = _pos_profiles(ms_words, eva_syms)
    lat_prof = _pos_profiles(lat_abbr, lat_syms)

    # Observed 45-cell (15 glyphs x 3 positions) correlation under visual bijection
    ms_vec = [v for e in eva_syms for v in ms_prof[e]]
    lat_vec = [v for l in lat_syms for v in lat_prof[l]]
    obs_r, obs_p_ana = spearmanr(ms_vec, lat_vec)

    # Exact 10,000x permutation test over all bijections between the 15 EVA glyphs and 15 Latin symbols!
    rng = random.Random(396)
    null_rs = []
    perm_syms = list(lat_syms)
    for _ in range(10000):
        rng.shuffle(perm_syms)
        lv = [v for l in perm_syms for v in lat_prof[l]]
        r_p, _ = spearmanr(ms_vec, lv)
        null_rs.append(float(r_p))
    perm_p = (1 + sum(x >= obs_r for x in null_rs)) / 10001.0
    perm_z = (obs_r - float(np.mean(null_rs))) / (float(np.std(null_rs)) or 1e-9)

    # Also test specifically the 4 iconic Cappelli abbreviation glyphs (y/9, q/4, d/d, s/s)
    icon_pairs = []
    for e, l in VISUAL_MAP:
        mp = ms_prof[e]
        lp = lat_prof[l]
        l1 = sum(abs(a - b) for a, b in zip(mp, lp))
        icon_pairs.append({
            "eva": e,
            "latin_cappelli": l,
            "ms408_init_med_fin": [round(x * 100.0, 1) for x in mp],
            "latin_init_med_fin": [round(x * 100.0, 1) for x in lp],
            "L1_distance": round(l1, 3),
        })

    result = {
        "experiment": "Exp396",
        "n_visual_glyph_pairs": len(VISUAL_MAP),
        "n_cells_15x3": len(ms_vec),
        "observed_visual_bijection_spearman_r": round(float(obs_r), 4),
        "analytic_p": float(obs_p_ana),
        "perm_10000x_null_mean_r": round(float(np.mean(null_rs)), 4),
        "perm_10000x_z": round(float(perm_z), 2),
        "perm_10000x_p": round(float(perm_p), 5),
        "glyph_by_glyph_comparison": icon_pairs,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp396 (Paleographic Cappelli Shape->Position Audit) saved to {OUT_JSON}")
    print(f"  Visual Bijection (15x3=45 cells): r={obs_r:+.4f} vs null {np.mean(null_rs):+.4f} (z={perm_z:+.2f}, perm_p={perm_p:.5f})")
    for row in icon_pairs[:6]:
        print(f"    EVA '{row['eva']}' <-> Lat '{row['latin_cappelli']}': MS={row['ms408_init_med_fin']} vs Lat={row['latin_init_med_fin']} (L1={row['L1_distance']:.2f})")
    return result


if __name__ == "__main__":
    run_exp396()
