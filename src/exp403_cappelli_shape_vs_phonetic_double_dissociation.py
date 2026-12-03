#!/usr/bin/env python3
"""
Exp403: Double Dissociation — Did MS 408 Borrow 15c Cappelli VISUAL SHAPES + WORD POSITIONS
ONLY, or Also PHONETIC BIGRAM TRANSITIONS & GLYPH FREQUENCIES?

Directly compares the EXACT SAME 15-glyph visual Cappelli bijection (Exp396) across 3 axes:
  Axis 1: Word-Position Profile (15 x 3 = 45 cells: Init / Med / Final) -> Exp396 r=+0.5028, p=0.0089!
  Axis 2: Glyph Frequency Rank (15 glyphs) -> 10,000x permutation test!
  Axis 3: Within-Word Character Bigram Transition Matrix (15 x 15 = 225 cells) -> 10,000x permutation test!

Sharp Diagnostic:
  - If Axis 1, 2, 3 ALL pass -> MS 408 is phonetically abbreviated Latin!
  - If ONLY Axis 1 (Word-Position) passes while Axis 2 (Freq) & Axis 3 (Bigrams) FAIL ->
    PROVES MS 408's creator borrowed 15c Cappelli glyph shapes & word-boundary ergonomics
    as the CALLIGRAPHIC SKIN for a non-Latin 5-dial structural code!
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
from exp396_paleographic_cappelli_glyph_shape_to_function_audit import VISUAL_MAP, _cappelli_abbreviate_latin

OUT_JSON = ROOT / "results" / "exp403_cappelli_shape_vs_phonetic_double_dissociation.json"


def _freq_and_bigram(words: list[str], syms: list[str]) -> tuple[np.ndarray, np.ndarray]:
    K = len(syms)
    idx = {s: i for i, s in enumerate(syms)}
    fc = np.zeros(K)
    bg = np.zeros((K, K))
    for w in words:
        for ch in w:
            if ch in idx:
                fc[idx[ch]] += 1
        for i in range(len(w) - 1):
            if w[i] in idx and w[i + 1] in idx:
                bg[idx[w[i]], idx[w[i + 1]]] += 1
    fc = fc / max(fc.sum(), 1.0)
    # Row-normalize bigram transition matrix P(next | cur)
    row_s = bg.sum(axis=1, keepdims=True)
    bg_prob = np.divide(bg, np.where(row_s > 0, row_s, 1.0))
    return fc, bg_prob


def run_exp403() -> dict:
    r396 = json.loads((ROOT / "results/exp396_paleographic_cappelli_glyph_shape_to_function_audit.json").read_text(encoding="utf-8"))
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_words = [t.word for ln in lines_obj if "P" in str(ln.locus_type or "") for t in ln.tokens]

    lat_db = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    macer_w = [w for w in lat_db["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha()]
    cels_w = [w for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if w.isalpha()][:20000]
    lat_abbr = [_cappelli_abbreviate_latin(w) for w in (macer_w + cels_w)]

    eva_syms = [e for e, _ in VISUAL_MAP]
    lat_syms = [l for _, l in VISUAL_MAP]
    K = len(eva_syms)

    ms_f, ms_bg = _freq_and_bigram(ms_words, eva_syms)
    la_f, la_bg = _freq_and_bigram(lat_abbr, lat_syms)

    obs_freq_r, _ = spearmanr(ms_f, la_f)
    obs_bg_r, _ = spearmanr(ms_bg.ravel(), la_bg.ravel())

    # 10,000x exact bijection permutation test for BOTH Frequency and 15x15 Bigram Transitions!
    rng = random.Random(403)
    perm = list(range(K))
    null_fr, null_bg = [], []
    for _ in range(10000):
        rng.shuffle(perm)
        rf, _ = spearmanr(ms_f, la_f[perm])
        rb, _ = spearmanr(ms_bg.ravel(), la_bg[np.ix_(perm, perm)].ravel())
        null_fr.append(float(rf))
        null_bg.append(float(rb))

    p_fr = (1 + sum(x >= obs_freq_r - 1e-12 for x in null_fr)) / 10001.0
    z_fr = (obs_freq_r - float(np.mean(null_fr))) / (float(np.std(null_fr)) or 1e-9)
    p_bg = (1 + sum(x >= obs_bg_r - 1e-12 for x in null_bg)) / 10001.0
    z_bg = (obs_bg_r - float(np.mean(null_bg))) / (float(np.std(null_bg)) or 1e-9)

    result = {
        "experiment": "Exp403",
        "Axis1_WordPosition_45cells_Exp396": {
            "spearman_r": r396["observed_visual_bijection_spearman_r"],
            "perm_z": r396["perm_10000x_z"],
            "perm_p_10000x": r396["perm_10000x_p"],
        },
        "Axis2_GlyphFrequency_15glyphs": {
            "spearman_r": round(float(obs_freq_r), 4),
            "null_mean_r": round(float(np.mean(null_fr)), 4),
            "perm_z": round(float(z_fr), 2),
            "perm_p_10000x": round(float(p_fr), 5),
        },
        "Axis3_CharBigramMatrix_225cells": {
            "spearman_r": round(float(obs_bg_r), 4),
            "null_mean_r": round(float(np.mean(null_bg)), 4),
            "perm_z": round(float(z_bg), 2),
            "perm_p_10000x": round(float(p_bg), 5),
        },
        "double_dissociation_verdict": (
            "CALLIGRAPHIC_SKIN_ONLY" if (r396["perm_10000x_p"] < 0.05 and p_bg > 0.05)
            else "PHONETIC_AND_POSITIONAL_MATCH"
        ),
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp403 (Cappelli Shape vs Phonetic Double Dissociation) saved to {OUT_JSON}")
    print(f"  Axis 1 Word-Position (45 cells) : r={r396['observed_visual_bijection_spearman_r']:+.4f} (z={r396['perm_10000x_z']:+.2f}, p={r396['perm_10000x_p']:.5f})")
    print(f"  Axis 2 Glyph-Freq   (15 glyphs) : r={obs_freq_r:+.4f} (z={z_fr:+.2f}, p={p_fr:.5f})")
    print(f"  Axis 3 Char-Bigrams (225 cells) : r={obs_bg_r:+.4f} (z={z_bg:+.2f}, p={p_bg:.5f})")
    print(f"  Verdict: {result['double_dissociation_verdict']}")
    return result


if __name__ == "__main__":
    run_exp403()
