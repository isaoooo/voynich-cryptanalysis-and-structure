#!/usr/bin/env python3
"""
Exp409: Cross-Language Paleographic Fingerprint Showdown for Exp396/Exp404's Visual Bijection —
Does MS 408's Word-Position & Interior Character-Bigram Matrix Match 15c Cappelli Latin Best,
or Old Italian / Middle High German / Old Occitan / Mandarin Pinyin?

Evaluates the EXACT shared 13-letter visual alphabet {d,s,a,o,e,c,i,n,m,r,l,p,f} (plus the
15-glyph Cappelli set for Latin/Italian/Occitan) across 5 real language families with 5,000x
exact bijection permutation tests on BOTH:
  - Axis 1: Word-Position Profile (Init / Med / Final)
  - Axis 3: Strict Word-Interior Character Bigram Matrix
"""
import json
import random
import sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp396_paleographic_cappelli_glyph_shape_to_function_audit import VISUAL_MAP, _cappelli_abbreviate_latin
from exp394_option2_medieval_german_and_occitan_5dial_collision import MHG_MEDICAL_CLAUSES, OCCITAN_MEDICAL_CLAUSES
from exp404_cappelli_bigram_225cell_driver_dissection import _bigram_matrix

OUT_JSON = ROOT / "results" / "exp409_cappelli_interior_bigram_language_family_fingerprint.json"


def _pos_matrix(words: list[str], syms: list[str]) -> np.ndarray:
    K = len(syms)
    idx = {s: i for i, s in enumerate(syms)}
    mat = np.zeros((K, 3))
    for w in words:
        L = len(w)
        if L == 0:
            continue
        for pos, ch in enumerate(w):
            if ch not in idx:
                continue
            c = 0 if pos == 0 else (2 if pos == L - 1 else 1)
            mat[idx[ch], c] += 1
    rs = mat.sum(axis=1, keepdims=True)
    return np.divide(mat, np.where(rs > 0, rs, 1.0))


def _perm_pos_and_bg(ms_p: np.ndarray, tg_p: np.ndarray, ms_b: np.ndarray, tg_b: np.ndarray, n_perm: int = 5000, seed: int = 409) -> dict:
    K = ms_p.shape[0]
    rp_obs, _ = spearmanr(ms_p.ravel(), tg_p.ravel())
    rb_obs, _ = spearmanr(ms_b.ravel(), tg_b.ravel())
    rng = random.Random(seed)
    perm = list(range(K))
    np_list, nb_list = [], []
    for _ in range(n_perm):
        rng.shuffle(perm)
        rp, _ = spearmanr(ms_p.ravel(), tg_p[perm].ravel())
        rb, _ = spearmanr(ms_b.ravel(), tg_b[np.ix_(perm, perm)].ravel())
        np_list.append(float(rp))
        nb_list.append(float(rb))
    pp = (1 + sum(x >= rp_obs - 1e-12 for x in np_list)) / (n_perm + 1.0)
    pb = (1 + sum(x >= rb_obs - 1e-12 for x in nb_list)) / (n_perm + 1.0)
    zp = (rp_obs - float(np.mean(np_list))) / (float(np.std(np_list)) or 1e-9)
    zb = (rb_obs - float(np.mean(nb_list))) / (float(np.std(nb_list)) or 1e-9)
    return {
        "word_pos_r": round(float(rp_obs), 4),
        "word_pos_z": round(float(zp), 2),
        "word_pos_p": round(float(pp), 5),
        "interior_bigram_r": round(float(rb_obs), 4),
        "interior_bigram_z": round(float(zb), 2),
        "interior_bigram_p": round(float(pb), 5),
        "combined_mean_z": round(float((zp + zb) / 2.0), 2),
    }


def run_exp409() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_words = [t.word for ln in lines_obj if "P" in str(ln.locus_type or "") for t in ln.tokens]

    lat_db = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    macer_w = [w.lower() for w in lat_db["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha()]
    cels_w = [w.lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if w.isalpha()][:20000]
    ital_w = [w.lower() for w in (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8").split() if w.isalpha()][:25000]
    mhg_w = [w.lower() for cl in MHG_MEDICAL_CLAUSES for w in cl.split() if w.isalpha()]
    occ_w = [w.lower() for cl in OCCITAN_MEDICAL_CLAUSES for w in cl.split() if w.isalpha()]
    pinyin_w = []
    for ln in (ROOT / "data/corpora_compact/pinyin_mandarin.tsv").read_text(encoding="utf-8").splitlines():
        parts = ln.split("\t")
        if len(parts) >= 3:
            syl = (parts[1] + parts[2]).lower()
            if syl.isalpha():
                pinyin_w.append(syl)

    # 1. Full 15-glyph Cappelli visual bijection (including y/9 and q/4)
    eva15 = [e for e, _ in VISUAL_MAP]
    lat15 = [l for _, l in VISUAL_MAP]
    ms_p15 = _pos_matrix(ms_words, eva15)
    ms_b15 = _bigram_matrix(ms_words, eva15, interior_only=True)

    cappelli_corpora = {
        "15c_Cappelli_Latin": [_cappelli_abbreviate_latin(w) for w in (macer_w + cels_w)],
        "15c_Cappelli_OldItalian": [_cappelli_abbreviate_latin(w) for w in ital_w],
        "15c_Cappelli_OldOccitan": [_cappelli_abbreviate_latin(w) for w in occ_w],
        "15c_Cappelli_MHG_German": [_cappelli_abbreviate_latin(w) for w in mhg_w],
    }
    res_15 = {}
    for idx, (name, ws) in enumerate(cappelli_corpora.items()):
        res_15[name] = _perm_pos_and_bg(
            ms_p15, _pos_matrix(ws, lat15),
            ms_b15, _bigram_matrix(ws, lat15, interior_only=True),
            n_perm=5000, seed=4090 + idx,
        )

    # 2. Pure 13-letter shared alphabet (NO Cappelli 9/4 abbreviation — 100% raw comparison across 5 languages!)
    shared13 = [(e, l) for e, l in VISUAL_MAP if e not in ("y", "q")]
    eva13 = [e for e, _ in shared13]
    lat13 = [l for _, l in shared13]
    ms_p13 = _pos_matrix(ms_words, eva13)
    ms_b13 = _bigram_matrix(ms_words, eva13, interior_only=True)

    raw_corpora = {
        "Raw_Latin": macer_w + cels_w,
        "Raw_Old_Italian": ital_w,
        "Raw_Old_Occitan": occ_w,
        "Raw_MHG_German": mhg_w,
        "Raw_Mandarin_Pinyin": pinyin_w,
    }
    res_13 = {}
    for idx, (name, ws) in enumerate(raw_corpora.items()):
        res_13[name] = _perm_pos_and_bg(
            ms_p13, _pos_matrix(ws, lat13),
            ms_b13, _bigram_matrix(ws, lat13, interior_only=True),
            n_perm=5000, seed=4100 + idx,
        )

    ranked_15 = sorted(res_15.items(), key=lambda kv: kv[1]["combined_mean_z"], reverse=True)
    ranked_13 = sorted(res_13.items(), key=lambda kv: kv[1]["combined_mean_z"], reverse=True)

    result = {
        "experiment": "Exp409",
        "cappelli_15glyph_language_ranking": [{"language": k, **v} for k, v in ranked_15],
        "raw_13glyph_language_ranking": [{"language": k, **v} for k, v in ranked_13],
        "winner_15glyph": ranked_15[0][0],
        "winner_13glyph": ranked_13[0][0],
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp409 (Cross-Language Paleographic Fingerprint Showdown) saved to {OUT_JSON}")
    print("  [15-Glyph Cappelli Visual Bijection Ranking]")
    for row in result["cappelli_15glyph_language_ranking"]:
        print(f"    {row['language']:24s}: Pos r={row['word_pos_r']:+.4f} (z={row['word_pos_z']:+.2f}, p={row['word_pos_p']:.4f}) | IntBg r={row['interior_bigram_r']:+.4f} (z={row['interior_bigram_z']:+.2f}, p={row['interior_bigram_p']:.4f}) | MeanZ={row['combined_mean_z']:+.2f}")
    print("  [13-Glyph Pure Raw Alphabet Ranking (5 Languages)]")
    for row in result["raw_13glyph_language_ranking"]:
        print(f"    {row['language']:24s}: Pos r={row['word_pos_r']:+.4f} (z={row['word_pos_z']:+.2f}, p={row['word_pos_p']:.4f}) | IntBg r={row['interior_bigram_r']:+.4f} (z={row['interior_bigram_z']:+.2f}, p={row['interior_bigram_p']:.4f}) | MeanZ={row['combined_mean_z']:+.2f}")
    return result


if __name__ == "__main__":
    run_exp409()
