#!/usr/bin/env python3
"""
Exp404: Exact Dissection of Exp403's 15x15 (225-Cell) Cappelli Character-Bigram Match
(r=+0.2358, p=0.01990) — Boundary-Driven Artifact vs. Genuine Word-Interior Phonetic Bigrams.

Tests:
  1. Strict Word-Interior-Only 15x15 Bigram Matrix (excluding w[0] and w[-1] so word-initial q/4
     and word-final y/9 boundary habits CANNOT contribute!) with 10,000x bijection permutation test.
  2. Leave-One-Glyph-Out (LOGO) Ablation across all 15 Cappelli visual glyph pairs to pinpoint
     which exact glyphs drive r=+0.2358.
  3. Boundary-Stripped (removing y/9 and q/4 simultaneously, 13x13 = 169 cells) 10,000x perm test.
  4. Top-15 Concordant Bigram Pairs (MS 408 vs 15c Cappelli Latin) ranked by joint z-score product.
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

OUT_JSON = ROOT / "results" / "exp404_cappelli_bigram_225cell_driver_dissection.json"


def _bigram_matrix(words: list[str], syms: list[str], interior_only: bool = False) -> np.ndarray:
    K = len(syms)
    idx = {s: i for i, s in enumerate(syms)}
    bg = np.zeros((K, K))
    for w in words:
        sub = w[1:-1] if interior_only else w
        if len(sub) < 2:
            continue
        for i in range(len(sub) - 1):
            a, b = sub[i], sub[i + 1]
            if a in idx and b in idx:
                bg[idx[a], idx[b]] += 1
    row_s = bg.sum(axis=1, keepdims=True)
    return np.divide(bg, np.where(row_s > 0, row_s, 1.0))


def _perm_test_matrix(m1: np.ndarray, m2: np.ndarray, n_perm: int = 10000, seed: int = 404) -> dict:
    K = m1.shape[0]
    obs_r, _ = spearmanr(m1.ravel(), m2.ravel())
    rng = random.Random(seed)
    perm = list(range(K))
    null_rs = []
    for _ in range(n_perm):
        rng.shuffle(perm)
        r, _ = spearmanr(m1.ravel(), m2[np.ix_(perm, perm)].ravel())
        null_rs.append(float(r))
    p = (1 + sum(x >= obs_r - 1e-12 for x in null_rs)) / (n_perm + 1.0)
    z = (obs_r - float(np.mean(null_rs))) / (float(np.std(null_rs)) or 1e-9)
    return {
        "spearman_r": round(float(obs_r), 4),
        "null_mean_r": round(float(np.mean(null_rs)), 4),
        "perm_z": round(float(z), 2),
        "perm_p_10000x": round(float(p), 5),
    }


def run_exp404() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_words = [t.word for ln in lines_obj if "P" in str(ln.locus_type or "") for t in ln.tokens]

    lat_db = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    macer_w = [w for w in lat_db["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha()]
    cels_w = [w for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if w.isalpha()][:20000]
    lat_abbr = [_cappelli_abbreviate_latin(w) for w in (macer_w + cels_w)]

    eva_syms = [e for e, _ in VISUAL_MAP]
    lat_syms = [l for _, l in VISUAL_MAP]
    K = len(eva_syms)

    # 1. Full 15x15 vs Strict Word-Interior-Only 15x15
    ms_full = _bigram_matrix(ms_words, eva_syms, interior_only=False)
    la_full = _bigram_matrix(lat_abbr, lat_syms, interior_only=False)
    res_full = _perm_test_matrix(ms_full, la_full, n_perm=10000, seed=4041)

    ms_int = _bigram_matrix(ms_words, eva_syms, interior_only=True)
    la_int = _bigram_matrix(lat_abbr, lat_syms, interior_only=True)
    res_int = _perm_test_matrix(ms_int, la_int, n_perm=10000, seed=4042)

    # 2. Boundary-Stripped 13x13 (removing iconic boundary markers y/9 and q/4)
    keep_13 = [i for i, e in enumerate(eva_syms) if e not in ("y", "q")]
    ms_13 = _bigram_matrix(ms_words, [eva_syms[i] for i in keep_13], interior_only=False)
    la_13 = _bigram_matrix(lat_abbr, [lat_syms[i] for i in keep_13], interior_only=False)
    res_no_yq = _perm_test_matrix(ms_13, la_13, n_perm=10000, seed=4043)

    # 3. Leave-One-Glyph-Out (LOGO) Ablation on the full 15x15 matrix
    logo = []
    for drop_i in range(K):
        keep = [i for i in range(K) if i != drop_i]
        r_drop, _ = spearmanr(ms_full[np.ix_(keep, keep)].ravel(), la_full[np.ix_(keep, keep)].ravel())
        logo.append({
            "dropped_pair": f"{eva_syms[drop_i]}<->{lat_syms[drop_i]}",
            "r_without_glyph": round(float(r_drop), 4),
            "delta_r_contribution": round(float(res_full["spearman_r"] - r_drop), 4),
        })
    logo.sort(key=lambda x: x["delta_r_contribution"], reverse=True)

    # 4. Top-15 Concordant Bigram Pairs (by standardized product in full 15x15)
    ms_z = (ms_full - ms_full.mean()) / (ms_full.std() or 1e-9)
    la_z = (la_full - la_full.mean()) / (la_full.std() or 1e-9)
    pairs = []
    for i in range(K):
        for j in range(K):
            if ms_full[i, j] > 0.01 and la_full[i, j] > 0.01:
                pairs.append({
                    "eva_bigram": eva_syms[i] + eva_syms[j],
                    "cappelli_bigram": lat_syms[i] + lat_syms[j],
                    "ms408_cond_prob": round(float(ms_full[i, j]), 4),
                    "latin_cond_prob": round(float(la_full[i, j]), 4),
                    "z_product": round(float(ms_z[i, j] * la_z[i, j]), 3),
                })
    pairs.sort(key=lambda x: x["z_product"], reverse=True)

    verdict = (
        "GENUINE_INTERIOR_PHONETIC_BIGRAMS"
        if (res_int["perm_p_10000x"] < 0.05 and res_no_yq["perm_p_10000x"] < 0.05)
        else (
            "PARTIAL_INTERIOR_PLUS_BOUNDARY"
            if (res_int["perm_p_10000x"] < 0.05 or res_no_yq["perm_p_10000x"] < 0.05)
            else "BOUNDARY_DRIVEN_ARTIFACT"
        )
    )

    result = {
        "experiment": "Exp404",
        "full_15x15_matrix": res_full,
        "strict_word_interior_only_15x15": res_int,
        "no_y_no_q_13x13_matrix": res_no_yq,
        "logo_top5_positive_drivers": logo[:5],
        "logo_bottom3_negative_drags": logo[-3:],
        "top15_concordant_bigrams": pairs[:15],
        "verdict": verdict,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp404 (Cappelli Bigram 225-Cell Driver Dissection) saved to {OUT_JSON}")
    print(f"  Full 15x15            : r={res_full['spearman_r']:+.4f} (z={res_full['perm_z']:+.2f}, p={res_full['perm_p_10000x']:.5f})")
    print(f"  Strict Interior 15x15 : r={res_int['spearman_r']:+.4f} (z={res_int['perm_z']:+.2f}, p={res_int['perm_p_10000x']:.5f})")
    print(f"  No y/9, No q/4 (13x13): r={res_no_yq['spearman_r']:+.4f} (z={res_no_yq['perm_z']:+.2f}, p={res_no_yq['perm_p_10000x']:.5f})")
    print(f"  Top-3 LOGO drivers    : {[(x['dropped_pair'], x['delta_r_contribution']) for x in logo[:3]]}")
    print(f"  Top-5 concordant pairs: {[(x['eva_bigram'], x['cappelli_bigram'], x['z_product']) for x in pairs[:5]]}")
    print(f"  Verdict: {verdict}")
    return result


if __name__ == "__main__":
    run_exp404()
