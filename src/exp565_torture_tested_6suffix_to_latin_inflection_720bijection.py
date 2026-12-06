#!/usr/bin/env python3
"""
Exp565 (External Decipherment Probe / 勝負手 — Torture-Tested 6! = 720 Bijection):
Direct 1-to-1 Alignment of MS 408's 6 Major Suffixes (-edy, -ey, -in, -or, -ol, -y) to Authentic
Medieval Latin Inflectional Classes (Apicius Recipes vs Macer Verse & Vitruvius NegCtrl).

Strictly enforces EVERY anti-mirage safeguard from Exp480 -> Exp482/483/484:
  1. STRICTLY OFF-DIAGONAL (30 directed transition PMI cells; diagonal zeroed & excluded!).
  2. STRICTLY DOUBLE-CENTERED (row means and column means subtracted!) to eliminate hub mirages.
  3. STRICTLY BLIND ODD -> EVEN: select the single best 1:1 bijection out of all 6! = 720
     permutations on MS 408 ODD folios ONLY, freeze it, and score on MS 408 BLIND EVEN folios
     (reporting blind Even r and exact permutation p out of 720).
  4. NEGATIVE CONTROLS: run the EXACT same double-centered off-diagonal Odd->Even 720-perm test
     against (a) Apicius Recipes, (b) 11c Macer Floridus Verse, and (c) Vitruvius Architecture!
"""
import itertools
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import CLOSE_SUFS, _fnum

OUT_JSON = ROOT / "results" / "exp565_torture_tested_6suffix_to_latin_inflection_720bijection.json"
MS_SUFS = ["edy", "ey", "in", "or", "ol", "y"]
LAT_CLASSES = [
    ("V_ACT", ("at", "et", "it", "nt", "tis", "mus")),        # Active finite verbs
    ("V_IMP_INF", ("re", "to", "te", "tur", "ntur")),         # Imperative / infinitive / passive verbs
    ("N_NOM_US", ("us", "er", "or")),                         # Nominative / agentive
    ("N_ACC_UM", ("um", "am", "em")),                         # Accusative singular (direct object)
    ("N_GEN_DAT_IS", ("is", "ae", "orum", "arum", "ibus")),   # Genitive / dative / ablative plural
    ("N_ABL_PL", ("a", "e", "o", "os", "as", "es")),          # Ablative singular / acc plural
]
LAT_NAMES = [c[0] for c in LAT_CLASSES]


def _ms_suf(w: str) -> str:
    for s in CLOSE_SUFS:
        if w.endswith(s) and len(w) > len(s) + 1:
            return s if s in MS_SUFS else ""
    return ""


def _lat_cls(w: str) -> str:
    w = re.sub(r"[^a-z]", "", w.lower())
    if len(w) < 3:
        return ""
    for nm, sufs in LAT_CLASSES:
        for s in sufs:
            if w.endswith(s) and len(w) > len(s) + 1:
                return nm
    return ""


def _double_centered_offdiag_pmi(lines_tags: list[list[str]], labels: list[str]) -> np.ndarray:
    K = len(labels)
    idx = {l: i for i, l in enumerate(labels)}
    mat = np.full((K, K), 0.5, dtype=float)  # Laplace 0.5 smoothing
    for tags in lines_tags:
        for a, b in zip(tags, tags[1:]):
            if a in idx and b in idx:
                mat[idx[a], idx[b]] += 1.0
    tot = mat.sum()
    p_xy = mat / tot
    p_x = p_xy.sum(axis=1, keepdims=True)
    p_y = p_xy.sum(axis=0, keepdims=True)
    pmi = np.log2(p_xy / (p_x @ p_y))
    # Zero diagonal, then double-center off-diagonal entries iteratively (5 passes -> exact zero row/col mean)
    M = pmi.copy()
    np.fill_diagonal(M, 0.0)
    mask = ~np.eye(K, dtype=bool)
    for _ in range(8):
        for i in range(K):
            M[i, mask[i]] -= M[i, mask[i]].mean()
        for j in range(K):
            M[mask[:, j], j] -= M[mask[:, j], j].mean()
        np.fill_diagonal(M, 0.0)
    return M


def _offdiag_vec(M: np.ndarray) -> np.ndarray:
    K = M.shape[0]
    return M[~np.eye(K, dtype=bool)]


def _eval_720_blind(M_odd: np.ndarray, M_even: np.ndarray, M_lat: np.ndarray) -> dict:
    perms = list(itertools.permutations(range(6)))
    v_lat = _offdiag_vec(M_lat)
    odd_scores = []
    even_scores = []
    for p in perms:
        idx = list(p)
        vo = _offdiag_vec(M_odd[np.ix_(idx, idx)])
        ve = _offdiag_vec(M_even[np.ix_(idx, idx)])
        odd_scores.append(float(np.corrcoef(vo, v_lat)[0, 1]))
        even_scores.append(float(np.corrcoef(ve, v_lat)[0, 1]))
    best_i = int(np.argmax(odd_scores))
    best_perm = perms[best_i]
    best_odd_r = odd_scores[best_i]
    blind_even_r = even_scores[best_i]
    # Exact rank & one-sided perm p of the FROZEN Odd-selected bijection on blind Even
    ge = sum(1 for sc in even_scores if sc >= blind_even_r - 1e-12)
    even_p = ge / len(perms)
    mapping = {MS_SUFS[best_perm[j]]: LAT_NAMES[j] for j in range(6)}
    return {
        "odd_train_best_r": round(best_odd_r, 4),
        "blind_even_frozen_r": round(blind_even_r, 4),
        "blind_even_rank_of_720": ge,
        "blind_even_exact_720perm_p": round(even_p, 5),
        "even_null_mean_r": round(float(np.mean(even_scores)), 4),
        "even_null_sd_r": round(float(np.std(even_scores)), 4),
        "blind_even_z": round((blind_even_r - float(np.mean(even_scores))) / max(float(np.std(even_scores)), 1e-6), 2),
        "frozen_odd_mapping": mapping,
    }


def run_exp565() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    odd_lns, even_lns = [], []
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3:
            continue
        if ln.section == "H" and str(ln.language) == "A":
            continue
        tags = [_ms_suf(t.word) for t in ln.tokens]
        (odd_lns if _fnum(ln.folio) % 2 == 1 else even_lns).append(tags)

    M_odd = _double_centered_offdiag_pmi(odd_lns, MS_SUFS)
    M_even = _double_centered_offdiag_pmi(even_lns, MS_SUFS)
    self_r = float(np.corrcoef(_offdiag_vec(M_odd), _offdiag_vec(M_even))[0, 1])

    corp = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]

    def _to_tags(lines_words):
        return [[_lat_cls(w) for w in ln] for ln in lines_words if len(ln) >= 3]

    ap_lns = [re.findall(r"[A-Za-z]+", str(ln)) for ln in corp["Apicius_DeReCoquinaria_LibriI_III"]["authentic_recipe_clause_lines"]]
    mc_lns = [re.findall(r"[A-Za-z]+", str(ln)) for ln in corp["Macer_Floridus_DeViribusHerbarum_11c"]["authentic_hexameter_lines"]]
    vt_w = [w for w in corp["Vitruvius_DeArchitectura_LiberII_NegCtrl"]["words"] if w.isalpha()]
    vt_lns = [vt_w[i:i + 9] for i in range(0, len(vt_w) - 8, 9)]

    M_ap = _double_centered_offdiag_pmi(_to_tags(ap_lns), LAT_NAMES)
    M_mc = _double_centered_offdiag_pmi(_to_tags(mc_lns), LAT_NAMES)
    M_vt = _double_centered_offdiag_pmi(_to_tags(vt_lns), LAT_NAMES)

    res = {
        "experiment": "Exp565",
        "title": "Torture-Tested 6! = 720 Bijection: MS 408 6 Suffixes vs Authentic Latin Inflections (Double-Centered, Zero-Diagonal, Blind Odd->Even + NegCtrls)",
        "prior_check": ["Exp480", "Exp482", "Exp483", "Exp560", "Exp562"],
        "ms408_odd_vs_even_double_centered_self_r": round(self_r, 4),
        "corpora_blind_even_720perm": {
            "Apicius_Recipes_Target": _eval_720_blind(M_odd, M_even, M_ap),
            "Macer_Floridus_Verse_Control": _eval_720_blind(M_odd, M_even, M_mc),
            "Vitruvius_Architecture_NegCtrl": _eval_720_blind(M_odd, M_even, M_vt),
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    run_exp565()
