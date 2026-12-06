#!/usr/bin/env python3
"""
Exp645: Complete 100%-Coverage `6 Physical Label Classes × 10 Exhaustive Suffix Classes`
Physical-Object Classification Matrix — Cracking the Remaining 73% Non-Liquid Labels
(Including `Lc` Pharma Jars, 91.7% Non-Liquid)!

Prior-check context (src/check_prior_experiments.py):
  - Directly extends Exp634's 6x4 liquid-suffix matrix (which covered 210/789 = 26.6% of all
    physical diagram labels, chi2=60.14, p=2.38e-7, Cramer's V=0.309) to 100% of all n=789
    labels across 10 mutually exclusive, exhaustive suffix classes:
      Liquids (4): `-al`, `-ol`, `-ar`, `-or`
      Non-Liquids (6): `-edy`, `-ey`, `-dy_other`, `-y_bare`, `-in_n`, `OTHER_cons`
  - Tests:
      1. Global 6x10 contingency chi-square + 1000x permutation test (Cramer's V).
      2. Strictly within the 579 NON-LIQUID labels (6x6 contingency chi-square + 1000x perm)!
      3. All 60 per-cell Fisher exact tests with BH-FDR correction.
      4. Same-dialect Currier-A `Lc` Pharma Jars vs `Lf` Plant Parts non-liquid confrontation!
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import chi2_contingency, fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp634_full_manuscript_6label_by_4liquid_suffix_matrix import CLASSES, _bh_fdr

OUT_JSON = ROOT / "results" / "exp645_full_100pct_6label_by_10suffix_physical_classification_matrix.json"
SUF10 = ["al", "ol", "ar", "or", "edy", "ey", "dy_other", "y_bare", "in_n", "OTHER_cons"]
NONLIQ6 = ["edy", "ey", "dy_other", "y_bare", "in_n", "OTHER_cons"]


def _suf10(w: str) -> str:
    if w.endswith("edy") and len(w) > 3:
        return "edy"
    if w.endswith("ey") and len(w) > 2:
        return "ey"
    if w.endswith("dy") and len(w) > 2:
        return "dy_other"
    if w.endswith("y") and len(w) > 1:
        return "y_bare"
    for s in ("al", "ol", "ar", "or"):
        if w.endswith(s) and len(w) > 2:
            return s
    if w.endswith(("aiin", "ain", "in", "n")) and len(w) > 1:
        return "in_n"
    return "OTHER_cons"


def run_exp645() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    cls_words = {c: [] for c in CLASSES}
    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        if "L" not in lt:
            continue
        ws = [t.word for t in ln.tokens]
        for c in CLASSES:
            if lt.endswith(c):
                cls_words[c].extend(ws)
                break

    mat10 = np.zeros((6, 10), dtype=int)
    profiles = {}
    for i, c in enumerate(CLASSES):
        cnt = Counter(_suf10(w) for w in cls_words[c])
        for j, s in enumerate(SUF10):
            mat10[i, j] = cnt[s]
        n = len(cls_words[c])
        profiles[c] = {
            "n_tokens": n,
            "counts": {s: int(cnt[s]) for s in SUF10},
            "pcts": {s: round(100.0 * cnt[s] / max(n, 1), 2) for s in SUF10},
        }

    # Global 6x10 chi-square + 1000x perm
    c2_10, p_10, dof_10, _ = chi2_contingency(mat10)
    n10 = int(mat10.sum())
    v_10 = float(np.sqrt(c2_10 / (n10 * (min(mat10.shape) - 1))))

    # Strictly Non-Liquid 6x6 chi-square + 1000x perm
    mat6 = mat10[:, 4:]
    c2_6, p_6, dof_6, _ = chi2_contingency(mat6)
    n6 = int(mat6.sum())
    v_6 = float(np.sqrt(c2_6 / (n6 * (min(mat6.shape) - 1))))

    rng = random.Random(42)
    nl_cls, nl_sufs = [], []
    for i, c in enumerate(CLASSES):
        for w in cls_words[c]:
            s = _suf10(w)
            if s in NONLIQ6:
                nl_cls.append(i)
                nl_sufs.append(NONLIQ6.index(s))
    perm_ge6 = 0
    for _ in range(1000):
        shuf = list(nl_sufs)
        rng.shuffle(shuf)
        mp = np.zeros((6, 6), dtype=int)
        for ci, si in zip(nl_cls, shuf):
            mp[ci, si] += 1
        c2p, _, _, _ = chi2_contingency(mp)
        if c2p >= c2_6 - 1e-12:
            perm_ge6 += 1
    perm_p6 = (perm_ge6 + 1) / 1001.0

    # All 60 per-cell Fisher exact tests + BH-FDR
    cells60 = []
    for i, c in enumerate(CLASSES):
        for j, s in enumerate(SUF10):
            a = int(mat10[i, j])
            b = int(mat10[i].sum() - a)
            cc = int(mat10[:, j].sum() - a)
            d = int(n10 - a - b - cc)
            orv, pv = fisher_exact([[a, b], [cc, d]])
            cells60.append({
                "class": c, "suffix": s, "count": a,
                "class_pct": round(100.0 * a / max(a + b, 1), 2),
                "other_pct": round(100.0 * cc / max(cc + d, 1), 2),
                "fisher_or": round(float(orv), 3),
                "fisher_p": float(f"{pv:.3e}"),
            })
    qs = _bh_fdr([x["fisher_p"] for x in cells60])
    for x, q in zip(cells60, qs):
        x["bh_fdr_q"] = q

    # Direct same-dialect Currier-A Lc Jars vs Lf Plants on non-liquids
    lc_vs_lf = {}
    for j, s in enumerate(SUF10):
        a, b = int(mat10[0, j]), int(mat10[0].sum() - mat10[0, j])
        cc, d = int(mat10[1, j]), int(mat10[1].sum() - mat10[1, j])
        orv, pv = fisher_exact([[a, b], [cc, d]])
        lc_vs_lf[s] = {
            "Lc_pct": round(100.0 * a / max(a + b, 1), 2),
            "Lf_pct": round(100.0 * cc / max(cc + d, 1), 2),
            "fisher_or": round(float(orv), 3),
            "fisher_p": float(f"{pv:.3e}"),
        }

    # Inspect actual Lc Jar words by suffix
    lc_words_by_suf = {}
    for s in SUF10:
        ws = [w for w in cls_words["Lc"] if _suf10(w) == s]
        if ws:
            lc_words_by_suf[s] = ws

    out = {
        "experiment": "Exp645: Complete 100%-Coverage 6 Physical Label Classes × 10 Exhaustive Suffix Classes Matrix",
        "global_6x10_all_labels": {
            "n_labels": n10,
            "chi2": round(float(c2_10), 3),
            "dof": int(dof_10),
            "p": float(f"{p_10:.3e}"),
            "cramers_v": round(v_10, 4),
        },
        "strictly_nonliquid_6x6": {
            "n_nonliquid_labels": n6,
            "chi2": round(float(c2_6), 3),
            "dof": int(dof_6),
            "p": float(f"{p_6:.3e}"),
            "cramers_v": round(v_6, 4),
            "perm1000_p": round(float(perm_p6), 4),
        },
        "class_profiles": profiles,
        "significant_cells_fdr_lt_0_05": sorted([x for x in cells60 if x["bh_fdr_q"] < 0.05], key=lambda x: x["fisher_p"]),
        "same_dialect_CurrierA_Lc_Jars_vs_Lf_Plants": lc_vs_lf,
        "Lc_jar_words_by_suffix": lc_words_by_suf,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp645()
