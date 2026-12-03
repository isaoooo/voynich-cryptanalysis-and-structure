#!/usr/bin/env python3
"""
Exp205: Peeled H+P+S Triad Top-25 Ingredient-Candidate Cores vs. Botanical Visual Descriptors
(Strict Within-Scribe-1 Herbal-A Control & BH-FDR Multi-Feature Audit).

Earlier visual tests (Exp68, Exp111, Exp138A) tested unpeeled surface words across Herbal
pages. Exp205 tests the 25 mathematically isolated, blind-replicated H+P+S Triad Peeled
Content Cores from Exp202 (`cfh, old, chod, cthe, ...`) against 16 physical botanical/pigment
descriptors from Yale Beinecke Herbal scans (`data/ms408_folio_visual_descriptors.json`),
controlling strictly for Scribe 1 / Currier A Herbal folios (`n ~ 85`) to eliminate any
cross-scribe or cross-dialect layout confound!

Applies Benjamini-Hochberg FDR across all `25 x 16 = 400` (peeled_core x visual_feature)
pairs and compares against a 500x folio-permutation null.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core

OUT_JSON = ROOT / "results" / "exp205_hps_top25_visual_botanical_alignment.json"


def _bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    idx = np.argsort(pvals)
    qs = np.ones(m)
    prev = 1.0
    for rank_i in range(m - 1, -1, -1):
        i = idx[rank_i]
        q = min(prev, pvals[i] * m / (rank_i + 1))
        qs[i] = q
        prev = q
    return [float(x) for x in qs]


def run_exp205() -> dict:
    d202 = json.loads((ROOT / "results/exp202_hps_triad_ingredient_dossier.json").read_text(encoding="utf-8"))
    top25 = [item["peeled_core"] for item in d202["top25_hps_triad_ingredient_dossier"]]

    vis_data = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))
    feat_names = vis_data["feature_names_16d"]
    folios_vis = vis_data["folios"]

    # Strict within-Scribe-1 Herbal-A folios (eliminates scribe & dialect confounds)
    s1_herbal_folios = sorted(
        f for f, info in folios_vis.items()
        if info.get("section") == "H" and info.get("scribe_hand") == "1" and "features_16d" in info
    )

    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    folio_core_cnt: dict[str, Counter] = defaultdict(Counter)
    folio_tot: Counter = Counter()
    for ln in lines_obj:
        if ln.folio not in s1_herbal_folios:
            continue
        for t in ln.tokens:
            if t.word.isalpha() and len(t.word) >= 3:
                c = _peel_voynich_core(t.word)
                folio_core_cnt[ln.folio][c] += 1
                folio_tot[ln.folio] += 1

    # Keep folios with >= 20 tokens
    valid_folios = [f for f in s1_herbal_folios if folio_tot[f] >= 20]
    F_vis = np.array([[folios_vis[f]["features_16d"][fn] for fn in feat_names] for f in valid_folios], dtype=float)

    tests = []
    for core in top25:
        rates = np.array([folio_core_cnt[f][core] / max(folio_tot[f], 1) for f in valid_folios], dtype=float)
        if np.sum(rates > 0) < 3:
            continue
        for fi, fn in enumerate(feat_names):
            r, p = spearmanr(rates, F_vis[:, fi])
            if np.isnan(r) or np.isnan(p):
                continue
            tests.append({
                "peeled_core": core,
                "visual_feature": fn,
                "spearman_r": round(float(r), 4),
                "raw_p": float(p),
                "n_folios_present": int(np.sum(rates > 0)),
            })

    qs = _bh_fdr([t["raw_p"] for t in tests])
    for t, q in zip(tests, qs):
        t["bh_fdr_q"] = round(q, 5)
    tests.sort(key=lambda x: x["raw_p"])

    n_surv_fdr = sum(1 for t in tests if t["bh_fdr_q"] < 0.05)
    min_q = tests[0]["bh_fdr_q"] if tests else 1.0
    max_abs_r = max((abs(t["spearman_r"]) for t in tests), default=0.0)

    # Global max-|r| permutation test (500x folio shuffle) to check if ANY pair beats family-wise null
    rng = np.random.default_rng(42)
    core_mat = np.array([
        [folio_core_cnt[f][c] / max(folio_tot[f], 1) for f in valid_folios]
        for c in top25 if sum(folio_core_cnt[f][c] > 0 for f in valid_folios) >= 3
    ], dtype=float)
    # Rank-transform rows/cols once for fast Spearman matrix
    from scipy.stats import rankdata
    C_rk = np.apply_along_axis(rankdata, 1, core_mat)
    C_rk = (C_rk - C_rk.mean(axis=1, keepdims=True)) / (C_rk.std(axis=1, keepdims=True) + 1e-12)
    V_rk = np.apply_along_axis(rankdata, 0, F_vis)
    V_rk = (V_rk - V_rk.mean(axis=0, keepdims=True)) / (V_rk.std(axis=0, keepdims=True) + 1e-12)
    obs_max = float(np.max(np.abs((C_rk @ V_rk) / len(valid_folios))))
    null_max = []
    for _ in range(500):
        perm = rng.permutation(len(valid_folios))
        null_max.append(float(np.max(np.abs((C_rk @ V_rk[perm]) / len(valid_folios)))))
    fwer_p = float((int(np.sum(np.array(null_max) >= obs_max)) + 1) / 501)

    res = {
        "experiment": "Exp205_HPS_Top25_Peeled_Cores_vs_Scribe1_Botanical_Visual_Descriptors",
        "n_scribe1_herbal_folios": len(valid_folios),
        "n_tests_conducted": len(tests),
        "n_surviving_bh_fdr_005": n_surv_fdr,
        "min_bh_fdr_q": min_q,
        "global_max_abs_r": round(obs_max, 4),
        "global_fwer_perm_p_500x": round(fwer_p, 4),
        "top8_strongest_pairs": tests[:8],
        "headline_metrics": {
            "n_scribe1_herbal_folios": len(valid_folios),
            "n_tests": len(tests),
            "n_surviving_bh_fdr_005": n_surv_fdr,
            "min_bh_fdr_q": min_q,
            "global_max_abs_r": round(obs_max, 4),
            "global_fwer_perm_p": round(fwer_p, 4),
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Exp205 saved -> {OUT_JSON.name}")
    print(json.dumps(res["headline_metrics"], indent=2))
    return res


if __name__ == "__main__":
    run_exp205()
