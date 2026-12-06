#!/usr/bin/env python3
"""
Exp745 (Core Bet — 745-Experiment Milestone): Does Scribe-1 Herbal-A's Folio-Level 2D
Coordinate (V:a/V:e x -l/-r) Track Any of the 16D Botanical Illustration Features?
======================================================================================
Exp741 proved Scribe-1 Herbal-A folios carry highly reliable folio-specific 2D coordinates
(Axis 1 V:a r=+0.633 p=8.6e-10; Axis 2 -l r=+0.458 p=3.2e-5). Here we test whether either
axis correlates with ANY of the 16 objective Beinecke PDF botanical visual features
(root size, green foliage, red/blue blossom, vertical centroid, leaf serration, etc.),
controlling for folio order & text line count, with strict BH-FDR across all 32 tests!
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp739_unified_2x2_elemental_humoral_axis_test_across_4_sections import axis_scores


def partial_spearman(x: np.ndarray, y: np.ndarray, covs: np.ndarray) -> tuple[float, float]:
    def rank(v: np.ndarray) -> np.ndarray:
        order = np.argsort(v)
        r = np.empty_like(v, dtype=float)
        r[order] = np.arange(len(v), dtype=float)
        return r

    rx, ry = rank(x), rank(y)
    rc = np.column_stack([rank(covs[:, j]) for j in range(covs.shape[1])] + [np.ones(len(x))])
    bx, _, _, _ = np.linalg.lstsq(rc, rx, rcond=None)
    by, _, _, _ = np.linalg.lstsq(rc, ry, rcond=None)
    r_val, p_val = spearmanr(rx - rc @ bx, ry - rc @ by)
    return float(r_val), float(p_val)


def bh_fdr(ps: list[float]) -> list[float]:
    m = len(ps)
    order = np.argsort(ps)
    qs = np.empty(m, dtype=float)
    prev = 1.0
    for rank_idx in range(m - 1, -1, -1):
        i = order[rank_idx]
        q = min(prev, ps[i] * m / (rank_idx + 1))
        qs[i] = q
        prev = q
    return [float(x) for x in qs]


def fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def run_exp745() -> dict:
    print("=== Exp745 (745-Exp Milestone): Herbal-A Folio 2D (V:a, -l) vs 16D Botanical Visuals ===")
    vis_data = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))
    feat_names = vis_data["feature_names_16d"]
    vis_fols = vis_data["folios"]

    lines, _, meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_words = defaultdict(list)
    fol_nlines = defaultdict(int)
    for r in lines:
        if r.locus_class == "P" and r.tokens:
            fol_words[r.folio].extend(t.word for t in r.tokens)
            fol_nlines[r.folio] += 1

    # Strictly Scribe-1 Herbal-A folios present in vis_fols with sufficient tokens
    rows = []
    for fol in sorted(vis_fols.keys(), key=fnum):
        m = meta.get(fol, {})
        if m.get("H") != "1" or m.get("L") != "A" or m.get("I") != "H":
            continue
        ws = fol_words.get(fol, [])
        if len(ws) < 30:
            continue
        va, vl, na, nl = axis_scores(ws)
        if na >= 8 and nl >= 6:
            rows.append({
                "folio": fol,
                "fnum": fnum(fol),
                "nlines": fol_nlines[fol],
                "va": va,
                "vl": vl,
                "f16": vis_fols[fol]["features_16d"],
            })

    x_va = np.array([r["va"] for r in rows])
    x_vl = np.array([r["vl"] for r in rows])
    covs = np.column_stack([[r["fnum"] for r in rows], [r["nlines"] for r in rows]])

    tests = []
    for ax_name, x_arr in [("Axis1_Va", x_va), ("Axis2_L", x_vl)]:
        for j, fn in enumerate(feat_names):
            y_arr = np.array([r["f16"][fn] for r in rows])
            raw_r, raw_p = spearmanr(x_arr, y_arr)
            part_r, part_p = partial_spearman(x_arr, y_arr, covs)
            tests.append({
                "axis": ax_name,
                "feature": fn,
                "raw_r": round(float(raw_r), 4),
                "raw_p": float(raw_p),
                "partial_r": round(float(part_r), 4),
                "partial_p": float(part_p),
            })

    qs_raw = bh_fdr([t["raw_p"] for t in tests])
    qs_part = bh_fdr([t["partial_p"] for t in tests])
    for t, qr, qp in zip(tests, qs_raw, qs_part):
        t["raw_bh_q"] = round(qr, 4)
        t["partial_bh_q"] = round(qp, 4)

    ranked = sorted(tests, key=lambda x: x["partial_p"])
    n_fdr_raw = sum(1 for t in tests if t["raw_bh_q"] < 0.05)
    n_fdr_part = sum(1 for t in tests if t["partial_bh_q"] < 0.05)

    print(f"  Scribe-1 Herbal-A folios tested: n={len(rows)} | 32 tests (2 axes x 16 visuals)")
    print(f"  BH-FDR < 0.05 survivors: raw={n_fdr_raw}/32 | partial(folio_order+nlines)={n_fdr_part}/32")
    for t in ranked[:5]:
        print(f"    {t['axis']:8s} vs {t['feature']:32s}: raw r={t['raw_r']:+.3f} (p={t['raw_p']:.4f}) | part r={t['partial_r']:+.3f} (p={t['partial_p']:.4f}, q={t['partial_bh_q']:.4f})")

    out = {
        "experiment": "Exp745_745Exp_Milestone_HerbalA_Folio_2D_Coordinate_vs_16D_Botanical_Visuals",
        "milestone": "745-Experiment Milestone",
        "n_scribe1_herbalA_folios": len(rows),
        "n_tests": len(tests),
        "n_bh_fdr_raw": n_fdr_raw,
        "n_bh_fdr_partial": n_fdr_part,
        "top5_partial": ranked[:5],
        "summary": {
            "n_folios": len(rows),
            "n_fdr_raw": n_fdr_raw,
            "n_fdr_partial": n_fdr_part,
            "min_partial_p": ranked[0]["partial_p"],
            "min_partial_q": ranked[0]["partial_bh_q"],
            "top_pair": f"{ranked[0]['axis']}:{ranked[0]['feature']}",
        },
        "historical_plaintext_words_claimed": 0,
    }
    (ROOT / "results/exp745_745exp_milestone_herbalA_folio_2d_coordinate_vs_16d_botanical_visuals.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp745()
