#!/usr/bin/env python3
"""
Exp771 (Solid 2): Does One Single Binary Rule — Final `-y` (*y) vs `V:a` —
Unify All Three Zodiac @Lz Winter Endings (-edy, -ey, -y_bare)?
==========================================================================
Exp764 & Exp768 found that Winter Zodiac @Lz surges in -edy (r=-0.896),
-ey/-ee (r=-0.839), AND -y_bare (r=-0.782). Here we test whether unifying
ALL final `-y` words against `V:a` (or simply measuring `ends_y%` across
ALL 344 @Lz tokens with zero filtering) improves Solar Declination R^2,
LOMO R^2, AICc, and 12/12 jackknife while keeping same-page @Cc rings NULL!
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


def ols_lomo_metrics(y: np.ndarray, x: np.ndarray) -> dict:
    n = len(y)
    X = np.column_stack([np.ones(n), x])
    b, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    yhat = X @ b
    rss = float(np.sum((y - yhat) ** 2))
    tss = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - rss / max(tss, 1e-12)
    k = 3  # intercept + slope + sigma^2
    aicc = n * np.log(max(rss / n, 1e-12)) + 2 * k + (2 * k * (k + 1)) / max(n - k - 1, 1)
    # Strict LOMO
    preds = []
    for i in range(n):
        m = np.ones(n, dtype=bool)
        m[i] = False
        bi, _, _, _ = np.linalg.lstsq(X[m], y[m], rcond=None)
        preds.append(float(X[i] @ bi))
    lomo_rss = float(np.sum((y - np.array(preds)) ** 2))
    lomo_r2 = 1.0 - lomo_rss / max(tss, 1e-12)
    r_sp, p_sp = spearmanr(y, x)
    jk_sig = 0
    for i in range(n):
        m = np.ones(n, dtype=bool)
        m[i] = False
        _, pi = spearmanr(y[m], x[m])
        if pi < 0.05:
            jk_sig += 1
    return {
        "spearman_r": round(float(r_sp), 4),
        "p": float(p_sp),
        "ols_r2": round(float(r2), 4),
        "lomo_r2": round(float(lomo_r2), 4),
        "aicc": round(float(aicc), 2),
        "jk_sig_of_12": jk_sig,
    }


def run_exp771() -> dict:
    print("=== Exp771 (Solid 2): Zodiac @Lz Unified Final `-y` vs `V:a` Compression Audit ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    zod_info = [
        ("f70v2", "Pisces", 0), ("f70v1", "Aries", 1), ("f71r", "Taurus", 2),
        ("f71v", "Gemini", 3), ("f72r1", "Cancer", 4), ("f72r2", "Leo", 5),
        ("f72r3", "Virgo", 6), ("f72v3", "Libra", 7), ("f72v2", "Scorpio", 8),
        ("f72v1", "Sagittarius", 9), ("f73r", "Capricorn", 10), ("f73v", "Aquarius", 11),
    ]
    lz_by_fol = defaultdict(list)
    cc_by_fol = defaultdict(list)
    for r in lines:
        if r.locus_type.endswith("Lz"):
            lz_by_fol[r.folio].extend(t.word for t in r.tokens)
        elif r.locus_type.endswith("Cc"):
            cc_by_fol[r.folio].extend(t.word for t in r.tokens)

    ecl = np.array([((idx - 1) % 12) * 30.0 + 15.0 for _, _, idx in zod_info])
    decl = 23.44 * np.sin(np.deg2rad(ecl))

    va_ve, va_vs_anyy, anyy_all, cc_anyy_all = [], [], [], []
    for fol, _, _ in zod_info:
        ws = lz_by_fol[fol]
        va_ve.append(axis_scores(ws)[0])
        na = sum(1 for w in ws if ("al" in w or "ar" in w or "aiin" in w or "ain" in w) and not w.endswith("y"))
        ny = sum(1 for w in ws if w.endswith("y"))
        va_vs_anyy.append(100.0 * na / max(na + ny, 1))
        anyy_all.append(100.0 * ny / max(len(ws), 1))
        cws = cc_by_fol[fol]
        cc_anyy_all.append(100.0 * sum(1 for w in cws if w.endswith("y")) / max(len(cws), 1))

    m1 = ols_lomo_metrics(np.array(va_ve), decl)
    m2 = ols_lomo_metrics(np.array(va_vs_anyy), decl)
    m3 = ols_lomo_metrics(np.array(anyy_all), decl)
    r_cc, p_cc = spearmanr(cc_anyy_all, decl)

    print(f"  M1 Baseline V:a/(V:a+V:e) : r={m1['spearman_r']:+.4f} (p={m1['p']:.4f}) | R2={m1['ols_r2']:.3f} | LOMO R2={m1['lomo_r2']:.3f} | JK={m1['jk_sig_of_12']}/12")
    print(f"  M2 Unified V:a/(V:a+AnyY) : r={m2['spearman_r']:+.4f} (p={m2['p']:.4f}) | R2={m2['ols_r2']:.3f} | LOMO R2={m2['lomo_r2']:.3f} | JK={m2['jk_sig_of_12']}/12")
    print(f"  M3 Unfiltered AnyY% (all) : r={m3['spearman_r']:+.4f} (p={m3['p']:.4f}) | R2={m3['ols_r2']:.3f} | LOMO R2={m3['lomo_r2']:.3f} | JK={m3['jk_sig_of_12']}/12")
    print(f"  Same-Page @Cc Ring AnyY%  : r={r_cc:+.4f} (p={p_cc:.4f} — Ring Control)")

    res = {
        "experiment": "Exp771_Zodiac_Unified_Final_Y_vs_Va_12Month_Compression",
        "M1_baseline_va_vs_ve": m1,
        "M2_unified_va_vs_anyy": m2,
        "M3_unfiltered_anyy_pct": m3,
        "cc_ring_anyy_control": {"r": round(float(r_cc), 4), "p": float(p_cc)},
        "summary": {
            "m2_r": m2["spearman_r"],
            "m2_p": m2["p"],
            "m2_lomo_r2": m2["lomo_r2"],
            "m3_r": m3["spearman_r"],
            "m3_p": m3["p"],
            "m3_lomo_r2": m3["lomo_r2"],
            "cc_anyy_p": float(p_cc),
        },
    }
    out = ROOT / "results/exp771_zodiac_unified_final_y_vs_va_12month_compression.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved -> {out.relative_to(ROOT)}")
    return res


if __name__ == "__main__":
    run_exp771()
