#!/usr/bin/env python3
"""
Exp889 ([Hole L2-3]): Zodiac 12-Month Solar Wave — True Cyclic Year Wraparound
(Pisces f70v2 <-> Sagittarius f73v) vs Linear Folio-Order Scribal Drift
=============================================================================
Zodiac @Lz nymph labels show MS 408's strongest diagram correlation (V:a% vs
solar declination r ~ +0.80). Because n=12 folios runs roughly from Spring
to Winter (f70v2 Pisces -> f73v Sagittarius), a critical skeptic's question
remains: is this a TRUE CYCLIC ASTRONOMICAL WAVE (low in BOTH early Pisces
f70v2 AND late Sagittarius f73v, peaking in the middle at Gemini/Cancer
f71v-f72r2), OR merely a monotonic page-order scribal drift?

Decisive tests:
  1. Direct Model Comparison (AICc & R^2) on BOTH raw @Lz D1(V:a%) AND
     within-page drift-subtracted Delta(f) = @Lz(f) - @Cc(f) (subtracting
     100% of any same-page scribal/ink drift!):
       - M0: Linear Page Order (t = 1..12)
       - M1: Exact Solar Declination (0 free phase params!)
       - M2: Quadratic / Middle-Peak Wave (t + t^2)
  2. Exact 10,000x permutation test of drift-subtracted Delta(f) = @Lz - @Cc
     against Solar Declination.
  3. Direct Wraparound Check: does early Pisces (f70v2) sit BELOW the summer
     peak (f71v..f72r2) just like late Sagittarius (f73v), proving non-monotonic
     cyclic rise-and-fall?
Zero historical plaintext words are claimed.
"""
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp813_universal_otv_okv_paradigm_12month_solar_and_6label_test import ZODIAC_DECL
from exp822_2x2_orthogonal_d1_d2_plane_vs_medieval_knowledge_taxonomies import classify_d1

ZODIAC_ORDER = [
    ("f70v2", "Pisces", 1),
    ("f70v1", "Aries_1", 2),
    ("f71r", "Aries_2", 3),
    ("f71v", "Taurus_1", 4),
    ("f72r1", "Taurus_2", 5),
    ("f72r2", "Gemini", 6),
    ("f72r3", "Cancer", 7),
    ("f72v3", "Leo", 8),
    ("f72v2", "Virgo", 9),
    ("f72v1", "Libra", 10),
    ("f73r", "Scorpio", 11),
    ("f73v", "Sagittarius", 12),
]


def ols_r2_aicc(X: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    n = len(y)
    k = X.shape[1] + 1  # predictors + intercept + sigma2
    Xd = np.column_stack([np.ones(n), X])
    beta, *_ = np.linalg.lstsq(Xd, y, rcond=None)
    yhat = Xd @ beta
    rss = max(float(np.sum((y - yhat) ** 2)), 1e-12)
    tss = max(float(np.sum((y - np.mean(y)) ** 2)), 1e-12)
    r2 = 1.0 - rss / tss
    aic = n * math.log(rss / n) + 2 * k
    aicc = aic + (2 * k * (k + 1)) / max(n - k - 1, 1)
    return round(r2, 4), round(aicc, 2)


def run_exp889() -> dict:
    print("=== Exp889 ([Hole L2-3]): Zodiac 12-Month Cyclic Wraparound vs Linear Folio Drift ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    lz_va, lz_ve = defaultdict(int), defaultdict(int)
    cc_va, cc_ve = defaultdict(int), defaultdict(int)

    z_fols = {f for f, _, _ in ZODIAC_ORDER}
    for r in lines:
        if r.folio not in z_fols or not r.tokens:
            continue
        lc = re.sub(r"^[@+*=~&]+", "", r.locus_type)
        for t in r.tokens:
            d1 = classify_d1(t.word)
            if d1 not in ("VA", "VE"):
                continue
            if r.locus_class == "L" and lc == "Lz":
                if d1 == "VA":
                    lz_va[r.folio] += 1
                else:
                    lz_ve[r.folio] += 1
            elif r.locus_class == "C":
                if d1 == "VA":
                    cc_va[r.folio] += 1
                else:
                    cc_ve[r.folio] += 1

    rows = []
    t_arr, decl_arr, lz_arr, cc_arr, delta_arr = [], [], [], [], []
    for fol, sign, idx in ZODIAC_ORDER:
        lz_p = 100.0 * lz_va[fol] / max(lz_va[fol] + lz_ve[fol], 1)
        cc_p = 100.0 * cc_va[fol] / max(cc_va[fol] + cc_ve[fol], 1)
        dl = lz_p - cc_p
        dc = ZODIAC_DECL[fol]
        rows.append({
            "idx": idx,
            "folio": fol,
            "sign": sign,
            "solar_decl": dc,
            "lz_d1_pct": round(lz_p, 1),
            "cc_d1_pct": round(cc_p, 1),
            "delta_lz_minus_cc": round(dl, 1),
        })
        t_arr.append(float(idx))
        decl_arr.append(float(dc))
        lz_arr.append(lz_p)
        cc_arr.append(cc_p)
        delta_arr.append(dl)
        print(f"  {idx:2d}. {fol:6s} ({sign:11s}) decl={dc:+6.3f} | @Lz={lz_p:5.1f}% | @Cc={cc_p:5.1f}% | Delta(Lz-Cc)={dl:+5.1f}pp")

    t_v = np.array(t_arr)
    dc_v = np.array(decl_arr)
    lz_v = np.array(lz_arr)
    cc_v = np.array(cc_arr)
    dl_v = np.array(delta_arr)

    # Compare M0 (Linear Page Order) vs M1 (Exact Solar Declination) vs M2 (Quadratic Middle Peak)
    m_lz = {
        "M0_LinearOrder": ols_r2_aicc(t_v[:, None], lz_v),
        "M1_SolarDecl": ols_r2_aicc(dc_v[:, None], lz_v),
        "M2_Quadratic": ols_r2_aicc(np.column_stack([t_v, t_v ** 2]), lz_v),
    }
    m_dl = {
        "M0_LinearOrder": ols_r2_aicc(t_v[:, None], dl_v),
        "M1_SolarDecl": ols_r2_aicc(dc_v[:, None], dl_v),
        "M2_Quadratic": ols_r2_aicc(np.column_stack([t_v, t_v ** 2]), dl_v),
    }

    # Exact 10,000x permutation test of drift-subtracted Delta = @Lz - @Cc vs Solar Declination & Linear Order
    rng = np.random.default_rng(889)
    r_dl_decl = float(spearmanr(dl_v, dc_v).statistic)
    r_dl_lin = float(spearmanr(dl_v, t_v).statistic)
    r_cc_decl = float(spearmanr(cc_v, dc_v).statistic)

    p_dl_decl = (sum(1 for _ in range(10000) if float(spearmanr(rng.permutation(dl_v), dc_v).statistic) >= r_dl_decl) + 1) / 10001.0
    p_dl_lin = (sum(1 for _ in range(10000) if abs(float(spearmanr(rng.permutation(dl_v), t_v).statistic)) >= abs(r_dl_lin)) + 1) / 10001.0

    # Check Pisces (idx 1) vs Summer Peak (idx 4..7) vs Late Winter (idx 11..12)
    pisces_lz = float(lz_v[0])
    summer_mean = float(np.mean(lz_v[3:7]))
    winter_mean = float(np.mean(lz_v[10:12]))
    pisces_dl = float(dl_v[0])
    summer_dl = float(np.mean(dl_v[3:7]))
    winter_dl = float(np.mean(dl_v[10:12]))

    print(f"  Raw @Lz Models (R2, AICc):     Linear={m_lz['M0_LinearOrder']} | SolarDecl={m_lz['M1_SolarDecl']} | Quad={m_lz['M2_Quadratic']}")
    print(f"  Drift-Subtracted Delta(Lz-Cc): Linear={m_dl['M0_LinearOrder']} | SolarDecl={m_dl['M1_SolarDecl']} | Quad={m_dl['M2_Quadratic']}")
    print(f"  Delta(Lz-Cc) Spearman: vs SolarDecl r={r_dl_decl:+.4f} (perm p={p_dl_decl:.4f}) | vs LinearOrder r={r_dl_lin:+.4f} (p={p_dl_lin:.4f})")
    print(f"  Same-page @Cc Rings vs SolarDecl: r={r_cc_decl:+.4f}")
    print(f"  Wraparound Check (@Lz):   Pisces(p1)={pisces_lz:.1f}% | Summer(p4-7)={summer_mean:.1f}% | Winter(p11-12)={winter_mean:.1f}%")
    print(f"  Wraparound Check (Delta): Pisces(p1)={pisces_dl:+.1f}pp | Summer(p4-7)={summer_dl:+.1f}pp | Winter(p11-12)={winter_dl:+.1f}pp")

    out = {
        "experiment": "Exp889_Zodiac_12Month_Cyclic_Wraparound_vs_Linear_Folio_Drift_Decider",
        "folios": rows,
        "raw_lz_models": {k: {"r2": v[0], "aicc": v[1]} for k, v in m_lz.items()},
        "delta_lz_minus_cc_models": {k: {"r2": v[0], "aicc": v[1]} for k, v in m_dl.items()},
        "delta_vs_solar_decl_r": round(r_dl_decl, 4),
        "delta_vs_solar_decl_perm_p": round(p_dl_decl, 5),
        "delta_vs_linear_order_r": round(r_dl_lin, 4),
        "delta_vs_linear_order_perm_p": round(p_dl_lin, 5),
        "cc_rings_vs_solar_decl_r": round(r_cc_decl, 4),
        "wraparound_lz": {
            "pisces_f70v2_pct": round(pisces_lz, 1),
            "summer_p4_7_pct": round(summer_mean, 1),
            "winter_p11_12_pct": round(winter_mean, 1),
        },
        "wraparound_delta": {
            "pisces_f70v2_pp": round(pisces_dl, 1),
            "summer_p4_7_pp": round(summer_dl, 1),
            "winter_p11_12_pp": round(winter_dl, 1),
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp889_zodiac_12month_cyclic_wraparound_vs_linear_folio_drift_decider.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp889()
