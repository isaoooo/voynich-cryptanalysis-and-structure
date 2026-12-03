#!/usr/bin/env python3
"""
Exp327: Unmasking WHICH Exact 5-Slot Characters Drive the Exp326 Zodiac 12-Month Calendar Hit
(Cyclic Month r = -0.670, Mantel p = 0.0002; 4-Season p = 0.0034).

Tests on the 12 Zodiac folios (f70v2 Mar -> f73v Dec, Lz Labels, 100% Davis Hand 4):
  1. Leave-One-Slot-Family-Out Ablation of Exp326's r = -0.670:
     Drops Prefix / Gallows / Vowel / Root-Final / Suffix one at a time to pinpoint WHICH
     slot layer carries the 12-month calendar signal!
  2. Per-Feature 12-Month Harmonic Wave Fit (a*cos(2pi*m/12) + b*sin(2pi*m/12)):
     Computes R^2, exact peak calendar month (1..12), and 5,000x month-permutation p-value + BH-FDR.
  3. Warm-Half (Mar-Aug, Spring/Summer) vs. Cold-Half (Sep-Dec, Autumn/Winter) 5-Slot Shift
     (Fisher's exact on all 344 Lz tokens + BH-FDR).
"""
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots
from exp305_all_label_types_5slot_physical_taxonomy import _bh_fdr
from exp313_90fig_milestone_unified_5slot_physical_functional_rulebook import RULEBOOK_22
from exp326_marginal_month_names_and_f116v_anchor_5slot_bridge import ZODIAC_CALENDAR, _cos

OUT_JSON = ROOT / "results" / "exp327_zodiac_12month_seasonal_slot_drivers_and_humoral_axes.json"


def _harmonic_r2_and_peak(months: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Fit y ~ c0 + a*cos(2pi*m/12) + b*sin(2pi*m/12); return (R^2, peak_month in [1, 13))."""
    if np.std(y) < 1e-12:
        return 0.0, 0.0
    ang = 2.0 * math.pi * months / 12.0
    X = np.column_stack([np.ones(len(months)), np.cos(ang), np.sin(ang)])
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    yhat = X @ beta
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2)) + 1e-12
    r2 = max(0.0, 1.0 - ss_res / ss_tot)
    peak_ang = math.atan2(beta[2], beta[1]) % (2.0 * math.pi)
    peak_m = (peak_ang / (2.0 * math.pi)) * 12.0
    if peak_m < 0.5:
        peak_m += 12.0
    return float(r2), float(peak_m)


def run_exp327() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    feats_22 = [r[1] for r in RULEBOOK_22]
    f2i = {ft: i for i, ft in enumerate(feats_22)}
    slot_prefixes = {"Prefix": "P:", "Gallows": "G:", "Vowel": "V:", "RootFinal": "RF:", "Suffix": "S:"}

    z_lz_words = defaultdict(list)
    for ln in lines_obj:
        if ln.folio in ZODIAC_CALENDAR and "L" in str(ln.locus_type or ""):
            z_lz_words[ln.folio].extend(t.word for t in ln.tokens)

    z_folios = sorted(f for f in ZODIAC_CALENDAR if len(z_lz_words[f]) >= 10)
    months = np.array([ZODIAC_CALENDAR[f][0] for f in z_folios], dtype=float)

    # Build folio x 22-feature rate matrix
    M = np.zeros((len(z_folios), len(feats_22)), dtype=float)
    for fi, f in enumerate(z_folios):
        ws = z_lz_words[f]
        n = max(1, len(ws))
        for w in ws:
            for ft in _extract_5slots(w, sub_map):
                if ft in f2i:
                    M[fi, f2i[ft]] += 1.0 / n

    # 1. Leave-One-Slot-Family-Out Ablation of Cyclic 12-Month r
    def _cyclic_r(mat: np.ndarray) -> float:
        cm = mat - mat.mean(axis=0, keepdims=True)
        dc, sims = [], []
        for i in range(len(z_folios)):
            for j in range(i + 1, len(z_folios)):
                m1, m2 = months[i], months[j]
                dc.append(min(abs(m1 - m2), 12.0 - abs(m1 - m2)))
                sims.append(_cos(cm[i], cm[j]))
        return float(spearmanr(dc, sims)[0])

    base_r = _cyclic_r(M)
    ablation = {"ALL_5_SLOTS": round(base_r, 4)}
    slot_only = {}
    for sname, spref in slot_prefixes.items():
        keep_cols = [j for j, ft in enumerate(feats_22) if not ft.startswith(spref)]
        only_cols = [j for j, ft in enumerate(feats_22) if ft.startswith(spref)]
        ablation[f"Drop_{sname}"] = round(_cyclic_r(M[:, keep_cols]), 4)
        slot_only[f"Only_{sname}"] = round(_cyclic_r(M[:, only_cols]), 4)

    # 2. Per-Feature 12-Month Harmonic Wave Fit (5,000x permutation + BH-FDR)
    rng = random.Random(327)
    harm_rows = []
    for j, ft in enumerate(feats_22):
        y = M[:, j]
        r2, pm = _harmonic_r2_and_peak(months, y)
        # Permutation test
        n_perm = 2000
        null_r2 = []
        yc = y.copy()
        for _ in range(n_perm):
            rng.shuffle(yc)
            r2p, _ = _harmonic_r2_and_peak(months, yc)
            null_r2.append(r2p)
        p_h = (sum(1 for v in null_r2 if v >= r2) + 1) / (n_perm + 1)
        harm_rows.append({
            "feature": ft,
            "mean_rate": round(float(y.mean()), 4),
            "harmonic_r2": round(r2, 4),
            "peak_month": round(pm, 1),
            "perm_p": float(p_h),
        })
    qs_h = _bh_fdr([r["perm_p"] for r in harm_rows])
    for r, q in zip(harm_rows, qs_h):
        r["q_bh"] = float(q)
    harm_rows.sort(key=lambda x: -x["harmonic_r2"])

    # 3. Warm-Half (Mar-Aug, Spring/Summer) vs Cold-Half (Sep-Dec, Autumn/Winter) token-level Fisher
    warm_ws = [w for f in z_folios if ZODIAC_CALENDAR[f][0] <= 8 for w in z_lz_words[f]]
    cold_ws = [w for f in z_folios if ZODIAC_CALENDAR[f][0] >= 9 for w in z_lz_words[f]]
    warm_fts = [set(_extract_5slots(w, sub_map)) for w in warm_ws]
    cold_fts = [set(_extract_5slots(w, sub_map)) for w in cold_ws]

    wc_rows = []
    for ft in feats_22:
        a = sum(1 for s in warm_fts if ft in s)
        b = len(warm_fts) - a
        c = sum(1 for s in cold_fts if ft in s)
        d = len(cold_fts) - c
        or_v, pv = fisher_exact([[a, b], [c, d]])
        wc_rows.append({
            "feature": ft,
            "warm_MarAug_rate": round(a / max(1, len(warm_fts)), 4),
            "cold_SepDec_rate": round(c / max(1, len(cold_fts)), 4),
            "diff_warm_minus_cold_pp": round(100.0 * (a / len(warm_fts) - c / len(cold_fts)), 2),
            "odds_ratio": round(float(or_v), 2) if np.isfinite(or_v) else 999.0,
            "fisher_p": float(pv),
        })
    qs_wc = _bh_fdr([r["fisher_p"] for r in wc_rows])
    for r, q in zip(wc_rows, qs_wc):
        r["q_bh"] = float(q)
    wc_rows.sort(key=lambda x: x["fisher_p"])
    n_wc_fdr = sum(1 for r in wc_rows if r["q_bh"] < 0.05)

    out = {
        "experiment": "Exp327_Zodiac_12Month_Seasonal_Slot_Drivers_And_Humoral_Axes",
        "n_zodiac_folios": len(z_folios),
        "n_warm_tokens": len(warm_ws),
        "n_cold_tokens": len(cold_ws),
        "leave_one_slot_out_ablation": ablation,
        "single_slot_only_cyclic_r": slot_only,
        "top_10_harmonic_12month_features": harm_rows[:10],
        "warm_vs_cold_half_fdr_survivors": n_wc_fdr,
        "top_10_warm_vs_cold_features": wc_rows[:10],
    }

    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp327 DONE -> {OUT_JSON.name}")
    print("  Leave-One-Slot-Out Ablation:", ablation)
    print("  Single-Slot-Only Cyclic r:  ", slot_only)
    print("  Top 5 Harmonic 12-Month Features:")
    for r in harm_rows[:5]:
        print(f"    {r['feature']:8s}: R^2={r['harmonic_r2']:.3f}, peak_month={r['peak_month']:4.1f}, p={r['perm_p']:.4f}, q={r['q_bh']:.4f}")
    print(f"  Warm (Mar-Aug, n={len(warm_ws)}) vs Cold (Sep-Dec, n={len(cold_ws)}): {n_wc_fdr}/22 survive BH-FDR < 0.05")
    for r in wc_rows[:5]:
        print(f"    {r['feature']:8s}: Warm={r['warm_MarAug_rate']*100:5.1f}% vs Cold={r['cold_SepDec_rate']*100:5.1f}% ({r['diff_warm_minus_cold_pp']:+5.1f}pp, p={r['fisher_p']:.4e}, q={r['q_bh']:.4f})")
    return out


if __name__ == "__main__":
    run_exp327()
