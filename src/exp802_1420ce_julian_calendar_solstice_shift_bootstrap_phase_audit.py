#!/usr/bin/env python3
"""
Exp802 (Core Bet — Track A+B): Precision Bootstrap Phase Audit of Zodiac @Lz
(84.3-84.8 deg) — Testing 1420 CE Julian Calendar Drift (72 deg) vs Modern
Civil Months (81 deg) vs Tropical Solstice (90 deg) vs Galenic Heat (45 deg)
=============================================================================
Exp797 discovered that BOTH independent BH-FDR-surviving Zodiac @Lz dials
peak at the exact same pre-solstice angle (D1 V:a = 84.3 deg, D6 -edy inv =
84.8 deg — 0.5 deg agreement, ~5.5 deg before 90 deg Tropical Solstice).

In 1420 CE (MS 408's radiocarbon window 1404-1438 CE), the Julian calendar
had drifted ~9 days behind the tropical year, placing Summer Solstice on
June 12 (72.0 deg in the marginal-month f70v2=March..f71v=June grid), versus
June 21 (81.0 deg modern civil) and 90.0 deg (Tropical Gemini/Cancer boundary).

Here we run a 5,000x stratified token-level bootstrap across all 344 @Lz
tokens in the 12 Zodiac folios to compute exact 95% confidence intervals for
phi_peak on D1 (V:a), D6 (-edy inv), and the Joint Solstice Dial (z(D1)-z(D6)),
directly testing which calendar hypotheses fall INSIDE vs OUTSIDE the 95% CI!
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff


def fit_peak_deg(y: np.ndarray, ecls_rad: np.ndarray) -> float:
    X = np.column_stack([np.ones(12), np.sin(ecls_rad), np.cos(ecls_rad)])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    return float((90.0 - np.rad2deg(np.arctan2(b[2], b[1]))) % 360.0)


def circ_ci95(angles_deg: np.ndarray, center_deg: float) -> tuple[float, float, float]:
    """Compute circular 95% CI and std around center_deg (in [-180, 180] offset space)."""
    diffs = ((angles_deg - center_deg + 180.0) % 360.0) - 180.0
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return round(float((center_deg + lo) % 360.0), 1), round(float((center_deg + hi) % 360.0), 1), round(float(diffs.std(ddof=1)), 1)


def run_exp802() -> dict:
    print("=== Exp802 (Core Bet — Track A+B): 5,000x Bootstrap Phase CI vs 1420 CE Julian / Tropical / Galenic ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    zod_fols = ["f70v2", "f70v1", "f71r", "f71v", "f72r1", "f72r2", "f72r3", "f72v3", "f72v2", "f72v1", "f73r", "f73v"]
    lz_f = defaultdict(list)
    for r in lines:
        if r.locus_type.endswith("Lz"):
            lz_f[r.folio].extend(t.word for t in r.tokens)

    # Pre-encode every @Lz token as (is_va, is_ve, is_edy, is_ey) for fast 5,000x stratified bootstrap
    fol_flags = []
    for f in zod_fols:
        arr = []
        for w in lz_f[f]:
            has_a = ("al" in w or "ar" in w or "aiin" in w or "ain" in w)
            has_e = ("ey" in w or "ee" in w or "edy" in w)
            is_va = int(has_a and not has_e)
            is_ve = int(has_e and not has_a)
            is_edy = int("edy" in w)
            is_ey = int(("ey" in w or "ee" in w) and "edy" not in w)
            arr.append((is_va, is_ve, is_edy, is_ey))
        fol_flags.append(np.array(arr, dtype=int))

    ecls_deg = np.array([((idx - 1) % 12) * 30.0 + 15.0 for idx in range(12)], dtype=float)
    ecls_rad = np.deg2rad(ecls_deg)

    def compute_dials(flag_list) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        d1, d6 = np.zeros(12), np.zeros(12)
        for i, fl in enumerate(flag_list):
            na, ne, ned, ney = fl[:, 0].sum(), fl[:, 1].sum(), fl[:, 2].sum(), fl[:, 3].sum()
            d1[i] = 100.0 * na / max(na + ne, 1)
            d6[i] = 100.0 * ned / max(ned + ney, 1)
        z1 = (d1 - d1.mean()) / max(d1.std(ddof=0), 1e-9)
        z6 = (d6 - d6.mean()) / max(d6.std(ddof=0), 1e-9)
        joint = z1 - z6
        return d1, -d6, joint

    obs_d1, obs_d6i, obs_j = compute_dials(fol_flags)
    pk_d1 = fit_peak_deg(obs_d1, ecls_rad)
    pk_d6 = fit_peak_deg(obs_d6i, ecls_rad)
    pk_j = fit_peak_deg(obs_j, ecls_rad)

    rng = np.random.default_rng(802)
    n_boot = 5000
    b_d1, b_d6, b_j = np.empty(n_boot), np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        samp = [fl[rng.integers(0, len(fl), size=len(fl))] for fl in fol_flags]
        d1_b, d6_b, j_b = compute_dials(samp)
        b_d1[b] = fit_peak_deg(d1_b, ecls_rad)
        b_d6[b] = fit_peak_deg(d6_b, ecls_rad)
        b_j[b] = fit_peak_deg(j_b, ecls_rad)

    ci_d1 = circ_ci95(b_d1, pk_d1)
    ci_d6 = circ_ci95(b_d6, pk_d6)
    ci_j = circ_ci95(b_j, pk_j)

    print(f"  Observed Peaks & 95% Token-Bootstrap CIs (n_boot={n_boot}):")
    print(f"    D1 (V:a/V:e)   : {pk_d1:5.1f} deg | 95% CI = [{ci_d1[0]:5.1f}, {ci_d1[1]:5.1f}] deg (SE={ci_d1[2]:4.1f} deg)")
    print(f"    D6 (-edy inv)  : {pk_d6:5.1f} deg | 95% CI = [{ci_d6[0]:5.1f}, {ci_d6[1]:5.1f}] deg (SE={ci_d6[2]:4.1f} deg)")
    print(f"    Joint (D1 - D6): {pk_j:5.1f} deg | 95% CI = [{ci_j[0]:5.1f}, {ci_j[1]:5.1f}] deg (SE={ci_j[2]:4.1f} deg)")

    # Test 5 exact historical calendar/knowledge peak hypotheses against Joint 95% CI
    hyps = {
        "H1_Galenic_Heat_45deg": 45.0,
        "H2_1420CE_Julian_CivilMonth_72deg": 72.0,
        "H3_Modern_Gregorian_CivilMonth_81deg": 81.0,
        "H4_Tropical_Zodiac_Solstice_90deg": 90.0,
        "H5_Ambient_Weather_Lag30_120deg": 120.0,
    }
    diffs_j = ((b_j - pk_j + 180.0) % 360.0) - 180.0
    hyp_results = {}
    print("  Hypothesis Tests vs Joint Solstice Dial (two-sided bootstrap p):")
    for hname, target in hyps.items():
        # Two-sided bootstrap p: fraction of bootstrap draws as far from pk_j as target is
        obs_off = ((target - pk_j + 180.0) % 360.0) - 180.0
        # Shift bootstrap distribution to be centered at target
        p_two = float((np.sum(np.abs(diffs_j) >= abs(obs_off)) + 1) / (n_boot + 1))
        in_ci = bool(ci_j[0] <= target <= ci_j[1])
        hyp_results[hname] = {
            "target_deg": target,
            "offset_from_obs_deg": round(float(obs_off), 1),
            "inside_joint_95ci": in_ci,
            "two_sided_boot_p": round(p_two, 4),
        }
        print(f"    {hname:38s}: offset={obs_off:+6.1f} deg | in_95CI={str(in_ci):5s} | boot_p={p_two:.4f}")

    res = {
        "experiment": "Exp802_1420CE_Julian_Calendar_Solstice_Shift_Bootstrap_Phase_Audit",
        "n_boot": n_boot,
        "peaks_and_ci95": {
            "D1_Va": {"peak_deg": round(pk_d1, 1), "ci95_lo": ci_d1[0], "ci95_hi": ci_d1[1], "se_deg": ci_d1[2]},
            "D6_Edy_inv": {"peak_deg": round(pk_d6, 1), "ci95_lo": ci_d6[0], "ci95_hi": ci_d6[1], "se_deg": ci_d6[2]},
            "Joint_Solstice": {"peak_deg": round(pk_j, 1), "ci95_lo": ci_j[0], "ci95_hi": ci_j[1], "se_deg": ci_j[2]},
        },
        "calendar_hypotheses": hyp_results,
    }
    out_p = ROOT / "results/exp802_1420ce_julian_calendar_solstice_shift_bootstrap_phase_audit.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp802()
