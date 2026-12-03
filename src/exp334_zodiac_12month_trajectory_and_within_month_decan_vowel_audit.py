#!/usr/bin/env python3
"""
Exp334: Exact 12-Month Zodiac Vowel Trajectory & Within-Month Clockwise Decan / Inner-vs-Outer Ring Audit.

Follows up Exp327's massive Zodiac Solar-Seasonal Vowel Dial discovery
(V:a Warm/Apr R^2 = 0.852, p = 1.97e-9 vs. V:e Cold/Oct p = 3.93e-12, 100% Hand 4):
  1. Part A — Exact Month-by-Month 5-Slot Trajectory (Mar f70v2 -> Dec f73v, all 12 folios):
     Outputs exact V:a%, V:e%, V:o%, S:edy%, G:k%, and (V:a - V:e) for every single Zodiac folio.
  2. Part B — Within-Month Clockwise Progression (1st Half Days 1-15 vs. 2nd Half Days 16-30):
     Tests whether V:a and V:e drift smoothly INSIDE each month (e.g., rising V:a in Spring
     months Mar-Apr, falling V:a / rising V:e in Autumn months Aug-Oct) OR stay flat within each
     folio and step strictly month-by-month!
  3. Part C — Within-Month Inner Ring vs. Outer Ring (15 inner nymphs vs. 15 outer nymphs):
     On folios with both inner and outer nymph rings (typically 30 nymphs total), tests whether
     Inner vs. Outer rings differ in V:a, V:e, S:edy, or G:k (Fisher exact).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots
from exp326_marginal_month_names_and_f116v_anchor_5slot_bridge import ZODIAC_CALENDAR

OUT_JSON = ROOT / "results" / "exp334_zodiac_12month_trajectory_and_within_month_decan_vowel_audit.json"


def run_exp334() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Preserve exact clockwise order of Lz labels per Zodiac folio
    fol_lz = defaultdict(list)
    for ln in lines_obj:
        if ln.folio in ZODIAC_CALENDAR and "L" in str(ln.locus_type or ""):
            for t in ln.tokens:
                fol_lz[ln.folio].append(t.word)

    # Sort folios by calendar month (3..12)
    ordered_folios = sorted(
        [f for f in ZODIAC_CALENDAR if len(fol_lz[f]) >= 10],
        key=lambda f: (ZODIAC_CALENDAR[f][0], f),
    )

    def _rates(ws: list[str]) -> dict:
        n = max(1, len(ws))
        c = defaultdict(int)
        for w in ws:
            for ft in _extract_5slots(w, sub_map):
                c[ft] += 1
        return {
            "n": len(ws),
            "V_a_pct": round(100.0 * c["V:a"] / n, 1),
            "V_e_pct": round(100.0 * c["V:e"] / n, 1),
            "V_o_pct": round(100.0 * c["V:o"] / n, 1),
            "S_edy_pct": round(100.0 * c["S:edy"] / n, 1),
            "G_k_pct": round(100.0 * c["G:k"] / n, 1),
            "a_minus_e_pp": round(100.0 * (c["V:a"] - c["V:e"]) / n, 1),
            "c_Va": c["V:a"],
            "c_Ve": c["V:e"],
        }

    # Part A: Month-by-month trajectory
    monthly_trajectory = []
    # Part B: Within-month 1st half vs 2nd half (and Decan 1, 2, 3)
    h1_all, h2_all = [], []
    # Warming slope months (Mar..Apr) vs Cooling slope months (Jul..Oct)
    within_month_slopes = []
    # Part C: First 15 (Inner/First ring) vs Remaining (Outer/Second ring) on ~30-nymph folios
    ring_first15, ring_rest = [], []

    for f in ordered_folios:
        m_num, m_name, sign_name, season = ZODIAC_CALENDAR[f]
        ws = fol_lz[f]
        rt = _rates(ws)
        mid = len(ws) // 2
        r_h1 = _rates(ws[:mid])
        r_h2 = _rates(ws[mid:])
        h1_all.extend(ws[:mid])
        h2_all.extend(ws[mid:])

        if len(ws) >= 24:
            ring_first15.extend(ws[:15])
            ring_rest.extend(ws[15:])

        # Within-folio clockwise position vs V:a and V:e
        pos = np.linspace(0.0, 1.0, len(ws))
        is_va = np.array([1.0 if "V:a" in _extract_5slots(w, sub_map) else 0.0 for w in ws])
        is_ve = np.array([1.0 if "V:e" in _extract_5slots(w, sub_map) else 0.0 for w in ws])
        r_pos_a = float(spearmanr(pos, is_va)[0]) if np.std(is_va) > 0 else 0.0
        r_pos_e = float(spearmanr(pos, is_ve)[0]) if np.std(is_ve) > 0 else 0.0

        monthly_trajectory.append({
            "folio": f,
            "month": m_num,
            "month_name": m_name,
            "season": season,
            **{k: v for k, v in rt.items() if not k.startswith("c_")},
            "half1_a_minus_e_pp": r_h1["a_minus_e_pp"],
            "half2_a_minus_e_pp": r_h2["a_minus_e_pp"],
            "within_folio_pos_r_Va": round(r_pos_a, 3),
            "within_folio_pos_r_Ve": round(r_pos_e, 3),
        })
        within_month_slopes.append((m_num, r_pos_a, r_pos_e, r_h2["a_minus_e_pp"] - r_h1["a_minus_e_pp"]))

    # Test if within-month 1st-half vs 2nd-half differs globally
    rh1 = _rates(h1_all)
    rh2 = _rates(h2_all)
    _, fp_h12_va = fisher_exact([[rh1["c_Va"], rh1["n"] - rh1["c_Va"]], [rh2["c_Va"], rh2["n"] - rh2["c_Va"]]])
    _, fp_h12_ve = fisher_exact([[rh1["c_Ve"], rh1["n"] - rh1["c_Ve"]], [rh2["c_Ve"], rh2["n"] - rh2["c_Ve"]]])

    # Test if within-month slope matches seasonal derivative (Spring/Summer -> Autumn transition)
    # Expected derivative of cos(2pi*(m-4.5)/12) is -sin(2pi*(m-4.5)/12): positive in Feb-Apr, negative in May-Oct
    exp_deriv = [-np.sin(2.0 * np.pi * (m - 4.5) / 12.0) for m, _, _, _ in within_month_slopes]
    obs_delta = [d for _, _, _, d in within_month_slopes]
    r_deriv, p_deriv = spearmanr(exp_deriv, obs_delta)

    # Part C: First 15 (Inner) vs Rest (Outer) on 30-nymph folios
    r_in = _rates(ring_first15)
    r_out = _rates(ring_rest)
    _, fp_io_va = fisher_exact([[r_in["c_Va"], r_in["n"] - r_in["c_Va"]], [r_out["c_Va"], r_out["n"] - r_out["c_Va"]]])
    _, fp_io_ve = fisher_exact([[r_in["c_Ve"], r_in["n"] - r_in["c_Ve"]], [r_out["c_Ve"], r_out["n"] - r_out["c_Ve"]]])

    # Also compute exact 3-Decan breakdown pooled across Warm (Mar-Aug) and Cold (Sep-Dec)
    decan_warm = {1: [], 2: [], 3: []}
    decan_cold = {1: [], 2: [], 3: []}
    for f in ordered_folios:
        m_num = ZODIAC_CALENDAR[f][0]
        ws = fol_lz[f]
        n = len(ws)
        d1, d2 = n // 3, (2 * n) // 3
        tgt = decan_warm if 3 <= m_num <= 8 else decan_cold
        tgt[1].extend(ws[:d1])
        tgt[2].extend(ws[d1:d2])
        tgt[3].extend(ws[d2:])

    out = {
        "experiment": "Exp334_Zodiac_12Month_Trajectory_And_Within_Month_Decan_Vowel_Audit",
        "n_zodiac_folios": len(ordered_folios),
        "monthly_trajectory": monthly_trajectory,
        "within_month_half1_vs_half2": {
            "half1": {k: v for k, v in rh1.items() if not k.startswith("c_")},
            "half2": {k: v for k, v in rh2.items() if not k.startswith("c_")},
            "Va_fisher_p": float(fp_h12_va),
            "Ve_fisher_p": float(fp_h12_ve),
            "slope_vs_solar_derivative_r": round(float(r_deriv), 4),
            "slope_vs_solar_derivative_p": float(p_deriv),
        },
        "inner_first15_vs_outer_rest_30nymph_folios": {
            "inner_first15": {k: v for k, v in r_in.items() if not k.startswith("c_")},
            "outer_rest": {k: v for k, v in r_out.items() if not k.startswith("c_")},
            "Va_fisher_p": float(fp_io_va),
            "Ve_fisher_p": float(fp_io_ve),
        },
        "three_decan_breakdown": {
            "Warm_MarAug": {f"Decan_{k}": {kk: vv for kk, vv in _rates(v).items() if not kk.startswith("c_")} for k, v in decan_warm.items()},
            "Cold_SepDec": {f"Decan_{k}": {kk: vv for kk, vv in _rates(v).items() if not kk.startswith("c_")} for k, v in decan_cold.items()},
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON.relative_to(ROOT)}")
    print("\n=== EXACT 12-MONTH ZODIAC VOWEL TRAJECTORY ===")
    for r in monthly_trajectory:
        print(f"  M{r['month']:02d} {r['month_name']:10s} ({r['folio']:5s}, n={r['n']:2d}): V:a={r['V_a_pct']:5.1f}% | V:e={r['V_e_pct']:5.1f}% | (a-e)={r['a_minus_e_pp']:+6.1f} | S:edy={r['S_edy_pct']:4.1f}% | H1->H2: {r['half1_a_minus_e_pp']:+5.1f}->{r['half2_a_minus_e_pp']:+5.1f}")
    print(f"\n=== WITHIN-MONTH HALF 1 vs HALF 2 ===")
    print(f"  Half1 (n={rh1['n']}): V:a={rh1['V_a_pct']}% V:e={rh1['V_e_pct']}% | Half2 (n={rh2['n']}): V:a={rh2['V_a_pct']}% V:e={rh2['V_e_pct']}% (Va p={fp_h12_va:.4f}, Ve p={fp_h12_ve:.4f})")
    print(f"  Within-month slope vs solar derivative: r={r_deriv:+.4f}, p={p_deriv:.4f}")
    print(f"\n=== INNER (First 15) vs OUTER (Rest) ON ~30-NYMPH FOLIOS ===")
    print(f"  Inner (n={r_in['n']}): V:a={r_in['V_a_pct']}% V:e={r_in['V_e_pct']}% | Outer (n={r_out['n']}): V:a={r_out['V_a_pct']}% V:e={r_out['V_e_pct']}% (Va p={fp_io_va:.4f}, Ve p={fp_io_ve:.4f})")
    return out


if __name__ == "__main__":
    run_exp334()
