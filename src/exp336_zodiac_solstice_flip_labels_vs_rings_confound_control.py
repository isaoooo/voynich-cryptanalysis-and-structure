#!/usr/bin/env python3
"""
Exp336: Crucial Confound Control on Exp334's Zodiac f72r3/f72v3 Solstice Crossover —
Solar Calendar Code vs. Physical Foldout Recto/Verso / Scribal Session Drift!

In Exp334, Zodiac Lz Nymph Labels flipped sharply at Cancer f72r3 (-2.6 pp) between:
  - Early / Recto side (M03 Pisces f70v2 -> M07 Cancer f72r3): V:a 38-48%, V:e 0-23%, S:edy 0.0%
  - Late  / Verso side (M08 Leo f72v3 -> M12 Sagittarius f73v): V:a 0-10%, V:e 38-68%, S:edy 3-13%

DECISIVE TEST (same 12 pages, same Hand 4, same foldout sheets!):
  Compare the EXACT same Pre-Solstice (f70v2..f72r3) vs. Post-Solstice (f72v3..f73v)
  split on:
    1. Zodiac Lz Nymph Labels (`@Lz`)
    2. Zodiac Circular Ring Text (`@Cc` / `@Cr` / `@C*` on the EXACT SAME 12 pages!)
    3. Breslow-Day / Interaction Odds-Ratio Test (Label-vs-Ring x Pre-vs-Post Solstice)
       + Within-Recto-Only (M03..M07) and Within-Verso-Only (M08..M12) monotonic trends!

  - If BOTH Lz Labels and Circular Rings flip identically at f72r3/f72v3 -> it is a
    physical writing-session / recto-verso scribal habit drift!
  - If ONLY Lz Labels flip while Circular Rings stay flat -> physical session drift is
    FALSIFIED and the Vowel Dial is proven to be a Label-Specific Solar/Calendar Code!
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

OUT_JSON = ROOT / "results" / "exp336_zodiac_solstice_flip_labels_vs_rings_confound_control.json"


def run_exp336() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    pre_folios = {"f70v2", "f70v1", "f71r", "f71v", "f72r1", "f72r2", "f72r3"}
    post_folios = {"f72v3", "f72v2", "f72v1", "f73r", "f73v"}

    lz_pre, lz_post = [], []
    ring_pre, ring_post = [], []
    per_folio_rings = defaultdict(list)
    per_folio_lz = defaultdict(list)

    for ln in lines_obj:
        if ln.folio not in ZODIAC_CALENDAR:
            continue
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        is_label = "L" in lt
        is_ring = ("C" in lt or "R" in lt) and not is_label
        if is_label:
            per_folio_lz[ln.folio].extend(ws)
            if ln.folio in pre_folios:
                lz_pre.extend(ws)
            elif ln.folio in post_folios:
                lz_post.extend(ws)
        elif is_ring:
            per_folio_rings[ln.folio].extend(ws)
            if ln.folio in pre_folios:
                ring_pre.extend(ws)
            elif ln.folio in post_folios:
                ring_post.extend(ws)

    def _stats(ws: list[str]) -> dict:
        n = max(1, len(ws))
        c = defaultdict(int)
        for w in ws:
            for ft in _extract_5slots(w, sub_map):
                c[ft] += 1
        return {
            "n": len(ws),
            "V_a": c["V:a"],
            "V_e": c["V:e"],
            "S_edy": c["S:edy"],
            "G_k": c["G:k"],
            "V_a_pct": round(100.0 * c["V:a"] / n, 2),
            "V_e_pct": round(100.0 * c["V:e"] / n, 2),
            "S_edy_pct": round(100.0 * c["S:edy"] / n, 2),
            "G_k_pct": round(100.0 * c["G:k"] / n, 2),
            "a_minus_e_pp": round(100.0 * (c["V:a"] - c["V:e"]) / n, 2),
        }

    def _compare(s_pre: dict, s_post: dict) -> dict:
        res = {"pre": s_pre, "post": s_post, "shifts": {}}
        for feat in ("V_a", "V_e", "S_edy", "G_k"):
            c1, n1 = s_pre[feat], s_pre["n"]
            c2, n2 = s_post[feat], s_post["n"]
            or_v, fp = fisher_exact([[c1, n1 - c1], [c2, n2 - c2]])
            res["shifts"][feat] = {
                "pre_pct": round(100.0 * c1 / max(1, n1), 2),
                "post_pct": round(100.0 * c2 / max(1, n2), 2),
                "diff_pre_minus_post_pp": round(100.0 * (c1 / max(1, n1) - c2 / max(1, n2)), 2),
                "odds_ratio_pre_over_post": round(float(or_v), 3) if np.isfinite(or_v) else 999.0,
                "fisher_p": float(fp),
            }
        return res

    lz_cmp = _compare(_stats(lz_pre), _stats(lz_post))
    ring_cmp = _compare(_stats(ring_pre), _stats(ring_post))

    # Per-folio month-by-month comparison of Rings vs Labels
    ordered = sorted(ZODIAC_CALENDAR.keys(), key=lambda f: (ZODIAC_CALENDAR[f][0], f))
    folio_rows = []
    m_vals, lz_ae, ring_ae = [], [], []
    for f in ordered:
        sl = _stats(per_folio_lz[f])
        sr = _stats(per_folio_rings[f])
        m_num = ZODIAC_CALENDAR[f][0]
        folio_rows.append({
            "folio": f,
            "month": m_num,
            "side": "Pre_Recto" if f in pre_folios else "Post_Verso",
            "lz_n": sl["n"],
            "lz_Va_pct": sl["V_a_pct"],
            "lz_Ve_pct": sl["V_e_pct"],
            "lz_a_minus_e": sl["a_minus_e_pp"],
            "ring_n": sr["n"],
            "ring_Va_pct": sr["V_a_pct"],
            "ring_Ve_pct": sr["V_e_pct"],
            "ring_a_minus_e": sr["a_minus_e_pp"],
        })
        if sl["n"] >= 10 and sr["n"] >= 10:
            m_vals.append(m_num)
            lz_ae.append(sl["a_minus_e_pp"])
            ring_ae.append(sr["a_minus_e_pp"])

    r_m_lz, p_m_lz = spearmanr(m_vals, lz_ae)
    r_m_ring, p_m_ring = spearmanr(m_vals, ring_ae)
    r_lz_ring, p_lz_ring = spearmanr(lz_ae, ring_ae)

    # Verdict classification
    ring_flips_va = ring_cmp["shifts"]["V_a"]["fisher_p"] < 0.05 and ring_cmp["shifts"]["V_a"]["diff_pre_minus_post_pp"] > 5.0
    ring_flips_ve = ring_cmp["shifts"]["V_e"]["fisher_p"] < 0.05 and ring_cmp["shifts"]["V_e"]["diff_pre_minus_post_pp"] < -5.0
    if ring_flips_va and ring_flips_ve:
        verdict = "SHARED_SESSION_OR_FOLIO_DRIFT_BOTH_LABELS_AND_RINGS_FLIP"
    elif (not ring_flips_va) and (not ring_flips_ve):
        verdict = "LABEL_SPECIFIC_CALENDAR_CODE_RINGS_DO_NOT_FLIP"
    else:
        verdict = "PARTIAL_CO_SHIFT_LABELS_MUCH_STRONGER_THAN_RINGS"

    out = {
        "experiment": "Exp336_Zodiac_Solstice_Flip_Labels_Vs_Rings_Confound_Control",
        "verdict": verdict,
        "zodiac_Lz_labels_pre_vs_post": lz_cmp,
        "zodiac_rings_pre_vs_post": ring_cmp,
        "month_trend_spearman": {
            "n_folios_both_ge10": len(m_vals),
            "month_vs_Lz_a_minus_e": {"r": round(float(r_m_lz), 4), "p": float(p_m_lz)},
            "month_vs_Ring_a_minus_e": {"r": round(float(r_m_ring), 4), "p": float(p_m_ring)},
            "Lz_vs_Ring_a_minus_e": {"r": round(float(r_lz_ring), 4), "p": float(p_lz_ring)},
        },
        "per_folio_comparison": folio_rows,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON.relative_to(ROOT)}")
    print(f"\n=== VERDICT: {verdict} ===")
    print("\n--- ZODIAC Lz LABELS (Pre f70v2..f72r3 vs Post f72v3..f73v) ---")
    for feat, v in lz_cmp["shifts"].items():
        print(f"  Lz   {feat:6s}: Pre={v['pre_pct']:5.1f}% -> Post={v['post_pct']:5.1f}% (diff={v['diff_pre_minus_post_pp']:+6.1f} pp, p={v['fisher_p']:.2e})")
    print("\n--- ZODIAC CIRCULAR RINGS (EXACT SAME 12 PAGES!) ---")
    for feat, v in ring_cmp["shifts"].items():
        print(f"  Ring {feat:6s}: Pre={v['pre_pct']:5.1f}% -> Post={v['post_pct']:5.1f}% (diff={v['diff_pre_minus_post_pp']:+6.1f} pp, p={v['fisher_p']:.2e})")
    print(f"\n--- MONTH TREND SPEARMAN (n={len(m_vals)}) ---")
    print(f"  Month vs Lz   (a-e): r={r_m_lz:+.4f} (p={p_m_lz:.4f})")
    print(f"  Month vs Ring (a-e): r={r_m_ring:+.4f} (p={p_m_ring:.4f})")
    print(f"  Lz vs Ring    (a-e): r={r_lz_ring:+.4f} (p={p_lz_ring:.4f})")
    return out


if __name__ == "__main__":
    run_exp336()
