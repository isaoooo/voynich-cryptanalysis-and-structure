#!/usr/bin/env python3
"""
Exp333: Currier-A <-> Currier-B 5-Slot Conversion Table & Unbiased Herbal-B Visual Scan.

Resolves Exp331's finding that Herbal-A's `t`-Root vs `h/ch`-Canopy coding does NOT
transfer to Currier-B Herbal-B (r = -0.185, p = 0.386):
  1. Part A — Complete 22-Feature Currier-A vs. Currier-B Herbal 5-Slot Shift Atlas:
     Quantifies the exact pp shift & Fisher exact p-value for every RULEBOOK_22 feature
     between Herbal-A (n = 7,967) and Herbal-B (n = 3,462).
  2. Part B — Unbiased All-22-Feature Visual Scan on Currier-B Herbal (n = 24):
     Tests ALL 22 5-slot features against `vertical_paint_centroid` and `root_to_canopy_ratio`
     (with BH-FDR) to determine whether Currier-B Herbal uses a DIFFERENT slot for root/canopy
     OR is genuinely visually decoupled.
  3. Part C — Same-Root Currier-A -> Currier-B 5-Slot Conversion Matrix:
     Across shared Stage-2 root skeletons attested >= 10x in BOTH Currier A and Currier B,
     measures how Prefix, Gallows, Vowel, Root-Final, and Suffix systematically transform
     when the SAME root crosses from Currier A to Currier B!
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp245_root_internal_allomorph_homophone_discovery import _skeletonize_core
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots
from exp305_all_label_types_5slot_physical_taxonomy import _bh_fdr
from exp313_90fig_milestone_unified_5slot_physical_functional_rulebook import RULEBOOK_22

OUT_JSON = ROOT / "results" / "exp333_currier_a_vs_b_5slot_conversion_table_and_herbal_b_visual_audit.json"


def run_exp333() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    vis_db = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    feats_22 = [r[1] for r in RULEBOOK_22]
    f2i = {ft: i for i, ft in enumerate(feats_22)}

    # Collect Herbal-A & Herbal-B prose tokens + All Currier-A & Currier-B prose tokens
    ha_ws, hb_ws = [], []
    hb_folio_ws = defaultdict(list)
    all_a_ws, all_b_ws = [], []

    for ln in lines_obj:
        if "P" not in str(ln.locus_type or ""):
            continue
        ws = [t.word for t in ln.tokens]
        lang = str(ln.language)
        if lang == "A":
            all_a_ws.extend(ws)
            if ln.section == "H":
                ha_ws.extend(ws)
        elif lang == "B":
            all_b_ws.extend(ws)
            if ln.section == "H":
                hb_ws.extend(ws)
                hb_folio_ws[ln.folio].extend(ws)

    # Part A: 22-Feature Currier-A vs Currier-B Herbal Shift Atlas
    def _counts_22(ws: list[str]) -> Counter:
        c = Counter()
        for w in ws:
            for ft in _extract_5slots(w, sub_map):
                if ft in f2i:
                    c[ft] += 1
        return c

    ca = _counts_22(ha_ws)
    cb = _counts_22(hb_ws)
    na, nb = len(ha_ws), len(hb_ws)
    shift_rows = []
    for ft in feats_22:
        a_c, b_c = ca[ft], cb[ft]
        or_v, fp = fisher_exact([[b_c, nb - b_c], [a_c, na - a_c]])
        shift_rows.append({
            "feature": ft,
            "herbal_A_pct": round(100.0 * a_c / na, 2),
            "herbal_B_pct": round(100.0 * b_c / nb, 2),
            "diff_B_minus_A_pp": round(100.0 * (b_c / nb - a_c / na), 2),
            "odds_ratio_B_over_A": round(float(or_v), 3) if np.isfinite(or_v) else 999.0,
            "fisher_p": float(fp),
        })
    qs_a = _bh_fdr([r["fisher_p"] for r in shift_rows])
    for r, q in zip(shift_rows, qs_a):
        r["q_bh"] = float(q)
    shift_rows.sort(key=lambda x: abs(x["diff_B_minus_A_pp"]), reverse=True)

    # Part B: Unbiased All-22-Feature Visual Scan on Currier-B Herbal (n = 24)
    v_folios = vis_db.get("folios", {})
    hb_folios = sorted(f for f in hb_folio_ws if f in v_folios and len(hb_folio_ws[f]) >= 20)
    M_hb = np.zeros((len(hb_folios), len(feats_22)), dtype=float)
    vert_hb, rc_hb = [], []
    for fi, f in enumerate(hb_folios):
        ws = hb_folio_ws[f]
        n = max(1, len(ws))
        for w in ws:
            for ft in _extract_5slots(w, sub_map):
                if ft in f2i:
                    M_hb[fi, f2i[ft]] += 1.0 / n
        f16 = v_folios[f]["features_16d"]
        vert_hb.append(float(f16["vertical_paint_centroid"]))
        rc_hb.append(float(f16["root_to_canopy_ratio"]))

    hb_vis_rows = []
    for j, ft in enumerate(feats_22):
        y = M_hb[:, j]
        if np.std(y) < 1e-12:
            continue
        rv, pv = spearmanr(y, vert_hb)
        rr, pr = spearmanr(y, rc_hb)
        hb_vis_rows.append({
            "feature": ft,
            "mean_rate_hb": round(float(y.mean()), 4),
            "r_vert_centroid": round(float(rv), 4),
            "p_vert": float(pv),
            "r_root_canopy": round(float(rr), 4),
            "p_root": float(pr),
        })
    q_v = _bh_fdr([r["p_vert"] for r in hb_vis_rows])
    q_r = _bh_fdr([r["p_root"] for r in hb_vis_rows])
    for r, qv, qr in zip(hb_vis_rows, q_v, q_r):
        r["q_vert_bh"] = float(qv)
        r["q_root_bh"] = float(qr)
    hb_vis_rows.sort(key=lambda x: min(x["p_vert"], x["p_root"]))

    # Part C: Same-Root Currier-A -> Currier-B 5-Slot Conversion Table
    def _root_skel(w: str) -> str:
        return _skeletonize_core(_peel_voynich_core(w), sub_map)

    root_a_slots = defaultdict(lambda: {s: Counter() for s in ("P", "G", "V", "RF", "S")})
    root_b_slots = defaultdict(lambda: {s: Counter() for s in ("P", "G", "V", "RF", "S")})
    root_a_n = Counter()
    root_b_n = Counter()

    for w in all_a_ws:
        sk = _root_skel(w)
        if len(sk) < 2:
            continue
        root_a_n[sk] += 1
        for ft in _extract_5slots(w, sub_map):
            tag, val = ft.split(":", 1)
            root_a_slots[sk][tag][val] += 1

    for w in all_b_ws:
        sk = _root_skel(w)
        if len(sk) < 2:
            continue
        root_b_n[sk] += 1
        for ft in _extract_5slots(w, sub_map):
            tag, val = ft.split(":", 1)
            root_b_slots[sk][tag][val] += 1

    shared_roots = sorted(sk for sk in root_a_n if root_a_n[sk] >= 10 and root_b_n[sk] >= 10)
    slot_preservation = {}
    top_conversions = {}
    for tag in ("P", "G", "V", "RF", "S"):
        same = 0
        pairs = Counter()
        for sk in shared_roots:
            dom_a = root_a_slots[sk][tag].most_common(1)[0][0]
            dom_b = root_b_slots[sk][tag].most_common(1)[0][0]
            if dom_a == dom_b:
                same += 1
            else:
                pairs[(dom_a, dom_b)] += 1
        slot_preservation[tag] = {
            "n_shared_roots": len(shared_roots),
            "same_dominant_value_pct": round(100.0 * same / max(1, len(shared_roots)), 1),
            "top_3_A_to_B_shifts": [
                {"from_A": a, "to_B": b, "n_roots": cnt}
                for (a, b), cnt in pairs.most_common(3)
            ],
        }

    out = {
        "experiment": "Exp333_Currier_A_vs_B_5Slot_Conversion_Table_And_HerbalB_Visual_Audit",
        "herbal_A_tokens": na,
        "herbal_B_tokens": nb,
        "partA_top10_herbal_AB_5slot_shifts": shift_rows[:10],
        "partA_n_fdr_005_of_22": sum(1 for r in shift_rows if r["q_bh"] < 0.05),
        "partB_herbalB_n_folios": len(hb_folios),
        "partB_herbalB_visual_fdr_005_vert": sum(1 for r in hb_vis_rows if r["q_vert_bh"] < 0.05),
        "partB_herbalB_visual_fdr_005_root": sum(1 for r in hb_vis_rows if r["q_root_bh"] < 0.05),
        "partB_herbalB_visual_top5": hb_vis_rows[:5],
        "partC_n_shared_roots_ge10_both_AB": len(shared_roots),
        "partC_same_root_AB_5slot_preservation": slot_preservation,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON.relative_to(ROOT)}")
    print(f"\n=== PART A: HERBAL-A vs HERBAL-B TOP 5-SLOT SHIFTS ({out['partA_n_fdr_005_of_22']}/22 BH-FDR < 0.05) ===")
    for r in shift_rows[:8]:
        print(f"  {r['feature']:8s}: H_A={r['herbal_A_pct']:5.1f}% -> H_B={r['herbal_B_pct']:5.1f}% ({r['diff_B_minus_A_pp']:+6.1f} pp, p={r['fisher_p']:.1e})")
    print(f"\n=== PART B: UNBIASED HERBAL-B VISUAL SCAN (n={len(hb_folios)}, FDR hits vert={out['partB_herbalB_visual_fdr_005_vert']}, root={out['partB_herbalB_visual_fdr_005_root']}) ===")
    for r in hb_vis_rows[:5]:
        print(f"  {r['feature']:8s}: vert r={r['r_vert_centroid']:+.3f} (p={r['p_vert']:.4f}, q={r['q_vert_bh']:.3f}) | root r={r['r_root_canopy']:+.3f} (p={r['p_root']:.4f}, q={r['q_root_bh']:.3f})")
    print(f"\n=== PART C: SAME-ROOT CURRIER-A -> CURRIER-B 5-SLOT PRESERVATION (n={len(shared_roots)} shared roots) ===")
    for tag, v in slot_preservation.items():
        shifts = ", ".join(f"{x['from_A']}->{x['to_B']}({x['n_roots']})" for x in v["top_3_A_to_B_shifts"])
        print(f"  Slot {tag:2s}: preserved={v['same_dominant_value_pct']:5.1f}% | top shifts: {shifts}")
    return out


if __name__ == "__main__":
    run_exp333()
