#!/usr/bin/env python3
"""
Exp468: Dissecting Herbal-A's Strongest Visual-Text Anchor (w0 S:ol x green_foliage_pct,
d=-1.02, p=0.0003) — Prefix-by-Prefix Invariance, Short vs. Compound -ol, and Full-Line
Zone x 6-Suffix Scan!

Tests on 87 Scribe-1 Herbal-A folios (with objective 16D Beinecke visual descriptors):
  1. Prefix-by-Prefix check of w0 S:ol vs green_foliage_pct: Does the negative link hold
     across multiple independent prefixes (P:ch+ol, P:sh+ol, P:qo+ol, P:o+ol, P:d+ol),
     proving the visual signal lives in the -ol suffix/stem rather than one prefix?
  2. Short pure -ol (len<=4: chol, shol, dol, tol) vs Longer compound -ol (len>=5:
     otchol, qotol, qokol, cthol) vs green_foliage_pct.
  3. Full 4-Zone (w0, w1, wMid, wLast) x 6-Suffix (S:ol, S:or, S:y, S:in, S:ain, S:l)
     scan against green_foliage_pct to verify whether w0 S:ol is uniquely #1!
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
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp468_herbalA_w0_sol_green_foliage_peeled_root_and_prefix_dissection.json"
SUFS6 = ["S:ol", "S:or", "S:y", "S:in", "S:ain", "S:l"]
PREFS5 = ["P:ch", "P:sh", "P:qo", "P:o", "P:d"]


def run_exp468() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    vdesc = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))
    v_folios = vdesc["folios"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    zones = {z: defaultdict(list) for z in ("w0", "w1", "wMid", "wLast")}
    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if "P" not in lt or len(ws) < 4:
            continue
        if ln.section == "H" and str(ln.language) == "A" and str(ln.hand) == "1" and ln.folio in v_folios:
            zones["w0"][ln.folio].append(ws[0])
            zones["w1"][ln.folio].append(ws[1])
            zones["wMid"][ln.folio].append(ws[len(ws) // 2])
            zones["wLast"][ln.folio].append(ws[-1])

    folios = sorted(f for f in zones["w0"] if len(zones["w0"][f]) >= 3)
    greens = [float(v_folios[f]["features_16d"]["green_foliage_pct"]) for f in folios]

    # 1. Prefix-by-Prefix check of w0 S:ol
    pref_ol = {}
    for p in PREFS5:
        rates = []
        tot_hits = 0
        for f in folios:
            ws = zones["w0"][f]
            h = sum(1 for w in ws if _extract_5slots(w, sub_map)[0] == p and _extract_5slots(w, sub_map)[4] == "S:ol")
            tot_hits += h
            rates.append(h / len(ws))
        r, pv = spearmanr(rates, greens)
        if np.isnan(r):
            r, pv = 0.0, 1.0
        pref_ol[p] = {"n_tokens": tot_hits, "spearman_r": round(float(r), 4), "p_value": round(float(pv), 4)}

    # 2. Short (len <= 4) vs Long/Compound (len >= 5) w0 S:ol
    short_rates, long_rates = [], []
    n_short = n_long = 0
    for f in folios:
        ws = zones["w0"][f]
        sh = sum(1 for w in ws if _extract_5slots(w, sub_map)[4] == "S:ol" and len(w) <= 4)
        lg = sum(1 for w in ws if _extract_5slots(w, sub_map)[4] == "S:ol" and len(w) >= 5)
        n_short += sh
        n_long += lg
        short_rates.append(sh / len(ws))
        long_rates.append(lg / len(ws))
    rs, ps = spearmanr(short_rates, greens)
    rl, pl = spearmanr(long_rates, greens)

    # 3. Full 4-Zone x 6-Suffix scan
    grid = []
    for z in ("w0", "w1", "wMid", "wLast"):
        for s in SUFS6:
            rates = [
                sum(1 for w in zones[z][f] if _extract_5slots(w, sub_map)[4] == s) / len(zones[z][f])
                for f in folios
            ]
            r, pv = spearmanr(rates, greens)
            if np.isnan(r):
                r, pv = 0.0, 1.0
            grid.append({
                "zone": z,
                "suffix": s,
                "spearman_r": round(float(r), 4),
                "p_value": round(float(pv), 5),
            })
    grid.sort(key=lambda d: d["p_value"])

    n_neg_prefs = sum(1 for p in PREFS5 if pref_ol[p]["n_tokens"] >= 3 and pref_ol[p]["spearman_r"] < 0)
    n_valid_prefs = sum(1 for p in PREFS5 if pref_ol[p]["n_tokens"] >= 3)

    result = {
        "experiment": "Exp468",
        "n_folios": len(folios),
        "prefix_by_prefix_w0_sol_vs_green": pref_ol,
        "prefix_sign_consistency": f"{n_neg_prefs}/{n_valid_prefs} negative",
        "short_vs_compound_w0_sol": {
            "short_len_le4": {"n_tokens": n_short, "spearman_r": round(float(rs), 4), "p_value": round(float(ps), 5)},
            "compound_len_ge5": {"n_tokens": n_long, "spearman_r": round(float(rl), 4), "p_value": round(float(pl), 5)},
        },
        "full_4zone_x_6suffix_ranked_top8": grid[:8],
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp468 (Herbal-A w0 S:ol Visual Anchor Dissection) saved to {OUT_JSON}")
    print(f"  Prefix consistency: {result['prefix_sign_consistency']}")
    for p, d in pref_ol.items():
        print(f"    {p:4s} + S:ol (n={d['n_tokens']:2d}): r={d['spearman_r']:+.4f} (p={d['p_value']:.4f})")
    print(f"  Short (<=4, n={n_short}): r={rs:+.4f} (p={ps:.5f}) | Compound (>=5, n={n_long}): r={rl:+.4f} (p={pl:.5f})")
    print("  Top-5 of 24 (4 Zones x 6 Suffixes) vs green_foliage_pct:")
    for d in grid[:5]:
        print(f"    {d['zone']:5s} {d['suffix']:5s}: r={d['spearman_r']:+.4f} (p={d['p_value']:.5f})")
    return result


if __name__ == "__main__":
    run_exp468()
