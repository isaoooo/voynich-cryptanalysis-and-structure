#!/usr/bin/env python3
"""
Exp426: Pharma Lf Vertical Shelf Tier (Top vs. Bottom Rows on f88r-f102v) vs.
Herbal Visual Root-to-Canopy Ratio & Vertical Paint Centroid (Objective Beinecke Scans).

Tests whether Pharma plant-part labels (Lf) drawn on the TOP shelves vs BOTTOM shelves of
f88r-f102v map onto Herbal folios with systematically different objective Beinecke PDF
visual features (vertical_paint_centroid & root_to_canopy_ratio from data/ms408_folio_visual_descriptors.json):
  1. Splits Pharma Lf labels on each folio into Top-half shelves vs Bottom-half shelves.
  2. For each Scribe-1 Currier-A Herbal folio (87 folios, controlling scribe & dialect!),
     computes Top-shelf minus Bottom-shelf Lf enrichment score and correlates with
     vertical_paint_centroid and root_to_canopy_ratio (Spearman r + p)!
  3. Directly compares Top-shelf vs Bottom-shelf Lf 5-dial vowel/prefix composition.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp426_pharma_lf_shelf_tier_vs_herbal_visual_root_canopy.json"


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def run_exp426() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    vdesc = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))
    v_folios = vdesc.get("folios", {})
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # 1. Collect Pharma Lf lines per folio in top-to-bottom order
    pharma_lf_by_f = defaultdict(list)
    herbal_s1_words = defaultdict(list)
    for ln in lines_obj:
        fn = _fnum(ln.folio)
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        if 88 <= fn <= 102 and "Lf" in lt:
            pharma_lf_by_f[ln.folio].append(ws)
        elif ln.section == "H" and "P" in lt and str(ln.language) == "A" and str(ln.hand) == "1":
            herbal_s1_words[ln.folio].extend(ws)

    top_lf, bot_lf = set(), set()
    top_lf_list, bot_lf_list = [], []
    for f, lns in pharma_lf_by_f.items():
        mid = len(lns) // 2
        for ws in lns[:max(mid, 1)]:
            top_lf.update(ws)
            top_lf_list.extend(ws)
        for ws in lns[max(mid, 1):]:
            bot_lf.update(ws)
            bot_lf_list.extend(ws)

    # Exclusive top-shelf vs exclusive bottom-shelf Lf sets
    top_only = top_lf - bot_lf
    bot_only = bot_lf - top_lf

    # 2. Correlate Top-minus-Bottom Lf score across Scribe-1 Herbal-A folios with objective visual traits
    scores, verts, rcs = [], [], []
    for f in sorted(herbal_s1_words.keys()):
        if f not in v_folios or len(herbal_s1_words[f]) < 20:
            continue
        ws = herbal_s1_words[f]
        t_rate = sum(1 for w in ws if w in top_only) / len(ws)
        b_rate = sum(1 for w in ws if w in bot_only) / len(ws)
        scores.append(t_rate - b_rate)
        f16 = v_folios[f]["features_16d"]
        verts.append(float(f16["vertical_paint_centroid"]))
        rcs.append(float(f16["root_to_canopy_ratio"]))

    r_vert, p_vert = spearmanr(scores, verts)
    r_rc, p_rc = spearmanr(scores, rcs)

    # 3. Direct 5-dial V:o vs V:a/V:e and P:o comparison between Top-shelf and Bottom-shelf Lf
    def _dial_counts(wlist: list[str]) -> Counter:
        c = Counter()
        for w in wlist:
            for s in _extract_5slots(w, sub_map):
                c[s] += 1
        return c

    tc = _dial_counts(top_lf_list)
    bc = _dial_counts(bot_lf_list)
    n_t, n_b = len(top_lf_list), len(bot_lf_list)
    dial_shifts = {}
    for feat in ("P:o", "V:o", "V:a", "V:e", "S:y"):
        or_v, pv = fisher_exact([[tc[feat], n_t - tc[feat]], [bc[feat], n_b - bc[feat]]])
        dial_shifts[feat] = {
            "top_pct": round(tc[feat] / max(n_t, 1) * 100.0, 1),
            "bot_pct": round(bc[feat] / max(n_b, 1) * 100.0, 1),
            "odds_ratio": round(float(or_v), 3),
            "fisher_p": round(float(pv), 4),
        }

    result = {
        "experiment": "Exp426",
        "n_top_only_Lf": len(top_only),
        "n_bot_only_Lf": len(bot_only),
        "n_scribe1_herbalA_folios": len(scores),
        "herbal_visual_coupling": {
            "top_minus_bot_Lf_vs_vertical_paint_centroid": {"spearman_r": round(float(r_vert), 4), "p_value": round(float(p_vert), 4)},
            "top_minus_bot_Lf_vs_root_to_canopy_ratio": {"spearman_r": round(float(r_rc), 4), "p_value": round(float(p_rc), 4)},
        },
        "pharma_top_vs_bottom_shelf_5dial_shifts": dial_shifts,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp426 (Pharma Lf Shelf Tier vs Herbal Visual Root/Canopy) saved to {OUT_JSON}")
    print(f"  Herbal Visuals (n={len(scores)} S1-A): vs VertCentroid r={r_vert:+.4f} (p={p_vert:.4f}) | vs Root/Canopy r={r_rc:+.4f} (p={p_rc:.4f})")
    print(f"  Top vs Bot Shelf V:o={dial_shifts['V:o']['top_pct']}%/{dial_shifts['V:o']['bot_pct']}% (p={dial_shifts['V:o']['fisher_p']:.4f}) | P:o={dial_shifts['P:o']['top_pct']}%/{dial_shifts['P:o']['bot_pct']}% (p={dial_shifts['P:o']['fisher_p']:.4f})")
    return result


if __name__ == "__main__":
    run_exp426()
