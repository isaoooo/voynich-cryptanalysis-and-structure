#!/usr/bin/env python3
"""
Exp475: Cross-Section Visual & Shelf-Tier Anchor Test for the Low-Green -l/-ol Stems
(tchol, chol, tol, kol, ychol, tshol, kchol, ycheol)!

Tests TWO independent cross-anchors:
  1. Pharma Lf Shelf Tier (Top-Shelf = 0.0 vs Bottom-Shelf = 1.0):
     Do Pharma Lf plant labels ending in -l/-ol (or carrying the Herbal-A peeled -l/-ol stems)
     sit significantly higher (top shelf) or lower (bottom shelf) than non-l/-ol Lf labels?
  2. Whole-Folio Herbal-A 16D Visual Profile (Not just w0!):
     Does the WHOLE-FOLIO rate of these peeled -l/-ol stems (across all words on the page,
     or strictly excluding w0!) ALSO correlate negatively with green_foliage_pct and/or
     positively with root/non-green descriptors across all 87 Scribe-1 Herbal-A folios?
"""
import json
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp475_low_green_l_ol_stems_pharma_shelf_tier_and_visual_cross_anchor.json"
ROT_PREFS = ("qo", "ch", "sh", "o", "d")


def _peel_rot(w: str) -> str:
    for p in ROT_PREFS:
        if w.startswith(p) and len(w) > len(p) + 2:
            return w[len(p):]
    return w


def run_exp475() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    vdesc = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))
    v_folios = vdesc["folios"]
    feat_names = vdesc["feature_names_16d"]
    r472 = json.loads((ROOT / "results/exp472_herbalA_compound_w0_l_ol_stems_cross_section_tracking.json").read_text(encoding="utf-8"))
    top_stems = {d["stem"] for d in r472["top15_peeled_stems"]}

    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # 1. Pharma Lf Shelf-Tier Position (0.0 top .. 1.0 bottom within each Pharma folio)
    pharma_lf_by_folio = defaultdict(list)
    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        if ln.section == "P" and "Lf" in lt and ln.tokens:
            for t in ln.tokens:
                if len(t.word) >= 2:
                    pharma_lf_by_folio[ln.folio].append(t.word)

    lol_pos, non_lol_pos = [], []
    stem_pos, non_stem_pos = [], []
    for f, ws in sorted(pharma_lf_by_folio.items()):
        if len(ws) < 3:
            continue
        L = len(ws)
        for i, w in enumerate(ws):
            rel = i / max(L - 1, 1)
            suf = _extract_5slots(w, sub_map)[4]
            if suf in ("S:l", "S:ol"):
                lol_pos.append(rel)
            else:
                non_lol_pos.append(rel)
            if _peel_rot(w) in top_stems:
                stem_pos.append(rel)
            else:
                non_stem_pos.append(rel)

    _, p_lol_shelf = mannwhitneyu(lol_pos, non_lol_pos, alternative="two-sided") if lol_pos else (0.0, 1.0)
    _, p_stem_shelf = mannwhitneyu(stem_pos, non_stem_pos, alternative="two-sided") if stem_pos else (0.0, 1.0)

    # 2. Whole-Folio (and Body-Only w1..wLast!) Herbal-A rate of top -l/-ol peeled stems vs 16D visuals
    ha_body_stems = defaultdict(lambda: [0, 0])  # [hits, total] strictly w1..wLast
    ha_all_stems = defaultdict(lambda: [0, 0])   # [hits, total] all words
    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if "P" not in lt or len(ws) < 4:
            continue
        if ln.section == "H" and str(ln.language) == "A" and str(ln.hand) == "1" and ln.folio in v_folios:
            for idx, w in enumerate(ws):
                hit = int(_peel_rot(w) in top_stems)
                ha_all_stems[ln.folio][0] += hit
                ha_all_stems[ln.folio][1] += 1
                if idx >= 1:
                    ha_body_stems[ln.folio][0] += hit
                    ha_body_stems[ln.folio][1] += 1

    folios = sorted(f for f in ha_body_stems if ha_body_stems[f][1] >= 15)
    body_rates = [ha_body_stems[f][0] / ha_body_stems[f][1] for f in folios]
    all_rates = [ha_all_stems[f][0] / ha_all_stems[f][1] for f in folios]

    body_16d = []
    all_16d = []
    for k in feat_names:
        vals = [float(v_folios[f]["features_16d"][k]) for f in folios]
        rb, pb = spearmanr(body_rates, vals)
        ra, pa = spearmanr(all_rates, vals)
        body_16d.append({"feature": k, "spearman_r": round(float(rb), 4), "p_value": round(float(pb), 5)})
        all_16d.append({"feature": k, "spearman_r": round(float(ra), 4), "p_value": round(float(pa), 5)})
    body_16d.sort(key=lambda d: d["p_value"])
    all_16d.sort(key=lambda d: d["p_value"])

    result = {
        "experiment": "Exp475",
        "pharma_lf_shelf_tier_test": {
            "S_l_or_ol_labels": {
                "n_labels": len(lol_pos),
                "mean_shelf_pos_0top_1bot": round(float(np.mean(lol_pos)), 4) if lol_pos else 0.0,
                "other_mean_shelf_pos": round(float(np.mean(non_lol_pos)), 4) if non_lol_pos else 0.0,
                "mw_p_two_sided": round(float(p_lol_shelf), 5),
            },
            "top15_peeled_stems_labels": {
                "n_labels": len(stem_pos),
                "mean_shelf_pos_0top_1bot": round(float(np.mean(stem_pos)), 4) if stem_pos else 0.0,
                "other_mean_shelf_pos": round(float(np.mean(non_stem_pos)), 4) if non_stem_pos else 0.0,
                "mw_p_two_sided": round(float(p_stem_shelf), 5),
            },
        },
        "herbalA_body_only_w1plus_top15_stems_vs_16d_top5": body_16d[:5],
        "herbalA_all_words_top15_stems_vs_16d_top5": all_16d[:5],
        "green_foliage_body_only": next(d for d in body_16d if d["feature"] == "green_foliage_pct"),
        "green_foliage_all_words": next(d for d in all_16d if d["feature"] == "green_foliage_pct"),
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp475 (Low-Green -l/-ol Stems Pharma Shelf & Body-Only 16D Anchor) saved to {OUT_JSON}")
    pl = result["pharma_lf_shelf_tier_test"]["S_l_or_ol_labels"]
    ps = result["pharma_lf_shelf_tier_test"]["top15_peeled_stems_labels"]
    print(f"  Pharma Lf S:l/S:ol (n={pl['n_labels']}): shelf={pl['mean_shelf_pos_0top_1bot']:.3f} vs {pl['other_mean_shelf_pos']:.3f} (MW p={pl['mw_p_two_sided']:.4f})")
    print(f"  Pharma Lf top15 stems (n={ps['n_labels']}): shelf={ps['mean_shelf_pos_0top_1bot']:.3f} vs {ps['other_mean_shelf_pos']:.3f} (MW p={ps['mw_p_two_sided']:.4f})")
    print(f"  Herbal-A Body-Only (w1..wLast) top15 stems vs green_foliage_pct: r={result['green_foliage_body_only']['spearman_r']:+.4f} (p={result['green_foliage_body_only']['p_value']:.5f})")
    print(f"  Herbal-A All-Words top15 stems vs green_foliage_pct:            r={result['green_foliage_all_words']['spearman_r']:+.4f} (p={result['green_foliage_all_words']['p_value']:.5f})")
    print("  Top-3 Body-Only 16D visual hits:")
    for d in body_16d[:3]:
        print(f"    {d['feature']:24s}: r={d['spearman_r']:+.4f} (p={d['p_value']:.5f})")
    return result


if __name__ == "__main__":
    run_exp475()
