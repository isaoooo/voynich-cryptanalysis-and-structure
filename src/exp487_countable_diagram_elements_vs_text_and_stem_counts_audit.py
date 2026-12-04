#!/usr/bin/env python3
"""
Exp487: Countable Diagram Elements & Physical Page Area vs. Text Volume,
Paragraph Count, and Stem Richness Across Herbal-A, Pharma, and Zodiac!

Tests objective countable/measurable physical quantities on each folio:
  1. Herbal-A (n=87 Scribe-1 folios):
     - Does illustration paint area (green + brown + total ink) correlate with text volume
       (word count, line count, paragraph count), AND controlling for word count, does
       visual complexity correlate with peeled-stem richness (TTR@40)?
  2. Pharma (f88r-f102v):
     - Does the number of plant labels (Lf) or jar labels (Lc) on a Pharma folio correlate
       with the number of prose words or prose paragraphs on that exact folio?
  3. Zodiac (12 signs, f70v2-f73v):
     - Does the number of nymph labels (Lz) on a Zodiac folio correlate with the ring text
       word count (@R/@C) on that folio?
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel,
)

OUT_JSON = ROOT / "results" / "exp487_countable_diagram_elements_vs_text_and_stem_counts_audit.json"


def run_exp487() -> dict:
    vdesc = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))
    v_folios = vdesc["folios"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # 1. Herbal-A per-folio text metrics
    ha_words = defaultdict(list)
    ha_lines = Counter()
    ha_paras = Counter()

    # 2. Pharma per-folio counts
    ph_lf = Counter()
    ph_lc = Counter()
    ph_prose_w = Counter()
    ph_prose_p = Counter()

    # 3. Zodiac per-folio counts
    zo_lz = Counter()
    zo_ring_w = Counter()

    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if ln.section == "H" and str(ln.language) == "A" and str(ln.hand) == "1" and "P" in lt and ws:
            ha_words[ln.folio].extend(ws)
            ha_lines[ln.folio] += 1
            if ln.is_para_start_line:
                ha_paras[ln.folio] += 1
        elif ln.section == "P":
            if "Lf" in lt:
                ph_lf[ln.folio] += len(ws)
            elif "Lc" in lt:
                ph_lc[ln.folio] += len(ws)
            elif "P" in lt and ws:
                ph_prose_w[ln.folio] += len(ws)
                if ln.is_para_start_line:
                    ph_prose_p[ln.folio] += 1
        elif ln.section == "Z":
            if "Lz" in lt:
                zo_lz[ln.folio] += len(ws)
            elif ln.locus_class in ("R", "C"):
                zo_ring_w[ln.folio] += len(ws)

    # Evaluate Herbal-A (n=87 folios with visual descriptors)
    ha_f = sorted(f for f in ha_words if f in v_folios and len(ha_words[f]) >= 20)
    # Use mean of non-background paint area proxy: total_paint = green_foliage_pct + brown_root_pct (or whatever area features exist)
    # Inspect available keys safely
    sample_k = set(v_folios[ha_f[0]]["features_16d"].keys())
    area_key = "total_ink_pct" if "total_ink_pct" in sample_k else ("illus_area_pct" if "illus_area_pct" in sample_k else "green_foliage_pct")

    area_vals = [float(v_folios[f]["features_16d"][area_key]) for f in ha_f]
    w_counts = [len(ha_words[f]) for f in ha_f]
    p_counts = [ha_paras[f] for f in ha_f]
    # Matched-length TTR@40 on peeled stems (only folios with >= 40 words)
    ha_f40 = [f for f in ha_f if len(ha_words[f]) >= 40]
    ttr40 = [len({_peel(w, ROT_PREFS, CLOSE_SUFS) for w in ha_words[f][:40]}) / 40.0 for f in ha_f40]
    area40 = [float(v_folios[f]["features_16d"][area_key]) for f in ha_f40]
    green40 = [float(v_folios[f]["features_16d"]["green_foliage_pct"]) for f in ha_f40]

    r_aw, p_aw = spearmanr(area_vals, w_counts)
    r_ap, p_ap = spearmanr(area_vals, p_counts)
    r_at, p_at = spearmanr(area40, ttr40)
    r_gt, p_gt = spearmanr(green40, ttr40)

    # Evaluate Pharma folios having both labels and prose
    ph_f = sorted(set(ph_lf.keys()) | set(ph_prose_w.keys()))
    r_lf_w, p_lf_w = spearmanr([ph_lf[f] for f in ph_f], [ph_prose_w[f] for f in ph_f])
    r_lf_p, p_lf_p = spearmanr([ph_lf[f] for f in ph_f], [ph_prose_p[f] for f in ph_f])
    r_lc_w, p_lc_w = spearmanr([ph_lc[f] for f in ph_f], [ph_prose_w[f] for f in ph_f])

    # Evaluate Zodiac folios
    zo_f = sorted(set(zo_lz.keys()) & set(zo_ring_w.keys()))
    r_zo, p_zo = spearmanr([zo_lz[f] for f in zo_f], [zo_ring_w[f] for f in zo_f])

    result = {
        "experiment": "Exp487",
        "herbalA_physical_area_vs_text": {
            "n_folios": len(ha_f),
            "area_feature_used": area_key,
            "area_vs_word_count": {"spearman_r": round(float(r_aw), 4), "p_value": round(float(p_aw), 5)},
            "area_vs_para_count": {"spearman_r": round(float(r_ap), 4), "p_value": round(float(p_ap), 5)},
            "area_vs_peeled_TTR40": {"n_folios_ge40": len(ha_f40), "spearman_r": round(float(r_at), 4), "p_value": round(float(p_at), 5)},
            "green_foliage_vs_peeled_TTR40": {"spearman_r": round(float(r_gt), 4), "p_value": round(float(p_gt), 5)},
        },
        "pharma_labels_vs_prose": {
            "n_pharma_folios": len(ph_f),
            "Lf_count_vs_prose_words": {"spearman_r": round(float(r_lf_w), 4), "p_value": round(float(p_lf_w), 5)},
            "Lf_count_vs_prose_paras": {"spearman_r": round(float(r_lf_p), 4), "p_value": round(float(p_lf_p), 5)},
            "Lc_jar_count_vs_prose_words": {"spearman_r": round(float(r_lc_w), 4), "p_value": round(float(p_lc_w), 5)},
        },
        "zodiac_nymphs_vs_ring_words": {
            "n_zodiac_folios": len(zo_f),
            "Lz_count_vs_ring_words": {"spearman_r": round(float(r_zo), 4), "p_value": round(float(p_zo), 5)},
        },
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp487 (Countable Diagram Elements vs Text & Stem Counts) saved to {OUT_JSON}")
    ha = result["herbalA_physical_area_vs_text"]
    print(f"  Herbal-A ({area_key}, n={ha['n_folios']}): vs words r={ha['area_vs_word_count']['spearman_r']:+.3f} (p={ha['area_vs_word_count']['p_value']}) | vs paras r={ha['area_vs_para_count']['spearman_r']:+.3f} | vs TTR40 r={ha['area_vs_peeled_TTR40']['spearman_r']:+.3f} (p={ha['area_vs_peeled_TTR40']['p_value']})")
    ph = result["pharma_labels_vs_prose"]
    print(f"  Pharma (n={ph['n_pharma_folios']}): Lf vs prose words r={ph['Lf_count_vs_prose_words']['spearman_r']:+.3f} (p={ph['Lf_count_vs_prose_words']['p_value']}) | Lf vs paras r={ph['Lf_count_vs_prose_paras']['spearman_r']:+.3f} (p={ph['Lf_count_vs_prose_paras']['p_value']}) | Lc vs words r={ph['Lc_jar_count_vs_prose_words']['spearman_r']:+.3f}")
    zo = result["zodiac_nymphs_vs_ring_words"]
    print(f"  Zodiac (n={zo['n_zodiac_folios']}): Lz nymphs vs ring words r={zo['Lz_count_vs_ring_words']['spearman_r']:+.3f} (p={zo['Lz_count_vs_ring_words']['p_value']})")
    return result


if __name__ == "__main__":
    run_exp487()
