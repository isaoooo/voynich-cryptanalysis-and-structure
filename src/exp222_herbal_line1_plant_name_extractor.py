#!/usr/bin/env python3
"""
Exp222: Herbal Line-1 "Chapter-Title Plant Name" Signature Extractor —
Calibrated on 76 Authentic Herb Chapters of 11c Macer Floridus vs. MS 408 Herbal Folios.

In a medieval herbal (1 herb per chapter/folio), the herb's own name should exhibit a
distinctive 2-part signature:
  (1) Peak folio-specific TF-IDF (concentrated on its own chapter/folio, rare elsewhere)
  (2) Disproportionate appearance in the OPENING lines (Line 1–2) of its chapter/folio!

Exp222 calibrates this exact Line-1/2 TF-IDF Plant-Name Extractor on Macer Floridus's
76 authentic Latin herb chapters (measuring both Line-1/2 TF-IDF enrichment vs. 500x
within-chapter line-shuffle null AND exact Precision against the true Latin chapter title!),
then applies the identical test to MS 408's Herbal folios (both Raw Words and Peeled Cores),
and checks whether MS 408's Line-1/2 TF-IDF candidates bridge into Pharmaceutical Labels
(`@Lc/@Lf`) and Quire 20 Starred Recipes (`@P`)!
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core

OUT_JSON = ROOT / "results" / "exp222_herbal_line1_plant_name_extractor.json"


def _line12_tfidf_enrichment(docs: list[list[list[str]]], n_perm: int = 500, seed: int = 42) -> dict:
    """
    Given docs = list of folios/chapters, each a list of lines (each a list of stems):
      - Compute global DF across docs.
      - For each doc with >= 4 lines, identify its #1 highest TF-IDF stem (with tf >= 2 in doc).
      - Measure fraction of docs where that #1 TF-IDF stem appears in Line 1 or Line 2 (lines[:2]).
      - Compare against 500x within-doc line-order permutation null!
    """
    valid_docs = [d for d in docs if len(d) >= 4]
    n_docs = len(valid_docs)
    df = Counter()
    for d in valid_docs:
        df.update({w for ln in d for w in ln})

    doc_top_stems = []
    obs_hits = 0
    for d in valid_docs:
        tf = Counter(w for ln in d for w in ln)
        # Filter to stems appearing >= 2 times in this doc (repeated topic/plant term)
        cands = [(w, c * math.log((n_docs + 1) / (df[w] + 1))) for w, c in tf.items() if c >= 2]
        if not cands:
            cands = [(w, c * math.log((n_docs + 1) / (df[w] + 1))) for w, c in tf.items()]
        cands.sort(key=lambda x: -x[1])
        top_w = cands[0][0]
        doc_top_stems.append(top_w)
        open_set = {w for ln in d[:2] for w in ln}
        if top_w in open_set:
            obs_hits += 1

    obs_rate = obs_hits / max(n_docs, 1)

    # 500x within-doc line permutation null
    rng = np.random.default_rng(seed)
    null_rates = []
    for _ in range(n_perm):
        hits = 0
        for d, top_w in zip(valid_docs, doc_top_stems):
            L = len(d)
            pick = rng.choice(L, size=2, replace=False)
            if top_w in d[pick[0]] or top_w in d[pick[1]]:
                hits += 1
        null_rates.append(hits / max(n_docs, 1))
    arr = np.array(null_rates)
    mu, sd = float(arr.mean()), float(arr.std() + 1e-12)
    z = (obs_rate - mu) / sd
    p = float((np.sum(arr >= obs_rate) + 1) / (n_perm + 1))

    return {
        "n_docs_evaluated": n_docs,
        "obs_top_tfidf_in_line12_pct": round(100.0 * obs_rate, 2),
        "null_line_shuffle_mean_pct": round(100.0 * mu, 2),
        "enrichment_ratio": round(obs_rate / max(mu, 1e-9), 3),
        "z_score": round(z, 3),
        "perm_p": round(p, 5),
        "doc_top_stems": doc_top_stems,
    }


def run_exp222() -> dict:
    # 1. Positive Control: 76 Authentic Herb Chapters of 11c Macer Floridus
    med_lat = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    macer_chaps = med_lat["Macer_Floridus_DeViribusHerbarum_11c"]["chapters"]
    macer_docs = []
    macer_titles = []
    for ch in macer_chaps:
        lns = [[w[:5] for w in ln if len(w) >= 4] for ln in ch["lines"]]
        lns = [ln for ln in lns if ln]
        if len(lns) >= 4:
            macer_docs.append(lns)
            # Extract true herb name stem from title (e.g., "I.  Artemisia." -> "artem")
            twords = [w.lower() for w in re.findall(r"[A-Za-z]+", ch["title"]) if len(w) >= 4]
            macer_titles.append(twords[0][:5] if twords else "")

    res_macer = _line12_tfidf_enrichment(macer_docs, n_perm=500, seed=42)
    # Check exact Precision against true Latin herb title!
    true_matches = 0
    l12_true_matches = 0
    l12_total = 0
    matched_examples = []
    for d, top_w, title_st in zip(macer_docs, res_macer["doc_top_stems"], macer_titles):
        is_true = bool(title_st and (top_w == title_st or top_w[:4] == title_st[:4]))
        if is_true:
            true_matches += 1
        in_l12 = any(top_w in ln for ln in d[:2])
        if in_l12:
            l12_total += 1
            if is_true:
                l12_true_matches += 1
                matched_examples.append(title_st)
    res_macer["exact_herb_title_precision_all_pct"] = round(100.0 * true_matches / max(len(macer_docs), 1), 1)
    res_macer["exact_herb_title_precision_when_in_line12_pct"] = round(100.0 * l12_true_matches / max(l12_total, 1), 1)
    res_macer["matched_herb_examples"] = matched_examples[:10]
    del res_macer["doc_top_stems"]

    # 2. Target: MS 408 Herbal Folios (Raw Words & Peeled Cores)
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    fol_raw: dict[str, list[list[str]]] = defaultdict(list)
    fol_peel: dict[str, list[list[str]]] = defaultdict(list)
    pharma_labels = Counter()
    recipe_cores = Counter()

    for ln in lines_obj:
        if ln.section == "H" and ln.locus_class == "P":
            rw = [t.word for t in ln.tokens if t.word.isalpha() and len(t.word) >= 3]
            if rw:
                fol_raw[ln.folio].append(rw)
                pc = [_peel_voynich_core(w) for w in rw]
                pc = [c for c in pc if len(c) >= 2]
                if pc:
                    fol_peel[ln.folio].append(pc)
        elif ln.section == "P" and ln.locus_class == "L":
            for t in ln.tokens:
                if t.word.isalpha() and len(t.word) >= 3:
                    c = _peel_voynich_core(t.word)
                    if len(c) >= 2:
                        pharma_labels[c] += 1
        elif ln.section == "S" and ln.locus_class == "P":
            for t in ln.tokens:
                if t.word.isalpha() and len(t.word) >= 3:
                    c = _peel_voynich_core(t.word)
                    if len(c) >= 2:
                        recipe_cores[c] += 1

    ms_fids_raw = sorted(f for f, lns in fol_raw.items() if len(lns) >= 4)
    ms_fids_peel = sorted(f for f, lns in fol_peel.items() if len(lns) >= 4)

    res_ms_raw = _line12_tfidf_enrichment([fol_raw[f] for f in ms_fids_raw], n_perm=500, seed=42)
    del res_ms_raw["doc_top_stems"]

    res_ms_peel = _line12_tfidf_enrichment([fol_peel[f] for f in ms_fids_peel], n_perm=500, seed=42)
    top_peel_stems = res_ms_peel.pop("doc_top_stems")

    # Check Pharma Label & Quire 20 Recipe bridge rate for Line-1/2 candidates vs non-Line-1/2 candidates
    l12_cands, non_l12_cands = [], []
    bridge_candidates = []
    for fid, top_c in zip(ms_fids_peel, top_peel_stems):
        d = fol_peel[fid]
        in_l12 = any(top_c in ln for ln in d[:2])
        in_p = pharma_labels[top_c] > 0
        in_s = recipe_cores[top_c] > 0
        rec = {"folio": fid, "peeled_core": top_c, "pharma_label_hits": pharma_labels[top_c], "recipe_hits": recipe_cores[top_c]}
        if in_l12:
            l12_cands.append((in_p, in_s))
            if in_p and in_s:
                bridge_candidates.append(rec)
        else:
            non_l12_cands.append((in_p, in_s))

    l12_both_pct = round(100.0 * sum(1 for p, s in l12_cands if p and s) / max(len(l12_cands), 1), 1)
    non_both_pct = round(100.0 * sum(1 for p, s in non_l12_cands if p and s) / max(len(non_l12_cands), 1), 1)

    res = {
        "experiment": "Exp222_Herbal_Line1_PlantName_Signature_Extractor",
        "posctrl_macer_76_chapters": res_macer,
        "ms408_herbal_raw_words": res_ms_raw,
        "ms408_herbal_peeled_cores": {
            **res_ms_peel,
            "line12_candidates_bridging_pharma_and_recipes_pct": l12_both_pct,
            "non_line12_candidates_bridging_pharma_and_recipes_pct": non_both_pct,
            "top_bridge_candidates": bridge_candidates[:15],
        },
        "headline_metrics": {
            "macer_line12_enrichment_z": res_macer["z_score"],
            "macer_line12_perm_p": res_macer["perm_p"],
            "macer_true_herb_title_precision_pct": res_macer["exact_herb_title_precision_when_in_line12_pct"],
            "ms408_raw_line12_enrichment_z": res_ms_raw["z_score"],
            "ms408_raw_line12_perm_p": res_ms_raw["perm_p"],
            "ms408_peeled_line12_enrichment_z": res_ms_peel["z_score"],
            "ms408_peeled_line12_perm_p": res_ms_peel["perm_p"],
            "ms408_n_line12_pharma_recipe_bridges": len(bridge_candidates),
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Exp222 saved -> {OUT_JSON.name}")
    print(json.dumps(res["headline_metrics"], indent=2))
    print(f"  Macer PosCtrl: {res_macer['obs_top_tfidf_in_line12_pct']}% vs null {res_macer['null_line_shuffle_mean_pct']}% (z={res_macer['z_score']:+.2f}, p={res_macer['perm_p']}) | True Herb Precision={res_macer['exact_herb_title_precision_when_in_line12_pct']}%")
    print(f"  MS 408 Raw   : {res_ms_raw['obs_top_tfidf_in_line12_pct']}% vs null {res_ms_raw['null_line_shuffle_mean_pct']}% (z={res_ms_raw['z_score']:+.2f}, p={res_ms_raw['perm_p']})")
    print(f"  MS 408 Peeled: {res_ms_peel['obs_top_tfidf_in_line12_pct']}% vs null {res_ms_peel['null_line_shuffle_mean_pct']}% (z={res_ms_peel['z_score']:+.2f}, p={res_ms_peel['perm_p']}) | Bridges={len(bridge_candidates)}")
    return res


if __name__ == "__main__":
    run_exp222()
