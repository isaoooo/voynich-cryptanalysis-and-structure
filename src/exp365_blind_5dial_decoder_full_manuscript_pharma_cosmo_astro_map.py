#!/usr/bin/env python3
"""
Exp365: Deploying the Frozen 5-Dial Compositional Decoder Across ALL Unmapped Sections of MS 408
(Pharma `f88r..f102v`, Cosmology/Rosettes, Astronomy `f67..f70` & Herbal-B)!

Uses Exp361's strictly additive 5-Dial Naive Bayes decoder (trained ONLY on Herbal-A, Balneo,
Q20 Recipes, and Zodiac Pre/Post-Solstice) to project every remaining unmapped folio of MS 408
into TWO verified coordinate systems simultaneously:
  1. Part A — 3-Domain Structural Assignment (`Herbal-A` vs. `Balneo` vs. `Q20-Recipes`) for
     every Pharma, Cosmology, Astronomy, and Herbal-B folio (strictly out-of-domain blind!).
     Tests whether Currier-A Pharma maps cleanly onto Herbal-A while Currier-B Herbal-B &
     Cosmology map cleanly onto Q20-Recipes / Balneo!
  2. Part B — Zodiac Solstice Polarity Projection (`Pre-Solstice V:a` vs. `Post-Solstice V:e`)
     across ALL sections of MS 408 (Pharma, Cosmo, Astro, Herbal-A, Herbal-B, Balneo, Q20),
     ranking every manuscript section on the verified Zodiac Pre-vs-Post axis!
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, kruskal, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots
from exp326_marginal_month_names_and_f116v_anchor_5slot_bridge import ZODIAC_CALENDAR

OUT_JSON = ROOT / "results" / "exp365_blind_5dial_decoder_full_manuscript_pharma_cosmo_astro_map.json"


def _train_5dial_nb(samples: list[tuple[tuple[str, ...], str]]) -> dict:
    cls_counts = Counter()
    dial_counts: dict[str, list[Counter]] = defaultdict(lambda: [Counter() for _ in range(5)])
    vocab_per_dial = [set() for _ in range(5)]
    for tup, cls in samples:
        cls_counts[cls] += 1
        for i in range(5):
            dial_counts[cls][i][tup[i]] += 1
            vocab_per_dial[i].add(tup[i])
    return {"cls_counts": cls_counts, "dial_counts": dial_counts, "vocab_sizes": [len(v) for v in vocab_per_dial]}


def _log_prob_5dial(nb: dict, tup: tuple[str, ...], cls: str) -> float:
    tot_c = nb["cls_counts"][cls]
    lp = 0.0
    for i in range(5):
        vsz = max(nb["vocab_sizes"][i], 1)
        c = nb["dial_counts"][cls][i][tup[i]]
        lp += math.log((c + 1.0) / (tot_c + vsz))
    return lp


def run_exp365() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    pre_folios = {"f70v2", "f70v1", "f71r", "f71v", "f72r1", "f72r2", "f72r3"}

    dom_train = []
    zod_train = []
    unmapped_folios: dict[str, list[tuple[str, ...]]] = defaultdict(list)
    unmapped_meta: dict[str, dict] = {}
    all_sec_tups: dict[str, dict[str, list[tuple[str, ...]]]] = defaultdict(lambda: defaultdict(list))

    for ln in lines_obj:
        loc = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        f = ln.folio
        m = fmeta.get(f, {})
        sec = m.get("I", "?")
        lang = m.get("L", "?")
        tups = [_extract_5slots(w, sub_map) for w in ws]

        if f in ZODIAC_CALENDAR and "L" in loc:
            cls = "Pre" if f in pre_folios else "Post"
            for tup in tups:
                zod_train.append((tup, cls))

        if "P" in loc or (sec in ("A", "C", "P") and ("P" in loc or "C" in loc)):
            if sec == "H" and lang == "A" and "P" in loc:
                for tup in tups:
                    dom_train.append((tup, "Herbal-A"))
                all_sec_tups["Herbal-A"][f].extend(tups)
            elif sec == "B" and "P" in loc:
                for tup in tups:
                    dom_train.append((tup, "Balneo"))
                all_sec_tups["Balneo"][f].extend(tups)
            elif sec == "S" and str(ln.quire) == "T" and "P" in loc:
                for tup in tups:
                    dom_train.append((tup, "Q20-Recipes"))
                all_sec_tups["Q20-Recipes"][f].extend(tups)
            elif sec in ("P", "C", "A") or (sec == "H" and lang == "B"):
                skey = "Pharma" if sec == "P" else ("Cosmo" if sec == "C" else ("Astro" if sec == "A" else "Herbal-B"))
                unmapped_folios[f].extend(tups)
                unmapped_meta[f] = {"section": skey, "currier_lang": lang, "hand": m.get("H", "?")}
                all_sec_tups[skey][f].extend(tups)

    nb_dom = _train_5dial_nb(dom_train)
    nb_zod = _train_5dial_nb(zod_train)

    # Project every unmapped folio (>= 20 tokens)
    sec_assign = defaultdict(Counter)
    folio_rows = []
    for f in sorted(unmapped_folios):
        tups = unmapped_folios[f]
        if len(tups) < 20:
            continue
        scores = {c: sum(_log_prob_5dial(nb_dom, tup, c) for tup in tups) / len(tups) for c in ("Herbal-A", "Balneo", "Q20-Recipes")}
        pred = max(scores, key=scores.get)
        zod_llr = float(np.mean([_log_prob_5dial(nb_zod, tup, "Pre") - _log_prob_5dial(nb_zod, tup, "Post") for tup in tups]))
        meta = unmapped_meta[f]
        sec_assign[meta["section"]][pred] += 1
        folio_rows.append({
            "folio": f,
            "section": meta["section"],
            "currier_lang": meta["currier_lang"],
            "n_tokens": len(tups),
            "predicted_3domain": pred,
            "zodiac_pre_minus_post_llr": round(zod_llr, 4),
        })

    # Test Currier-A vs Currier-B alignment of unmapped folios (A -> Herbal-A vs B -> Q20/Balneo)
    a_ha = sum(1 for r in folio_rows if r["currier_lang"] == "A" and r["predicted_3domain"] == "Herbal-A")
    a_non = sum(1 for r in folio_rows if r["currier_lang"] == "A" and r["predicted_3domain"] != "Herbal-A")
    b_ha = sum(1 for r in folio_rows if r["currier_lang"] == "B" and r["predicted_3domain"] == "Herbal-A")
    b_non = sum(1 for r in folio_rows if r["currier_lang"] == "B" and r["predicted_3domain"] != "Herbal-A")
    or_ab, p_ab = fisher_exact([[a_ha, a_non], [b_ha, b_non]])

    # Part B: Zodiac Pre-vs-Post LLR across ALL 7 manuscript sections (folio-level)
    sec_zod_scores = {}
    kw_groups = []
    for skey in ("Herbal-A", "Pharma", "Astro", "Cosmo", "Herbal-B", "Q20-Recipes", "Balneo"):
        fscores = []
        for f, tups in sorted(all_sec_tups[skey].items()):
            if len(tups) < 20:
                continue
            fscores.append(float(np.mean([_log_prob_5dial(nb_zod, tup, "Pre") - _log_prob_5dial(nb_zod, tup, "Post") for tup in tups])))
        if fscores:
            sec_zod_scores[skey] = {
                "n_folios": len(fscores),
                "mean_pre_minus_post_llr": round(float(np.mean(fscores)), 4),
                "median_pre_minus_post_llr": round(float(np.median(fscores)), 4),
            }
            kw_groups.append(fscores)
    kw_stat, kw_p = kruskal(*kw_groups)

    # Direct Pharma vs Balneo & Herbal-A vs Balneo on Zodiac Solstice Polarity LLR
    ph_sc = [r["zodiac_pre_minus_post_llr"] for r in folio_rows if r["section"] == "Pharma"]
    bal_sc = [
        float(np.mean([_log_prob_5dial(nb_zod, tup, "Pre") - _log_prob_5dial(nb_zod, tup, "Post") for tup in tups]))
        for f, tups in all_sec_tups["Balneo"].items() if len(tups) >= 20
    ]
    _, p_ph_gt_bal = mannwhitneyu(ph_sc, bal_sc, alternative="greater")

    result = {
        "experiment": "Exp365",
        "partA_unmapped_sections_blind_3domain_projection": {
            "n_unmapped_folios_projected": len(folio_rows),
            "assignment_by_section": {k: dict(v) for k, v in sec_assign.items()},
            "currierA_to_HerbalA_vs_currierB_to_BQ20": {
                "A_to_HerbalA": f"{a_ha}/{a_ha + a_non}",
                "B_to_Balneo_or_Q20": f"{b_non}/{b_ha + b_non}",
                "odds_ratio": round(float(or_ab), 2) if np.isfinite(or_ab) else 999.0,
                "fisher_p": float(p_ab),
            },
        },
        "partB_7section_zodiac_solstice_polarity_map": {
            "kruskal_stat": round(float(kw_stat), 2),
            "kruskal_p": float(kw_p),
            "pharma_warmer_than_balneo_mw_p": float(p_ph_gt_bal),
            "sections_ranked_warm_to_cold": sorted(
                [{"section": k, **v} for k, v in sec_zod_scores.items()],
                key=lambda x: x["mean_pre_minus_post_llr"],
                reverse=True,
            ),
        },
        "unmapped_folio_projections": folio_rows,
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp365 saved to {OUT_JSON} (n_unmapped={len(folio_rows)})")
    for s, c in sec_assign.items():
        print(f"  Unmapped {s:10s}: {dict(c)}")
    print(f"  Currier A->HerbalA ({a_ha}/{a_ha+a_non}) vs B->Balneo/Q20 ({b_non}/{b_ha+b_non}): Fisher p={p_ab:.3e}")
    print(f"  7-Section Zodiac Solstice Polarity (KW={kw_stat:.2f}, p={kw_p:.2e}; Pharma > Balneo p={p_ph_gt_bal:.3e}):")
    for row in result["partB_7section_zodiac_solstice_polarity_map"]["sections_ranked_warm_to_cold"]:
        print(f"    {row['section']:12s} (n={row['n_folios']:2d}f): Pre-Post LLR = {row['mean_pre_minus_post_llr']:+.4f}")
    return result


if __name__ == "__main__":
    run_exp365()
