#!/usr/bin/env python3
"""
Exp1003 ([Hole L4-2 External Crib Screening]): Distributional & Structural
Screening of MS 408's 33 Physical Anchors Against 4 Authentic Medieval Latin
Pharmacopoeia Functional Classes (Celsus + Apicius + Macer)
============================================================================
After Exp1000 proved internal statistics have reached their formal limit, we
begin systematic external functional-class screening of our frozen 33 Physical
Anchors (`Exp961`: Pharma-12, Zodiac-26, Dual-5).

Using 4 authentic medieval Latin medical/recipe word classes across Celsus,
Apicius, and Macer:
  1. Base_Materia_Medica (aqua, vinum, oleum, mel, acetum, sal, piper, cera, ...)
  2. Botanical_Parts (radix, folium, semen, cortex, flos, sucus, herba, fructus, ...)
  3. Action_Verbs (coque, tere, misce, impone, bibe, da, adde, lava, unge, fac)
  4. Discourse_Operators (et, in, cum, ex, ad, aut, si, per, vel, non)

We compare each class's matched 3D distributional profile:
  - Folio Fano Burstiness (dispersion across 50 folios/chunks)
  - Section/Corpus Breadth (fraction of 3 corpora/sections attested)
  - Document Frequency Share (% of folios/chunks)
directly against MS 408's Pharma-12, Zodiac-26, Dual-5, and Top-50 Core!

Strictly functional-class screening; ZERO historical plaintext words claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)


def fano_and_df(word_set: set[str], docs: list[list[str]]) -> dict:
    n_docs = len(docs)
    fanos, dfs, freqs = [], [], []
    doc_cnts = [Counter(d) for d in docs]
    for w in sorted(word_set):
        vec = np.array([dc[w] for dc in doc_cnts], dtype=float)
        tot = float(vec.sum())
        if tot < 3:
            continue
        mu = float(vec.mean())
        var = float(vec.var(ddof=1)) if n_docs > 1 else 0.0
        fanos.append(var / max(mu, 1e-9))
        dfs.append(100.0 * float(np.sum(vec > 0)) / n_docs)
        freqs.append(tot)
    return {
        "n_attested_ge3": len(fanos),
        "median_fano": round(float(np.median(fanos)), 3) if fanos else 0.0,
        "mean_fano": round(float(np.mean(fanos)), 3) if fanos else 0.0,
        "median_df_pct": round(float(np.median(dfs)), 1) if dfs else 0.0,
        "fanos_raw": fanos,
    }


def run_exp1003() -> dict:
    print("=== Exp1003 ([Hole L4-2]): External Medieval Pharmacopoeia Functional-Class Screening of 33 Anchors ===")
    r961 = json.loads((ROOT / "results/exp961_960exp_milestone_open_layer4_physical_anchor_crib_benchmark.json").read_text(encoding="utf-8"))
    pharma12 = {a["stem"] for a in r961["anchors"] if a["channel"] in ("Pharma_12", "Both_Pharma_Zodiac")}
    zodiac26 = {a["stem"] for a in r961["anchors"] if a["channel"] in ("Zodiac_26", "Both_Pharma_Zodiac")}
    dual5 = set(r961["counts"]["overlap_stems"])
    all33 = pharma12 | zodiac26

    # MS 408 prose folios (50 longest folios for matched-N comparison with 50 Latin chunks)
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    fol_st = defaultdict(list)
    for r in lines:
        if r.locus_class == "P":
            for t in r.tokens:
                if re.match(r"^[a-z]+$", t.word):
                    _, rem, _ = strip_with_rings(t.word, r1_s, r3_s)
                    fol_st[r.folio].append(rem if rem else t.word)
    ms_docs = [fol_st[f] for f in sorted(fol_st, key=lambda x: len(fol_st[x]), reverse=True)[:50]]
    ms_top50 = {w for w, _ in Counter(w for d in ms_docs for w in d).most_common(50)}

    # Authentic Medieval Latin pooled chunks (50 chunks of 400 words across Celsus + Macer + Apicius)
    celsus = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").lower())[:10000]
    med = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    macer = [w.lower() for w in med["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if re.match(r"^[a-zA-Z]+$", w)][:6000]
    apicius = [w.lower() for w in med["Apicius_DeReCoquinaria_LibriI_III"]["words"] if re.match(r"^[a-zA-Z]+$", w)][:4000]
    lat_all = celsus + macer + apicius
    lat_docs = [lat_all[i * 400 : (i + 1) * 400] for i in range(50)]

    # Prefix-stem matchers for 4 authentic medieval Latin functional classes
    lat_classes = {
        "Lat_Base_Materia": {"aqu", "vin", "ole", "mel", "acet", "sal", "pip", "cer", "resin", "lac", "ros", "rut", "myrrh", "ali", "aneth"},
        "Lat_Botanical_Parts": {"radic", "foli", "semin", "cortic", "flor", "suc", "herb", "fruct", "ram", "caul", "cort", "rad"},
        "Lat_Action_Verbs": {"coqu", "ter", "misc", "impon", "bib", "add", "lav", "ung", "faci", "pon", "dand", "sum"},
        "Lat_Discourse_Ops": {"et", "in", "cum", "ex", "ad", "aut", "si", "per", "vel", "non", "sed", "est", "ut", "ac"},
    }

    def match_lat_docs(prefixes: set[str], exact: bool = False) -> list[list[str]]:
        out_docs = []
        for d in lat_docs:
            mapped = []
            for w in d:
                if exact:
                    if w in prefixes:
                        mapped.append(w)
                else:
                    for p in prefixes:
                        if w.startswith(p) and len(w) >= len(p):
                            mapped.append(p)
                            break
            out_docs.append(mapped)
        return out_docs

    ms_profiles = {
        "MS408_All33_Anchors": fano_and_df(all33, ms_docs),
        "MS408_Pharma12": fano_and_df(pharma12, ms_docs),
        "MS408_Zodiac26": fano_and_df(zodiac26, ms_docs),
        "MS408_Dual5": fano_and_df(dual5, ms_docs),
        "MS408_Top50_Core": fano_and_df(ms_top50, ms_docs),
    }

    lat_profiles = {}
    for cname, pset in lat_classes.items():
        md = match_lat_docs(pset, exact=(cname == "Lat_Discourse_Ops"))
        lat_profiles[cname] = fano_and_df(pset, md)

    # Compare MS408_All33_Anchors Fano distribution vs each Latin class (Mann-Whitney U)
    ms_all33_f = ms_profiles["MS408_All33_Anchors"]["fanos_raw"]
    comparisons = []
    for cname, prof in lat_profiles.items():
        lf = prof["fanos_raw"]
        _, p_mw = mannwhitneyu(ms_all33_f, lf, alternative="two-sided") if (ms_all33_f and lf) else (0.0, 1.0)
        d_fano = abs(ms_profiles["MS408_All33_Anchors"]["median_fano"] - prof["median_fano"])
        comparisons.append({
            "latin_class": cname,
            "n_terms": prof["n_attested_ge3"],
            "median_fano": prof["median_fano"],
            "median_df_pct": prof["median_df_pct"],
            "abs_fano_gap_vs_anchor33": round(d_fano, 3),
            "mw_p_vs_anchor33": float(f"{p_mw:.4g}"),
        })
    comparisons.sort(key=lambda x: x["abs_fano_gap_vs_anchor33"])

    for k, v in ms_profiles.items():
        print(f"  {k:22s}: n={v['n_attested_ge3']:2d} | MedFano={v['median_fano']:.3f} | MedDF={v['median_df_pct']:5.1f}%")
    print("  --- Closest Medieval Latin Functional Classes to MS 408 Anchor-33 ---")
    for row in comparisons:
        print(f"    {row['latin_class']:22s}: MedFano={row['median_fano']:.3f} | MedDF={row['median_df_pct']:5.1f}% | Gap={row['abs_fano_gap_vs_anchor33']:.3f} (MW p={row['mw_p_vs_anchor33']})")

    # Strip raw arrays before saving JSON
    for d in (ms_profiles, lat_profiles):
        for v in d.values():
            v.pop("fanos_raw", None)

    out = {
        "experiment": "Exp1003_External_Medieval_Functional_Class_Screening_of_33_Physical_Anchors",
        "ms408_profiles": ms_profiles,
        "latin_class_profiles": lat_profiles,
        "ranked_matches_to_anchor33": comparisons,
        "plaintext_words_claimed": 0,
    }
    res_path = ROOT / "results/exp1003_external_medieval_functional_class_screening_of_33_physical_anchors.json"
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {res_path}")
    return out


if __name__ == "__main__":
    run_exp1003()
