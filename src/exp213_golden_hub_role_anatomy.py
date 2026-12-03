#!/usr/bin/env python3
"""
Exp213 (Plan B): Syntactic & Functional-Role Anatomy of MS 408's Top-3 Golden PMI-Hubs
(`os`, `ho`, `eeo`) vs. Medieval Latin Pharmacopoeia Anchors (Macer Floridus & Apicius).

Profiles each Golden PMI-Hub across 5 structural/distributional axes:
  1. Mean relative line slot (0..1)
  2. Line-initial rate (pos == 0)
  3. Line-final rate (pos == L-1)
  4. Paragraph-opening (@P0) enrichment
  5. Morph-paradigm productivity (distinct surface forms per 100 tokens)

Compares directly against the Top-30 high-frequency pharmaceutical & functional anchors in
Medieval Latin (Macer Floridus + Apicius) to identify closest structural-role counterparts
(explicitly labeled as structural counterparts, NOT claimed historical translations!).
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core

OUT_JSON = ROOT / "results" / "exp213_golden_hub_role_anatomy.json"


def _profile_ms408_cores(target_cores: list[str]) -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    slots: dict[str, list[float]] = defaultdict(list)
    init_c = Counter()
    fin_c = Counter()
    p0_c = Counter()
    tot_c = Counter()
    forms: dict[str, set[str]] = defaultdict(set)
    tot_all = 0
    tot_p0 = 0

    for ln in lines_obj:
        if ln.locus_class != "P":
            continue
        toks = [t.word for t in ln.tokens if t.word.isalpha() and len(t.word) >= 3]
        L = len(toks)
        if L < 3:
            continue
        for j, w in enumerate(toks):
            c = _peel_voynich_core(w)
            tot_all += 1
            if ln.is_para_start_line:
                tot_p0 += 1
            if c in target_cores:
                tot_c[c] += 1
                slots[c].append(j / max(L - 1, 1))
                forms[c].add(w)
                if j == 0:
                    init_c[c] += 1
                if j == L - 1:
                    fin_c[c] += 1
                if ln.is_para_start_line:
                    p0_c[c] += 1

    base_p0 = tot_p0 / max(tot_all, 1)
    out = {}
    for c in target_cores:
        n = max(tot_c[c], 1)
        out[c] = {
            "n_tokens": tot_c[c],
            "mean_slot": round(float(np.mean(slots[c])) if slots[c] else 0.5, 3),
            "line_init_pct": round(100.0 * init_c[c] / n, 2),
            "line_final_pct": round(100.0 * fin_c[c] / n, 2),
            "p0_enrich": round((p0_c[c] / n) / max(base_p0, 1e-6), 3),
            "forms_per_100tok": round(100.0 * len(forms[c]) / n, 2),
        }
    return out


def _profile_latin_anchors() -> dict:
    med_lat = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    txt = str(med_lat["Macer_Floridus_DeViribusHerbarum_11c"]) + "\n" + str(med_lat["Apicius_DeReCoquinaria_LibriI_III"])
    lines = [re.findall(r"[a-z]+", ln.lower()) for ln in txt.splitlines()]
    lines = [w for w in lines if len(w) >= 3]
    if len(lines) < 50:
        ws = re.findall(r"[a-z]+", txt.lower())
        lines = [ws[i:i + 8] for i in range(0, len(ws) - 8, 8)]

    # Group by 4-char Latin stem prefix to measure inflectional forms per 100 tokens!
    cnt = Counter(w[:4] for ln in lines for w in ln if len(w) >= 3)
    top30 = [s for s, _ in cnt.most_common(35)]
    slots: dict[str, list[float]] = defaultdict(list)
    init_c, fin_c, tot_c = Counter(), Counter(), Counter()
    forms: dict[str, set[str]] = defaultdict(set)
    ex_form: dict[str, Counter] = defaultdict(Counter)

    for ln in lines:
        L = len(ln)
        for j, w in enumerate(ln):
            if len(w) < 3:
                continue
            st = w[:4]
            if st in top30:
                tot_c[st] += 1
                slots[st].append(j / max(L - 1, 1))
                forms[st].add(w)
                ex_form[st][w] += 1
                if j == 0:
                    init_c[st] += 1
                if j == L - 1:
                    fin_c[st] += 1

    out = {}
    for st in top30:
        n = max(tot_c[st], 1)
        rep = ex_form[st].most_common(1)[0][0]
        out[rep] = {
            "stem4": st,
            "n_tokens": tot_c[st],
            "mean_slot": round(float(np.mean(slots[st])), 3),
            "line_init_pct": round(100.0 * init_c[st] / n, 2),
            "line_final_pct": round(100.0 * fin_c[st] / n, 2),
            "forms_per_100tok": round(100.0 * len(forms[st]) / n, 2),
        }
    return out


def run_exp213() -> dict:
    d210 = json.loads((ROOT / "results/exp210_golden_pmi_hub_top15_dossier.json").read_text(encoding="utf-8"))
    top5_hubs = [x["peeled_core"] for x in d210["top15_golden_pmi_hubs"][:5]]
    ms_prof = _profile_ms408_cores(top5_hubs)
    lat_prof = _profile_latin_anchors()

    # Standardize 4-dim vector [mean_slot, line_init_pct, line_final_pct, forms_per_100tok]
    keys_lat = list(lat_prof.keys())
    M_lat = np.array([[lat_prof[k]["mean_slot"], lat_prof[k]["line_init_pct"], lat_prof[k]["line_final_pct"], lat_prof[k]["forms_per_100tok"]] for k in keys_lat])
    mu, sd = M_lat.mean(axis=0), M_lat.std(axis=0) + 1e-8
    M_lat_z = (M_lat - mu) / sd

    matches = {}
    for c in top5_hubs:
        v = np.array([ms_prof[c]["mean_slot"], ms_prof[c]["line_init_pct"], ms_prof[c]["line_final_pct"], ms_prof[c]["forms_per_100tok"]])
        vz = (v - mu) / sd
        dists = np.linalg.norm(M_lat_z - vz[None, :], axis=1)
        ord_i = np.argsort(dists)[:3]
        matches[c] = {
            "ms408_profile": ms_prof[c],
            "top3_latin_structural_counterparts": [
                {"latin_word": keys_lat[i], "role_distance": round(float(dists[i]), 3), "latin_slot": lat_prof[keys_lat[i]]["mean_slot"]}
                for i in ord_i
            ],
        }

    res = {
        "experiment": "Exp213_Golden_PMI_Hub_Functional_Role_Anatomy",
        "top5_golden_hub_profiles_and_latin_counterparts": matches,
        "headline_metrics": {
            "os_mean_slot": ms_prof["os"]["mean_slot"],
            "os_p0_enrich": ms_prof["os"]["p0_enrich"],
            "ho_mean_slot": ms_prof["ho"]["mean_slot"],
            "ho_p0_enrich": ms_prof["ho"]["p0_enrich"],
            "eeo_mean_slot": ms_prof["eeo"]["mean_slot"],
            "eeo_p0_enrich": ms_prof["eeo"]["p0_enrich"],
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Exp213 saved -> {OUT_JSON.name}")
    print(json.dumps(res["headline_metrics"], indent=2))
    return res


if __name__ == "__main__":
    run_exp213()
