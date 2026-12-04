#!/usr/bin/env python3
"""
Exp434: Testing Exp433's Role-Inversion Hypothesis — Open-Class Content Word vs. Closed-Class
Function Word Audit of (PROC_QO, PROC_EDY, PROC_EY, MAT) vs. Authentic Latin Apicius Roles.

In natural languages:
  - Content Nouns / Objects = OPEN CLASS (high TTR@500, high Shannon H, high Folio MI / topic-bound)
  - Prepositions / Linkers  = CLOSED CLASS (low TTR@500, low Shannon H, low Folio MI / flat across pages)

Measures sample-size-matched (200x bootstrap at N=500 tokens):
  1. TTR@500 (unique word types per 500 tokens) & Word Entropy H (bits)
  2. Folio-Specificity: Mutual Information I(word; folio) on top-500 tokens & mean IDF across folios
  3. Direct positive-control benchmark on Authentic Latin Apicius (NOUN_ING vs VERB_IMP vs PREP_CONJ)!
"""
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots
from exp433_q20_microsyntax_vs_medieval_latin_apicius_word_order import _lat_role

OUT_JSON = ROOT / "results" / "exp434_qo_vs_edy_vs_mat_lexical_openness_and_folio_specificity.json"
MS_NAMES = ["PROC_QO", "PROC_EDY", "PROC_EY", "MAT"]
LAT_NAMES = ["LAT_PREP_CONJ", "LAT_VERB_IMP", "LAT_MOD_ADV", "LAT_NOUN_ING"]


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _entropy_bits(words: list[str]) -> float:
    c = Counter(words)
    n = len(words)
    if n == 0:
        return 0.0
    return float(-sum((v / n) * math.log2(v / n) for v in c.values()))


def _mi_word_doc(pairs: list[tuple[str, str]]) -> float:
    """Empirical mutual information I(word; doc) in bits."""
    n = len(pairs)
    if n == 0:
        return 0.0
    cw = Counter(w for w, _ in pairs)
    cd = Counter(d for _, d in pairs)
    cwd = Counter(pairs)
    mi = 0.0
    for (w, d), v in cwd.items():
        mi += (v / n) * math.log2((v * n) / (cw[w] * cd[d]))
    return float(mi)


def _boot_stats(pairs: list[tuple[str, str]], n_sample: int = 500, n_boot: int = 200, seed: int = 434) -> dict:
    rng = random.Random(seed)
    n_tot = len(pairs)
    k = min(n_sample, n_tot)
    ttrs, ents, mis = [], [], []
    for _ in range(n_boot):
        sub = [pairs[rng.randrange(n_tot)] for _ in range(k)]
        ws = [w for w, _ in sub]
        ttrs.append(len(set(ws)) / k)
        ents.append(_entropy_bits(ws))
        mis.append(_mi_word_doc(sub))
    # Mean IDF across documents
    docs = set(d for _, d in pairs)
    n_docs = max(len(docs), 1)
    df = defaultdict(set)
    for w, d in pairs:
        df[w].add(d)
    idfs = [math.log2(n_docs / len(df[w])) for w, _ in pairs]
    return {
        "n_tokens_total": n_tot,
        "n_unique_types_total": len(set(w for w, _ in pairs)),
        "ttr_at_500_mean": round(float(np.mean(ttrs)), 4),
        "ttr_at_500_sd": round(float(np.std(ttrs)), 4),
        "entropy_bits_500_mean": round(float(np.mean(ents)), 3),
        "folio_mi_bits_500_mean": round(float(np.mean(mis)), 4),
        "mean_token_idf_bits": round(float(np.mean(idfs)), 3),
        "_ttrs": ttrs,
        "_mis": mis,
    }


def run_exp434() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    lf_set = set()
    ms_pairs = {i: [] for i in range(4)}
    for ln in lines_obj:
        fn = _fnum(ln.folio)
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        if 88 <= fn <= 102 and "Lf" in lt:
            lf_set.update(ws)
        elif "P" in lt and str(ln.language) == "B":
            for w in ws:
                p, g, v, rf, s = _extract_5slots(w, sub_map)
                if p == "P:qo":
                    ch = 0
                elif s == "S:edy":
                    ch = 1
                elif s == "S:ey":
                    ch = 2
                elif (w in lf_set) or s in ("S:ar", "S:al"):
                    ch = 3
                else:
                    continue
                ms_pairs[ch].append((w, ln.folio))

    # Authentic Latin Apicius positive control (chunked into 30 pseudo-folios matching Currier-B folio count)
    lat_db = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    apic_w = [w.lower() for w in lat_db["corpora"]["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha()]
    chunk = max(len(apic_w) // 30, 1)
    lat_pairs = {i: [] for i in range(4)}
    for idx, w in enumerate(apic_w):
        r = _lat_role(w)
        if r < 4:
            lat_pairs[r].append((w, f"ap{idx // chunk}"))

    ms_stats = {}
    raw_ms = {}
    for i, name in enumerate(MS_NAMES):
        st = _boot_stats(ms_pairs[i], n_sample=500, n_boot=200, seed=4340 + i)
        raw_ms[name] = st
        ms_stats[name] = {k: v for k, v in st.items() if not k.startswith("_")}

    lat_stats = {}
    for i, name in enumerate(LAT_NAMES):
        if len(lat_pairs[i]) < 50:
            continue
        st = _boot_stats(lat_pairs[i], n_sample=min(500, len(lat_pairs[i])), n_boot=200, seed=4350 + i)
        lat_stats[name] = {k: v for k, v in st.items() if not k.startswith("_")}

    # Direct statistical comparisons on MS 408
    _, p_ttr_mat_vs_qo = mannwhitneyu(raw_ms["MAT"]["_ttrs"], raw_ms["PROC_QO"]["_ttrs"], alternative="two-sided")
    _, p_ttr_qo_vs_edy = mannwhitneyu(raw_ms["PROC_QO"]["_ttrs"], raw_ms["PROC_EDY"]["_ttrs"], alternative="two-sided")
    _, p_ttr_ey_vs_edy = mannwhitneyu(raw_ms["PROC_EY"]["_ttrs"], raw_ms["PROC_EDY"]["_ttrs"], alternative="two-sided")

    ranked_openness = sorted(MS_NAMES, key=lambda n: ms_stats[n]["ttr_at_500_mean"], reverse=True)

    result = {
        "experiment": "Exp434",
        "ms408_currierB_4channels": ms_stats,
        "ms408_openness_ranking_most_to_least_open": ranked_openness,
        "ms408_pairwise_ttr500_mw_p": {
            "MAT_vs_PROC_QO": float(f"{p_ttr_mat_vs_qo:.3e}"),
            "PROC_QO_vs_PROC_EDY": float(f"{p_ttr_qo_vs_edy:.3e}"),
            "PROC_EY_vs_PROC_EDY": float(f"{p_ttr_ey_vs_edy:.3e}"),
        },
        "apicius_latin_positive_control": lat_stats,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp434 (Lexical Openness & Folio Specificity: Content vs Function Class) saved to {OUT_JSON}")
    print("  MS408 Currier-B (N=500 bootstrap):")
    for n in ranked_openness:
        s = ms_stats[n]
        print(f"    {n:10s}: TTR@500={s['ttr_at_500_mean']:.3f} | H={s['entropy_bits_500_mean']:.2f}b | FolioMI={s['folio_mi_bits_500_mean']:.3f}b | IDF={s['mean_token_idf_bits']:.2f}b (types={s['n_unique_types_total']}/{s['n_tokens_total']})")
    print("  Apicius Latin Positive Control:")
    for n, s in lat_stats.items():
        print(f"    {n:14s}: TTR@500={s['ttr_at_500_mean']:.3f} | H={s['entropy_bits_500_mean']:.2f}b | IDF={s['mean_token_idf_bits']:.2f}b")
    return result


if __name__ == "__main__":
    run_exp434()
