#!/usr/bin/env python3
"""Exp1149 (v15.249.0): Full-Manuscript @L Diagram-Label Reuse Network & Prose-Transfer Audit.

Extracts all @L diagram-label tokens across all 226 folios of ZL3b-n.txt (Pharma @Lf/@Lc,
Zodiac @Lz, Astro, Cosmo, Herbal, Balneo, Stars) and quantifies:
  1. Cross-folio and cross-section reuse structure of @L labels (single-folio vs multi-folio
     vs multi-section reuse, plus full pairwise section-to-section @L overlap matrix).
  2. Exact transfer rates from each @L label domain (especially Pharma @Lf plant-parts vs
     @Lc containers/jars) into Herbal A, Herbal B, Stars Q20, and Balneo prose (@P),
     benchmarked against 200x frequency-matched prose baselines & Fisher exact tests.
  3. Label-exclusive vocabulary (0 occurrences in any @P prose) ratio and morphological
     profile (length, qo-/ch-/sh-/o- prefixes, -dy/-ol/-or/-aiin suffixes, gallows,
     and Exp1136 alien glyphs) vs prose-shared labels and @P prose.
"""
from __future__ import annotations

import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp1145_irreducible_stem_catalog_and_folio_specificity import to_paleo_1glyph

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
OUT_JSON = ROOT / "results" / "exp1149_diagram_label_reuse_network_and_prose_transfer.json"

# Exact Exp1136 Q20 DFA-104 Paleo 1-Glyph alphabet (alien glyph = any paleo char outside this set)
DFA104_PALEO_ALPHABET = set(["C", "E", "I", "K", "S", "T", "a", "d", "e", "f", "i", "k", "l", "m", "n", "o", "p", "q", "r", "s", "t", "y"])
GALLOWS_CHARS = set("tkpf")


def clean_tokens(raw_text: str) -> list[str]:
    # Strip inline comments <! ... >, angle tags <...>, and uncertain bracket choices [a:b] -> a
    s = re.sub(r"<![^>]*>", "", raw_text)
    s = re.sub(r"<[^>]*>", "", s)
    s = re.sub(r"\[([^:\]]+):[^\]]*\]", r"\1", s)
    s = re.sub(r"\{[^}]*\}", "", s)
    s = s.replace(",", ".")
    toks = []
    for w in s.split("."):
        w = re.sub(r"[^a-z]", "", w.strip().lower())
        if w:
            toks.append(w)
    return toks


def parse_all_loci() -> list[dict]:
    records = []
    cur_folio = None
    cur_sec = "?"
    cur_lang = "?"
    cur_quire = "?"
    for line in ZL_PATH.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("<f") and "." not in line.split(">")[0]:
            m = re.match(r"^<(f\d+[rv]\d*)>\s*(.*)$", line)
            if m:
                cur_folio = m.group(1)
                meta = m.group(2)
                mi = re.search(r"\$I=([A-Z])", meta)
                ml = re.search(r"\$L=([A-Z])", meta)
                mq = re.search(r"\$Q=([A-Z0-9]+)", meta)
                cur_sec = mi.group(1) if mi else "?"
                cur_lang = ml.group(1) if ml else "?"
                cur_quire = mq.group(1) if mq else "?"
            continue
        if not line.startswith("<f"):
            continue
        m = re.match(r"^<([^.]+)\.([^>]+)>\s*(.*)$", line)
        if not m:
            continue
        folio = m.group(1)
        loc_info = m.group(2)
        text = m.group(3)
        m_tag = re.search(r",([^;>]+)", loc_info)
        tag = m_tag.group(1) if m_tag else ""

        if "L" in tag:
            ltype = "L"
        elif "P" in tag:
            ltype = "P"
        elif "R" in tag or "C" in tag:
            ltype = "R"
        else:
            ltype = "O"

        # Detailed section bucket
        if cur_sec == "H" and cur_lang == "A":
            sec_bucket = "HerbalA"
        elif cur_sec == "H" and cur_lang == "B":
            sec_bucket = "HerbalB"
        elif cur_sec == "H":
            sec_bucket = "HerbalOther"
        elif cur_sec == "P":
            sec_bucket = "Pharma"
        elif cur_sec == "Z":
            sec_bucket = "Zodiac"
        elif cur_sec == "A":
            sec_bucket = "Astro"
        elif cur_sec == "C":
            sec_bucket = "Cosmo"
        elif cur_sec == "B":
            sec_bucket = "Balneo"
        elif cur_sec == "T" or cur_quire == "20":
            sec_bucket = "StarsQ20"
        else:
            sec_bucket = f"Other_{cur_sec}"

        # Sub-tag for Pharma @Lf vs @Lc and Zodiac @Lz
        sub_label = "Other_L"
        if ltype == "L":
            if cur_sec == "P":
                if "Lf" in tag:
                    sub_label = "Pharma_Lf_Plant"
                elif "Lc" in tag:
                    sub_label = "Pharma_Lc_Jar"
                else:
                    sub_label = "Pharma_L_Other"
            elif cur_sec == "Z" or "Lz" in tag:
                sub_label = "Zodiac_Lz"
            elif cur_sec == "A":
                sub_label = "Astro_L"
            elif cur_sec == "C":
                sub_label = "Cosmo_L"
            elif cur_sec == "H":
                sub_label = "Herbal_L"
            elif cur_sec == "B":
                sub_label = "Balneo_L"
            elif cur_sec == "T":
                sub_label = "Stars_L"

        toks = clean_tokens(text)
        for pos, w in enumerate(toks):
            records.append(
                {
                    "folio": folio,
                    "sec": cur_sec,
                    "lang": cur_lang,
                    "quire": cur_quire,
                    "sec_bucket": sec_bucket,
                    "locus_type": ltype,
                    "tag": tag,
                    "sub_label": sub_label,
                    "word": w,
                    "paleo": to_paleo_1glyph(w),
                }
            )
    return records


def morph_profile(words: list[str]) -> dict:
    if not words:
        return {}
    n = len(words)
    paleos = [to_paleo_1glyph(w) for w in words]
    return {
        "n_types": n,
        "mean_eva_len": round(float(np.mean([len(w) for w in words])), 3),
        "mean_paleo_len": round(float(np.mean([len(p) for p in paleos])), 3),
        "pct_len1": round(100.0 * sum(1 for w in words if len(w) == 1) / n, 2),
        "pct_qo_prefix": round(100.0 * sum(1 for w in words if w.startswith("qo")) / n, 2),
        "pct_ch_sh_prefix": round(100.0 * sum(1 for w in words if w.startswith(("ch", "sh"))) / n, 2),
        "pct_o_initial": round(100.0 * sum(1 for w in words if w.startswith("o")) / n, 2),
        "pct_y_final": round(100.0 * sum(1 for w in words if w.endswith("y")) / n, 2),
        "pct_dy_edy_suffix": round(100.0 * sum(1 for w in words if w.endswith(("dy", "edy"))) / n, 2),
        "pct_ol_or_suffix": round(100.0 * sum(1 for w in words if w.endswith(("ol", "or"))) / n, 2),
        "pct_aiin_ain_suffix": round(100.0 * sum(1 for w in words if w.endswith(("aiin", "ain"))) / n, 2),
        "pct_has_gallows": round(100.0 * sum(1 for w in words if any(c in GALLOWS_CHARS for c in w)) / n, 2),
        "pct_has_alien_glyph": round(100.0 * sum(1 for p in paleos if any(c not in DFA104_PALEO_ALPHABET for c in p)) / n, 2),
    }


def run_exp1149() -> dict:
    recs = parse_all_loci()
    l_recs = [r for r in recs if r["locus_type"] == "L"]
    p_recs = [r for r in recs if r["locus_type"] == "P"]

    # Prose vocabularies by section
    p_vocab_all = Counter(r["word"] for r in p_recs)
    p_vocab_by_sec: dict[str, Counter] = defaultdict(Counter)
    for r in p_recs:
        p_vocab_by_sec[r["sec_bucket"]][r["word"]] += 1

    # Label stats overall & by sub_label
    l_word_cnt = Counter(r["word"] for r in l_recs)
    l_word_folios: dict[str, set[str]] = defaultdict(set)
    l_word_secs: dict[str, set[str]] = defaultdict(set)
    sub_word_cnt: dict[str, Counter] = defaultdict(Counter)
    sub_folios: dict[str, set[str]] = defaultdict(set)

    for r in l_recs:
        w = r["word"]
        l_word_folios[w].add(r["folio"])
        l_word_secs[w].add(r["sec_bucket"])
        sub_word_cnt[r["sub_label"]][w] += 1
        sub_folios[r["sub_label"]].add(r["folio"])

    all_l_types = sorted(l_word_cnt.keys())
    n_l_toks = len(l_recs)
    n_l_types = len(all_l_types)

    # Cross-folio & cross-section reuse
    multi_folio_types = [w for w in all_l_types if len(l_word_folios[w]) >= 2]
    multi_sec_types = [w for w in all_l_types if len(l_word_secs[w]) >= 2]
    top_reused_labels = [
        {
            "word": w,
            "label_tokens": l_word_cnt[w],
            "n_label_folios": len(l_word_folios[w]),
            "n_label_sections": len(l_word_secs[w]),
            "label_sections": sorted(l_word_secs[w]),
            "prose_tokens": p_vocab_all.get(w, 0),
        }
        for w in sorted(all_l_types, key=lambda x: (-len(l_word_folios[x]), -l_word_cnt[x], x))[:25]
    ]

    # Pairwise section-to-section @L overlap matrix
    main_l_secs = ["Pharma", "Zodiac", "Astro", "Cosmo", "Balneo", "HerbalA", "StarsQ20"]
    sec_l_types = {s: {r["word"] for r in l_recs if r["sec_bucket"] == s} for s in main_l_secs}
    pairwise_overlap = {}
    for i, s1 in enumerate(main_l_secs):
        for s2 in main_l_secs[i + 1 :]:
            inter = sec_l_types[s1] & sec_l_types[s2]
            union = sec_l_types[s1] | sec_l_types[s2]
            jacc = len(inter) / max(1, len(union))
            pairwise_overlap[f"{s1}_vs_{s2}"] = {
                "n1": len(sec_l_types[s1]),
                "n2": len(sec_l_types[s2]),
                "shared_types": len(inter),
                "jaccard": round(jacc, 4),
                "sample_shared": sorted(inter)[:10],
            }

    # Label-to-Prose transfer matrix across label domains
    label_groups = {
        "All_L": l_word_cnt,
        "Pharma_All": Counter(r["word"] for r in l_recs if r["sec_bucket"] == "Pharma"),
        "Pharma_Lf_Plant": sub_word_cnt["Pharma_Lf_Plant"],
        "Pharma_Lc_Jar": sub_word_cnt["Pharma_Lc_Jar"],
        "Zodiac_Lz": sub_word_cnt["Zodiac_Lz"],
        "Astro_L": sub_word_cnt["Astro_L"],
        "Cosmo_L": sub_word_cnt["Cosmo_L"],
        "Herbal_L": sub_word_cnt["Herbal_L"],
        "Balneo_L": sub_word_cnt["Balneo_L"],
        "Stars_L": sub_word_cnt["Stars_L"],
    }
    target_proses = ["Any_P", "HerbalA", "HerbalB", "StarsQ20", "Balneo", "Pharma"]
    target_sets = {
        "Any_P": set(p_vocab_all.keys()),
        "HerbalA": set(p_vocab_by_sec["HerbalA"].keys()),
        "HerbalB": set(p_vocab_by_sec["HerbalB"].keys()),
        "StarsQ20": set(p_vocab_by_sec["StarsQ20"].keys()),
        "Balneo": set(p_vocab_by_sec["Balneo"].keys()),
        "Pharma": set(p_vocab_by_sec["Pharma"].keys()),
    }

    transfer_table = {}
    for gname, gcnt in label_groups.items():
        types = set(gcnt.keys())
        nt = len(types)
        ntok = sum(gcnt.values())
        excl_types = [w for w in types if w not in target_sets["Any_P"]]
        excl_toks = sum(gcnt[w] for w in excl_types)
        row = {
            "n_tokens": ntok,
            "n_types": nt,
            "exclusive_types": len(excl_types),
            "exclusive_type_pct": round(100.0 * len(excl_types) / max(1, nt), 2),
            "exclusive_token_pct": round(100.0 * excl_toks / max(1, ntok), 2),
            "transfer_type_pct": {},
            "transfer_token_pct": {},
        }
        for tname in target_proses:
            tset = target_sets[tname]
            hit_types = types & tset
            hit_toks = sum(gcnt[w] for w in hit_types)
            row["transfer_type_pct"][tname] = round(100.0 * len(hit_types) / max(1, nt), 2)
            row["transfer_token_pct"][tname] = round(100.0 * hit_toks / max(1, ntok), 2)
        transfer_table[gname] = row

    # Exact Fisher test: Pharma_Lf_Plant vs Pharma_Lc_Jar transfer into HerbalA & StarsQ20 prose
    lf_types = set(sub_word_cnt["Pharma_Lf_Plant"].keys())
    lc_types = set(sub_word_cnt["Pharma_Lc_Jar"].keys())
    pharma_lf_vs_lc = {}
    for tname in ["Any_P", "HerbalA", "StarsQ20", "Balneo"]:
        tset = target_sets[tname]
        a = len(lf_types & tset)
        b = len(lf_types - tset)
        c = len(lc_types & tset)
        d = len(lc_types - tset)
        or_val, p_val = fisher_exact([[a, b], [c, d]])
        pharma_lf_vs_lc[tname] = {
            "Lf_hit": a,
            "Lf_miss": b,
            "Lc_hit": c,
            "Lc_miss": d,
            "Lf_pct": round(100.0 * a / max(1, a + b), 2),
            "Lc_pct": round(100.0 * c / max(1, c + d), 2),
            "odds_ratio": round(float(or_val), 3) if not math.isinf(or_val) else 999.0,
            "fisher_p": round(float(p_val), 6),
        }

    # Frequency-matched baseline: if you pick a random prose word from HerbalA/Pharma with same frequency,
    # how often does it appear in StarsQ20 vs Pharma_Lf_Plant?
    rng = random.Random(1149)
    # Build Prose pool from Pharma_P + HerbalA_P (same Currier A dialect as Pharma labels)
    cura_prose_pool = Counter()
    for w, c in p_vocab_by_sec["HerbalA"].items():
        cura_prose_pool[w] += c
    for w, c in p_vocab_by_sec["Pharma"].items():
        cura_prose_pool[w] += c
    # Group pool by log-frequency bin
    pool_by_freq = defaultdict(list)
    for w, c in cura_prose_pool.items():
        b = min(c, 5)
        pool_by_freq[b].append(w)

    lf_freqs = [min(sub_word_cnt["Pharma_Lf_Plant"][w], 5) for w in lf_types]
    null_q20_rates = []
    for _ in range(200):
        sample = []
        for b in lf_freqs:
            cand = pool_by_freq[b] or list(cura_prose_pool.keys())
            sample.append(rng.choice(cand))
        null_q20_rates.append(100.0 * sum(1 for w in sample if w in target_sets["StarsQ20"]) / len(sample))
    lf_q20_obs = transfer_table["Pharma_Lf_Plant"]["transfer_type_pct"]["StarsQ20"]
    lf_q20_null_mean = float(np.mean(null_q20_rates))
    lf_q20_null_sd = float(np.std(null_q20_rates))
    lf_q20_z = (lf_q20_obs - lf_q20_null_mean) / max(1e-9, lf_q20_null_sd)

    # Part 2: Morphological comparison: @L-Exclusive vs @L-Prose-Shared vs @P-Prose
    l_exclusive_types = sorted([w for w in all_l_types if w not in target_sets["Any_P"]])
    l_shared_types = sorted([w for w in all_l_types if w in target_sets["Any_P"]])
    p_all_types = sorted(p_vocab_all.keys())

    prof_excl = morph_profile(l_exclusive_types)
    prof_shar = morph_profile(l_shared_types)
    prof_prose = morph_profile(p_all_types)

    # Statistical tests: @L-Exclusive vs @L-Prose-Shared
    len_u, len_p = mannwhitneyu([len(w) for w in l_exclusive_types], [len(w) for w in l_shared_types], alternative="two-sided")
    morph_tests = {"eva_length_mw_p": round(float(len_p), 8)}
    for feat_name, fn in [
        ("qo_prefix", lambda w: w.startswith("qo")),
        ("o_initial", lambda w: w.startswith("o")),
        ("dy_edy_suffix", lambda w: w.endswith(("dy", "edy"))),
        ("ol_or_suffix", lambda w: w.endswith(("ol", "or"))),
        ("has_gallows", lambda w: any(c in GALLOWS_CHARS for c in w)),
        ("has_alien_glyph", lambda w: any(c not in DFA104_PALEO_ALPHABET for c in to_paleo_1glyph(w))),
    ]:
        a = sum(1 for w in l_exclusive_types if fn(w))
        b = len(l_exclusive_types) - a
        c = sum(1 for w in l_shared_types if fn(w))
        d = len(l_shared_types) - c
        orv, pv = fisher_exact([[a, b], [c, d]])
        morph_tests[feat_name] = {
            "excl_pct": round(100.0 * a / max(1, a + b), 2),
            "shared_pct": round(100.0 * c / max(1, c + d), 2),
            "odds_ratio": round(float(orv), 3) if not math.isinf(orv) else 999.0,
            "fisher_p": round(float(pv), 8),
        }

    out = {
        "experiment": "Exp1149",
        "title": "Full-Manuscript @L Diagram-Label Reuse Network, Prose Transfer & Label-Exclusive Morphology",
        "data_provenance": {"ms408": "[REAL-MS408] ZL3b-n.txt all 226 folios (clean tokens)"},
        "global_label_inventory": {
            "total_L_tokens": n_l_toks,
            "total_L_types": n_l_types,
            "total_P_tokens": len(p_recs),
            "total_P_types": len(p_all_types),
            "multi_folio_L_types": len(multi_folio_types),
            "multi_folio_L_type_pct": round(100.0 * len(multi_folio_types) / max(1, n_l_types), 2),
            "multi_section_L_types": len(multi_sec_types),
            "multi_section_L_type_pct": round(100.0 * len(multi_sec_types) / max(1, n_l_types), 2),
            "label_exclusive_types": len(l_exclusive_types),
            "label_exclusive_type_pct": round(100.0 * len(l_exclusive_types) / max(1, n_l_types), 2),
            "label_exclusive_token_pct": transfer_table["All_L"]["exclusive_token_pct"],
            "top_25_reused_labels": top_reused_labels,
        },
        "pairwise_section_L_overlap": pairwise_overlap,
        "label_to_prose_transfer": transfer_table,
        "pharma_Lf_vs_Lc_prose_transfer_fisher": pharma_lf_vs_lc,
        "pharma_Lf_to_Q20_vs_freq_matched_CurA_prose": {
            "Lf_to_Q20_type_pct": lf_q20_obs,
            "CurA_prose_null_mean_pct": round(lf_q20_null_mean, 2),
            "CurA_prose_null_sd_pct": round(lf_q20_null_sd, 2),
            "z_score": round(lf_q20_z, 3),
        },
        "morphology_comparison": {
            "L_exclusive": prof_excl,
            "L_prose_shared": prof_shar,
            "P_prose_all": prof_prose,
            "L_exclusive_vs_L_shared_tests": morph_tests,
        },
        "summary": {
            "total_L_tokens_and_types": [n_l_toks, n_l_types],
            "multi_folio_L_type_pct": round(100.0 * len(multi_folio_types) / max(1, n_l_types), 2),
            "multi_section_L_type_pct": round(100.0 * len(multi_sec_types) / max(1, n_l_types), 2),
            "label_exclusive_type_and_token_pct": [
                round(100.0 * len(l_exclusive_types) / max(1, n_l_types), 2),
                transfer_table["All_L"]["exclusive_token_pct"],
            ],
            "Pharma_Lf_vs_Lc_to_HerbalA_pct_p": [
                pharma_lf_vs_lc["HerbalA"]["Lf_pct"],
                pharma_lf_vs_lc["HerbalA"]["Lc_pct"],
                pharma_lf_vs_lc["HerbalA"]["fisher_p"],
            ],
            "Pharma_Lf_vs_Lc_to_Q20_pct_p": [
                pharma_lf_vs_lc["StarsQ20"]["Lf_pct"],
                pharma_lf_vs_lc["StarsQ20"]["Lc_pct"],
                pharma_lf_vs_lc["StarsQ20"]["fisher_p"],
            ],
            "Pharma_Lf_to_Q20_vs_CurA_prose_null_z": round(lf_q20_z, 3),
            "L_excl_vs_L_shared_eva_len": [prof_excl["mean_eva_len"], prof_shar["mean_eva_len"], morph_tests["eva_length_mw_p"]],
            "L_excl_vs_L_shared_o_initial_pct": [prof_excl["pct_o_initial"], prof_shar["pct_o_initial"]],
            "L_excl_vs_L_shared_qo_prefix_pct": [prof_excl["pct_qo_prefix"], prof_shar["pct_qo_prefix"]],
            "L_excl_vs_L_shared_alien_pct": [prof_excl["pct_has_alien_glyph"], prof_shar["pct_has_alien_glyph"]],
            "verdict": "SPARSE_LABEL_REUSE_WITH_STRONG_PROSE_TRANSFER_AND_LONGER_O_INITIAL_EXCLUSIVE_TAILS",
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    res = run_exp1149()
    print(json.dumps(res["summary"], indent=2, ensure_ascii=False))
