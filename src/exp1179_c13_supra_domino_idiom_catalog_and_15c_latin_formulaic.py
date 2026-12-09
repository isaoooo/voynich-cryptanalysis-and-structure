#!/usr/bin/env python3
"""Exp1179 (v15.259.0): Exhaustive Catalog of Gate C13 Supra-Domino Multi-Word Idioms
(ZL == IT Unanimous Priority + Full Codex) & Structural Contrast vs Real 15th-Century
Latin Formulaic Phrases (CREMMA & Alphita).

In Exp1177, C4+DialectSplit failed Gate C13 (z = +0.62 vs MS 408 z = +9.13). This experiment
directly extracts the real MS 408 multi-word collocations that exceed character-boundary domino
expectations (prev_word[-1] -> next_word[0]) and contrasts them with real 15th-century Latin
formulaic idioms (CREMMA diplomatic/medical prose & Alphita medical glossary):
  1. Exhaustive catalog of domino-conditioned supra-domino 2-word collocations (obs >= 5,
     O/E_domino >= 2.0, BH-FDR < 0.05) and 3-word fixed chains (obs >= 3) on both
     ZL == IT unanimous consensus lines and full ZL3b-n prose.
  2. Positional distribution audit: where do supra-domino idioms occur?
       - Paragraph line P0 vs Non-P0;
       - Line-initial W0 (0->1), Interior, and Line-final W_last (L-2->L-1).
  3. Direct structural contrast with real 15th-century Latin (CREMMA & Alphita) extracted with
     the IDENTICAL domino-conditioned detector:
       - Idiom token coverage (%), Zipf concentration (Top-20 share of idiom tokens),
         function-wordness (Top-30 word share & mean word length), and line-edge locking.

Zero historical plaintext words are claimed.
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, poisson

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp1124_cremma_medieval_latin_diplomatic_vs_ms408_dfa_and_fp8 import CREMMA_DIR
from exp1125_alphita_glossary_and_nottingham_abc_raw_dfa_and_fp8 import ALPHITA_PATH
from exp1165_full_codex_zl_it_consensus_vocab_hapax_zipf_and_lev1_audit import parse_ivtff_loci_map
from exp1168_zl_it_unanimous_lines_lag1_delta_ring1_and_k108_coverage_audit import (
    parse_zl_prose_lines_ordered,
)
from exp1178_c12_interior_positional_slot_syntax_vs_15c_latin import (
    bh_fdr,
    load_alphita_physical_and_entry_lines,
    load_cremma_physical_and_sentence_lines,
)
from ivtff_parser import parse_ivtff

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
IT_PATH = ROOT / "data" / "transcriptions" / "IT2a-n.txt"
OUT_JSON = ROOT / "results" / "exp1179_c13_supra_domino_idiom_catalog_and_15c_latin_formulaic.json"


def extract_supra_domino_idioms(
    lines_meta: list[dict],
    min_obs_2: int = 5,
    min_obs_3: int = 3,
    min_oe: float = 2.0,
) -> dict:
    """
    lines_meta: list of {"tokens": [...], "is_p0": bool, "dialect": str}
    Computes domino-conditioned expected bigram count:
      E_dom(w1, w2) = count_prev(w1) * P(next_char0 = w2[0] | prev_char_last = w1[-1])
                      * P(next_word = w2 | next_char0 = w2[0])
    This strictly controls for both unigram word frequency AND character-boundary domino coupling.
    """
    bg_cnt = Counter()
    tg_cnt = Counter()
    prev_w_cnt = Counter()
    next_w_cnt = Counter()
    char_trans = Counter()
    prev_c_cnt = Counter()
    next_c_cnt = Counter()
    tok_cnt = Counter()

    bg_slots: dict[tuple[str, str], Counter] = defaultdict(Counter)
    bg_p0: dict[tuple[str, str], Counter] = defaultdict(Counter)
    bg_dial: dict[tuple[str, str], Counter] = defaultdict(Counter)
    all_bg_slots = Counter()
    all_bg_p0 = Counter()

    for ln in lines_meta:
        ws = ln["tokens"]
        is_p0 = bool(ln.get("is_p0", False))
        dial = ln.get("dialect", "?")
        L = len(ws)
        for w in ws:
            tok_cnt[w] += 1
        for i in range(L - 1):
            w1, w2 = ws[i], ws[i + 1]
            c1, c2 = w1[-1], w2[0]
            bg_cnt[(w1, w2)] += 1
            prev_w_cnt[w1] += 1
            next_w_cnt[w2] += 1
            char_trans[(c1, c2)] += 1
            prev_c_cnt[c1] += 1
            next_c_cnt[c2] += 1
            slot = "W0_INIT" if i == 0 else ("WLAST_FINAL" if i == L - 2 else "INTERIOR")
            bg_slots[(w1, w2)][slot] += 1
            all_bg_slots[slot] += 1
            p0_key = "P0" if is_p0 else "NON_P0"
            bg_p0[(w1, w2)][p0_key] += 1
            all_bg_p0[p0_key] += 1
            bg_dial[(w1, w2)][dial] += 1
        for i in range(L - 2):
            tg_cnt[(ws[i], ws[i + 1], ws[i + 2])] += 1

    total_bg = sum(bg_cnt.values())
    top30_words = set(w for w, _ in tok_cnt.most_common(30))

    cands = []
    pvals = []
    for (w1, w2), obs in bg_cnt.items():
        if obs < min_obs_2:
            continue
        c1, c2 = w1[-1], w2[0]
        p_c2_given_c1 = char_trans[(c1, c2)] / max(1, prev_c_cnt[c1])
        p_w2_given_c2 = next_w_cnt[w2] / max(1, next_c_cnt[c2])
        exp_dom = prev_w_cnt[w1] * p_c2_given_c1 * p_w2_given_c2
        oe = obs / max(1e-9, exp_dom)
        pmi_sup = math.log2(max(1e-9, oe))
        # Upper-tail Poisson p-value P(X >= obs | lambda = exp_dom)
        pv = float(poisson.sf(obs - 1, max(1e-9, exp_dom)))
        pvals.append(pv)
        cands.append({
            "pair": f"{w1} {w2}",
            "w1": w1,
            "w2": w2,
            "obs": int(obs),
            "exp_domino": round(exp_dom, 3),
            "oe_domino": round(oe, 3),
            "pmi_supra_bits": round(pmi_sup, 3),
            "p_val": pv,
            "is_exact_repeat": bool(w1 == w2),
            "both_in_top30": bool(w1 in top30_words and w2 in top30_words),
            "any_in_top30": bool(w1 in top30_words or w2 in top30_words),
            "w0_pct": round(100.0 * bg_slots[(w1, w2)]["W0_INIT"] / obs, 1),
            "wlast_pct": round(100.0 * bg_slots[(w1, w2)]["WLAST_FINAL"] / obs, 1),
            "p0_pct": round(100.0 * bg_p0[(w1, w2)]["P0"] / obs, 1),
            "curA_n": int(bg_dial[(w1, w2)]["A"]),
            "curB_n": int(bg_dial[(w1, w2)]["B"]),
        })

    qvals = bh_fdr(pvals)
    for r, q in zip(cands, qvals):
        r["q_fdr"] = round(q, 6)
        r["p_val"] = round(r["p_val"], 6)

    sig_idioms = [r for r in cands if r["q_fdr"] < 0.05 and r["oe_domino"] >= min_oe]
    sig_idioms_nonrep = [r for r in sig_idioms if not r["is_exact_repeat"]]
    sig_idioms.sort(key=lambda x: (-x["obs"], -x["pmi_supra_bits"]))
    sig_idioms_nonrep.sort(key=lambda x: (-x["obs"], -x["pmi_supra_bits"]))

    # Aggregate positional & structural profile of significant non-repeat supra-domino idioms
    idiom_tok_total = sum(r["obs"] for r in sig_idioms_nonrep)
    idiom_slot_cnt = Counter()
    idiom_p0_cnt = Counter()
    for r in sig_idioms_nonrep:
        k = (r["w1"], r["w2"])
        idiom_slot_cnt.update(bg_slots[k])
        idiom_p0_cnt.update(bg_p0[k])

    def slot_or(slot_name: str) -> tuple[float, float, float, float]:
        a = idiom_slot_cnt[slot_name]
        b = idiom_tok_total - a
        c = all_bg_slots[slot_name] - a
        d = (total_bg - idiom_tok_total) - c
        or_v, pv = fisher_exact([[max(0, a), max(0, b)], [max(0, c), max(0, d)]])
        return (
            round(100.0 * a / max(1, idiom_tok_total), 2),
            round(100.0 * all_bg_slots[slot_name] / max(1, total_bg), 2),
            round(float(or_v), 3),
            float(f"{pv:.3e}"),
        )

    p0_a = idiom_p0_cnt["P0"]
    p0_b = idiom_tok_total - p0_a
    p0_c = all_bg_p0["P0"] - p0_a
    p0_d = (total_bg - idiom_tok_total) - p0_c
    p0_or, p0_p = fisher_exact([[max(0, p0_a), max(0, p0_b)], [max(0, p0_c), max(0, p0_d)]])

    # Function-wordness & Zipf concentration
    top20_toks = sum(r["obs"] for r in sig_idioms_nonrep[:20])
    top20_share = 100.0 * top20_toks / max(1, idiom_tok_total)
    any_top30_tok_share = 100.0 * sum(r["obs"] for r in sig_idioms_nonrep if r["any_in_top30"]) / max(1, idiom_tok_total)
    both_top30_tok_share = 100.0 * sum(r["obs"] for r in sig_idioms_nonrep if r["both_in_top30"]) / max(1, idiom_tok_total)
    mean_wlen = (
        sum(r["obs"] * 0.5 * (len(r["w1"]) + len(r["w2"])) for r in sig_idioms_nonrep) / max(1, idiom_tok_total)
    )
    bg_mean_wlen = sum(len(w) * c for w, c in tok_cnt.items()) / max(1, sum(tok_cnt.values()))
    unique_words_in_idioms = set()
    for r in sig_idioms_nonrep:
        unique_words_in_idioms.add(r["w1"])
        unique_words_in_idioms.add(r["w2"])

    # Trigrams (obs >= min_obs_3, non-triple-repeat)
    tg_rows = []
    for (w1, w2, w3), obs in tg_cnt.most_common():
        if obs < min_obs_3:
            break
        if w1 == w2 == w3:
            continue
        # Expected under 1st-order word bigram chain: count(w1,w2) * P(w3|w2)
        exp_bg = bg_cnt[(w1, w2)] * (bg_cnt[(w2, w3)] / max(1, prev_w_cnt[w2]))
        oe3 = obs / max(1e-9, exp_bg)
        tg_rows.append({
            "trigram": f"{w1} {w2} {w3}",
            "obs": int(obs),
            "exp_markov1": round(exp_bg, 3),
            "oe_markov1": round(oe3, 2),
        })

    return {
        "total_bigrams": int(total_bg),
        "n_sig_supra_domino_all": len(sig_idioms),
        "n_sig_supra_domino_nonrepeat": len(sig_idioms_nonrep),
        "n_sig_exact_repeat_bigrams": len(sig_idioms) - len(sig_idioms_nonrep),
        "idiom_nonrepeat_token_total": int(idiom_tok_total),
        "idiom_nonrepeat_coverage_pct": round(100.0 * idiom_tok_total / max(1, total_bg), 3),
        "top20_concentration_pct": round(top20_share, 2),
        "any_top30_funcword_share_pct": round(any_top30_tok_share, 2),
        "both_top30_funcword_share_pct": round(both_top30_tok_share, 2),
        "idiom_mean_word_len_vs_corpus": [round(mean_wlen, 3), round(bg_mean_wlen, 3)],
        "n_unique_words_in_idioms": len(unique_words_in_idioms),
        "position_enrichment": {
            "W0_INIT_pct_vs_bg_or_p": list(slot_or("W0_INIT")),
            "INTERIOR_pct_vs_bg_or_p": list(slot_or("INTERIOR")),
            "WLAST_FINAL_pct_vs_bg_or_p": list(slot_or("WLAST_FINAL")),
            "P0_pct_vs_bg_or_p": [
                round(100.0 * p0_a / max(1, idiom_tok_total), 2),
                round(100.0 * all_bg_p0["P0"] / max(1, total_bg), 2),
                round(float(p0_or), 3),
                float(f"{p0_p:.3e}"),
            ],
        },
        "top20_supra_domino_nonrepeat": sig_idioms_nonrep[:20],
        "n_trigrams_ge_min": len(tg_rows),
        "top15_trigrams": tg_rows[:15],
    }


def run_exp1179() -> dict:
    if (not CREMMA_DIR.is_dir() or not ALPHITA_PATH.is_file()) and OUT_JSON.is_file():
        return json.loads(OUT_JSON.read_text(encoding="utf-8"))

    _, _, meta = parse_ivtff(str(ZL_PATH), exclude_uncertain=True)
    zl_lines = parse_zl_prose_lines_ordered(ZL_PATH)
    it_map = parse_ivtff_loci_map(IT_PATH)

    full_meta = []
    unan_meta = []
    curA_meta = []
    curB_meta = []

    seen_para = set()
    for ln in zl_lines:
        pid = (ln["folio"], ln["para_id"])
        is_p0 = pid not in seen_para
        seen_para.add(pid)
        dial = meta.get(ln["folio"], {}).get("L", "?")
        rec = {"tokens": ln["tokens"], "is_p0": is_p0, "dialect": dial}
        full_meta.append(rec)
        if dial == "A":
            curA_meta.append(rec)
        elif dial == "B":
            curB_meta.append(rec)
        it_rec = it_map.get((ln["folio"], ln["lid"]))
        it_ws = it_rec["tokens"] if it_rec else None
        if it_ws is not None and it_ws == ln["tokens"]:
            unan_meta.append(rec)

    res_unan = extract_supra_domino_idioms(unan_meta, min_obs_2=4, min_obs_3=3, min_oe=2.0)
    res_full = extract_supra_domino_idioms(full_meta, min_obs_2=5, min_obs_3=3, min_oe=2.0)
    res_curA = extract_supra_domino_idioms(curA_meta, min_obs_2=4, min_obs_3=3, min_oe=2.0)
    res_curB = extract_supra_domino_idioms(curB_meta, min_obs_2=5, min_obs_3=3, min_oe=2.0)

    # External 15c Latin benchmarks (CREMMA & Alphita)
    cremma_phys, _ = load_cremma_physical_and_sentence_lines()
    alphita_phys, _ = load_alphita_physical_and_entry_lines()

    cremma_meta = [{"tokens": ws, "is_p0": False, "dialect": "LAT"} for ws in cremma_phys if len(ws) >= 2]
    alphita_meta = [{"tokens": ws, "is_p0": False, "dialect": "LAT"} for ws in alphita_phys if len(ws) >= 2]

    res_cremma = extract_supra_domino_idioms(cremma_meta, min_obs_2=5, min_obs_3=3, min_oe=2.0)
    res_alphita = extract_supra_domino_idioms(alphita_meta, min_obs_2=5, min_obs_3=3, min_oe=2.0)

    # Check consensus replication of full top20 in unanimous
    unan_pairs = {r["pair"]: r for r in res_unan["top20_supra_domino_nonrepeat"]}
    full_top20_in_unan = sum(1 for r in res_full["top20_supra_domino_nonrepeat"] if r["pair"] in unan_pairs)

    out = {
        "experiment": "Exp1179",
        "title": "Exhaustive Catalog of Gate C13 Supra-Domino Multi-Word Idioms (ZL==IT Priority) & Contrast vs 15th-Century Latin (CREMMA & Alphita)",
        "data_provenance": {
            "source_files": ["data/ZL3b-n.txt", "data/transcriptions/IT2a-n.txt", "CREMMA-Medieval-LAT", "Alphita"],
            "n_ms408_full_lines": len(full_meta),
            "n_ms408_unanimous_lines": len(unan_meta),
            "n_cremma_lines": len(cremma_meta),
            "n_alphita_lines": len(alphita_meta),
        },
        "ms408_unanimous_zl_it": res_unan,
        "ms408_full_prose": res_full,
        "ms408_currier_A": {k: v for k, v in res_curA.items() if k not in ("top20_supra_domino_nonrepeat", "top15_trigrams")},
        "ms408_currier_B": {k: v for k, v in res_curB.items() if k not in ("top20_supra_domino_nonrepeat", "top15_trigrams")},
        "latin_15c_cremma": res_cremma,
        "latin_15c_alphita": res_alphita,
        "summary": {
            "ms408_full_n_idioms_and_cov_pct": [res_full["n_sig_supra_domino_nonrepeat"], res_full["idiom_nonrepeat_coverage_pct"]],
            "ms408_unan_n_idioms_and_cov_pct": [res_unan["n_sig_supra_domino_nonrepeat"], res_unan["idiom_nonrepeat_coverage_pct"]],
            "cremma_n_idioms_and_cov_pct": [res_cremma["n_sig_supra_domino_nonrepeat"], res_cremma["idiom_nonrepeat_coverage_pct"]],
            "alphita_n_idioms_and_cov_pct": [res_alphita["n_sig_supra_domino_nonrepeat"], res_alphita["idiom_nonrepeat_coverage_pct"]],
            "any_top30_funcword_pct_ms_unan_cremma_alphita": [
                res_full["any_top30_funcword_share_pct"],
                res_unan["any_top30_funcword_share_pct"],
                res_cremma["any_top30_funcword_share_pct"],
                res_alphita["any_top30_funcword_share_pct"],
            ],
            "top20_concentration_pct_ms_cremma_alphita": [
                res_full["top20_concentration_pct"],
                res_cremma["top20_concentration_pct"],
                res_alphita["top20_concentration_pct"],
            ],
            "ms408_full_w0_wlast_p0_or": [
                res_full["position_enrichment"]["W0_INIT_pct_vs_bg_or_p"][2],
                res_full["position_enrichment"]["WLAST_FINAL_pct_vs_bg_or_p"][2],
                res_full["position_enrichment"]["P0_pct_vs_bg_or_p"][2],
            ],
            "full_top20_replicated_in_unan_top20": full_top20_in_unan,
            "ms408_top5_nonrepeat_idioms": [r["pair"] for r in res_full["top20_supra_domino_nonrepeat"][:5]],
            "cremma_top5_nonrepeat_idioms": [r["pair"] for r in res_cremma["top20_supra_domino_nonrepeat"][:5]],
            "alphita_top5_nonrepeat_idioms": [r["pair"] for r in res_alphita["top20_supra_domino_nonrepeat"][:5]],
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Exp1179 complete -> {OUT_JSON.name}")
    print("  Summary:", json.dumps(out["summary"], ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp1179()
