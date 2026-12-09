#!/usr/bin/env python3
"""Exp1180 (v15.259.0): Lexical, Morphological & Functional Dissection of Paragraph First Line P0
(Gate C8 Hapax Spike + Exp1176 Zero d-Drop) — Header/Title vs Decorative Opening Line?

In Exp1176, directional d- prefix dropping was 0/0 on paragraph-initial line P0 (100% confined to
li >= 1), and in Exp1177 Gate C8 (P0 hapax spike) was one of the 9 walls C4+DialectSplit failed.

This experiment dissects P0 across 4 sub-zones (P0_W0, P0_W1..end, Body_W0, Body_W1..end) and
benchmarks against real 15th-century Alphita (true headword-titled entries) and CREMMA (prose):
  1. Morphology & transcriber-noise audit: hapax %, long-word (len>=7) %, gallows (p/f vs k/t) %,
     K*=108 out-of-wheel %, and ZL == IT exact token consensus % (testing whether C8 hapax spike
     survives strictly on zero-disagreement ZL == IT tokens).
  2. Functional Header/Title Test:
       - Does P0 (split into P0_W0, P0_pf_gallows, and P0_non_pf_normal) share significantly MORE
         stems / exact words / Lev<=1 neighbors with its OWN paragraph body (li >= 1) than with
         OTHER paragraphs on the SAME folio (paired permutation / Wilcoxon test)?
       - Stripping p/f gallows from P0_pf words: do they collapse back to own-paragraph body words
         or form a distinct P0-exclusive register?
  3. Section & Scribe universality (Currier A/B, Herbal A, Balneo, Stars Q20, Pharma, H1/H2/H3)
     and direct contrast with real 15th-century Alphita (true entry headers) vs CREMMA paragraphs.

Zero historical plaintext words are claimed.
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp1124_cremma_medieval_latin_diplomatic_vs_ms408_dfa_and_fp8 import CREMMA_DIR
from exp1125_alphita_glossary_and_nottingham_abc_raw_dfa_and_fp8 import ALPHITA_PATH
from exp1156_within_paragraph_burst_lag_and_15c_cremma_alphita import (
    load_alphita_paragraphs,
    load_cremma_paragraphs,
)
from exp1157_clean31_prose_independent_labels_volvelle_dfa_and_reuse_audit import strip_with_rings
from exp1158_lag1_adjacent_repeat_scribes_line_position_and_comma_audit import is_lev1
from exp1165_full_codex_zl_it_consensus_vocab_hapax_zipf_and_lev1_audit import parse_ivtff_loci_map
from exp1168_zl_it_unanimous_lines_lag1_delta_ring1_and_k108_coverage_audit import (
    parse_zl_prose_lines_ordered,
)
from ivtff_parser import parse_ivtff

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
IT_PATH = ROOT / "data" / "transcriptions" / "IT2a-n.txt"
OUT_JSON = ROOT / "results" / "exp1180_p0_paragraph_first_line_c8_hapax_gallows_and_function_audit.json"

PF_GALLOWS = set("pf")
KT_GALLOWS = set("kt")
ALL_GALLOWS = set("pfkt")


def _zone_metrics(
    toks: list[str],
    global_cnt: Counter,
    k108_vocab: set[str],
    it_match_flags: list[bool] | None = None,
) -> dict:
    n = len(toks)
    if n == 0:
        return {"n_tokens": 0}
    hapax_n = sum(1 for w in toks if global_cnt[w] == 1)
    long7_n = sum(1 for w in toks if len(w) >= 7)
    pf_n = sum(1 for w in toks if any(c in PF_GALLOWS for c in w))
    pf_init_n = sum(1 for w in toks if w and w[0] in PF_GALLOWS)
    kt_n = sum(1 for w in toks if any(c in KT_GALLOWS for c in w))
    any_g_n = sum(1 for w in toks if any(c in ALL_GALLOWS for c in w))
    out_k108_n = sum(1 for w in toks if w not in k108_vocab)
    res = {
        "n_tokens": n,
        "mean_len": round(float(np.mean([len(w) for w in toks])), 3),
        "hapax_pct": round(100.0 * hapax_n / n, 2),
        "long_ge7_pct": round(100.0 * long7_n / n, 2),
        "pf_gallows_pct": round(100.0 * pf_n / n, 2),
        "pf_initial_pct": round(100.0 * pf_init_n / n, 2),
        "kt_gallows_pct": round(100.0 * kt_n / n, 2),
        "any_gallows_pct": round(100.0 * any_g_n / n, 2),
        "outside_k108_pct": round(100.0 * out_k108_n / n, 2),
    }
    if it_match_flags is not None and len(it_match_flags) == n:
        res["zl_it_exact_match_pct"] = round(100.0 * sum(it_match_flags) / n, 2)
    return res


def _eval_p0_own_vs_other_para_sharing(
    paras_by_folio: dict[str, list[dict]],
    stem_fn,
) -> dict:
    """
    For folios with >= 2 multi-line paragraphs, test whether P0 words (split by subset:
    all P0, P0_W0, P0_pf_gallows, P0_non_pf) share more exact stems or Lev<=1 stems with
    their OWN paragraph body (li >= 1) than with OTHER paragraphs' bodies on the SAME folio.
    """
    subsets = ("P0_ALL", "P0_W0", "P0_PF_GALLOWS", "P0_NON_PF_NORMAL")
    results = {}

    for sub in subsets:
        own_exact_rates = []
        other_exact_rates = []
        own_lev1_rates = []
        other_lev1_rates = []
        n_paras_used = 0

        for fol, plist in paras_by_folio.items():
            multi = [p for p in plist if len(p["lines"]) >= 2]
            if len(multi) < 2:
                continue
            body_stems_list = []
            for p in multi:
                bs = set(stem_fn(w) for ln in p["lines"][1:] for w in ln)
                bs.discard("")
                body_stems_list.append(bs)

            for i, p in enumerate(multi):
                p0_ws = p["lines"][0]
                if sub == "P0_ALL":
                    q_ws = p0_ws
                elif sub == "P0_W0":
                    q_ws = p0_ws[:1]
                elif sub == "P0_PF_GALLOWS":
                    q_ws = [w for w in p0_ws if any(c in PF_GALLOWS for c in w)]
                else:
                    q_ws = [w for w in p0_ws if not any(c in PF_GALLOWS for c in w)]
                q_stems = [stem_fn(w) for w in q_ws]
                q_stems = [s for s in q_stems if len(s) >= 2]
                if not q_stems:
                    continue

                own_bs = body_stems_list[i]
                if not own_bs:
                    continue
                own_ex = sum(1 for s in q_stems if s in own_bs) / len(q_stems)
                own_l1 = sum(1 for s in q_stems if s in own_bs or any(is_lev1(s, b) for b in own_bs)) / len(q_stems)

                oth_exs, oth_l1s = [], []
                for j, oth_bs in enumerate(body_stems_list):
                    if j == i or not oth_bs:
                        continue
                    oth_exs.append(sum(1 for s in q_stems if s in oth_bs) / len(q_stems))
                    oth_l1s.append(sum(1 for s in q_stems if s in oth_bs or any(is_lev1(s, b) for b in oth_bs)) / len(q_stems))
                if not oth_exs:
                    continue

                n_paras_used += 1
                own_exact_rates.append(own_ex)
                other_exact_rates.append(float(np.mean(oth_exs)))
                own_lev1_rates.append(own_l1)
                other_lev1_rates.append(float(np.mean(oth_l1s)))

        if n_paras_used >= 10:
            diffs_ex = np.array(own_exact_rates) - np.array(other_exact_rates)
            nz_ex = diffs_ex[diffs_ex != 0]
            p_ex = float(wilcoxon(nz_ex, alternative="greater")[1]) if len(nz_ex) >= 5 else 1.0
            diffs_l1 = np.array(own_lev1_rates) - np.array(other_lev1_rates)
            nz_l1 = diffs_l1[diffs_l1 != 0]
            p_l1 = float(wilcoxon(nz_l1, alternative="greater")[1]) if len(nz_l1) >= 5 else 1.0
        else:
            p_ex, p_l1 = 1.0, 1.0

        results[sub] = {
            "n_paragraphs": n_paras_used,
            "own_body_exact_stem_pct": round(100.0 * float(np.mean(own_exact_rates)), 2) if own_exact_rates else 0.0,
            "other_para_same_folio_exact_stem_pct": round(100.0 * float(np.mean(other_exact_rates)), 2) if other_exact_rates else 0.0,
            "exact_delta_pp": round(100.0 * (float(np.mean(own_exact_rates)) - float(np.mean(other_exact_rates))), 2) if own_exact_rates else 0.0,
            "exact_wilcoxon_p_greater": float(f"{p_ex:.3e}"),
            "own_body_lev1_stem_pct": round(100.0 * float(np.mean(own_lev1_rates)), 2) if own_lev1_rates else 0.0,
            "other_para_same_folio_lev1_stem_pct": round(100.0 * float(np.mean(other_lev1_rates)), 2) if other_lev1_rates else 0.0,
            "lev1_delta_pp": round(100.0 * (float(np.mean(own_lev1_rates)) - float(np.mean(other_lev1_rates))), 2) if own_lev1_rates else 0.0,
            "lev1_wilcoxon_p_greater": float(f"{p_l1:.3e}"),
        }
    return results


def _latin_p0_benchmark(paras_raw: list[list[tuple[str, int, bool, bool]]]) -> dict:
    """Compute P0 vs Non-P0 hapax, word length, and own-vs-other paragraph sharing on 15c Latin."""
    cnt = Counter(w for p in paras_raw for w, _, _, _ in p)
    p0_w0, p0_rest, b_w0, b_rest = [], [], [], []
    # Group into pseudo-folios of 5 consecutive paragraphs for same-folio other-para control
    pseudo_folios: dict[str, list[dict]] = defaultdict(list)
    for idx, p in enumerate(paras_raw):
        by_li: dict[int, list[str]] = defaultdict(list)
        for w, li, _, _ in p:
            by_li[li].append(w)
        lns = [by_li[li] for li in sorted(by_li.keys()) if by_li[li]]
        if len(lns) < 2:
            continue
        p0_w0.append(lns[0][0])
        p0_rest.extend(lns[0][1:])
        for ln in lns[1:]:
            b_w0.append(ln[0])
            b_rest.extend(ln[1:])
        pseudo_folios[f"pf_{idx // 5}"].append({"lines": lns})

    p0_all = p0_w0 + p0_rest
    body_all = b_w0 + b_rest
    p0_hap = 100.0 * sum(1 for w in p0_all if cnt[w] == 1) / max(1, len(p0_all))
    p0_w0_hap = 100.0 * sum(1 for w in p0_w0 if cnt[w] == 1) / max(1, len(p0_w0))
    body_hap = 100.0 * sum(1 for w in body_all if cnt[w] == 1) / max(1, len(body_all))
    p0_len = float(np.mean([len(w) for w in p0_all])) if p0_all else 0.0
    body_len = float(np.mean([len(w) for w in body_all])) if body_all else 0.0

    # Own vs other paragraph sharing (word stem = first 5 chars for Latin inflection normalization)
    share = _eval_p0_own_vs_other_para_sharing(pseudo_folios, lambda w: w[:5] if len(w) >= 5 else w)
    return {
        "n_multi_line_paras": sum(len(v) for v in pseudo_folios.values()),
        "p0_w0_hapax_pct": round(p0_w0_hap, 2),
        "p0_all_hapax_pct": round(p0_hap, 2),
        "body_hapax_pct": round(body_hap, 2),
        "p0_w0_minus_body_hapax_pp": round(p0_w0_hap - body_hap, 2),
        "p0_all_minus_body_hapax_pp": round(p0_hap - body_hap, 2),
        "p0_mean_len_vs_body": [round(p0_len, 3), round(body_len, 3)],
        "own_vs_other_para_sharing_P0_ALL": share["P0_ALL"],
        "own_vs_other_para_sharing_P0_W0": share["P0_W0"],
    }


def run_exp1180() -> dict:
    if (not CREMMA_DIR.is_dir() or not ALPHITA_PATH.is_file()) and OUT_JSON.is_file():
        return json.loads(OUT_JSON.read_text(encoding="utf-8"))

    _, _, meta = parse_ivtff(str(ZL_PATH), exclude_uncertain=True)
    zl_lines = parse_zl_prose_lines_ordered(ZL_PATH)
    it_map = parse_ivtff_loci_map(IT_PATH)

    all_toks = [w for ln in zl_lines for w in ln["tokens"]]
    global_cnt = Counter(all_toks)
    r1_list, r2_list, r3_list, _ = extract_volvelle_108(all_toks, 18, 72, 18)
    r1_s = sorted([x for x in r1_list if x], key=len, reverse=True)
    r3_s = sorted([x for x in r3_list if x], key=len, reverse=True)
    r1_set, r2_set, r3_set = set(r1_list), set(r2_list), set(r3_list)
    k108_vocab = {p + s + f for p in r1_list for s in r2_list for f in r3_list}

    stem_cache: dict[str, str] = {}

    def get_stem(w: str) -> str:
        if w not in stem_cache:
            _, st, _ = strip_with_rings(w, r1_s, r3_s)
            stem_cache[w] = st
        return stem_cache[w]

    # Group into paragraphs preserving line order and ZL==IT token flags
    paras_dict: dict[tuple[str, int], dict] = {}
    paras_order: list[tuple[str, int]] = []
    for ln in zl_lines:
        key = (ln["folio"], ln["para_id"])
        if key not in paras_dict:
            fmeta = meta.get(ln["folio"], {})
            paras_dict[key] = {
                "folio": ln["folio"],
                "para_id": ln["para_id"],
                "dialect": fmeta.get("L", "?"),
                "scribe": fmeta.get("H", "?"),
                "section": fmeta.get("I", "?"),
                "lines": [],
                "it_flags": [],
                "line_unanimous": [],
            }
            paras_order.append(key)
        it_rec = it_map.get((ln["folio"], ln["lid"]))
        it_ws = it_rec["tokens"] if it_rec else None
        ws = ln["tokens"]
        if it_ws is not None and len(it_ws) == len(ws):
            flags = [a == b for a, b in zip(ws, it_ws)]
            is_u = all(flags)
        else:
            flags = [False] * len(ws)
            is_u = False
        paras_dict[key]["lines"].append(ws)
        paras_dict[key]["it_flags"].append(flags)
        paras_dict[key]["line_unanimous"].append(is_u)

    # 4-zone collection (full ZL and strictly ZL==IT unanimous tokens)
    z_toks: dict[str, list[str]] = defaultdict(list)
    z_it: dict[str, list[bool]] = defaultdict(list)
    z_unan_toks: dict[str, list[str]] = defaultdict(list)
    by_cohort_p0_vs_body: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))

    paras_by_folio: dict[str, list[dict]] = defaultdict(list)
    for key in paras_order:
        p = paras_dict[key]
        paras_by_folio[p["folio"]].append(p)
        dial = p["dialect"]
        scr = p["scribe"]
        sec = p["section"]
        for li, (ws, fl, is_u) in enumerate(zip(p["lines"], p["it_flags"], p["line_unanimous"])):
            if not ws:
                continue
            is_p0 = (li == 0)
            z0 = "P0_W0" if is_p0 else "BODY_W0"
            zr = "P0_W1_END" if is_p0 else "BODY_W1_END"
            z_toks[z0].append(ws[0])
            z_it[z0].append(fl[0])
            if is_u:
                z_unan_toks[z0].append(ws[0])
            for w, f in zip(ws[1:], fl[1:]):
                z_toks[zr].append(w)
                z_it[zr].append(f)
                if is_u:
                    z_unan_toks[zr].append(w)

            # Cohort tracking
            tag = "P0_W0" if is_p0 else "BODY"
            if dial in ("A", "B"):
                by_cohort_p0_vs_body[f"Currier_{dial}"]["P0_ALL" if is_p0 else "BODY_ALL"].extend(ws)
                if is_p0:
                    by_cohort_p0_vs_body[f"Currier_{dial}"]["P0_W0"].append(ws[0])
            if scr in ("1", "2", "3"):
                by_cohort_p0_vs_body[f"H{scr}"]["P0_ALL" if is_p0 else "BODY_ALL"].extend(ws)
                if is_p0:
                    by_cohort_p0_vs_body[f"H{scr}"]["P0_W0"].append(ws[0])
            if sec in ("H", "B", "S", "P"):
                by_cohort_p0_vs_body[f"Sec_{sec}"]["P0_ALL" if is_p0 else "BODY_ALL"].extend(ws)
                if is_p0:
                    by_cohort_p0_vs_body[f"Sec_{sec}"]["P0_W0"].append(ws[0])

    # Unanimous-only counter (so hapax is defined purely within zero-disagreement corpus!)
    unan_all = [w for v in z_unan_toks.values() for w in v]
    unan_cnt = Counter(unan_all)

    zones_full = {
        k: _zone_metrics(z_toks[k], global_cnt, k108_vocab, z_it[k])
        for k in ("P0_W0", "P0_W1_END", "BODY_W0", "BODY_W1_END")
    }
    zones_full["P0_ALL"] = _zone_metrics(
        z_toks["P0_W0"] + z_toks["P0_W1_END"],
        global_cnt,
        k108_vocab,
        z_it["P0_W0"] + z_it["P0_W1_END"],
    )
    zones_full["BODY_ALL"] = _zone_metrics(
        z_toks["BODY_W0"] + z_toks["BODY_W1_END"],
        global_cnt,
        k108_vocab,
        z_it["BODY_W0"] + z_it["BODY_W1_END"],
    )

    zones_unan = {
        k: _zone_metrics(z_unan_toks[k], unan_cnt, k108_vocab)
        for k in ("P0_W0", "P0_W1_END", "BODY_W0", "BODY_W1_END")
    }
    zones_unan["P0_ALL"] = _zone_metrics(z_unan_toks["P0_W0"] + z_unan_toks["P0_W1_END"], unan_cnt, k108_vocab)
    zones_unan["BODY_ALL"] = _zone_metrics(z_unan_toks["BODY_W0"] + z_unan_toks["BODY_W1_END"], unan_cnt, k108_vocab)

    # Cohort summary
    cohort_stats = {}
    for cname, d in sorted(by_cohort_p0_vs_body.items()):
        p0w0 = d["P0_W0"]
        p0a = d["P0_ALL"]
        ba = d["BODY_ALL"]
        cohort_stats[cname] = {
            "p0_w0_hapax_pct": round(100.0 * sum(1 for w in p0w0 if global_cnt[w] == 1) / max(1, len(p0w0)), 2),
            "p0_all_hapax_pct": round(100.0 * sum(1 for w in p0a if global_cnt[w] == 1) / max(1, len(p0a)), 2),
            "body_all_hapax_pct": round(100.0 * sum(1 for w in ba if global_cnt[w] == 1) / max(1, len(ba)), 2),
            "p0_all_pf_pct": round(100.0 * sum(1 for w in p0a if any(c in PF_GALLOWS for c in w)) / max(1, len(p0a)), 2),
            "body_all_pf_pct": round(100.0 * sum(1 for w in ba if any(c in PF_GALLOWS for c in w)) / max(1, len(ba)), 2),
        }

    # Functional Header/Title test: Own vs Other paragraph sharing on same folio
    own_vs_other = _eval_p0_own_vs_other_para_sharing(paras_by_folio, get_stem)

    # p/f stripping test: if we replace p/f with k/t or strip p/f in P0_pf words, do they hit own-paragraph body?
    pf_total = 0
    pf_hit_own_body_raw = 0
    pf_hit_own_body_kt_swap = 0
    pf_hit_any_body_kt_swap = 0
    all_body_vocab = set(z_toks["BODY_W0"] + z_toks["BODY_W1_END"])
    for plist in paras_by_folio.values():
        for p in plist:
            if len(p["lines"]) < 2:
                continue
            own_body_set = set(w for ln in p["lines"][1:] for w in ln)
            for w in p["lines"][0]:
                if not any(c in PF_GALLOWS for c in w):
                    continue
                pf_total += 1
                if w in own_body_set:
                    pf_hit_own_body_raw += 1
                cands = {w.replace("p", "k").replace("f", "k"), w.replace("p", "t").replace("f", "t"), w.replace("p", "").replace("f", "")}
                if cands & own_body_set:
                    pf_hit_own_body_kt_swap += 1
                if cands & all_body_vocab:
                    pf_hit_any_body_kt_swap += 1

    pf_stripping = {
        "n_p0_pf_tokens": pf_total,
        "raw_hit_own_body_pct": round(100.0 * pf_hit_own_body_raw / max(1, pf_total), 2),
        "kt_or_strip_hit_own_body_pct": round(100.0 * pf_hit_own_body_kt_swap / max(1, pf_total), 2),
        "kt_or_strip_hit_any_body_pct": round(100.0 * pf_hit_any_body_kt_swap / max(1, pf_total), 2),
    }

    # Real 15th-century Latin benchmarks (Alphita headword entries vs CREMMA prose paragraphs)
    cremma_paras, _ = load_cremma_paragraphs()
    alphita_paras, _ = load_alphita_paragraphs()
    lat_cremma = _latin_p0_benchmark(cremma_paras)
    lat_alphita = _latin_p0_benchmark(alphita_paras)

    # Determine functional verdict
    nonpf_p = own_vs_other["P0_NON_PF_NORMAL"]["exact_wilcoxon_p_greater"]
    pf_p = own_vs_other["P0_PF_GALLOWS"]["exact_wilcoxon_p_greater"]
    if nonpf_p < 0.01 and pf_p >= 0.05:
        verdict = "DUAL_FUNCTION_P0_NON_PF_PREVIEWS_OWN_BODY_WHILE_PF_GALLOWS_IS_DECORATIVE_HEADER_REGISTER"
    elif nonpf_p < 0.01 and pf_p < 0.01:
        verdict = "TRUE_CONTENT_HEADER_TITLE_LINE_PREVIEWING_OWN_PARAGRAPH"
    else:
        verdict = "DECORATIVE_OPENING_LINE_WITHOUT_OWN_PARAGRAPH_PREVIEW"

    out = {
        "experiment": "Exp1180",
        "title": "Lexical, Morphological & Functional Dissection of Paragraph First Line P0 (C8 Hapax Spike + Zero d-Drop)",
        "data_provenance": {
            "source_files": ["data/ZL3b-n.txt", "data/transcriptions/IT2a-n.txt", "CREMMA-Medieval-LAT", "Alphita"],
            "n_ms408_paragraphs": len(paras_order),
        },
        "zones_full_zl": zones_full,
        "zones_unanimous_zl_it": zones_unan,
        "cohort_p0_vs_body": cohort_stats,
        "own_vs_other_paragraph_sharing": own_vs_other,
        "pf_gallows_stripping_audit": pf_stripping,
        "latin_15c_benchmarks": {
            "CREMMA_Prose_Paragraphs": lat_cremma,
            "Alphita_Glossary_Entries": lat_alphita,
        },
        "summary": {
            "full_hapax_P0W0_P0rest_BodyW0_BodyRest": [
                zones_full["P0_W0"]["hapax_pct"],
                zones_full["P0_W1_END"]["hapax_pct"],
                zones_full["BODY_W0"]["hapax_pct"],
                zones_full["BODY_W1_END"]["hapax_pct"],
            ],
            "unanimous_hapax_P0W0_P0rest_BodyW0_BodyRest": [
                zones_unan["P0_W0"]["hapax_pct"],
                zones_unan["P0_W1_END"]["hapax_pct"],
                zones_unan["BODY_W0"]["hapax_pct"],
                zones_unan["BODY_W1_END"]["hapax_pct"],
            ],
            "zl_it_match_pct_P0W0_P0rest_Body": [
                zones_full["P0_W0"]["zl_it_exact_match_pct"],
                zones_full["P0_W1_END"]["zl_it_exact_match_pct"],
                zones_full["BODY_ALL"]["zl_it_exact_match_pct"],
            ],
            "pf_gallows_pct_P0W0_P0rest_Body": [
                zones_full["P0_W0"]["pf_gallows_pct"],
                zones_full["P0_W1_END"]["pf_gallows_pct"],
                zones_full["BODY_ALL"]["pf_gallows_pct"],
            ],
            "own_vs_other_delta_pp_and_p_ALL_PF_NONPF": [
                [own_vs_other["P0_ALL"]["exact_delta_pp"], own_vs_other["P0_ALL"]["exact_wilcoxon_p_greater"]],
                [own_vs_other["P0_PF_GALLOWS"]["exact_delta_pp"], own_vs_other["P0_PF_GALLOWS"]["exact_wilcoxon_p_greater"]],
                [own_vs_other["P0_NON_PF_NORMAL"]["exact_delta_pp"], own_vs_other["P0_NON_PF_NORMAL"]["exact_wilcoxon_p_greater"]],
            ],
            "latin_p0w0_minus_body_hapax_cremma_vs_alphita": [
                lat_cremma["p0_w0_minus_body_hapax_pp"],
                lat_alphita["p0_w0_minus_body_hapax_pp"],
            ],
            "verdict": verdict,
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Exp1180 complete -> {OUT_JSON.name}")
    print("  Summary:", json.dumps(out["summary"], ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp1180()
