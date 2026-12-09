#!/usr/bin/env python3
"""Exp1156 (v15.251.0): Physical Mechanism of Within-Paragraph Repeat Burstiness —
Word-Lag Decay (lag=1..5), Same-Line vs Adjacent-Line Distribution, P0 Gallows-Header
Repeat Share & Direct Benchmark vs Real 15th-Century CREMMA / Alphita Paragraphs.

In Exp1153, deduplicating within-paragraph repeats completely eliminated folio specificity
across all 4 MS 408 sections, showing that within-paragraph repeat burstiness explains
83.16% of BalneoQ13's and 76.47% of HerbalB's excess folio specificity.

This experiment dissects the physical mechanism of that within-paragraph repeat burstiness
and benchmarks it directly against real 15th-century Latin paragraphs:
  1. Word-lag distance distribution (consecutive repeats of the same super-stem family /
     content word inside the same paragraph): lag=1, 2, 3, 4, 5, >5, median lag, and
     short-range share (lag<=5) vs 1,000x within-paragraph word-order shuffle null.
  2. Line-distance distribution: same-line (d_line=0), adjacent-line (d_line=1), and
     distant-line (d_line>=2) repeat shares vs within-paragraph word-order shuffle null.
  3. P0 gallows-header repeat share: fraction of within-paragraph repeats anchored on
     paragraph-opening line P0 (and specifically P0_W0 gallows-initial p/f/t/k) vs
     baseline P0 token share.
  4. Direct external 15th-century benchmark:
     - CREMMA-Medieval-LAT (*.chocomufin.xml actual Alto-XML <TextBlock> paragraphs &
       <TextLine> lines, frequency-matched open-class Latin content words)
     - Alphita medical glossary (actual entry paragraphs, frequency-matched open-class
       medical Latin content words).
"""
from __future__ import annotations

import json
import math
import random
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp1124_cremma_medieval_latin_diplomatic_vs_ms408_dfa_and_fp8 import CREMMA_DIR, _strip_punct
from exp1125_alphita_glossary_and_nottingham_abc_raw_dfa_and_fp8 import ALPHITA_PATH, EN_EDITORIAL_RE
from exp1145_irreducible_stem_catalog_and_folio_specificity import (
    CURA_TO_CURB_RULES,
    CURB_TO_CURA_RULES,
    ZL_PATH,
    apply_rules,
    get_section_tag,
    parse_ivtff,
    to_paleo_1glyph,
)
from exp1146_irreducible_stems_vs_alphita_cremma_network import LATIN_FUNCTION_WORDS
from exp1148_irreducible_stem_lev1_superfamily_and_botanical_retest import build_lev1_components

EXP1145_JSON = ROOT / "results" / "exp1145_irreducible_stem_catalog.json"
OUT_JSON = ROOT / "results" / "exp1156_within_paragraph_burst_lag_and_15c_cremma_alphita.json"

GALLOWS_CHARS = set("pfkt")


def measure_paragraph_repeat_lags(
    paragraphs: list[list[tuple[str, int, bool, bool]]],
    target_set: set[str] | None = None,
    n_perm: int = 1000,
    seed: int = 115601,
) -> dict:
    """
    Each paragraph is a list of tuples: (item_key, line_idx, is_p0_line, is_p0_gallows_w0).
    Measures consecutive repeat lag distances for items in target_set (or all non-None items).
    Compares observed lag=1, lag<=5, same-line (d_line=0), and adj-line (d_line=1) shares
    against 1,000x within-paragraph item-order shuffles (preserving exact line lengths &
    exact item counts per paragraph).
    """

    def extract_stats(paras_items: list[list[str | None]], paras_lines: list[list[int]], paras_p0: list[list[bool]], paras_g0: list[list[bool]]):
        lags = []
        dlines = []
        p0_anchored = 0
        g0_anchored = 0
        tot_target_toks = 0
        p0_target_toks = 0
        for items, lidxs, p0s, g0s in zip(paras_items, paras_lines, paras_p0, paras_g0):
            last_pos: dict[str, tuple[int, int, bool, bool]] = {}
            for pos, (it, li, isp0, isg0) in enumerate(zip(items, lidxs, p0s, g0s)):
                if it is None:
                    continue
                if target_set is not None and it not in target_set:
                    continue
                tot_target_toks += 1
                if isp0:
                    p0_target_toks += 1
                if it in last_pos:
                    prev_pos, prev_li, prev_p0, prev_g0 = last_pos[it]
                    lags.append(pos - prev_pos)
                    dlines.append(li - prev_li)
                    if prev_p0:
                        p0_anchored += 1
                    if prev_g0:
                        g0_anchored += 1
                last_pos[it] = (pos, li, isp0, isg0)
        return lags, dlines, p0_anchored, g0_anchored, tot_target_toks, p0_target_toks

    p_items = [[x[0] for x in p] for p in paragraphs]
    p_lines = [[x[1] for x in p] for p in paragraphs]
    p_p0 = [[x[2] for x in p] for p in paragraphs]
    p_g0 = [[x[3] for x in p] for p in paragraphs]

    lags, dlines, p0_anc, g0_anc, tot_t, p0_t = extract_stats(p_items, p_lines, p_p0, p_g0)
    n_rep = len(lags)
    if n_rep == 0:
        return {"n_repeats": 0}

    lag_hist = {f"lag_{k}": round(100.0 * sum(1 for x in lags if x == k) / n_rep, 2) for k in range(1, 6)}
    lag_hist["lag_gt5"] = round(100.0 * sum(1 for x in lags if x > 5) / n_rep, 2)
    obs_lag1 = 100.0 * sum(1 for x in lags if x == 1) / n_rep
    obs_lag5 = 100.0 * sum(1 for x in lags if x <= 5) / n_rep
    obs_same_line = 100.0 * sum(1 for d in dlines if d == 0) / n_rep
    obs_adj_line = 100.0 * sum(1 for d in dlines if d == 1) / n_rep
    obs_dist_line = 100.0 * sum(1 for d in dlines if d >= 2) / n_rep
    obs_med_lag = float(np.median(lags))
    obs_mean_lag = float(np.mean(lags))

    # 1,000x within-paragraph shuffle null (only shuffle paragraphs that actually contain >=2 occurrences of some target item)
    active_paras = []
    for items, lidxs in zip(p_items, p_lines):
        cnt = Counter(it for it in items if it is not None and (target_set is None or it in target_set))
        if any(c >= 2 for c in cnt.values()):
            active_paras.append((items, lidxs))

    rng = random.Random(seed)
    null_lag1 = np.empty(n_perm, dtype=float)
    null_lag5 = np.empty(n_perm, dtype=float)
    null_same = np.empty(n_perm, dtype=float)
    null_adj = np.empty(n_perm, dtype=float)
    null_med = np.empty(n_perm, dtype=float)

    for k in range(n_perm):
        s_lags = []
        s_dlines = []
        for items, lidxs in active_paras:
            shuf = items[:]
            rng.shuffle(shuf)
            last_p: dict[str, tuple[int, int]] = {}
            for pos, (it, li) in enumerate(zip(shuf, lidxs)):
                if it is None:
                    continue
                if target_set is not None and it not in target_set:
                    continue
                if it in last_p:
                    pp, pli = last_p[it]
                    s_lags.append(pos - pp)
                    s_dlines.append(li - pli)
                last_p[it] = (pos, li)
        nr = len(s_lags)
        null_lag1[k] = 100.0 * sum(1 for x in s_lags if x == 1) / nr
        null_lag5[k] = 100.0 * sum(1 for x in s_lags if x <= 5) / nr
        null_same[k] = 100.0 * sum(1 for d in s_dlines if d == 0) / nr
        null_adj[k] = 100.0 * sum(1 for d in s_dlines if d == 1) / nr
        null_med[k] = float(np.median(s_lags))

    def z_and_p(obs_v: float, arr: np.ndarray, high: bool = True) -> tuple[float, float]:
        nm = float(arr.mean())
        nsd = float(arr.std(ddof=1))
        if high:
            z = (obs_v - nm) / max(1e-9, nsd)
            pv = float((1 + np.sum(arr >= obs_v)) / (n_perm + 1))
        else:
            z = (nm - obs_v) / max(1e-9, nsd)
            pv = float((1 + np.sum(arr <= obs_v)) / (n_perm + 1))
        return round(z, 3), round(pv, 5)

    z_l1, p_l1 = z_and_p(obs_lag1, null_lag1, True)
    z_l5, p_l5 = z_and_p(obs_lag5, null_lag5, True)
    z_sl, p_sl = z_and_p(obs_same_line, null_same, True)
    z_al, p_al = z_and_p(obs_adj_line, null_adj, True)
    z_md, p_md = z_and_p(obs_med_lag, null_med, False)

    p0_base_pct = 100.0 * p0_t / max(1, tot_t)
    p0_rep_pct = 100.0 * p0_anc / n_rep
    g0_rep_pct = 100.0 * g0_anc / n_rep

    return {
        "n_paragraphs": len(paragraphs),
        "n_active_repeat_paragraphs": len(active_paras),
        "n_target_tokens": tot_t,
        "n_repeats": n_rep,
        "lag_hist_pct": lag_hist,
        "lag1_pct_obs_vs_null_z_p": [round(obs_lag1, 2), round(float(null_lag1.mean()), 2), z_l1, p_l1],
        "lag_le5_pct_obs_vs_null_z_p": [round(obs_lag5, 2), round(float(null_lag5.mean()), 2), z_l5, p_l5],
        "median_lag_obs_vs_null_z_p": [round(obs_med_lag, 2), round(float(null_med.mean()), 2), z_md, p_md],
        "mean_lag_obs": round(obs_mean_lag, 2),
        "same_line_pct_obs_vs_null_z_p": [round(obs_same_line, 2), round(float(null_same.mean()), 2), z_sl, p_sl],
        "adj_line_pct_obs_vs_null_z_p": [round(obs_adj_line, 2), round(float(null_adj.mean()), 2), z_al, p_al],
        "distant_line_ge2_pct": round(obs_dist_line, 2),
        "p0_line_repeat_anchor_pct_vs_baseline": [round(p0_rep_pct, 2), round(p0_base_pct, 2)],
        "p0_w0_gallows_repeat_anchor_pct": round(g0_rep_pct, 2),
    }


def load_cremma_paragraphs() -> tuple[list[list[tuple[str, int, bool, bool]]], Counter]:
    """Load real 15th-century CREMMA-Medieval-LAT <TextBlock> paragraphs with <TextLine> indices."""
    choco_xml = sorted(CREMMA_DIR.rglob("*.chocomufin.xml"))
    paras = []
    cnt = Counter()
    for xf in choco_xml:
        root = ET.parse(xf).getroot()
        for tb in root.iter():
            if tb.tag.split("}")[-1] != "TextBlock":
                continue
            p_toks = []
            line_idx = 0
            for tl in tb:
                if tl.tag.split("}")[-1] != "TextLine":
                    continue
                line_toks = []
                for el in tl:
                    if el.tag.split("}")[-1] == "String":
                        c = el.attrib.get("CONTENT", "").strip()
                        if not c:
                            continue
                        for w in re.split(r"\s+", c):
                            wl = _strip_punct(w).lower()
                            if len(wl) >= 2 and any(ch.isalpha() or ord(ch) > 127 for ch in wl):
                                line_toks.append(wl)
                if line_toks:
                    for wi, w in enumerate(line_toks):
                        p_toks.append((w, line_idx, line_idx == 0, line_idx == 0 and wi == 0))
                        cnt[w] += 1
                    line_idx += 1
            if len(p_toks) >= 15:
                paras.append(p_toks)
    return paras, cnt


def load_alphita_paragraphs() -> tuple[list[list[tuple[str, int, bool, bool]]], Counter]:
    """Load real 15th-century Alphita glossary entry paragraphs preserving line breaks."""
    raw_txt = ALPHITA_PATH.read_text(encoding="utf-8", errors="replace")
    m_pre = re.search(r"<pre[^>]*>(.*?)</pre>", raw_txt, flags=re.S | re.I)
    pre_txt = m_pre.group(1) if m_pre else raw_txt
    pre_lines = pre_txt.splitlines()
    body_lines = pre_lines[320:17118] if len(pre_lines) > 17118 else pre_lines

    paras = []
    cnt = Counter()
    cur_lines: list[list[str]] = []

    def flush():
        nonlocal cur_lines
        if cur_lines:
            p = []
            for li, ltoks in enumerate(cur_lines):
                for wi, w in enumerate(ltoks):
                    p.append((w, li, li == 0, li == 0 and wi == 0))
                    cnt[w] += 1
            if len(p) >= 15:
                paras.append(p)
            cur_lines = []

    for ln in body_lines:
        s = ln.strip()
        if not s:
            flush()
            continue
        if re.match(r"^[\d\*\[\(§\^]", s) or EN_EDITORIAL_RE.search(s) or (s.isupper() and len(s) < 30):
            continue
        toks = [w.lower() for w in re.findall(r"[A-Za-z]+", s) if len(w) >= 2]
        if toks:
            # New glossary headword entry often starts unindented with capital letter
            if not ln.startswith("  ") and s[0].isupper() and cur_lines:
                flush()
            cur_lines.append(toks)
    flush()
    return paras, cnt


def run_exp1156() -> dict:
    if (not ALPHITA_PATH.is_file() or not CREMMA_DIR.is_dir()) and OUT_JSON.is_file():
        return json.loads(OUT_JSON.read_text(encoding="utf-8"))

    cat1145 = json.loads(EXP1145_JSON.read_text(encoding="utf-8"))
    lines, _, meta = parse_ivtff(str(ZL_PATH), exclude_uncertain=True)

    sec_rules = {
        "BalneoQ13": CURB_TO_CURA_RULES,
        "HerbalB": CURB_TO_CURA_RULES,
        "HerbalA": CURA_TO_CURB_RULES,
        "Q20": CURB_TO_CURA_RULES,
    }

    # Build super-stem family map per section
    sec_w2f: dict[str, dict[str, str]] = {}
    for sec in sec_rules:
        stems_paleo = [e["stem_s1"] for e in cat1145["full_irreducible_stem_catalog"][sec]]
        comps = build_lev1_components(stems_paleo)
        w2f = {}
        for i, c in enumerate(comps):
            fid = f"F{i+1:02d}_{c[0]}"
            for w in c:
                w2f[w] = fid
        sec_w2f[sec] = w2f

    # Build paragraph streams per section (both super-stem family stream AND general mid-freq content-word stream)
    sec_paras_fam: dict[str, list[list[tuple[str | None, int, bool, bool]]]] = defaultdict(list)
    sec_paras_all: dict[str, list[list[tuple[str, int, bool, bool]]]] = defaultdict(list)
    sec_word_cnt: dict[str, Counter] = defaultdict(Counter)

    cur_sec = None
    cur_fam_p: list[tuple[str | None, int, bool, bool]] = []
    cur_all_p: list[tuple[str, int, bool, bool]] = []
    cur_line_idx = 0

    def flush_p():
        nonlocal cur_fam_p, cur_all_p, cur_line_idx
        if cur_sec and cur_all_p:
            sec_paras_fam[cur_sec].append(cur_fam_p)
            sec_paras_all[cur_sec].append(cur_all_p)
        cur_fam_p = []
        cur_all_p = []
        cur_line_idx = 0

    prev_fol = None
    for ln in lines:
        if ln.locus_class != "P":
            continue
        stag = get_section_tag(ln.folio, meta.get(ln.folio, {}))
        if stag not in sec_rules:
            continue
        toks = [t.word for t in ln.tokens if t.word and t.word.isalpha()]
        if not toks:
            continue
        if ln.is_para_start_line or ln.folio != prev_fol or stag != cur_sec:
            flush_p()
            cur_sec = stag
            prev_fol = ln.folio
        is_p0 = (cur_line_idx == 0)
        for wi, w_eva in enumerate(toks):
            is_g0 = is_p0 and (wi == 0) and (w_eva[0] in GALLOWS_CHARS)
            w_pal = to_paleo_1glyph(w_eva)
            s1 = apply_rules(w_pal, sec_rules[stag]) if w_pal else ""
            fid = sec_w2f[stag].get(s1, None)
            cur_fam_p.append((fid, cur_line_idx, is_p0, is_g0))
            cur_all_p.append((w_eva, cur_line_idx, is_p0, is_g0))
            sec_word_cnt[stag][w_eva] += 1
        cur_line_idx += 1
    flush_p()

    ms408_superfam = {}
    ms408_midfreq_content = {}
    for idx_s, sec in enumerate(["BalneoQ13", "HerbalB", "HerbalA", "Q20"]):
        ms408_superfam[sec] = measure_paragraph_repeat_lags(
            sec_paras_fam[sec], target_set=None, n_perm=1000, seed=115601 + idx_s
        )
        # Mid-frequency content words (freq 5..50, len>=3) for apples-to-apples benchmark with CREMMA/Alphita
        mid_vocab = {w for w, c in sec_word_cnt[sec].items() if 5 <= c <= 50 and len(w) >= 3}
        ms408_midfreq_content[sec] = measure_paragraph_repeat_lags(
            sec_paras_all[sec], target_set=mid_vocab, n_perm=1000, seed=115610 + idx_s
        )

    # Real 15th-century CREMMA-Medieval-LAT benchmark (open-class mid-freq nouns 5..50, len>=3, excl. Latin function words)
    cremma_paras, cremma_cnt = load_cremma_paragraphs()
    cremma_mid_vocab = {
        w for w, c in cremma_cnt.items() if 5 <= c <= 50 and len(w) >= 3 and w not in LATIN_FUNCTION_WORDS
    }
    cremma_eval = measure_paragraph_repeat_lags(
        cremma_paras, target_set=cremma_mid_vocab, n_perm=1000, seed=115620
    )

    # Real 15th-century Alphita benchmark (open-class mid-freq nouns 5..50, len>=3, excl. Latin function words)
    alph_paras, alph_cnt = load_alphita_paragraphs()
    alph_mid_vocab = {
        w for w, c in alph_cnt.items() if 5 <= c <= 50 and len(w) >= 3 and w not in LATIN_FUNCTION_WORDS
    }
    alph_eval = measure_paragraph_repeat_lags(
        alph_paras, target_set=alph_mid_vocab, n_perm=1000, seed=115621
    )

    bq_sf = ms408_superfam["BalneoQ13"]
    hb_sf = ms408_superfam["HerbalB"]
    bq_mf = ms408_midfreq_content["BalneoQ13"]
    hb_mf = ms408_midfreq_content["HerbalB"]

    if bq_sf["same_line_pct_obs_vs_null_z_p"][3] < 0.01 and bq_sf["lag_le5_pct_obs_vs_null_z_p"][3] < 0.01:
        verdict = "SHORT_RANGE_SAME_LINE_REPEAT_BURST_CONFIRMED_AND_BENCHMARKED_VS_15C_LATIN"
    elif bq_mf["lag_le5_pct_obs_vs_null_z_p"][3] < 0.01:
        verdict = "GENERAL_SHORT_RANGE_BURST_IN_CONTENT_WORDS_SUPERFAM_DIFFUSE_WITHIN_PARAGRAPH"
    else:
        verdict = "PARAGRAPH_LEVEL_TOPIC_OR_CACHE_BURST_WITHOUT_LOCAL_LAG_CLUSTERING"

    out = {
        "experiment": "Exp1156",
        "title": "Physical Mechanism of Within-Paragraph Repeat Burstiness: Lag Decay (1..5), Same-Line vs Adjacent-Line, P0 Header Share & Real 15c CREMMA/Alphita Benchmark",
        "data_provenance": {
            "ms408": "[REAL-MS408] ZL3b-n.txt paragraphs + Exp1148 Lev=1 super-stem families",
            "cremma": f"[EXT-15C-REAL] local_data/external_15c/cremma_medieval_lat/ ({len(cremma_paras)} TextBlock paragraphs)",
            "alphita": f"[EXT-15C-REAL] local_data/external_15c/alphita_glossary.txt ({len(alph_paras)} entry paragraphs)",
        },
        "ms408_superstem_families": ms408_superfam,
        "ms408_midfreq_content_5_50": ms408_midfreq_content,
        "external_15c_midfreq_content_5_50": {
            "CREMMA_Medieval_LAT": cremma_eval,
            "Alphita_Medical_Glossary": alph_eval,
        },
        "summary": {
            "BalneoQ13_superfam_nRep_lag1_lag5_sameLine_z_p": [
                bq_sf["n_repeats"],
                bq_sf["lag1_pct_obs_vs_null_z_p"][0],
                bq_sf["lag_le5_pct_obs_vs_null_z_p"][0],
                bq_sf["same_line_pct_obs_vs_null_z_p"][0],
                bq_sf["lag_le5_pct_obs_vs_null_z_p"][2],
                bq_sf["lag_le5_pct_obs_vs_null_z_p"][3],
            ],
            "HerbalB_superfam_nRep_lag1_lag5_sameLine_z_p": [
                hb_sf["n_repeats"],
                hb_sf["lag1_pct_obs_vs_null_z_p"][0],
                hb_sf["lag_le5_pct_obs_vs_null_z_p"][0],
                hb_sf["same_line_pct_obs_vs_null_z_p"][0],
                hb_sf["lag_le5_pct_obs_vs_null_z_p"][2],
                hb_sf["lag_le5_pct_obs_vs_null_z_p"][3],
            ],
            "BalneoQ13_midfreq_lag1_lag5_sameLine_z": [
                bq_mf["lag1_pct_obs_vs_null_z_p"][0],
                bq_mf["lag_le5_pct_obs_vs_null_z_p"][0],
                bq_mf["same_line_pct_obs_vs_null_z_p"][0],
                bq_mf["lag_le5_pct_obs_vs_null_z_p"][2],
            ],
            "HerbalB_midfreq_lag1_lag5_sameLine_z": [
                hb_mf["lag1_pct_obs_vs_null_z_p"][0],
                hb_mf["lag_le5_pct_obs_vs_null_z_p"][0],
                hb_mf["same_line_pct_obs_vs_null_z_p"][0],
                hb_mf["lag_le5_pct_obs_vs_null_z_p"][2],
            ],
            "CREMMA_15c_midfreq_lag1_lag5_sameLine_z": [
                cremma_eval["lag1_pct_obs_vs_null_z_p"][0],
                cremma_eval["lag_le5_pct_obs_vs_null_z_p"][0],
                cremma_eval["same_line_pct_obs_vs_null_z_p"][0],
                cremma_eval["lag_le5_pct_obs_vs_null_z_p"][2],
            ],
            "Alphita_15c_midfreq_lag1_lag5_sameLine_z": [
                alph_eval["lag1_pct_obs_vs_null_z_p"][0],
                alph_eval["lag_le5_pct_obs_vs_null_z_p"][0],
                alph_eval["same_line_pct_obs_vs_null_z_p"][0],
                alph_eval["lag_le5_pct_obs_vs_null_z_p"][2],
            ],
            "BalneoQ13_P0_anchor_vs_baseline_pct": bq_sf["p0_line_repeat_anchor_pct_vs_baseline"],
            "HerbalB_P0_anchor_vs_baseline_pct": hb_sf["p0_line_repeat_anchor_pct_vs_baseline"],
            "verdict": verdict,
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    res = run_exp1156()
    print(json.dumps(res["summary"], indent=2, ensure_ascii=False))
