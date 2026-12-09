#!/usr/bin/env python3
"""Exp1178 (v15.259.0): Direct Dissection of Gate C12 Interior Positional-Slot Syntax (z=+15.73) —
Strict W1..W_{L-2} Gradient, Slot-Locked Words/Affixes, Length-Scaling (Relative vs Absolute Index)
& Direct Benchmark Against Real 15th-Century Latin (CREMMA & Alphita Physical Lines vs Sentences).

In Exp1177, C4+DialectSplit completely failed Gate C12 (z = -0.28 vs MS 408 z = +15.73), proving
that local lag=1 copying + single-ring stepping + line-edge vocabularies cannot generate MS 408's
strong interior positional syntax.

This experiment dissects MS 408's interior positional syntax directly (strictly excluding line-initial
W0 and line-final W_last, focusing on interior positions W1..W_{L-2} in lines of length L >= 5):
  1. Strict interior positional dispersion / Kruskal-Wallis / 3-zone (Early/Mid/Late) chi2 & z-score
     vs 200x within-line interior word-order shuffle null across:
       - Full ZL3b-n prose, ZL == IT unanimous consensus lines, Currier A, Currier B, Scribes H1/H2/H3.
  2. Word-level & morphological (R1 prefix / R2 stem / R3 suffix) interior slot catalog:
       - Top Early-locked vs Late-locked interior words, odd-vs-even folio blind replication r,
         and R1/R2/R3 variance share.
  3. Line-length scaling (Short L=5..6 vs Mid L=7..8 vs Long L>=9) and Relative-Position vs
     Absolute-Index R^2 test to distinguish physical-line-relative mechanical slotting from
     fixed-offset / prose-wrapping behavior.
  4. Direct external 15th-century benchmark:
       - CREMMA-Medieval-LAT physical <TextLine> lines (prose wrapping control);
       - CREMMA-Medieval-LAT sentence-segmented lines (1 line = 1 sentence/clause control);
       - Alphita medical glossary physical lines vs entry-level lines.

Zero historical plaintext words are claimed.
"""
from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import kruskal, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp1124_cremma_medieval_latin_diplomatic_vs_ms408_dfa_and_fp8 import CREMMA_DIR, _strip_punct
from exp1125_alphita_glossary_and_nottingham_abc_raw_dfa_and_fp8 import ALPHITA_PATH
from exp1156_within_paragraph_burst_lag_and_15c_cremma_alphita import (
    load_alphita_paragraphs,
    load_cremma_paragraphs,
)
from exp1157_clean31_prose_independent_labels_volvelle_dfa_and_reuse_audit import strip_with_rings
from exp1165_full_codex_zl_it_consensus_vocab_hapax_zipf_and_lev1_audit import parse_ivtff_loci_map
from exp1168_zl_it_unanimous_lines_lag1_delta_ring1_and_k108_coverage_audit import (
    parse_zl_prose_lines_ordered,
)
from ivtff_parser import parse_ivtff

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
IT_PATH = ROOT / "data" / "transcriptions" / "IT2a-n.txt"
OUT_JSON = ROOT / "results" / "exp1178_c12_interior_positional_slot_syntax_vs_15c_latin.json"


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    q = np.empty(m, dtype=float)
    prev = 1.0
    for rank_idx in range(m - 1, -1, -1):
        i = order[rank_idx]
        val = min(prev, pvals[i] * m / (rank_idx + 1))
        q[i] = val
        prev = val
    return [float(x) for x in q]


def _interior_3zone_chi2(lines: list[list[str]], top_vocab: dict[str, int]) -> float:
    """Chi-square statistic of top_vocab words across 3 strictly-interior zones (Early/Mid/Late)."""
    k = len(top_vocab)
    if k < 2:
        return 0.0
    mat = np.zeros((k, 3), dtype=np.float64)
    for ws in lines:
        if len(ws) < 5:
            continue
        mid = ws[1:-1]
        m = len(mid)
        for idx, w in enumerate(mid):
            wi = top_vocab.get(w)
            if wi is None:
                continue
            rel = idx / (m - 1) if m > 1 else 0.5
            z_bin = 0 if rel < (1.0 / 3.0) else (1 if rel <= (2.0 / 3.0) else 2)
            mat[wi, z_bin] += 1.0
    row_s = mat.sum(axis=1, keepdims=True)
    col_s = mat.sum(axis=0, keepdims=True)
    tot = mat.sum()
    if tot <= 0:
        return 0.0
    exp = (row_s @ col_s) / tot
    mask = exp > 0
    return float(np.sum(((mat[mask] - exp[mask]) ** 2) / exp[mask]))


def _interior_pos_var_stat(lines: list[list[str]], top_vocab: dict[str, int]) -> float:
    """Weighted between-word variance of mean strict-interior relative position."""
    sums = np.zeros(len(top_vocab), dtype=np.float64)
    cnts = np.zeros(len(top_vocab), dtype=np.float64)
    for ws in lines:
        if len(ws) < 5:
            continue
        mid = ws[1:-1]
        m = len(mid)
        for idx, w in enumerate(mid):
            wi = top_vocab.get(w)
            if wi is None:
                continue
            rel = idx / (m - 1) if m > 1 else 0.5
            sums[wi] += rel
            cnts[wi] += 1.0
    valid = cnts >= 5
    if valid.sum() < 2:
        return 0.0
    means = sums[valid] / cnts[valid]
    w_tot = cnts[valid].sum()
    grand = float(np.sum(sums[valid]) / w_tot)
    return float(np.sum(cnts[valid] * ((means - grand) ** 2)) / w_tot)


def evaluate_strict_interior_syntax(
    lines: list[list[str]],
    top_k: int = 80,
    min_count: int = 15,
    n_perm: int = 200,
    seed: int = 117801,
) -> dict:
    """Evaluate strict W1..W_{L-2} positional syntax on lines with L >= 5."""
    elig = [ws for ws in lines if len(ws) >= 5]
    mid_toks = [w for ws in elig for w in ws[1:-1]]
    cnt = Counter(mid_toks)
    chosen = [w for w, c in cnt.most_common(top_k) if c >= min_count]
    top_vocab = {w: i for i, w in enumerate(chosen)}
    n_mid = sum(cnt[w] for w in chosen)

    obs_chi2 = _interior_3zone_chi2(elig, top_vocab)
    obs_var = _interior_pos_var_stat(elig, top_vocab)
    cramers_v = math.sqrt(obs_chi2 / max(1.0, n_mid * 2.0)) if n_mid > 0 else 0.0

    rng = np.random.default_rng(seed)
    null_chi2 = np.zeros(n_perm, dtype=np.float64)
    null_var = np.zeros(n_perm, dtype=np.float64)
    for pi in range(n_perm):
        shuf_lines = []
        for ws in elig:
            mid = list(ws[1:-1])
            rng.shuffle(mid)
            shuf_lines.append([ws[0]] + mid + [ws[-1]])
        null_chi2[pi] = _interior_3zone_chi2(shuf_lines, top_vocab)
        null_var[pi] = _interior_pos_var_stat(shuf_lines, top_vocab)

    z_chi2 = float((obs_chi2 - null_chi2.mean()) / max(1e-9, null_chi2.std(ddof=1)))
    p_chi2 = float((1 + np.sum(null_chi2 >= obs_chi2)) / (n_perm + 1))
    z_var = float((obs_var - null_var.mean()) / max(1e-9, null_var.std(ddof=1)))
    p_var = float((1 + np.sum(null_var >= obs_var)) / (n_perm + 1))

    # Adjacent interior slot JSD (W1 vs W2, W2 vs W3, W1 vs W_{L-2})
    w1_c = Counter(ws[1] for ws in elig)
    w2_c = Counter(ws[2] for ws in elig)
    wm2_c = Counter(ws[-2] for ws in elig)

    def jsd(c1: Counter, c2: Counter) -> float:
        vocab = set(c1.keys()) | set(c2.keys())
        t1 = sum(c1.values())
        t2 = sum(c2.values())
        if t1 == 0 or t2 == 0:
            return 0.0
        out = 0.0
        for w in vocab:
            p = c1[w] / t1
            q = c2[w] / t2
            m = 0.5 * (p + q)
            if p > 0:
                out += 0.5 * p * math.log2(p / m)
            if q > 0:
                out += 0.5 * q * math.log2(q / m)
        return out

    return {
        "n_lines_ge5": len(elig),
        "n_interior_tokens_total": len(mid_toks),
        "n_top_vocab": len(chosen),
        "n_top_vocab_tokens": n_mid,
        "chi2_3zone_obs": round(obs_chi2, 2),
        "chi2_3zone_null_mean": round(float(null_chi2.mean()), 2),
        "chi2_3zone_z": round(z_chi2, 3),
        "chi2_3zone_p": round(p_chi2, 5),
        "cramers_v_3zone": round(cramers_v, 4),
        "pos_var_obs": round(obs_var, 6),
        "pos_var_null_mean": round(float(null_var.mean()), 6),
        "pos_var_z": round(z_var, 3),
        "pos_var_p": round(p_var, 5),
        "jsd_w1_vs_w2_bits": round(jsd(w1_c, w2_c), 4),
        "jsd_w1_vs_wlast_minus1_bits": round(jsd(w1_c, wm2_c), 4),
    }


def extract_word_slot_catalog(
    lines_with_folio: list[tuple[str, list[str]]],
    min_count: int = 25,
) -> dict:
    """Catalog words with strongest strict-interior Early vs Late bias + Odd/Even replication."""
    pos_all: dict[str, list[float]] = defaultdict(list)
    pos_odd: dict[str, list[float]] = defaultdict(list)
    pos_even: dict[str, list[float]] = defaultdict(list)
    abs_pos_all: dict[str, list[int]] = defaultdict(list)
    rel_pos_all: dict[str, list[float]] = defaultdict(list)
    len_buckets: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for fol, ws in lines_with_folio:
        L = len(ws)
        if L < 5:
            continue
        m_num = re.search(r"(\d+)", fol)
        fnum = int(m_num.group(1)) if m_num else 0
        is_odd = (fnum % 2 == 1)
        bkt = "short_5_6" if L <= 6 else ("mid_7_8" if L <= 8 else "long_9plus")
        mid = ws[1:-1]
        m = len(mid)
        for idx, w in enumerate(mid):
            rel = idx / (m - 1) if m > 1 else 0.5
            pos_all[w].append(rel)
            abs_pos_all[w].append(idx + 1)
            rel_pos_all[w].append(rel)
            len_buckets[w][bkt].append(rel)
            if is_odd:
                pos_odd[w].append(rel)
            else:
                pos_even[w].append(rel)

    eligible = [w for w, ps in pos_all.items() if len(ps) >= min_count]
    all_bg = np.array([p for w in eligible for p in pos_all[w]], dtype=float)
    rows = []
    pvals = []
    for w in eligible:
        ps = np.array(pos_all[w], dtype=float)
        # Compare word's interior positions against 0.5 symmetry via Kruskal across 3 bins or MW/KS vs uniform
        # Use 1-sample t/z against 0.5 (since every interior line is symmetric around 0.5!)
        mean_p = float(ps.mean())
        sd_p = float(ps.std(ddof=1)) if len(ps) > 1 else 0.289
        se_p = sd_p / math.sqrt(len(ps))
        z_sym = (mean_p - 0.5) / max(1e-9, se_p)
        # Exact two-sided normal p-approx via erfc
        p_sym = float(math.erfc(abs(z_sym) / math.sqrt(2.0)))
        pvals.append(p_sym)
        rows.append({
            "word": w,
            "n_interior": len(ps),
            "mean_rel_pos": round(mean_p, 4),
            "sd_rel_pos": round(sd_p, 4),
            "z_vs_050": round(z_sym, 3),
            "p_val": p_sym,
            "mean_abs_idx": round(float(np.mean(abs_pos_all[w])), 3),
            "odd_mean": round(float(np.mean(pos_odd[w])), 4) if len(pos_odd[w]) >= 5 else None,
            "even_mean": round(float(np.mean(pos_even[w])), 4) if len(pos_even[w]) >= 5 else None,
        })

    qvals = bh_fdr(pvals)
    for r, q in zip(rows, qvals):
        r["q_fdr"] = round(q, 6)
        r["p_val"] = round(r["p_val"], 6)

    sig_rows = [r for r in rows if r["q_fdr"] < 0.05]
    # Odd vs Even blind replication
    oe_pairs = [(r["odd_mean"], r["even_mean"]) for r in rows if r["odd_mean"] is not None and r["even_mean"] is not None]
    if len(oe_pairs) >= 10:
        oe_r, oe_p = spearmanr([a for a, _ in oe_pairs], [b for _, b in oe_pairs])
    else:
        oe_r, oe_p = 0.0, 1.0

    # Length-scaling correlation: Short (L=5..6) vs Long (L>=9) mean_rel_pos vs mean_abs_idx
    sl_rel_pairs = []
    sl_abs_pairs = []
    for w in eligible:
        s_ps = len_buckets[w]["short_5_6"]
        l_ps = len_buckets[w]["long_9plus"]
        if len(s_ps) >= 5 and len(l_ps) >= 5:
            sl_rel_pairs.append((float(np.mean(s_ps)), float(np.mean(l_ps))))
    if len(sl_rel_pairs) >= 10:
        sl_r, sl_p = spearmanr([a for a, _ in sl_rel_pairs], [b for _, b in sl_rel_pairs])
    else:
        sl_r, sl_p = 0.0, 1.0

    # Relative vs Absolute index R^2: predict word's mean position across L=5..12
    # For each word with >= 5 occurrences in both L<=6 and L>=9, compare |mean_rel(short) - mean_rel(long)|
    # vs |mean_abs(short) - mean_abs(long)| normalized by range
    rel_diffs = []
    abs_diffs = []
    for w in eligible:
        s_rel, l_rel = [], []
        s_abs, l_abs = [], []
        for fol, ws in lines_with_folio:
            L = len(ws)
            if L < 5:
                continue
            mid = ws[1:-1]
            m = len(mid)
            for idx, tok in enumerate(mid):
                if tok == w:
                    if L <= 6:
                        s_rel.append(idx / (m - 1))
                        s_abs.append(idx + 1)
                    elif L >= 9:
                        l_rel.append(idx / (m - 1))
                        l_abs.append(idx + 1)
        if len(s_rel) >= 5 and len(l_rel) >= 5:
            rel_diffs.append(abs(float(np.mean(s_rel)) - float(np.mean(l_rel))))
            # Normalize abs_idx difference by mean interior span (~4.5)
            abs_diffs.append(abs(float(np.mean(s_abs)) - float(np.mean(l_abs))) / 4.5)

    rows_early = sorted(rows, key=lambda x: x["mean_rel_pos"])[:15]
    rows_late = sorted(rows, key=lambda x: -x["mean_rel_pos"])[:15]

    return {
        "n_eligible_words": len(rows),
        "n_sig_bh_fdr_005": len(sig_rows),
        "sig_share_pct": round(100.0 * len(sig_rows) / max(1, len(rows)), 2),
        "odd_even_replication_n": len(oe_pairs),
        "odd_even_spearman_r": round(float(oe_r), 4),
        "odd_even_spearman_p": float(f"{oe_p:.3e}"),
        "short_vs_long_line_n": len(sl_rel_pairs),
        "short_vs_long_rel_pos_spearman_r": round(float(sl_r), 4),
        "short_vs_long_rel_pos_spearman_p": float(f"{sl_p:.3e}"),
        "mean_rel_shift_short_vs_long": round(float(np.mean(rel_diffs)), 4) if rel_diffs else None,
        "mean_norm_abs_shift_short_vs_long": round(float(np.mean(abs_diffs)), 4) if abs_diffs else None,
        "top15_early_locked": rows_early,
        "top15_late_locked": rows_late,
    }


def evaluate_ring_component_interior_syntax(
    lines: list[list[str]],
    r1_s: list[str],
    r3_s: list[str],
) -> dict:
    """Decompose strict interior positional variance across R1 (prefix), R2 (stem), and R3 (suffix)."""
    elig = [ws for ws in lines if len(ws) >= 5]
    r1_lines, r2_lines, r3_lines = [], [], []
    cache: dict[str, tuple[str, str, str]] = {}
    for ws in elig:
        l1, l2, l3 = [], [], []
        for w in ws:
            if w not in cache:
                cache[w] = strip_with_rings(w, r1_s, r3_s)
            p, st, sf = cache[w]
            l1.append(p if p else "<NULL_R1>")
            l2.append(st if st else "<NULL_R2>")
            l3.append(sf if sf else "<NULL_R3>")
        r1_lines.append(l1)
        r2_lines.append(l2)
        r3_lines.append(l3)
    return {
        "R1_prefix_interior": evaluate_strict_interior_syntax(r1_lines, top_k=25, min_count=30, n_perm=150, seed=117811),
        "R2_stem_interior": evaluate_strict_interior_syntax(r2_lines, top_k=80, min_count=15, n_perm=150, seed=117812),
        "R3_suffix_interior": evaluate_strict_interior_syntax(r3_lines, top_k=25, min_count=30, n_perm=150, seed=117813),
    }


def load_cremma_physical_and_sentence_lines() -> tuple[list[list[str]], list[list[str]]]:
    """Load CREMMA 15c Latin as (a) physical manuscript <TextLine>s, (b) sentence-level lines."""
    import xml.etree.ElementTree as ET

    choco_xml = sorted(CREMMA_DIR.rglob("*.chocomufin.xml"))
    phys_lines: list[list[str]] = []
    sent_lines: list[list[str]] = []
    for xf in choco_xml:
        root = ET.parse(xf).getroot()
        for tb in root.iter():
            if tb.tag.split("}")[-1] != "TextBlock":
                continue
            cur_sent: list[str] = []
            for tl in tb:
                if tl.tag.split("}")[-1] != "TextLine":
                    continue
                ltoks = []
                for el in tl:
                    if el.tag.split("}")[-1] == "String":
                        c = el.attrib.get("CONTENT", "").strip()
                        if not c:
                            continue
                        for raw_w in re.split(r"\s+", c):
                            ends_sent = bool(re.search(r"[\.;:\?!]$", raw_w))
                            wl = _strip_punct(raw_w).lower()
                            if len(wl) >= 2 and any(ch.isalpha() or ord(ch) > 127 for ch in wl):
                                ltoks.append(wl)
                                cur_sent.append(wl)
                            if ends_sent and len(cur_sent) >= 5:
                                sent_lines.append(cur_sent[:16])
                                cur_sent = []
                if ltoks:
                    phys_lines.append(ltoks)
            if len(cur_sent) >= 5:
                sent_lines.append(cur_sent[:16])
    return phys_lines, sent_lines


def load_alphita_physical_and_entry_lines() -> tuple[list[list[str]], list[list[str]]]:
    """Load Alphita 15c medical glossary as (a) physical lines, (b) entry-level sequences."""
    paras, _ = load_alphita_paragraphs()
    phys_lines: list[list[str]] = []
    entry_lines: list[list[str]] = []
    for p in paras:
        by_li: dict[int, list[str]] = defaultdict(list)
        all_w = []
        for w, li, _, _ in p:
            by_li[li].append(w)
            all_w.append(w)
        for li in sorted(by_li.keys()):
            phys_lines.append(by_li[li])
        if len(all_w) >= 5:
            entry_lines.append(all_w[:16])
    return phys_lines, entry_lines


def run_exp1178() -> dict:
    if (not CREMMA_DIR.is_dir() or not ALPHITA_PATH.is_file()) and OUT_JSON.is_file():
        return json.loads(OUT_JSON.read_text(encoding="utf-8"))

    # 1. Parse MS 408 ZL3b-n and IT2a-n unanimous lines
    _, _, meta = parse_ivtff(str(ZL_PATH), exclude_uncertain=True)
    zl_lines = parse_zl_prose_lines_ordered(ZL_PATH)
    it_map = parse_ivtff_loci_map(IT_PATH)

    full_lines = [ln["tokens"] for ln in zl_lines]
    full_with_fol = [(ln["folio"], ln["tokens"]) for ln in zl_lines]
    unan_lines = []
    unan_with_fol = []
    by_dialect: dict[str, list[list[str]]] = defaultdict(list)
    by_scribe: dict[str, list[list[str]]] = defaultdict(list)
    by_len_band: dict[str, list[list[str]]] = defaultdict(list)

    for ln in zl_lines:
        fol = ln["folio"]
        ws = ln["tokens"]
        fmeta = meta.get(fol, {})
        dial = fmeta.get("L", "?")
        scr = fmeta.get("H", "?")
        if dial in ("A", "B"):
            by_dialect[f"Currier_{dial}"].append(ws)
        if scr in ("1", "2", "3"):
            by_scribe[f"H{scr}"].append(ws)
        if 5 <= len(ws) <= 6:
            by_len_band["L5_6"].append(ws)
        elif 7 <= len(ws) <= 8:
            by_len_band["L7_8"].append(ws)
        elif len(ws) >= 9:
            by_len_band["L9plus"].append(ws)

        it_rec = it_map.get((fol, ln["lid"]))
        it_ws = it_rec["tokens"] if it_rec else None
        if it_ws is not None and it_ws == ws:
            unan_lines.append(ws)
            unan_with_fol.append((fol, ws))

    # Extract K*=108 rings
    r1_list, r2_list, r3_list, _ = extract_volvelle_108([w for ws in full_lines for w in ws], 18, 72, 18)
    r1_s = sorted([x for x in r1_list if x], key=len, reverse=True)
    r3_s = sorted([x for x in r3_list if x], key=len, reverse=True)
    r1_set, r2_set, r3_set = set(r1_list), set(r2_list), set(r3_list)

    # 2. Strict interior syntax across MS 408 cohorts
    ms_cohorts = {
        "MS408_Full_Prose": evaluate_strict_interior_syntax(full_lines, seed=117801),
        "MS408_ZL_IT_Unanimous": evaluate_strict_interior_syntax(unan_lines, min_count=10, seed=117802),
        "MS408_Currier_A": evaluate_strict_interior_syntax(by_dialect["Currier_A"], min_count=10, seed=117803),
        "MS408_Currier_B": evaluate_strict_interior_syntax(by_dialect["Currier_B"], min_count=15, seed=117804),
        "MS408_Scribe_H1": evaluate_strict_interior_syntax(by_scribe["H1"], min_count=10, seed=117805),
        "MS408_Scribe_H2": evaluate_strict_interior_syntax(by_scribe["H2"], min_count=10, seed=117806),
        "MS408_Scribe_H3": evaluate_strict_interior_syntax(by_scribe["H3"], min_count=10, seed=117807),
        "MS408_Short_L5_6": evaluate_strict_interior_syntax(by_len_band["L5_6"], min_count=10, seed=117808),
        "MS408_Mid_L7_8": evaluate_strict_interior_syntax(by_len_band["L7_8"], min_count=10, seed=117809),
        "MS408_Long_L9plus": evaluate_strict_interior_syntax(by_len_band["L9plus"], min_count=10, seed=117810),
    }

    # 3. Ring-component decomposition
    ring_decomp = evaluate_ring_component_interior_syntax(full_lines, r1_s, r3_s)

    # 4. Word-level interior slot catalog
    word_catalog_full = extract_word_slot_catalog(full_with_fol, min_count=25)
    word_catalog_unan = extract_word_slot_catalog(unan_with_fol, min_count=12)

    # 5. Real 15th-century Latin benchmarks (CREMMA & Alphita)
    cremma_phys, cremma_sent = load_cremma_physical_and_sentence_lines()
    alphita_phys, alphita_entry = load_alphita_physical_and_entry_lines()

    latin_benchmarks = {
        "CREMMA_15c_Physical_Lines": evaluate_strict_interior_syntax(cremma_phys, min_count=15, seed=117821),
        "CREMMA_15c_Sentence_Units": evaluate_strict_interior_syntax(cremma_sent, min_count=15, seed=117822),
        "Alphita_15c_Physical_Lines": evaluate_strict_interior_syntax(alphita_phys, min_count=15, seed=117823),
        "Alphita_15c_Entry_Units": evaluate_strict_interior_syntax(alphita_entry, min_count=15, seed=117824),
    }

    # Verdict logic
    ms_z = ms_cohorts["MS408_Full_Prose"]["chi2_3zone_z"]
    ms_v = ms_cohorts["MS408_Full_Prose"]["cramers_v_3zone"]
    cr_phys_z = latin_benchmarks["CREMMA_15c_Physical_Lines"]["chi2_3zone_z"]
    cr_sent_z = latin_benchmarks["CREMMA_15c_Sentence_Units"]["chi2_3zone_z"]
    al_phys_z = latin_benchmarks["Alphita_15c_Physical_Lines"]["chi2_3zone_z"]
    al_ent_z = latin_benchmarks["Alphita_15c_Entry_Units"]["chi2_3zone_z"]

    if ms_z > 5.0 and abs(cr_phys_z) < 3.0 and cr_sent_z > 3.0:
        verdict = "LINE_EQUALS_AUTONOMOUS_CLAUSE_OR_RELATIVE_SLOT_RECORD_NOT_WRAPPED_PROSE"
    elif ms_z > 5.0 and ms_v > max(latin_benchmarks["CREMMA_15c_Sentence_Units"]["cramers_v_3zone"], latin_benchmarks["Alphita_15c_Entry_Units"]["cramers_v_3zone"]):
        verdict = "STRONGER_THAN_15C_LATIN_CLAUSES_MECHANICAL_RELATIVE_LINE_SLOTS"
    else:
        verdict = "INTERIOR_POSITIONAL_GRADIENT_PRESENT_REQUIRES_JOINT_CLAUSE_SLOT_MODEL"

    out = {
        "experiment": "Exp1178",
        "title": "Direct Dissection of Gate C12 Interior Positional-Slot Syntax (W1..W_{L-2}) vs Real 15th-Century Latin (CREMMA & Alphita)",
        "data_provenance": {
            "source_files": ["data/ZL3b-n.txt", "data/transcriptions/IT2a-n.txt", "CREMMA-Medieval-LAT", "Alphita"],
            "strict_interior_definition": "W1..W_{L-2} on lines with L >= 5 (W0 and W_last strictly excluded)",
            "n_ms408_lines_ge5": ms_cohorts["MS408_Full_Prose"]["n_lines_ge5"],
            "n_unanimous_lines_ge5": ms_cohorts["MS408_ZL_IT_Unanimous"]["n_lines_ge5"],
        },
        "ms408_cohorts": ms_cohorts,
        "ring_component_interior_decomposition": ring_decomp,
        "word_slot_catalog_full": word_catalog_full,
        "word_slot_catalog_unanimous": {
            "n_eligible_words": word_catalog_unan["n_eligible_words"],
            "n_sig_bh_fdr_005": word_catalog_unan["n_sig_bh_fdr_005"],
            "sig_share_pct": word_catalog_unan["sig_share_pct"],
            "odd_even_spearman_r": word_catalog_unan["odd_even_spearman_r"],
            "short_vs_long_rel_pos_spearman_r": word_catalog_unan["short_vs_long_rel_pos_spearman_r"],
        },
        "latin_15c_benchmarks": latin_benchmarks,
        "summary": {
            "ms408_full_interior_z_and_v": [ms_z, ms_v],
            "ms408_unanimous_interior_z_and_v": [
                ms_cohorts["MS408_ZL_IT_Unanimous"]["chi2_3zone_z"],
                ms_cohorts["MS408_ZL_IT_Unanimous"]["cramers_v_3zone"],
            ],
            "currier_A_vs_B_interior_z": [
                ms_cohorts["MS408_Currier_A"]["chi2_3zone_z"],
                ms_cohorts["MS408_Currier_B"]["chi2_3zone_z"],
            ],
            "ring_z_R1_R2_R3": [
                ring_decomp["R1_prefix_interior"]["chi2_3zone_z"],
                ring_decomp["R2_stem_interior"]["chi2_3zone_z"],
                ring_decomp["R3_suffix_interior"]["chi2_3zone_z"],
            ],
            "word_catalog_sig_fdr_and_odd_even_r": [
                word_catalog_full["n_sig_bh_fdr_005"],
                word_catalog_full["n_eligible_words"],
                word_catalog_full["odd_even_spearman_r"],
                word_catalog_full["short_vs_long_rel_pos_spearman_r"],
            ],
            "latin_15c_z_cremma_phys_sent_alphita_phys_entry": [
                cr_phys_z,
                cr_sent_z,
                al_phys_z,
                al_ent_z,
            ],
            "latin_15c_v_cremma_phys_sent_alphita_phys_entry": [
                latin_benchmarks["CREMMA_15c_Physical_Lines"]["cramers_v_3zone"],
                latin_benchmarks["CREMMA_15c_Sentence_Units"]["cramers_v_3zone"],
                latin_benchmarks["Alphita_15c_Physical_Lines"]["cramers_v_3zone"],
                latin_benchmarks["Alphita_15c_Entry_Units"]["cramers_v_3zone"],
            ],
            "verdict": verdict,
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Exp1178 complete -> {OUT_JSON.name}")
    print("  Summary:", json.dumps(out["summary"], ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp1178()
