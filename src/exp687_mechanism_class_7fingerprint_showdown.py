#!/usr/bin/env python3
"""
Exp687 (Breakthrough 2): 9-Mechanism 7-Fingerprint Breakthrough Showdown
=========================================================================
With Syllable-Split Natural Language decisively falsified by Exp683-684, WHICH concrete
generation / encoding mechanism class simultaneously matches MS 408's 7 breakthrough fingerprints?
  1. mean_tok_len (~4.99 ch)
  2. h2_bits (~1.61 bits)
  3. inline_excess_mi (~0.179 bits)
  4. wrap_retention_pct (~6.0%)
  5. max_wlast_or (~27.4x)
  6. adj_len_r (+0.1556, POSITIVE!)
  7. k1000_merge_pct (~4.44% — true word boundaries!)

Evaluated across 9 concrete corpora/mechanisms:
  1. Voynich_MS408_Actual
  2. TimmSchinner_Official (2020 self-citation generator)
  3. Greshko_Naibbe_Official (2025 homophonic/card cipher)
  4. DeNovo_15c_SlotWorkshop (Exp63 calibrated slot-morpheme workshop)
  5. Abjad_Latin_Celsus (vowel-stripped Latin)
  6. Abjad_Old_Italian (vowel-stripped Old Italian)
  7. Medieval_Latin_Macer (authentic 11c herbal hexameter)
  8. Medieval_Latin_Apicius (authentic Roman/medieval recipes)
  9. SyllableSplit_Latin (falsified Exp683 benchmark)
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp683_syllable_split_natural_language_6fingerprint_showdown import calc_h2, calc_mi, syllabify_word
from exp63_gate18_m_truncation_and_split_codex_auroc import synthesize_gate18_denovo_15c_workshop_codex

VOWELS = set("aeiouy")


def strip_vowels_abjad(w: str) -> str:
    c = "".join(ch for ch in w if ch not in VOWELS)
    return c if c else w[0]


def k1000_pmi_merge_pct(lines_ws: list[list[str]], K: int = 1000) -> float:
    toks = [w for ws in lines_ws for w in ws]
    n_tok = len(toks)
    if n_tok < 100:
        return 0.0
    unig = Counter(toks)
    big = Counter()
    total_adj = 0
    for ws in lines_ws:
        for j in range(len(ws) - 1):
            big[(ws[j], ws[j + 1])] += 1
            total_adj += 1
    if total_adj == 0:
        return 0.0
    pmis = []
    for (a, b), c in big.items():
        if c >= 5:
            p_ab = c / total_adj
            p_a = unig[a] / n_tok
            p_b = unig[b] / n_tok
            pmi = float(np.log2(p_ab / (p_a * p_b)))
            if pmi > 0:
                pmis.append((pmi, (a, b)))
    pmis.sort(reverse=True)
    merge_set = {pair for _, pair in pmis[:K]}
    merged = 0
    for ws in lines_ws:
        j = 0
        while j < len(ws) - 1:
            if (ws[j], ws[j + 1]) in merge_set:
                merged += 1
                j += 2
            else:
                j += 1
    return round(100.0 * merged / total_adj, 2)


def eval_7fingerprints(name: str, lines_ws: list[list[str]]) -> dict:
    in_pairs, wrap_pairs = [], []
    in_l1, in_l2 = [], []
    all_ws = []
    wl_end, int_end = Counter(), Counter()

    for idx, ws in enumerate(lines_ws):
        if len(ws) < 2:
            continue
        all_ws.extend(ws)
        for j in range(len(ws) - 1):
            a, b = ws[j], ws[j + 1]
            if a and b:
                in_pairs.append((a[-1], b[0]))
                in_l1.append(len(a))
                in_l2.append(len(b))
        for j, w in enumerate(ws):
            if len(w) >= 2:
                if j == len(ws) - 1:
                    wl_end[w[-1]] += 1
                else:
                    int_end[w[-1]] += 1
        if idx + 1 < len(lines_ws) and lines_ws[idx + 1]:
            a, b = ws[-1], lines_ws[idx + 1][0]
            if a and b:
                wrap_pairs.append((a[-1], b[0]))

    rng = np.random.default_rng(687)
    raw_in = calc_mi(in_pairs)
    xs_in = [x for x, _ in in_pairs]
    ys_in = [y for _, y in in_pairs]
    null_in = []
    for _ in range(30):
        yp = ys_in.copy()
        rng.shuffle(yp)
        null_in.append(calc_mi(list(zip(xs_in, yp))))
    ex_in = raw_in - float(np.mean(null_in))

    raw_wr = calc_mi(wrap_pairs)
    xs_wr = [x for x, _ in wrap_pairs]
    ys_wr = [y for _, y in wrap_pairs]
    null_wr = []
    for _ in range(30):
        yp = ys_wr.copy()
        rng.shuffle(yp)
        null_wr.append(calc_mi(list(zip(xs_wr, yp))))
    ex_wr = raw_wr - float(np.mean(null_wr))
    wrap_ret = (100.0 * ex_wr / ex_in) if ex_in > 1e-4 else 0.0

    tot_wl = sum(wl_end.values())
    tot_in = sum(int_end.values())
    max_or = 1.0
    max_ch = "-"
    for ch, c_wl in wl_end.items():
        if c_wl >= 15:
            c_in = int_end[ch]
            or_v, _ = fisher_exact([[c_wl, tot_wl - c_wl], [c_in, tot_in - c_in]])
            if np.isfinite(or_v) and or_v > max_or:
                max_or = float(or_v)
                max_ch = ch

    r_len, p_len = spearmanr(in_l1, in_l2) if len(in_l1) >= 20 else (0.0, 1.0)
    if np.isnan(r_len):
        r_len, p_len = 0.0, 1.0

    h2 = calc_h2(all_ws)
    m_len = float(np.mean([len(w) for w in all_ws]))
    m_pct = k1000_pmi_merge_pct(lines_ws, K=1000)

    return {
        "mechanism": name,
        "n_lines": len(lines_ws),
        "n_tokens": len(all_ws),
        "mean_tok_len": round(m_len, 2),
        "h2_bits": round(h2, 3),
        "inline_excess_mi": round(ex_in, 4),
        "wrap_retention_pct": round(wrap_ret, 1),
        "max_wlast_or": round(max_or, 2),
        "max_wlast_end": max_ch,
        "adj_len_r": round(float(r_len), 4),
        "adj_len_p": float(f"{p_len:.3e}"),
        "k1000_merge_pct": m_pct,
    }


def wrap_words(words: list[str], wpl: int = 8) -> list[list[str]]:
    return [words[i:i + wpl] for i in range(0, len(words) - wpl + 1, wpl)]


def run_exp687() -> dict:
    # 1. MS 408
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_lines = [[t.word for t in ln.tokens] for ln in lines if ln.locus_class == "P" and len(ln.tokens) >= 2]

    # 2. Timm-Schinner Official
    ts_raw = (ROOT / "data/external_benchmarks/timm_schinner_official_generated_text.txt").read_text(encoding="utf-8")
    ts_lines = [re.findall(r"[a-z]+", ln.lower()) for ln in ts_raw.splitlines() if ln.strip()]
    ts_lines = [ws for ws in ts_lines if len(ws) >= 2]

    # 3. Greshko Naibbe Official
    nb_raw = (ROOT / "data/greshko_naibbe/nathist_output_ciphertext_respaced.txt").read_text(encoding="utf-8")
    nb_words = re.findall(r"[a-z]+", nb_raw.lower())[:35000]
    nb_lines = wrap_words(nb_words, 8)

    # 4. DeNovo 15c Slot-Morpheme Workshop (Exp63)
    dn_codex = synthesize_gate18_denovo_15c_workshop_codex(seed=687)
    dn_lines = [ln for f in dn_codex for p in f["paragraphs"] for ln in p if len(ln) >= 2]

    # 5-6. Abjad Latin & Old Italian
    lat_words = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").lower())[:25000]
    ita_words = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8").lower())[:25000]
    abj_lat_lines = wrap_words([strip_vowels_abjad(w) for w in lat_words], 8)
    abj_ita_lines = wrap_words([strip_vowels_abjad(w) for w in ita_words], 8)

    # 7-8. Medieval Latin Macer & Apicius
    med = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    macer_lines = [ws for ws in med["Macer_Floridus_DeViribusHerbarum_11c"]["authentic_hexameter_lines"] if isinstance(ws, list) and len(ws) >= 2]
    if not macer_lines:
        macer_lines = [re.findall(r"[a-z]+", ln.lower()) for ln in med["Macer_Floridus_DeViribusHerbarum_11c"]["authentic_hexameter_lines"] if isinstance(ln, str)]
        macer_lines = [ws for ws in macer_lines if len(ws) >= 2]
    apic_raw = med["Apicius_DeReCoquinaria_LibriI_III"]["authentic_recipe_clause_lines"]
    apic_lines = [ws for ws in apic_raw if isinstance(ws, list) and len(ws) >= 2]
    if not apic_lines:
        apic_lines = [re.findall(r"[a-z]+", ln.lower()) for ln in apic_raw if isinstance(ln, str)]
        apic_lines = [ws for ws in apic_lines if len(ws) >= 2]

    # 9. SyllableSplit Latin
    syl_lat_lines = []
    for i in range(0, len(lat_words) - 8, 4):
        chunk = lat_words[i:i + 4]
        syls = [s for w in chunk for s in syllabify_word(w)]
        if len(syls) >= 2:
            syl_lat_lines.append(syls)

    streams = [
        ("Voynich_MS408_Actual", ms_lines),
        ("DeNovo_15c_SlotWorkshop", dn_lines),
        ("TimmSchinner_Official", ts_lines),
        ("Greshko_Naibbe_Official", nb_lines),
        ("Abjad_Latin_Celsus", abj_lat_lines),
        ("Abjad_Old_Italian", abj_ita_lines),
        ("Medieval_Latin_Macer", macer_lines),
        ("Medieval_Latin_Apicius", apic_lines),
        ("SyllableSplit_Latin", syl_lat_lines),
    ]

    results = [eval_7fingerprints(name, lns) for name, lns in streams]

    # Compute standardized 7D Euclidean distance to MS 408
    feat_keys = ["mean_tok_len", "h2_bits", "inline_excess_mi", "wrap_retention_pct", "max_wlast_or", "adj_len_r", "k1000_merge_pct"]
    mat = np.array([[r[k] for k in feat_keys] for r in results], dtype=float)
    # Log-transform max_wlast_or so 27.4 doesn't dwarf everything
    mat[:, 4] = np.log2(np.maximum(mat[:, 4], 1.0))
    mu = mat.mean(axis=0)
    sd = np.where(mat.std(axis=0) > 1e-9, mat.std(axis=0), 1.0)
    Z = (mat - mu) / sd
    for i, r in enumerate(results):
        d7 = float(np.linalg.norm(Z[i] - Z[0]))
        r["dist_7d_to_ms408"] = round(d7, 3)

    ranked_non_ms = sorted(results[1:], key=lambda x: x["dist_7d_to_ms408"])
    n_pos_adj = sum(1 for r in results[1:] if r["adj_len_r"] >= 0.05)

    out = {
        "experiment": "Exp687 (Breakthrough 2): 9-Mechanism 7-Fingerprint Breakthrough Showdown (Incl. adj_len_r & k1000_merge_pct)",
        "mechanisms": results,
        "ranked_closest_to_ms408": [{"rank": i + 1, "mechanism": r["mechanism"], "dist_7d": r["dist_7d_to_ms408"], "adj_len_r": r["adj_len_r"], "h2_bits": r["h2_bits"], "k1000_merge_pct": r["k1000_merge_pct"]} for i, r in enumerate(ranked_non_ms)],
        "summary": {
            "rank1_closest_mechanism": ranked_non_ms[0]["mechanism"],
            "rank1_dist_7d": ranked_non_ms[0]["dist_7d_to_ms408"],
            "rank2_closest_mechanism": ranked_non_ms[1]["mechanism"],
            "rank2_dist_7d": ranked_non_ms[1]["dist_7d_to_ms408"],
            "n_external_with_pos_adj_len_r_ge_005": n_pos_adj,
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp687_mechanism_class_7fingerprint_showdown.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=" * 102)
    print("EXP687 — 9-MECHANISM 7-FINGERPRINT BREAKTHROUGH SHOWDOWN")
    print("=" * 102)
    print(f"{'Mechanism':26s} | {'Len':>4s} | {'h2':>5s} | {'inMI':>6s} | {'Wrap%':>5s} | {'WL_OR':>5s} | {'adj_r':>7s} | {'Mrg%':>5s} | {'d7D':>5s}")
    print("-" * 102)
    for r in results:
        print(f"{r['mechanism']:26s} | {r['mean_tok_len']:4.2f} | {r['h2_bits']:5.3f} | {r['inline_excess_mi']:6.4f} | {r['wrap_retention_pct']:5.1f} | {r['max_wlast_or']:5.2f} | {r['adj_len_r']:+7.4f} | {r['k1000_merge_pct']:5.2f} | {r['dist_7d_to_ms408']:5.3f}")
    return out


if __name__ == "__main__":
    run_exp687()
