#!/usr/bin/env python3
"""
Exp690 (690-Experiment Milestone / Breakthrough 2): Re-Diagnosing MS 408 After Multi-Stroke
EVA Glyph Collapse (Paleo-L2 & BPE-35) — Word-Length Symmetry, ECC Redundancy & Writing-System Map
==================================================================================================
Exp688 showed that collapsing multi-stroke EVA units (BPE-35) catapults MS 408's conditional
entropy h2 from 1.606 to 2.373 bits — matching Normal Latin (2.421) and Old Italian (2.309)!

Critical breakthrough test:
  Once EVA's multi-stroke decomposition bias is removed (Paleo-L2 & BPE-35), do MS 408's OTHER
  famous "alien" statistical anomalies ALSO normalize into standard natural-language / Abjad
  ranges, OR do they remain uniquely Voynichese?
  We measure 6 core invariants across MS 408 (Raw EVA, Paleo-L2, BPE-35) vs Normal Latin,
  Normal Old Italian, Abjad Latin, and Mandarin Pinyin:
    1. Mean word length (symbols)
    2. Word-length Coefficient of Variation (CV = std / mean) — MS 408 is famously tight/Binomial!
    3. Word-length Skewness — MS 408 is famously symmetric (~0) vs right-skewed natural langs!
    4. Conditional glyph entropy h2 (bits/symbol)
    5. 1-Symbol Error-Detection Rate (%) & Unique-Repair Rate (%) on a 1,500-token blind sample!
    6. Within-line adjacent symbol-length correlation adj_len_r!
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import skew, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp688_eva_multistroke_glyph_collapse_entropy_and_len_audit import calc_h1_h2_tokens, tokenize_paleo

VOWELS = set("aeiouy")


def apply_bpe_k(lines_ws: list[list[str]], k_merges: int) -> list[list[list[str]]]:
    type_counts = Counter(w for ln in lines_ws for w in ln)
    type_syms = {w: list(w) for w in type_counts}
    for _ in range(k_merges):
        pair_counts = Counter()
        for w, cnt in type_counts.items():
            syms = type_syms[w]
            for j in range(len(syms) - 1):
                pair_counts[(syms[j], syms[j + 1])] += cnt
        if not pair_counts:
            break
        (a, b), _ = pair_counts.most_common(1)[0]
        ab = a + b
        for w in type_counts:
            syms = type_syms[w]
            if len(syms) < 2:
                continue
            new_s = []
            j = 0
            while j < len(syms):
                if j + 1 < len(syms) and syms[j] == a and syms[j + 1] == b:
                    new_s.append(ab)
                    j += 2
                else:
                    new_s.append(syms[j])
                    j += 1
            type_syms[w] = new_s
    return [[type_syms[w] for w in ln] for ln in lines_ws]


def eval_ecc_and_profile(name: str, lines_seqs: list[list[list[str]]], seed: int = 690) -> dict:
    all_seqs = [tuple(s) for ln in lines_seqs for s in ln if s]
    lens = np.array([len(s) for s in all_seqs], dtype=float)
    m_len = float(np.mean(lens))
    sd_len = float(np.std(lens))
    cv_len = sd_len / m_len if m_len > 0 else 0.0
    sk_len = float(skew(lens))
    h1, h2 = calc_h1_h2_tokens([list(s) for s in all_seqs])

    # Word unigram entropy & TTR
    wc = Counter(all_seqs)
    n_tok = len(all_seqs)
    h_word = -sum((c / n_tok) * np.log2(c / n_tok) for c in wc.values())
    ttr = len(wc) / n_tok

    # Adjacent symbol-length correlation
    l1, l2 = [], []
    for ln in lines_seqs:
        for j in range(len(ln) - 1):
            l1.append(len(ln[j]))
            l2.append(len(ln[j + 1]))
    r_adj, _ = spearmanr(l1, l2)
    r_adj = 0.0 if np.isnan(r_adj) else float(r_adj)

    # 1-Symbol Substitution ECC on tokens of length >= 2 (1,500 random tokens)
    # Build lexicon from Odd lines (train), test on Even lines (blind) for zero leakage!
    odd_lex = Counter(tuple(s) for i, ln in enumerate(lines_seqs) if i % 2 == 0 for s in ln if len(s) >= 2)
    alph = sorted({g for s in odd_lex for g in s})
    even_toks = [tuple(s) for i, ln in enumerate(lines_seqs) if i % 2 == 1 for s in ln if len(s) >= 2 and tuple(s) in odd_lex]

    rng = np.random.default_rng(seed)
    n_eval = min(1200, len(even_toks))
    idxs = rng.choice(len(even_toks), size=n_eval, replace=False) if n_eval > 0 else []
    detected = 0
    unique_repaired = 0
    for ix in idxs:
        orig = even_toks[ix]
        pos = int(rng.integers(0, len(orig)))
        cur_g = orig[pos]
        # Pick a different symbol from alphabet
        cand_g = alph[int(rng.integers(0, len(alph)))]
        while cand_g == cur_g and len(alph) > 1:
            cand_g = alph[int(rng.integers(0, len(alph)))]
        corrupted = orig[:pos] + (cand_g,) + orig[pos + 1:]
        if corrupted not in odd_lex:
            detected += 1
            # Check how many 1-sub neighbors exist in odd_lex
            n_hits = 0
            for p2 in range(len(corrupted)):
                for g2 in alph:
                    if g2 == corrupted[p2]:
                        continue
                    nb = corrupted[:p2] + (g2,) + corrupted[p2 + 1:]
                    if nb in odd_lex:
                        n_hits += 1
                        if n_hits > 1:
                            break
                if n_hits > 1:
                    break
            if n_hits == 1:
                unique_repaired += 1

    det_pct = 100.0 * detected / n_eval if n_eval else 0.0
    rep_pct = 100.0 * unique_repaired / n_eval if n_eval else 0.0

    return {
        "stream": name,
        "alphabet_size": len(alph),
        "mean_len": round(m_len, 2),
        "len_cv": round(cv_len, 3),
        "len_skewness": round(sk_len, 3),
        "h2_bits": round(h2, 3),
        "h_word_bits": round(h_word, 2),
        "ttr": round(ttr, 4),
        "ecc_detect_pct": round(det_pct, 1),
        "ecc_unique_repair_pct": round(rep_pct, 1),
        "adj_len_r": round(r_adj, 4),
    }


def run_exp690() -> dict:
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_lines = [[t.word for t in ln.tokens] for ln in lines if ln.locus_class == "P" and len(ln.tokens) >= 2]

    lat_words = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").lower())[:34800]
    ita_words = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8").lower())[:34800]
    lat_lines = [lat_words[i:i + 8] for i in range(0, len(lat_words) - 8, 8)]
    ita_lines = [ita_words[i:i + 8] for i in range(0, len(ita_words) - 8, 8)]

    abj_lat_lines = [["".join(c for c in w if c not in VOWELS) or w[0] for w in ln] for ln in lat_lines]

    pin_map = {}
    for ln in (ROOT / "data/corpora_compact/pinyin_mandarin.tsv").read_text(encoding="utf-8").splitlines():
        parts = ln.split("\t")
        if len(parts) >= 3:
            ch = parts[0]
            py = ("" if parts[1] == "0" else parts[1]) + parts[2]
            if py.isalpha():
                pin_map[ch] = py
    bc_txt = (ROOT / "data/corpora_compact/bencao_train.txt").read_text(encoding="utf-8")[:40000]
    pin_words = [pin_map[c] for c in bc_txt if c in pin_map][:34800]
    pin_lines = [pin_words[i:i + 8] for i in range(0, len(pin_words) - 8, 8)]

    ms_raw = [[list(w) for w in ln] for ln in ms_lines]
    ms_paleo2 = [[tokenize_paleo(w, 2) for w in ln] for ln in ms_lines]
    ms_bpe35 = apply_bpe_k(ms_lines, 35)
    lat_raw = [[list(w) for w in ln] for ln in lat_lines]
    ita_raw = [[list(w) for w in ln] for ln in ita_lines]
    abj_raw = [[list(w) for w in ln] for ln in abj_lat_lines]
    pin_raw_s = [[list(w) for w in ln] for ln in pin_lines]

    profiles = [
        eval_ecc_and_profile("MS408_Raw_EVA", ms_raw, seed=6901),
        eval_ecc_and_profile("MS408_Paleo_L2", ms_paleo2, seed=6902),
        eval_ecc_and_profile("MS408_BPE35_Collapsed", ms_bpe35, seed=6903),
        eval_ecc_and_profile("Normal_Latin_Celsus", lat_raw, seed=6904),
        eval_ecc_and_profile("Normal_Old_Italian", ita_raw, seed=6905),
        eval_ecc_and_profile("Abjad_Latin_Celsus", abj_raw, seed=6906),
        eval_ecc_and_profile("Mandarin_Pinyin", pin_raw_s, seed=6907),
    ]

    # Compare distances of MS408_BPE35_Collapsed to external corpora on 5D (len_cv, len_skewness, h2_bits, ecc_detect_pct, adj_len_r)
    keys5 = ["len_cv", "len_skewness", "h2_bits", "ecc_detect_pct", "adj_len_r"]
    mat = np.array([[p[k] for k in keys5] for p in profiles], dtype=float)
    mu = mat.mean(axis=0)
    sd = np.where(mat.std(axis=0) > 1e-9, mat.std(axis=0), 1.0)
    Z = (mat - mu) / sd
    for i, p in enumerate(profiles):
        p["dist_5d_to_bpe35"] = round(float(np.linalg.norm(Z[i] - Z[2])), 3)
        p["dist_5d_to_raw_ms408"] = round(float(np.linalg.norm(Z[i] - Z[0])), 3)

    ext_ranked = sorted(profiles[3:], key=lambda x: x["dist_5d_to_bpe35"])

    out = {
        "experiment": "Exp690 (690-Exp Milestone / Breakthrough 2): Re-Diagnosing MS 408 After Multi-Stroke EVA Collapse (Paleo-L2 & BPE-35)",
        "profiles": profiles,
        "closest_external_to_bpe35": [{"rank": i + 1, "stream": r["stream"], "dist_5d": r["dist_5d_to_bpe35"], "h2": r["h2_bits"], "ecc_det": r["ecc_detect_pct"], "cv": r["len_cv"], "skew": r["len_skewness"]} for i, r in enumerate(ext_ranked)],
        "summary": {
            "raw_ecc_detect_pct": profiles[0]["ecc_detect_pct"],
            "bpe35_ecc_detect_pct": profiles[2]["ecc_detect_pct"],
            "latin_ecc_detect_pct": profiles[3]["ecc_detect_pct"],
            "raw_len_cv": profiles[0]["len_cv"],
            "bpe35_len_cv": profiles[2]["len_cv"],
            "latin_len_cv": profiles[3]["len_cv"],
            "bpe35_len_skew": profiles[2]["len_skewness"],
            "latin_len_skew": profiles[3]["len_skewness"],
            "closest_external_to_bpe35_name": ext_ranked[0]["stream"],
            "closest_external_to_bpe35_dist": ext_ranked[0]["dist_5d_to_bpe35"],
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp690_690exp_milestone_bpe35_collapsed_ms408_rediagnosis.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=" * 106)
    print("EXP690 (690-EXP MILESTONE) — RE-DIAGNOSING MS 408 AFTER MULTI-STROKE EVA COLLAPSE")
    print("=" * 106)
    print(f"{'Stream':22s} | {'Alph':>4s} | {'Len':>4s} | {'CV':>5s} | {'Skew':>6s} | {'h2':>5s} | {'ECC_Det':>7s} | {'ECC_Rep':>7s} | {'adj_r':>7s} | {'dBPE':>5s}")
    print("-" * 106)
    for p in profiles:
        print(f"{p['stream']:22s} | {p['alphabet_size']:4d} | {p['mean_len']:4.2f} | {p['len_cv']:5.3f} | {p['len_skewness']:+6.3f} | {p['h2_bits']:5.3f} | {p['ecc_detect_pct']:6.1f}% | {p['ecc_unique_repair_pct']:6.1f}% | {p['adj_len_r']:+7.4f} | {p['dist_5d_to_bpe35']:5.3f}")
    return out


if __name__ == "__main__":
    run_exp690()
