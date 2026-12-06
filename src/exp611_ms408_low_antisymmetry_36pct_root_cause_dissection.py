#!/usr/bin/env python3
"""
Exp611: Root-Cause Dissection of MS 408's Low Top-15 Antisymmetric Energy (36.2% vs 50.7-62.0% in Natural Languages) —
Single-Section/Single-Scribe Controls, Vocabulary Scale Sweep (K=10,15,25,40),
Token-Count-Matched Natural-Language Bootstrap, and Blind Odd->Even `S` vs `A` Signal Replication.

Prior-check context (src/check_prior_experiments.py):
  - Directly follows Exp610, which decomposed double-centered zero-diagonal 15x15 log-PMI
    matrices M = S + A and uncovered a sharp gap: MS 408 Currier-B has only 36.19%
    antisymmetric variance vs 50.69-61.95% in all 5 natural languages.
  - Tests 4 competing causes:
      1. Section-mixing dilution (Balneo S2 vs Q20 S3 vs Herbal-B vs Currier-A individually)
      2. Vocabulary scale artifact (K = 10, 15, 25, 40)
      3. Finite-sample size confound (token-count-matched 200x bootstrap of Celsus & Old Italian)
      4. True signal decomposition: blind Odd->Even correlation of S (symmetric co-occurrence)
         vs A (pure directed flow) + top symmetric bidirectional pairs vs top directed pairs.
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp604_external_top15_function_word_transition_network_qap_showdown import (
    _build_top15_pmi_matrix,
    _chunk_words,
)
from exp610_external_pure_antisymmetric_directed_flow_qap_showdown import _decompose

OUT_JSON = ROOT / "results" / "exp611_ms408_low_antisymmetry_36pct_root_cause_dissection.json"


def _analyze_stream(lines: list[list[str]], k: int = 15) -> dict:
    vocab = [w for w, _ in Counter(w for ws in lines for w in ws).most_common(k)]
    M = _build_top15_pmi_matrix(lines, vocab)
    S, A, fa = _decompose(M)

    # Blind Odd->Even replication of S and A (upper triangle for S and A)
    odd, even = lines[0::2], lines[1::2]
    So, Ao, fa_o = _decompose(_build_top15_pmi_matrix(odd, vocab))
    Se, Ae, fa_e = _decompose(_build_top15_pmi_matrix(even, vocab))
    iu = np.triu_indices(len(vocab), k=1)
    r_s, p_s = pearsonr(So[iu], Se[iu])
    r_a, p_a = pearsonr(Ao[iu], Ae[iu])
    return {
        "n_lines": len(lines),
        "n_tokens": sum(len(ws) for ws in lines),
        "k": len(vocab),
        "antisym_var_pct": round(100.0 * fa, 2),
        "sym_var_pct": round(100.0 * (1.0 - fa), 2),
        "odd_even_S_r": round(float(r_s), 4),
        "odd_even_S_p": float(f"{p_s:.3e}"),
        "odd_even_A_r": round(float(r_a), 4),
        "odd_even_A_p": float(f"{p_a:.3e}"),
    }


def run_exp611() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_b = [[t.word for t in ln.tokens] for ln in lines_obj if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and str(ln.language) == "B"]
    ms_a = [[t.word for t in ln.tokens] for ln in lines_obj if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and str(ln.language) == "A"]
    ms_bal = [[t.word for t in ln.tokens] for ln in lines_obj if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and str(ln.language) == "B" and ln.section == "B"]
    ms_q20 = [[t.word for t in ln.tokens] for ln in lines_obj if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and str(ln.language) == "B" and ln.section == "S"]
    ms_hb = [[t.word for t in ln.tokens] for ln in lines_obj if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and str(ln.language) == "B" and ln.section == "H"]

    ce_w = [w.lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text().split() if w.isalpha()]
    it_w = [w.lower() for w in (ROOT / "data/corpora_compact/italian_old_words.txt").read_text().split() if w.isalpha()]
    ce_l = _chunk_words(ce_w, 9)
    it_l = _chunk_words(it_w, 9)

    # 1. Section / Dialect isolation
    by_section = {
        "MS408_Currier_B_Full": _analyze_stream(ms_b, 15),
        "MS408_Currier_B_Balneo_S2": _analyze_stream(ms_bal, 15),
        "MS408_Currier_B_Q20_Recipes_S3": _analyze_stream(ms_q20, 15),
        "MS408_Currier_B_HerbalB": _analyze_stream(ms_hb, 15),
        "MS408_Currier_A_Full": _analyze_stream(ms_a, 15),
        "Latin_Celsus_MatchedLen": _analyze_stream(ce_l[:len(ms_b)], 15),
        "Old_Italian_MatchedLen": _analyze_stream(it_l[:len(ms_b)], 15),
    }

    # 2. Scale sweep K = 10, 15, 25, 40 (matched line count)
    scale_sweep = {}
    for k in (10, 15, 25, 40):
        scale_sweep[f"Top_{k}"] = {
            "MS408_Currier_B": _analyze_stream(ms_b, k),
            "Latin_Celsus_Matched": _analyze_stream(ce_l[:len(ms_b)], k),
            "Old_Italian_Matched": _analyze_stream(it_l[:len(ms_b)], k),
        }

    # 3. 200x Token-matched bootstrap of Celsus and Old Italian vs MS 408 Currier-B (36.19%)
    rng = random.Random(42)
    n_b = len(ms_b)
    ms_fa = by_section["MS408_Currier_B_Full"]["antisym_var_pct"]
    boot = {}
    for name, corpus_lines in [("Latin_Celsus", ce_l), ("Old_Italian", it_l)]:
        vals = []
        v_all = [w for w, _ in Counter(w for ws in corpus_lines for w in ws).most_common(15)]
        for _ in range(200):
            samp = rng.sample(corpus_lines, min(n_b, len(corpus_lines)))
            _, _, fa = _decompose(_build_top15_pmi_matrix(samp, v_all))
            vals.append(100.0 * fa)
        arr = np.array(vals)
        z = (ms_fa - arr.mean()) / max(arr.std(), 1e-9)
        p = (int(np.sum(arr <= ms_fa)) + 1) / 201.0
        boot[name] = {
            "mean_antisym_pct": round(float(arr.mean()), 2),
            "sd_antisym_pct": round(float(arr.std()), 2),
            "ms408_z_vs_corpus": round(float(z), 2),
            "empirical_p_ms408_lower": round(float(p), 4),
        }

    # 4. Top symmetric co-occurring pairs vs top antisymmetric directed pairs in MS 408 Currier-B
    v_ms = [w for w, _ in Counter(w for ws in ms_b for w in ws).most_common(15)]
    S_ms, A_ms, _ = _decompose(_build_top15_pmi_matrix(ms_b, v_ms))
    sym_pairs, anti_pairs = [], []
    for i in range(15):
        for j in range(i + 1, 15):
            sym_pairs.append({"pair": f"{v_ms[i]} <-> {v_ms[j]}", "S": round(float(S_ms[i, j]), 3), "A": round(float(A_ms[i, j]), 3)})
            if A_ms[i, j] >= 0:
                anti_pairs.append({"dir": f"{v_ms[i]} -> {v_ms[j]}", "A": round(float(A_ms[i, j]), 3), "S": round(float(S_ms[i, j]), 3)})
            else:
                anti_pairs.append({"dir": f"{v_ms[j]} -> {v_ms[i]}", "A": round(float(-A_ms[i, j]), 3), "S": round(float(S_ms[i, j]), 3)})
    sym_pairs.sort(key=lambda x: x["S"], reverse=True)
    anti_pairs.sort(key=lambda x: x["A"], reverse=True)

    out = {
        "experiment": "Exp611: Root-Cause Dissection of MS 408's Low Top-15 Antisymmetric Energy (36.2% vs 51-62% in Natural Languages)",
        "section_and_dialect_isolation": by_section,
        "vocabulary_scale_sweep": scale_sweep,
        "token_matched_200x_bootstrap_vs_ms408": boot,
        "ms408_top8_symmetric_bidirectional_pairs": sym_pairs[:8],
        "ms408_top8_antisymmetric_directed_pairs": anti_pairs[:8],
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp611()
