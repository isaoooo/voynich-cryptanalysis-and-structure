#!/usr/bin/env python3
"""
Exp215: The Famous "Sorted-Letter / Intra-Word Anagram Cipher" Hypothesis (Stolfi / Schinner / Guy).

A classic Voynich decipherment hypothesis proposes that MS 408's rigid intra-word character
order (`q-o-k-e-e-d-y`) and unusually low conditional character entropy (`H2 ~ 2.1b`) arise
because plaintext Latin or Italian words had their letters ALPHABETICALLY SORTED (anagrammed)
before substitution — which would simultaneously explain why normal directed character/syllable
transition QAP fails (Exp214)!

Exp215 tests this hypothesis directly on two fronts:
  1. Structural Fingerprint Test: Alphabetically sort letters inside every word of Medieval Latin
     (Macer Floridus) and Old Italian (1,200-line matched windows) and measure:
       - Within-word conditional char entropy `H2` (does sorting drop Latin `H2` to MS 408's `~2.1b`?)
       - 5-gram ECC auto-correction rate
       - The 3-Way Paradox (`Wrap MI < 75%` x `Cross-Line d=1 > 1.15x` x `OOV Morph Slot r > 0.35`)!
  2. Order-Invariant Multiset Anagram Decipherment Test:
       - Treats every word as an unordered character multiset (bag-of-chars) and runs frequency-
         ranked character-co-occurrence QAP (symmetric within-word char co-occurrence, invariant
         to intra-word letter order!).
       - Calibrated on a strict Positive Control (Sorted-Letter Encrypted Latin) to test whether
         MS 408's unordered character co-occurrence matches Sorted Latin or Sorted Old Italian!
"""
import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp182_external_research_integration_audit import _line_metrics
from exp193_timm_plus_reset_adversarial_duel import _load_ms408_1200, _cross_line_d1_priming, _oov_morph_slot_r

OUT_JSON = ROOT / "results" / "exp215_sorted_letter_anagram_cipher_audit.json"


def _char_h2(lines: list[list[str]]) -> float:
    uni = Counter()
    bi = Counter()
    for ln in lines:
        for w in ln:
            s = "^" + w + "$"
            for ch in s[:-1]:
                uni[ch] += 1
            for a, b in zip(s, s[1:]):
                bi[(a, b)] += 1
    tot = sum(bi.values()) + 1e-12
    h2 = 0.0
    for (a, b), c in bi.items():
        h2 -= (c / tot) * math.log2(c / max(uni[a], 1))
    return round(h2, 3)


def _eval_stream(lines: list[list[str]]) -> dict:
    lm = _line_metrics(lines)
    d1 = _cross_line_d1_priming(lines, seed=42)
    oov = _oov_morph_slot_r(lines, seed=42)
    pw = lm["wrap_mi_retention_pct"] < 75.0
    pd = d1["adj_over_distant_ratio"] > 1.15
    po = oov > 0.35
    return {
        "char_H2_bits": _char_h2(lines),
        "ecc_5gram_pct": lm.get("ecc_5gram_pct", lm.get("ecc_5gram_correct_pct", 0.0)),
        "wrap_mi_retention_pct": lm["wrap_mi_retention_pct"],
        "cross_line_d1_ratio": d1["adj_over_distant_ratio"],
        "oov_morph_slot_r": oov,
        "paradox_gates_of_3": int(pw) + int(pd) + int(po),
    }


def _unordered_char_cooc(words: list[str], k: int = 18) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Build Top-K char log-freq vector and symmetric within-word co-occurrence PMI matrix (100% anagram-invariant!)."""
    cnt = Counter(ch for w in words for ch in w)
    vocab = [c for c, _ in cnt.most_common(k)]
    v2i = {c: i for i, c in enumerate(vocab)}
    M = np.zeros((k, k), dtype=float)
    for w in words:
        cs = sorted({v2i[c] for c in w if c in v2i})
        for i in range(len(cs)):
            for j in range(i + 1, len(cs)):
                M[cs[i], cs[j]] += 1.0
                M[cs[j], cs[i]] += 1.0
    tot = M.sum() + 1e-12
    rs = M.sum(axis=1, keepdims=True) + 1e-12
    cs = M.sum(axis=0, keepdims=True) + 1e-12
    P = np.maximum(0.0, np.log2((M * tot) / (rs * cs) + 1e-12))
    np.fill_diagonal(P, 0.0)
    P = P / (np.linalg.norm(P) + 1e-12)
    F = np.array([math.log(cnt[c] + 1.0) for c in vocab], dtype=float)
    F = (F - F.mean()) / (F.std() + 1e-12)
    return vocab, F, P


def _align_anagram_chars(Fs, Ps, Ft, Pt, n_perm: int = 500, seed: int = 42) -> tuple[np.ndarray, dict]:
    S_f = -((Fs[:, None] - Ft[None, :]) ** 2)
    S_fz = (S_f - S_f.mean()) / (S_f.std() + 1e-12)
    r0, c0 = linear_sum_assignment(-S_fz)
    X = np.zeros_like(S_fz)
    X[r0, c0] = 1.0
    S = S_fz.copy()
    for _ in range(3):
        S_p = Ps @ X @ Pt.T
        S_pz = (S_p - S_p.mean()) / (S_p.std() + 1e-12)
        S = S_fz + 2.5 * S_pz
        r1, c1 = linear_sum_assignment(-S)
        X = np.zeros_like(S)
        X[r1, c1] = 1.0
    _, asg = linear_sum_assignment(-S)
    obs = float(np.sum(Ps * Pt[np.ix_(asg, asg)]))
    rng = np.random.default_rng(seed)
    nulls = [float(np.sum(Ps * Pt[np.ix_(pr, pr)])) for pr in (rng.permutation(Pt.shape[0]) for _ in range(n_perm))]
    na = np.array(nulls)
    z = float((obs - na.mean()) / (na.std() + 1e-12))
    p = float((int(np.sum(na >= obs)) + 1) / (n_perm + 1))
    return asg, {"anagram_cooc_score": round(obs, 4), "null_mean": round(float(na.mean()), 4), "rel_z": round(z, 3), "perm_p": round(p, 5)}


def run_exp215() -> dict:
    ms_lines = _load_ms408_1200()

    med_lat = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    mac_w = re.findall(r"[a-z]+", str(med_lat["Macer_Floridus_DeViribusHerbarum_11c"]).lower())
    mac_lines = [mac_w[i:i + 8] for i in range(0, min(len(mac_w), 9600) - 8, 8)][:1200]
    mac_sorted = [["".join(sorted(w)) for w in ln] for ln in mac_lines]

    ita_w = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8", errors="ignore").lower())
    ita_lines = [ita_w[i:i + 8] for i in range(0, min(len(ita_w), 9600) - 8, 8)][:1200]
    ita_sorted = [["".join(sorted(w)) for w in ln] for ln in ita_lines]

    part1 = {
        "MS408_Real": _eval_stream(ms_lines),
        "Sorted_Letter_Medieval_Latin": _eval_stream(mac_sorted),
        "Sorted_Letter_Old_Italian": _eval_stream(ita_sorted),
    }

    # Part 2: Order-Invariant Multiset Anagram Char Co-Occurrence QAP
    # Positive Control: Sorted + Monoalphabetic-Encrypted Macer Latin (even half vs odd half)
    mac_odd_w = [w for ln in mac_lines[0::2] for w in ln if len(w) >= 3]
    mac_even_w = [w for ln in mac_lines[1::2] for w in ln if len(w) >= 3]
    alpha = list("abcdefghijklmnopqrstuvwxyz")
    rng = random.Random(42)
    shuf = list(alpha)
    rng.shuffle(shuf)
    cmap = dict(zip(alpha, shuf))
    inv_cmap = {v: k for k, v in cmap.items()}
    enc_sorted_even = ["".join(sorted(cmap[c] for c in w if c in cmap)) for w in mac_even_w]

    K = 18
    vs_p, Fs_p, Ps_p = _unordered_char_cooc(enc_sorted_even, K)
    vt_p, Ft_p, Pt_p = _unordered_char_cooc(mac_odd_w, K)
    asg_p, st_pos = _align_anagram_chars(Fs_p, Ps_p, Ft_p, Pt_p, n_perm=500, seed=42)
    hits = sum(1 for i, c in enumerate(vs_p) if inv_cmap.get(c) == vt_p[asg_p[i]])
    st_pos["exact_char_recovery_pct"] = round(100.0 * hits / K, 2)

    ms_w = [w for ln in ms_lines for w in ln if len(w) >= 3]
    _, F_ms, P_ms = _unordered_char_cooc(ms_w, K)
    _, F_ml, P_ml = _unordered_char_cooc(mac_w[:9600], K)
    _, F_it, P_it = _unordered_char_cooc(ita_w[:9600], K)
    _, st_ms_lat = _align_anagram_chars(F_ms, P_ms, F_ml, P_ml, n_perm=500, seed=43)
    _, st_ms_ita = _align_anagram_chars(F_ms, P_ms, F_it, P_it, n_perm=500, seed=44)

    res = {
        "experiment": "Exp215_Sorted_Letter_Anagram_Cipher_Audit",
        "part1_structural_and_3way_paradox": part1,
        "part2_order_invariant_anagram_char_qap": {
            "Positive_Control_Sorted_Encrypted_Latin": st_pos,
            "MS408_vs_Medieval_Latin_Unordered": st_ms_lat,
            "MS408_vs_Old_Italian_Unordered": st_ms_ita,
        },
        "headline_metrics": {
            "ms408_char_H2": part1["MS408_Real"]["char_H2_bits"],
            "sorted_latin_char_H2": part1["Sorted_Letter_Medieval_Latin"]["char_H2_bits"],
            "sorted_latin_paradox_of_3": part1["Sorted_Letter_Medieval_Latin"]["paradox_gates_of_3"],
            "sorted_italian_paradox_of_3": part1["Sorted_Letter_Old_Italian"]["paradox_gates_of_3"],
            "posctrl_anagram_char_recovery_pct": st_pos["exact_char_recovery_pct"],
            "posctrl_anagram_z": st_pos["rel_z"],
            "ms408_vs_latin_anagram_z": st_ms_lat["rel_z"],
            "ms408_vs_latin_anagram_p": st_ms_lat["perm_p"],
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Exp215 saved -> {OUT_JSON.name}")
    print(json.dumps(res["headline_metrics"], indent=2))
    return res


if __name__ == "__main__":
    run_exp215()
