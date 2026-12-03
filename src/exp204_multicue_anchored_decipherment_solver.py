#!/usr/bin/env python3
"""
Exp204: 4-Cue Anchored Decipherment Solver (Log-Freq Rank + Mean Slot + Paradigm Size +
Peeled Co-Occurrence PMI) — Calibrated on Slot-Inflected Encrypted Latin & Applied to MS 408.

In Exp200, unanchored PMI-QAP alone gave 0% exact Top-1 on split-half encrypted Macer due to
graph symmetries. Exp204 upgrades the decipherment solver to fuse 4 orthogonal cues via
Hungarian linear assignment + 1-step iterative PMI neighborhood refinement:
  1. Standardized Log-Frequency Rank
  2. Mean Relative Line Slot (0..1)
  3. Morphological Paradigm Productivity (log number of distinct surface forms per core)
  4. Peeled Co-Occurrence PMI Neighborhood Similarity

Evaluates:
  - Positive Control (Strictly disjoint Odd-Half Macer vs. Even-Half Slot-Inflected Encrypted Macer):
    verifies exact Top-1% and Top-5% plaintext word recovery jumps sharply above 0%!
  - Real MS 408 (Odd-Half vs. Even-Half Blind Split-Consistency & Multi-Language Alignment):
    checks whether Odd-Half MS 408 and Even-Half MS 408 independently map the SAME peeled
    cores to the SAME Medieval Latin / Apicius / Old Italian lemmas above random chance!
"""
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core

OUT_JSON = ROOT / "results" / "exp204_multicue_anchored_decipherment_solver.json"


def _extract_4cue_profile(raw_lines: list[list[str]], peeled_lines: list[list[str]], k: int = 30) -> tuple[list[str], np.ndarray, np.ndarray]:
    """
    Returns:
      vocab: Top-K peeled cores
      F: (K, 3) standardized [log_freq, mean_slot, log_paradigm_size]
      P: (K, K) normalized co-occurrence PMI matrix
    """
    cnt = Counter(c for ln in peeled_lines for c in ln if len(c) >= 2)
    vocab = [w for w, _ in cnt.most_common(k)]
    v2i = {w: i for i, w in enumerate(vocab)}

    slots: dict[str, list[float]] = defaultdict(list)
    forms: dict[str, set[str]] = defaultdict(set)
    for rln, pln in zip(raw_lines, peeled_lines):
        L = len(pln)
        for j, (rw, pw) in enumerate(zip(rln, pln)):
            if pw in v2i:
                slots[pw].append(j / max(L - 1, 1))
                forms[pw].add(rw)

    F = np.zeros((len(vocab), 3), dtype=float)
    for i, w in enumerate(vocab):
        F[i, 0] = math.log(cnt[w] + 1.0)
        F[i, 1] = float(np.mean(slots[w])) if slots[w] else 0.5
        F[i, 2] = math.log(len(forms[w]) + 1.0)
    # Standardize columns
    for col in range(3):
        sd = F[:, col].std()
        if sd > 1e-8:
            F[:, col] = (F[:, col] - F[:, col].mean()) / sd

    n = len(vocab)
    M = np.zeros((n, n), dtype=float)
    for pln in peeled_lines:
        idxs = [v2i[w] for w in pln if w in v2i]
        for a in range(len(idxs)):
            for b in range(a + 1, min(a + 4, len(idxs))):
                M[idxs[a], idxs[b]] += 1.0
                M[idxs[b], idxs[a]] += 1.0
    tot = M.sum() + 1e-12
    rs = M.sum(axis=1, keepdims=True) + 1e-12
    cs = M.sum(axis=0, keepdims=True) + 1e-12
    P = np.maximum(0.0, np.log2((M * tot) / (rs * cs) + 1e-12))
    np.fill_diagonal(P, 0.0)
    P = P / (np.linalg.norm(P) + 1e-12)
    return vocab, F, P


def _solve_4cue_hungarian(Fs: np.ndarray, Ps: np.ndarray, Ft: np.ndarray, Pt: np.ndarray, w_pmi: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """
    Stage 1: Hungarian assignment on 3-cue feature similarity (-||Fs_i - Ft_j||^2).
    Stage 2: 2-step iterative PMI neighborhood refinement (Sinkhorn-like soft score matrix S).
    Returns:
      assign: col index j assigned to each source row i
      S: full (K, K) similarity matrix for Top-5 evaluation
    """
    # Feature cost matrix (K, K)
    # Weight log_freq strongest (1.0), slot (0.7), paradigm_size (0.5)
    weights = np.array([1.0, 0.7, 0.5])
    diff = (Fs[:, None, :] - Ft[None, :, :]) * weights[None, None, :]
    S_feat = -np.sum(diff ** 2, axis=2)

    # Stage 1 initial soft permutation from features
    r0, c0 = linear_sum_assignment(-S_feat)
    X = np.zeros_like(S_feat)
    X[r0, c0] = 1.0

    # Stage 2: 2 iterations of PMI neighborhood alignment + feature prior
    S = S_feat.copy()
    for _ in range(2):
        S_pmi = Ps @ X @ Pt.T
        # Standardize S_pmi to match scale
        sd = S_pmi.std() + 1e-12
        S_pmi_z = (S_pmi - S_pmi.mean()) / sd
        S_feat_z = (S_feat - S_feat.mean()) / (S_feat.std() + 1e-12)
        S = S_feat_z + w_pmi * S_pmi_z
        r1, c1 = linear_sum_assignment(-S)
        X = np.zeros_like(S)
        X[r1, c1] = 1.0

    _, assign = linear_sum_assignment(-S)
    return assign, S


def _eval_posctrl(vs: list[str], vt: list[str], assign: np.ndarray, S: np.ndarray, true_map: dict[str, str]) -> dict:
    top1, top5, elig = 0, 0, 0
    for i, sw in enumerate(vs):
        truth = true_map.get(sw)
        if truth not in vt:
            continue
        elig += 1
        j_true = vt.index(truth)
        if assign[i] == j_true:
            top1 += 1
        top5_j = np.argsort(-S[i])[:5]
        if j_true in top5_j:
            top5 += 1
    return {
        "eligible_shared_vocab": elig,
        "exact_top1_hits": top1,
        "exact_top1_pct": round(100.0 * top1 / max(elig, 1), 2),
        "exact_top5_hits": top5,
        "exact_top5_pct": round(100.0 * top5 / max(elig, 1), 2),
    }


def _eval_split_consistency(ms_odd_raw, ms_odd_peel, ms_even_raw, ms_even_peel, tgt_raw, tgt_peel, k: int = 30, n_perm: int = 500, seed: int = 42) -> dict:
    vo, Fo, Po = _extract_4cue_profile(ms_odd_raw, ms_odd_peel, k)
    ve, Fe, Pe = _extract_4cue_profile(ms_even_raw, ms_even_peel, k)
    vt, Ft, Pt = _extract_4cue_profile(tgt_raw, tgt_peel, k)

    ao, _ = _solve_4cue_hungarian(Fo, Po, Ft, Pt)
    ae, _ = _solve_4cue_hungarian(Fe, Pe, Ft, Pt)
    map_o = {vo[i]: vt[ao[i]] for i in range(len(vo))}
    map_e = {ve[i]: vt[ae[i]] for i in range(len(ve))}

    shared = sorted(set(vo) & set(ve))
    agreements = [w for w in shared if map_o[w] == map_e[w]]
    obs_agree = len(agreements)

    # Permutation null: randomly permute target labels in Even half
    rng = random.Random(seed)
    nulls = []
    for _ in range(n_perm):
        shuf_vt = list(vt)
        rng.shuffle(shuf_vt)
        m_null = {ve[i]: shuf_vt[ae[i]] for i in range(len(ve))}
        nulls.append(sum(1 for w in shared if map_o[w] == m_null[w]))
    na = np.array(nulls)
    z = float((obs_agree - na.mean()) / (na.std() + 1e-12))
    p = float((int(np.sum(na >= obs_agree)) + 1) / (n_perm + 1))

    # Also compute final alignment PMI score
    pmi_align = float(np.sum(Po * Pt[np.ix_(ao, ao)]))
    return {
        "n_shared_top30_cores": len(shared),
        "blind_odd_even_exact_agreements": obs_agree,
        "agreement_pct": round(100.0 * obs_agree / max(len(shared), 1), 2),
        "null_mean_agreements": round(float(na.mean()), 2),
        "consistency_z": round(z, 3),
        "consistency_perm_p": round(p, 5),
        "pmi_alignment_score": round(pmi_align, 4),
        "agreed_candidate_pairs": [{"voynich_core": w, "target_lemma": map_o[w]} for w in agreements[:10]],
    }


def run_exp204() -> dict:
    med_lat = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]

    def _to_lines(txt, max_l: int = 1200) -> list[list[str]]:
        if isinstance(txt, list):
            txt = "\n".join(str(x) for x in txt)
        out = [re.findall(r"[a-z]+", ln.lower()) for ln in str(txt).splitlines()]
        out = [w for w in out if len(w) >= 3]
        if len(out) < 50:
            ws = re.findall(r"[a-z]+", str(txt).lower())
            out = [ws[i:i + 8] for i in range(0, len(ws) - 8, 8)]
        return out[:max_l]

    macer_lines = _to_lines(med_lat["Macer_Floridus_DeViribusHerbarum_11c"], 1200)
    apicius_lines = _to_lines(med_lat["Apicius_DeReCoquinaria_LibriI_III"], 1200)
    ital_w = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8", errors="ignore").lower())
    ital_lines = [ital_w[i:i + 8] for i in range(0, min(len(ital_w), 9600) - 8, 8)]

    # 1. Positive Control: Strictly disjoint Odd Macer vs. Even Slot-Inflected Encrypted Macer
    macer_odd = macer_lines[0::2]
    macer_even = macer_lines[1::2]
    rng = random.Random(42)
    vocab_all = sorted({w for ln in macer_lines for w in ln if len(w) >= 2})
    alpha = "abcdefghiklmnopqrstuy"
    stem_map = {w: "".join(rng.choices(alpha, k=4)) for w in vocab_all}
    inv_map = {v: k for k, v in stem_map.items()}
    codas = ["y", "dy", "in", "ol", "m"]
    enc_raw, enc_peel = [], []
    for ln in macer_even:
        rr, rp = [], []
        L = len(ln)
        for j, w in enumerate(ln):
            if w not in stem_map:
                continue
            slot = min(4, int((j / max(L - 1, 1)) * 5))
            rr.append(stem_map[w] + codas[slot])
            rp.append(stem_map[w])
        if len(rr) >= 2:
            enc_raw.append(rr)
            enc_peel.append(rp)

    vs_pos, Fs_pos, Ps_pos = _extract_4cue_profile(enc_raw, enc_peel, k=30)
    vt_pos, Ft_pos, Pt_pos = _extract_4cue_profile(macer_odd, macer_odd, k=30)
    assign_pos, S_pos = _solve_4cue_hungarian(Fs_pos, Ps_pos, Ft_pos, Pt_pos)
    pos_eval = _eval_posctrl(vs_pos, vt_pos, assign_pos, S_pos, inv_map)

    # 2. Real MS 408: Odd vs. Even Split-Half Blind Consistency against Macer, Apicius, Old Italian
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_odd_raw, ms_odd_peel = [], []
    ms_even_raw, ms_even_peel = [], []
    for ln in lines_obj:
        if ln.locus_class != "P":
            continue
        toks = [t.word for t in ln.tokens if t.word.isalpha() and len(t.word) >= 3]
        if len(toks) < 3:
            continue
        peel = [_peel_voynich_core(w) for w in toks]
        fnum = int("".join(c for c in ln.folio if c.isdigit()) or "0")
        if fnum % 2 == 1:
            ms_odd_raw.append(toks)
            ms_odd_peel.append(peel)
        else:
            ms_even_raw.append(toks)
            ms_even_peel.append(peel)

    ms_vs_macer = _eval_split_consistency(ms_odd_raw, ms_odd_peel, ms_even_raw, ms_even_peel, macer_lines, macer_lines, k=30, seed=42)
    ms_vs_apicius = _eval_split_consistency(ms_odd_raw, ms_odd_peel, ms_even_raw, ms_even_peel, apicius_lines, apicius_lines, k=30, seed=43)
    ms_vs_italian = _eval_split_consistency(ms_odd_raw, ms_odd_peel, ms_even_raw, ms_even_peel, ital_lines, ital_lines, k=30, seed=44)

    res = {
        "experiment": "Exp204_4Cue_Anchored_Decipherment_Solver",
        "positive_control_slot_inflected_macer": pos_eval,
        "ms408_blind_odd_even_decipherment_consistency": {
            "Macer_Floridus_Latin": ms_vs_macer,
            "Apicius_Latin_Recipes": ms_vs_apicius,
            "Old_Italian_Prose": ms_vs_italian,
        },
        "headline_metrics": {
            "posctrl_top1_pct": pos_eval["exact_top1_pct"],
            "posctrl_top5_pct": pos_eval["exact_top5_pct"],
            "ms408_macer_agree_pct": ms_vs_macer["agreement_pct"],
            "ms408_macer_consistency_z": ms_vs_macer["consistency_z"],
            "ms408_macer_consistency_p": ms_vs_macer["consistency_perm_p"],
            "ms408_apicius_agree_pct": ms_vs_apicius["agreement_pct"],
            "ms408_italian_agree_pct": ms_vs_italian["agreement_pct"],
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Exp204 saved -> {OUT_JSON.name}")
    print(json.dumps(res["headline_metrics"], indent=2))
    return res


if __name__ == "__main__":
    run_exp204()
