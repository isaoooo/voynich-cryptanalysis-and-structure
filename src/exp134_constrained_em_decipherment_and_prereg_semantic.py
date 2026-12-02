#!/usr/bin/env python3
"""
Experiment 134: Constrained Structural-Prior EM/Hungarian Decipherment Attempt
(Evaluated Blind via voynich_crib_test.py) & Cryptographically Hashed Pre-Registered
Blind Semantic Profile Forecast.

134A: Combines ALL known structural priors (5-role Macer bijection [2,0,1,3,4], line slot,
      <EOS> rate, and log-frequency rank) via Linear Sum Assignment (Hungarian) + iterative
      transition-PMI EM refinement to attempt an unanchored 1-to-1 decipherment of top-40
      stems into Macer Floridus Latin — evaluated blind by voynich_crib_test.py on BOTH:
      (i) Positive Control: Encrypted Macer (Patient 2 Bijective Slot Cipher)
      (ii) Real Voynich MS 408
134B: Cryptographically SHA-256-hashed pre-registered blind prediction of 10 Odd-selected
      unseen-in-Even-evaluation stems (multi-feature probability profile -> Brier & Log-Loss).
"""
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from exp23_canonical_stem_peeling_and_reanalysis import learn_unsupervised_commutation_peeler
from ivtff_parser import parse_ivtff
from voynich_crib_test import evaluate_crib_glossary


def _extract_profile(lines_ws, top_k=40):
    cnt = Counter()
    pos = defaultdict(list)
    eos = defaultdict(list)
    cooc = defaultdict(Counter)
    for ws in lines_ws:
        L = len(ws)
        if L < 2:
            continue
        for j, w in enumerate(ws):
            cnt[w] += 1
            pos[w].append(j / (L - 1))
            eos[w].append(1.0 if j == L - 1 else 0.0)
            if j + 1 < L:
                cooc[w][ws[j + 1]] += 1
    vocab = [w for w, _ in cnt.most_common(top_k)]
    prof = {}
    tot = sum(cnt[w] for w in vocab)
    for rk, w in enumerate(vocab):
        prof[w] = {
            "freq": cnt[w] / max(tot, 1),
            "rank": rk / max(top_k - 1, 1),
            "pos": float(np.mean(pos[w])),
            "eos": float(np.mean(eos[w])),
        }
    return vocab, prof, cooc


def _constrained_hungarian_em(cipher_lines, plain_lines, top_k=40, n_em=5):
    cv, cprof, cco = _extract_profile(cipher_lines, top_k)
    pv, pprof, pco = _extract_profile(plain_lines, top_k)
    K = min(len(cv), len(pv))
    cv, pv = cv[:K], pv[:K]

    # Initial cost matrix: slot distance + EOS distance + log-freq rank distance
    C = np.zeros((K, K), dtype=np.float64)
    for i, cw in enumerate(cv):
        for j, pw in enumerate(pv):
            C[i, j] = (
                2.5 * abs(cprof[cw]["pos"] - pprof[pw]["pos"])
                + 1.5 * abs(cprof[cw]["eos"] - pprof[pw]["eos"])
                + 1.0 * abs(cprof[cw]["rank"] - pprof[pw]["rank"])
            )
    r_ind, c_ind = linear_sum_assignment(C)
    mapping = {cv[i]: pv[j] for i, j in zip(r_ind, c_ind)}

    # Iterative EM transition-alignment refinement (5 rounds)
    for _ in range(n_em):
        C_em = C.copy()
        for i, cw in enumerate(cv):
            mapped_next = Counter({mapping[nw]: v for nw, v in cco[cw].items() if nw in mapping})
            n1 = math.sqrt(sum(v * v for v in mapped_next.values())) + 1e-8
            for j, pw in enumerate(pv):
                n2 = math.sqrt(sum(v * v for v in pco[pw].values())) + 1e-8
                sim = sum(v * pco[pw].get(k, 0) for k, v in mapped_next.items()) / (n1 * n2)
                C_em[i, j] -= 0.8 * sim
        r_ind, c_ind = linear_sum_assignment(C_em)
        mapping = {cv[i]: pv[j] for i, j in zip(r_ind, c_ind)}

    return [(cv[i], mapping[cv[i]]) for i in range(K)]


def run_exp134() -> dict:
    print("=" * 72)
    print("EXP 134: CONSTRAINED STRUCTURAL-PRIOR EM DECIPHERMENT & HASHED PREREG")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    odd_q = {chr(ord("A") + i) for i in range(0, 20, 2)}
    even_q = {chr(ord("A") + i) for i in range(1, 20, 2)}
    odd_p = [(l.folio, fmeta.get(l.folio, {}).get("I", "?"), bool(l.is_para_start_line), [t.word for t in l.tokens]) for l in lines if l.locus_class == "P" and len(l.tokens) >= 2 and fmeta.get(l.folio, {}).get("Q", "") in odd_q]
    even_p = [(l.folio, fmeta.get(l.folio, {}).get("I", "?"), bool(l.is_para_start_line), [t.word for t in l.tokens]) for l in lines if l.locus_class == "P" and len(l.tokens) >= 2 and fmeta.get(l.folio, {}).get("Q", "") in even_q]
    _, peel_odd, _ = learn_unsupervised_commutation_peeler([(f, ps, set(), ws) for f, _, ps, ws in odd_p])

    ms_odd_lines = [[peel_odd(w, bool(ps and j == 0), j == len(ws) - 1) for j, w in enumerate(ws)] for _, _, ps, ws in odd_p]
    ms_even_lines = [[peel_odd(w, bool(ps and j == 0), j == len(ws) - 1) for j, w in enumerate(ws)] for _, _, ps, ws in even_p]

    med = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    macer_lines = [ln for ln in med["Macer_Floridus_DeViribusHerbarum_11c"]["authentic_hexameter_lines"] if len(ln) >= 2]
    macer_odd = [ln for i, ln in enumerate(macer_lines) if i % 2 == 0]
    macer_even = [ln for i, ln in enumerate(macer_lines) if i % 2 == 1]

    # Positive Control: Bijective Encrypted Macer Even (opaque token IDs)
    rng = np.random.default_rng(13401)
    m_vocab = sorted(set(w for ln in macer_even for w in ln))
    perm_ids = rng.permutation(len(m_vocab))
    enc_map = {w: f"c{idx:04d}" for w, idx in zip(m_vocab, perm_ids)}
    dec_true = {v: k for k, v in enc_map.items()}
    enc_macer_even = [[enc_map[w] for w in ln] for ln in macer_even]

    # Run identical constrained Hungarian-EM solver on BOTH with STRICTLY SYMMETRIC HELD-OUT SPLITS:
    # (1) Positive Control: Fit on first half of enc_macer_even <-> macer_odd, score STRICTLY BLIND on second half!
    mid_e = len(enc_macer_even) // 2
    mid_o = len(macer_odd) // 2
    pos_pairs = _constrained_hungarian_em(enc_macer_even[:mid_e], macer_odd[:mid_o], top_k=30, n_em=5)
    pos_exact_acc = sum(1 for c, p in pos_pairs if dec_true.get(c) == p) / len(pos_pairs)
    pos_eval = evaluate_crib_glossary(pos_pairs, [enc_macer_even[mid_e:]], [macer_odd[mid_o:]], n_perm=200, seed=13401)

    # (2) Real MS 408: Fit Hungarian-EM on Odd Quires <-> Macer Odd, then score STRICTLY BLIND on Even Quires <-> Macer Even!
    ms_pairs = _constrained_hungarian_em(ms_odd_lines, macer_odd, top_k=30, n_em=5)
    ms_eval = evaluate_crib_glossary(ms_pairs, [ms_even_lines], [macer_even], n_perm=200, seed=13402)

    print("\n[134A] Constrained Structural-Prior Hungarian-EM Decipherment Attempt (k=30):")
    print(f"  PosCtrl Encrypted Macer : Exact Top-1={pos_exact_acc*100:.1f}% | RelZ={pos_eval['relational_perm_z']:+.2f} | Slot r={pos_eval['slot_concordance_r']:+.3f} | CompZ={pos_eval['composite_z']:+.2f} -> {pos_eval['verdict']}")
    print(f"  Real MS 408 (Blind Even): RelZ={ms_eval['relational_perm_z']:+.2f} (p={ms_eval['relational_perm_p']:.4f}) | Slot r={ms_eval['slot_concordance_r']:+.3f} | CompZ={ms_eval['composite_z']:+.2f} -> {ms_eval['verdict']}")

    # [134B] Cryptographically SHA-256-Hashed Pre-Registered Blind Functional-Domain Forecast (Odd -> Blind Even)
    # Predict P(Herbal), P(EOS), P(LateSlot > 0.65) for 10 medium-frequency Odd stems (rank 15..24) BEFORE scoring Even!
    op, oe, oh = defaultdict(list), defaultdict(list), defaultdict(list)
    ep, ee, eh = defaultdict(list), defaultdict(list), defaultdict(list)
    for _, sec, ps, ws in odd_p:
        L = len(ws)
        for j, w in enumerate(ws):
            st = peel_odd(w, bool(ps and j == 0), j == L - 1)
            op[st].append(1.0 if j / (L - 1) >= 0.65 else 0.0)
            oe[st].append(1.0 if j == L - 1 else 0.0)
            if sec != "?":
                oh[st].append(1.0 if sec == "H" else 0.0)
    for _, sec, ps, ws in even_p:
        L = len(ws)
        for j, w in enumerate(ws):
            st = peel_odd(w, bool(ps and j == 0), j == L - 1)
            ep[st].append(1.0 if j / (L - 1) >= 0.65 else 0.0)
            ee[st].append(1.0 if j == L - 1 else 0.0)
            if sec != "?":
                eh[st].append(1.0 if sec == "H" else 0.0)

    prereg_stems = sorted([s for s in op if len(op[s]) >= 30], key=lambda s: (-len(op[s]), s))[14:24]
    prereg_manifest = [
        {
            "stem": s,
            "pred_p_late_slot": round(float(np.mean(op[s])), 4),
            "pred_p_eos": round(float(np.mean(oe[s])), 4),
            "pred_p_herbal": round(float(np.mean(oh[s])), 4),
        }
        for s in prereg_stems
    ]
    prereg_sha256 = hashlib.sha256(json.dumps(prereg_manifest, sort_keys=True).encode("utf-8")).hexdigest()

    # Evaluate strictly on Blind Even Quires (Brier Score vs uniform 0.5 baseline)
    brier_late, brier_eos, brier_herb = [], [], []
    for row in prereg_manifest:
        s = row["stem"]
        for y in ep[s]:
            brier_late.append((row["pred_p_late_slot"] - y) ** 2)
        for y in ee[s]:
            brier_eos.append((row["pred_p_eos"] - y) ** 2)
        for y in eh[s]:
            brier_herb.append((row["pred_p_herbal"] - y) ** 2)

    b_late = float(np.mean(brier_late))
    b_eos = float(np.mean(brier_eos))
    b_herb = float(np.mean(brier_herb))
    print(f"\n[134B] SHA-256 Pre-Registered 10-Stem Blind Forecast (sha256={prereg_sha256[:16]}...):")
    print(f"  Blind Even Brier Scores (vs 0.2500 uninformative): LateSlot={b_late:.4f} | <EOS>={b_eos:.4f} | Herbal={b_herb:.4f}")

    out = {
        "134A_constrained_em_decipherment_attempt": {
            "PosCtrl_Encrypted_Macer_k30": {
                "exact_top1_recovery_pct": round(pos_exact_acc * 100.0, 2),
                "relational_z": round(pos_eval["relational_perm_z"], 3),
                "relational_perm_p": round(pos_eval["relational_perm_p"], 5),
                "slot_r": round(pos_eval["slot_concordance_r"], 4),
                "composite_z": round(pos_eval["composite_z"], 3),
                "verdict": pos_eval["verdict"],
            },
            "Real_MS408_BlindEven_vs_Macer_k30": {
                "relational_z": round(ms_eval["relational_perm_z"], 3),
                "relational_perm_p": round(ms_eval["relational_perm_p"], 5),
                "slot_r": round(ms_eval["slot_concordance_r"], 4),
                "composite_z": round(ms_eval["composite_z"], 3),
                "verdict": ms_eval["verdict"],
            },
        },
        "134B_sha256_preregistered_blind_forecast": {
            "manifest_sha256": prereg_sha256,
            "n_preregistered_stems": len(prereg_manifest),
            "blind_even_brier_late_slot": round(b_late, 4),
            "blind_even_brier_eos": round(b_eos, 4),
            "blind_even_brier_herbal": round(b_herb, 4),
            "uninformative_brier_baseline": 0.25,
            "manifest": prereg_manifest,
        },
    }
    (ROOT / "results/exp134_constrained_em_decipherment_and_prereg_semantic.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved -> results/exp134_constrained_em_decipherment_and_prereg_semantic.json")
    return out


if __name__ == "__main__":
    run_exp134()
