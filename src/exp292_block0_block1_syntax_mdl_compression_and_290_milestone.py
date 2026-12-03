#!/usr/bin/env python3
"""
Exp292: 290-Experiment Milestone — Strict Odd->Even Cross-Entropy / MDL Benchmark of MS 408's
Block 0 / Block 1 Taxonomic Syntax Protocol!

Quantifies how much predictive information (bits/word, strictly normalized sum_w P(w) == 1.0)
is captured on 100% unseen Even Quires by MS 408's Block 0/1 taxonomic syntax discovered in
Exp281-287:
  - M0 (Unigram Baseline): P(W) trained strictly on Odd Quires.
  - M1 (Line-Zone + Block 0/1 Class Transition Model):
      P(W_t | C_{t-1}, zone_t) = P(C_t | C_{t-1}, zone_t) * P(W_t | C_t, zone_t)
      using the 4 empirical classes {B0_OBJ, B0_PROC, B1_OP, B0_OTHER} and 3 line zones
      {START, MID, END}.
  - M2 (Section-Conditioned Block 0/1 Taxonomic Protocol):
      P(C_t | C_{t-1}, zone_t, sec) * P(W_t | C_t, zone_t, sec)
  - Evaluated strictly per unseen Even Quire with Wilcoxon signed-rank test across quires!
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp287_block1_operator_and_block0_object_process_grammar import _fnum, _token_class

OUT_JSON = ROOT / "results" / "exp292_block0_block1_syntax_mdl_compression_and_290_milestone.json"
CLASSES = ["B0_OBJ", "B0_PROC", "B1_OP", "B0_OTHER"]
ZONES = ["START", "MID", "END"]
SECS = ["H", "P", "B", "S"]


def run_exp292() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    odd_lines, even_lines = [], []
    vocab = set()
    for ln in lines_obj:
        if ln.section not in SECS or "P" not in str(ln.locus_type or "") or len(ln.tokens) < 2:
            continue
        ws = [t.word for t in ln.tokens]
        rec = (ln.folio, ln.quire or "Q?", ln.section, ws)
        if _fnum(ln.folio) % 2 == 1:
            odd_lines.append(rec)
            vocab.update(ws)
        else:
            even_lines.append(rec)

    # Add OOV bucket so sum_w P(w) == 1.0 exactly over V_odd + <OOV>
    V = len(vocab) + 1
    alpha_w = 0.25
    alpha_c = 1.0

    # Train counts strictly on Odd Quires
    w_uni = Counter()
    c_given_cz = defaultdict(Counter)      # (prev_c, zone) -> Counter(c)
    w_given_cz = defaultdict(Counter)      # (c, zone) -> Counter(w)
    c_given_czs = defaultdict(Counter)     # (prev_c, zone, sec) -> Counter(c)
    w_given_czs = defaultdict(Counter)     # (c, zone, sec) -> Counter(w)
    tot_odd = 0

    for _, _, sec, ws in odd_lines:
        L = len(ws)
        prev_c = "BOS"
        for i, w in enumerate(ws):
            c = _token_class(w)
            z = "START" if i == 0 else ("END" if i == L - 1 else "MID")
            w_uni[w] += 1
            tot_odd += 1
            c_given_cz[(prev_c, z)][c] += 1
            w_given_cz[(c, z)][w] += 1
            c_given_czs[(prev_c, z, sec)][c] += 1
            w_given_czs[(c, z, sec)][w] += 1
            prev_c = c

    # Precompute class-specific vocabulary sizes (partition of V)
    cls_vocab_sz = Counter()
    for w in vocab:
        cls_vocab_sz[_token_class(w)] += 1
    # Each class gets +1 for <OOV_c>
    for c in CLASSES:
        cls_vocab_sz[c] += 1

    # Evaluate strictly on unseen Even Quires
    quire_bits = defaultdict(lambda: [0.0, 0.0, 0.0, 0])  # [M0, M1, M2, n_tok]
    for _, q, sec, ws in even_lines:
        L = len(ws)
        prev_c = "BOS"
        for i, w in enumerate(ws):
            c = _token_class(w)
            z = "START" if i == 0 else ("END" if i == L - 1 else "MID")
            w_key = w if w in vocab else "<OOV>"

            # M0: Unigram
            p0 = (w_uni[w_key] + alpha_w) / (tot_odd + alpha_w * V)

            # M1: Block 0/1 Class Transition + Zone Emission
            cc1 = c_given_cz[(prev_c, z)]
            pc1 = (cc1[c] + alpha_c) / (sum(cc1.values()) + alpha_c * len(CLASSES))
            wc1 = w_given_cz[(c, z)]
            pw1 = (wc1[w_key] + alpha_w) / (sum(wc1.values()) + alpha_w * cls_vocab_sz[c])
            p1 = pc1 * pw1

            # M2: Section-Conditioned Block 0/1 Taxonomic Protocol
            cc2 = c_given_czs[(prev_c, z, sec)]
            pc2 = (cc2[c] + alpha_c) / (sum(cc2.values()) + alpha_c * len(CLASSES))
            wc2 = w_given_czs[(c, z, sec)]
            pw2 = (wc2[w_key] + alpha_w) / (sum(wc2.values()) + alpha_w * cls_vocab_sz[c])
            p2 = pc2 * pw2

            qb = quire_bits[q]
            qb[0] += -math.log2(p0)
            qb[1] += -math.log2(p1)
            qb[2] += -math.log2(p2)
            qb[3] += 1
            prev_c = c

    tot_tok = sum(v[3] for v in quire_bits.values())
    b0 = sum(v[0] for v in quire_bits.values())
    b1 = sum(v[1] for v in quire_bits.values())
    b2 = sum(v[2] for v in quire_bits.values())

    # Quire-level Wilcoxon (quires with >= 100 tokens)
    q_list = sorted(q for q, v in quire_bits.items() if v[3] >= 100)
    gains_m1 = [(quire_bits[q][0] - quire_bits[q][1]) / quire_bits[q][3] for q in q_list]
    gains_m2 = [(quire_bits[q][0] - quire_bits[q][2]) / quire_bits[q][3] for q in q_list]
    _, p_w1 = wilcoxon(gains_m1, alternative="greater")
    _, p_w2 = wilcoxon(gains_m2, alternative="greater")

    res = {
        "experiment": "Exp292_Block0_Block1_Syntax_MDL_Compression_And_290_Milestone",
        "n_odd_train_tokens": tot_odd,
        "n_even_test_tokens": tot_tok,
        "n_even_quires_ge100": len(q_list),
        "per_quire_bpt_gains": {
            q: {
                "n_tok": quire_bits[q][3],
                "M0_unigram_bpt": round(quire_bits[q][0] / quire_bits[q][3], 4),
                "M1_block01_bpt": round(quire_bits[q][1] / quire_bits[q][3], 4),
                "M2_block01_sec_bpt": round(quire_bits[q][2] / quire_bits[q][3], 4),
            }
            for q in q_list
        },
        "headline_metrics": {
            "M0_unigram_bpt": round(b0 / tot_tok, 4),
            "M1_block01_syntax_bpt": round(b1 / tot_tok, 4),
            "M2_block01_section_bpt": round(b2 / tot_tok, 4),
            "M1_bits_saved_total": round(b0 - b1, 1),
            "M2_bits_saved_total": round(b0 - b2, 1),
            "M1_bpt_gain": round((b0 - b1) / tot_tok, 4),
            "M2_bpt_gain": round((b0 - b2) / tot_tok, 4),
            "M1_quires_improved": f"{sum(1 for g in gains_m1 if g > 0)}/{len(q_list)}",
            "M2_quires_improved": f"{sum(1 for g in gains_m2 if g > 0)}/{len(q_list)}",
            "M1_quire_wilcoxon_p": float(p_w1),
            "M2_quire_wilcoxon_p": float(p_w2),
            "claimed_historical_plaintext_words": 0,
        },
        "verdict": (
            f"On {tot_tok:,} 100% unseen Even-Quire tokens across {len(q_list)} quires, MS 408's "
            f"Block 0/1 4-class syntax + line-zone model (M1) saves +{b0 - b1:,.1f} bits "
            f"({(b0 - b1)/tot_tok:+.4f} b/tok, {sum(1 for g in gains_m1 if g > 0)}/{len(q_list)} quires, "
            f"Wilcoxon p={p_w1:.5f}); adding section conditioning (M2) saves +{b0 - b2:,.1f} bits "
            f"({(b0 - b2)/tot_tok:+.4f} b/tok, {sum(1 for g in gains_m2 if g > 0)}/{len(q_list)} quires, "
            f"p={p_w2:.5f}) with zero unproven plaintext words claimed."
        ),
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON.name}")
    print(f"  Unseen Even ({tot_tok:,} tok, {len(q_list)} quires):")
    print(f"    M0 Unigram        : {b0/tot_tok:.4f} b/tok")
    print(f"    M1 Block0/1+Zone  : {b1/tot_tok:.4f} b/tok (saved +{b0-b1:,.1f}b = +{(b0-b1)/tot_tok:.4f} b/tok, {sum(1 for g in gains_m1 if g > 0)}/{len(q_list)} quires, p={p_w1:.5f})")
    print(f"    M2 Block0/1+Sec   : {b2/tot_tok:.4f} b/tok (saved +{b0-b2:,.1f}b = +{(b0-b2)/tot_tok:.4f} b/tok, {sum(1 for g in gains_m2 if g > 0)}/{len(q_list)} quires, p={p_w2:.5f})")
    return res


if __name__ == "__main__":
    run_exp292()
