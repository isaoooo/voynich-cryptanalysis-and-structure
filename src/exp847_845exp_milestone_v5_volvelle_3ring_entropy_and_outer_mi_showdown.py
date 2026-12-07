#!/usr/bin/env python3
"""
Exp847 (Core Bet — 845-Experiment Milestone, Track B):
Can a Live 1-Sheet Concentric 108-Entry Volvelle (V5) Reproduce MS 408's
Exact 3-Ring Entropy Compression (6.0x vs Latin) & Outer-Ring Independence
Signature I(R1;R3) << I(R1;R2), I(R2;R3)?
=============================================================================
Exp844 revealed two sharp information-theoretic fingerprints of MS 408 under
unsupervised 3-ring decomposition (18 x 72 x 18, N=38,190):
  1. Closed-Class Ring-2 Compression: MS 408 H(R2)=6.83b (top-72=78.8%) vs
     Celsus Latin H(R2)=9.40b (top-72=48.4%), a 6.0x tighter stem space!
  2. Concentric Volvelle MI Signature: I(R1;R3)=0.384b is 5.0x SMALLER than
     hub couplings I(R1;R2)=1.728b & I(R2;R3)=2.087b (outer rings couple
     through the center ring, not directly!).

Here we test 4 competing generative models (all matched to N=38,190 tokens
and passed through the EXACT SAME unsupervised 3-ring extractor):
  - M1_Concentric_108Volvelle_V5: 1-sheet 18x72x18 volvelle where Ring-2
    stem selects conditionally compatible Ring-1 & Ring-3 slots independently
    P(R1|R2)*P(R3|R2) + 1-char edge extension (p_ext=0.16) — ZERO direct
    R1<->R3 coupling!
  - M2_Uncoupled_3Ring_Product: Independent P(R1)*P(R2)*P(R3) from the exact
    same 108 entries (no hub coupling).
  - M3_Celsus_Latin_Medical: Authentic medieval Latin medical prose.
  - M4_Random_Char_Bag: Matched character/length unigram stream.
Zero historical plaintext words are claimed.
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    load_latin_benchmark,
    mutual_info,
    shannon_entropy,
    strip_with_rings,
)


def profile_3ring(words: list[str]) -> dict:
    r1_set, r2_set, r3_set, _ = extract_volvelle_108(words, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    triples = [strip_with_rings(w, r1_s, r3_s) for w in words]

    c1 = Counter(p for p, _, _ in triples)
    c2 = Counter(st for _, st, _ in triples)
    c3 = Counter(s for _, _, s in triples)
    cw = Counter(words)

    h1, h2, h3, hw = shannon_entropy(c1), shannon_entropy(c2), shannon_entropy(c3), shannon_entropy(cw)
    top72_pct = 100.0 * sum(c for _, c in c2.most_common(72)) / max(len(words), 1)
    mi12 = mutual_info([(p, st) for p, st, _ in triples])
    mi23 = mutual_info([(st, s) for _, st, s in triples])
    mi13 = mutual_info([(p, s) for p, _, s in triples])
    hub_mean = 0.5 * (mi12 + mi23)
    outer_ratio = mi13 / max(hub_mean, 1e-6)

    return {
        "n_tokens": len(words),
        "H_word": round(hw, 3),
        "H_R1": round(h1, 3),
        "H_R2": round(h2, 3),
        "H_R3": round(h3, 3),
        "top72_R2_pct": round(top72_pct, 2),
        "MI_R1_R2": round(mi12, 3),
        "MI_R2_R3": round(mi23, 3),
        "MI_R1_R3": round(mi13, 3),
        "outer_to_hub_MI_ratio": round(outer_ratio, 3),
    }


def run_exp847() -> dict:
    print("=== Exp847 (Core Bet — 845-Exp Milestone, Track B): V5 Volvelle 3-Ring Entropy & Outer-MI Showdown ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    v_words = [t.word for r in lines for t in r.tokens]
    N = len(v_words)

    # Extract empirical 108-entry ring parameters for M1 (Concentric Hub-Coupled) & M2 (Uncoupled Product)
    r1_set, r2_set, r3_set, _ = extract_volvelle_108(v_words, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    v_triples = [strip_with_rings(w, r1_s, r3_s) for w in v_words]

    # Restrict empirical tables strictly to the 108-entry wheel (no extra stems!)
    r2_in = [t for t in v_triples if t[1] in r2_set]
    c_r2 = Counter(st for _, st, _ in r2_in)
    c_r1_all = Counter(p for p, _, _ in r2_in)
    c_r3_all = Counter(s for _, _, s in r2_in)
    c_r1_given_r2 = defaultdict(Counter)
    c_r3_given_r2 = defaultdict(Counter)
    for p, st, s in r2_in:
        c_r1_given_r2[st][p] += 1
        c_r3_given_r2[st][s] += 1

    rng = np.random.default_rng(847)
    edge_chars = ["e", "o", "l", "d", "k", "t", "p", "f"]
    edge_probs = np.array([0.24, 0.18, 0.14, 0.12, 0.10, 0.10, 0.06, 0.06])
    edge_probs /= edge_probs.sum()

    def sample_from_counter(cnt: Counter, size: int) -> list[str]:
        ks = list(cnt.keys())
        ps = np.array([cnt[k] for k in ks], dtype=float)
        ps /= ps.sum()
        return list(rng.choice(ks, size=size, p=ps))

    # M1: Concentric 108-Entry Volvelle (Hub-Coupled P(R1|R2) * P(R3|R2), ZERO direct R1<->R3 link + 16% 1-char ext)
    stems_m1 = sample_from_counter(c_r2, N)
    m1_words = []
    # Precompute CDF arrays per stem for fast sampling
    r1_cdf = {st: (list(cnt.keys()), np.array(list(cnt.values()), dtype=float) / sum(cnt.values())) for st, cnt in c_r1_given_r2.items()}
    r3_cdf = {st: (list(cnt.keys()), np.array(list(cnt.values()), dtype=float) / sum(cnt.values())) for st, cnt in c_r3_given_r2.items()}
    for st in stems_m1:
        ks1, ps1 = r1_cdf[st]
        ks3, ps3 = r3_cdf[st]
        p = ks1[int(rng.choice(len(ks1), p=ps1))]
        s = ks3[int(rng.choice(len(ks3), p=ps3))]
        w = p + st + s
        if rng.random() < 0.16 and len(w) >= 2:
            ch = edge_chars[int(rng.choice(len(edge_chars), p=edge_probs))]
            pos = int(rng.integers(1, len(w)))
            w = w[:pos] + ch + w[pos:]
        m1_words.append(w)

    # M2: Uncoupled 3-Ring Independent Product P(R1)*P(R2)*P(R3) + 16% 1-char ext
    p_m2 = sample_from_counter(c_r1_all, N)
    st_m2 = sample_from_counter(c_r2, N)
    s_m2 = sample_from_counter(c_r3_all, N)
    m2_words = []
    for p, st, s in zip(p_m2, st_m2, s_m2):
        w = p + st + s
        if rng.random() < 0.16 and len(w) >= 2:
            ch = edge_chars[int(rng.choice(len(edge_chars), p=edge_probs))]
            pos = int(rng.integers(1, len(w)))
            w = w[:pos] + ch + w[pos:]
        m2_words.append(w)

    # M3: Authentic Celsus Latin Medical Prose
    _, m3_words = load_latin_benchmark(N)

    # M4: Random Character Bag matched to MS 408 char frequencies & word lengths
    ch_cnt = Counter(c for w in v_words for c in w)
    ch_ks = list(ch_cnt.keys())
    ch_ps = np.array([ch_cnt[k] for k in ch_ks], dtype=float)
    ch_ps /= ch_ps.sum()
    lens = [len(w) for w in v_words]
    m4_words = ["".join(rng.choice(ch_ks, size=L, p=ch_ps)) for L in lens]

    models = {
        "MS408_Real": profile_3ring(v_words),
        "M1_Concentric_108Volvelle_V5": profile_3ring(m1_words),
        "M2_Uncoupled_3Ring_Product": profile_3ring(m2_words),
        "M3_Celsus_Latin_Medical": profile_3ring(m3_words),
        "M4_Random_Char_Bag": profile_3ring(m4_words),
    }

    # Standardized 6D distance to MS408_Real across (H_R1, H_R2, H_R3, top72_R2_pct, MI_R1_R2+MI_R2_R3, MI_R1_R3)
    feats = ["H_R1", "H_R2", "H_R3", "top72_R2_pct", "MI_R1_R2", "MI_R2_R3", "MI_R1_R3"]
    mat = np.array([[models[m][f] for f in feats] for m in models])
    stds = np.std(mat, axis=0) + 1e-9
    ref = mat[0]
    dists = {}
    for idx, m in enumerate(models.keys()):
        d = float(np.sqrt(np.mean(((mat[idx] - ref) / stds) ** 2)))
        models[m]["dist_7d_to_ms408"] = round(d, 3)
        dists[m] = round(d, 3)
        p = models[m]
        print(
            f"  [{m:28s}] H(R2)={p['H_R2']:.2f}b top72={p['top72_R2_pct']:5.1f}% | "
            f"MI(1;2)={p['MI_R1_R2']:.2f}b MI(2;3)={p['MI_R2_R3']:.2f}b MI(1;3)={p['MI_R1_R3']:.2f}b "
            f"(ratio={p['outer_to_hub_MI_ratio']:.2f}) | d7D={d:.3f}"
        )

    winner = min((m for m in dists if m != "MS408_Real"), key=lambda m: dists[m])
    runner_up = sorted((m for m in dists if m != "MS408_Real"), key=lambda m: dists[m])[1]
    ratio_win = round(dists[runner_up] / max(dists[winner], 1e-6), 2)
    print(f"  Winner: {winner} (d7D={dists[winner]:.3f}) — {ratio_win}x closer to MS 408 than #2 {runner_up} (d7D={dists[runner_up]:.3f})!")

    res = {
        "experiment": "Exp847_845Exp_Milestone_V5_Volvelle_3Ring_Entropy_and_Outer_MI_Showdown",
        "models": models,
        "ranking": sorted(((m, d) for m, d in dists.items() if m != "MS408_Real"), key=lambda x: x[1]),
        "winner": winner,
        "winner_d7d": dists[winner],
        "runner_up": runner_up,
        "runner_up_d7d": dists[runner_up],
        "winner_advantage_factor": ratio_win,
    }
    out_p = ROOT / "results/exp847_845exp_milestone_v5_volvelle_3ring_entropy_and_outer_mi_showdown.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp847()
