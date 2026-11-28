#!/usr/bin/env python3
"""
Experiment 34: Unsupervised Currier A <-> Currier B Distributional Context Alignment
(Testing Whether Currier A and B Share a Unified Positional/Contextual Grammar).

Using ONLY surrounding context features (left-neighbor ending class, right-neighbor onset
class, line-position zone `START / MID / END`, and paragraph-Line-1 indicator — ZERO spelling
features of the target word itself!), embeds the top `80` frequent words of Currier A and the
top `80` frequent words of Currier B into the exact same contextual feature space and tests:
  1. **Shared-Vocabulary Contextual Invariance**: For words appearing in BOTH Currier A and
     Currier B (`freq >= 15` in each, e.g., `daiin, chol, shol, or, ol, ar, al, dar, dal`),
     does a word's Currier-A context vector match its OWN Currier-B context vector far above
     a `2,000x` permutation null (and what is its Mean Reciprocal Rank / Top-5 self-retrieval)?
  2. **Cross-Dialect Mutual-Nearest-Neighbor "Translation" Pairs**: For Currier-A-exclusive
     vs. Currier-B-exclusive high-frequency words, extracts the strongest cross-dialect
     contextual equivalents (e.g., whether Currier-A `-ol/-or/-y` forms map systematically onto
     Currier-B `-edy/-eey/-ain` forms in identical syntactic/positional slots!).
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp3_domino_reduplication_and_strokes import word_ending_class, word_onset_class
from exp6_transition_matrix_memory_and_dialects import END_CLASSES, ONS_CLASSES


def build_context_vectors(p_lines_sub, min_freq=12):
    """
    Builds a pure-context feature vector for every word with `freq >= min_freq` using ONLY
    external distributional cues (zero spelling features of the word itself!):
      - Left neighbor ending class (`END_CLASSES + other + <BOS>`)
      - Right neighbor onset class (`ONS_CLASSES + other + <EOS>`)
      - Line zone (`LINE1_START`, `LINE2_START`, `EARLY_INT`, `LATE_INT`, `LINE_FINAL`)
    """
    e_feats = [f"L_end:{c}" for c in END_CLASSES + ["other", "BOS"]]
    o_feats = [f"R_ons:{c}" for c in ONS_CLASSES + ["other", "EOS"]]
    z_feats = ["Z:L1_START", "Z:L2_START", "Z:EARLY", "Z:LATE", "Z:FINAL"]
    all_feats = e_feats + o_feats + z_feats
    f2i = {f: i for i, f in enumerate(all_feats)}
    D = len(all_feats)

    wc = Counter(t.word for ln in p_lines_sub for t in ln.tokens)
    vocab = sorted([w for w, c in wc.items() if c >= min_freq], key=lambda w: (-wc[w], w))
    w2i = {w: i for i, w in enumerate(vocab)}
    V = len(vocab)
    X = np.zeros((V, D), dtype=np.float64)

    for ln in p_lines_sub:
        ws = [t.word for t in ln.tokens]
        L = len(ws)
        for idx, w in enumerate(ws):
            if w not in w2i:
                continue
            row = w2i[w]
            le = "BOS" if idx == 0 else word_ending_class(ws[idx - 1])
            ro = "EOS" if idx == L - 1 else word_onset_class(ws[idx + 1])
            X[row, f2i.get(f"L_end:{le}", f2i["L_end:other"])] += 1.0
            X[row, f2i.get(f"R_ons:{ro}", f2i["R_ons:other"])] += 1.0
            if idx == 0:
                zk = "Z:L1_START" if ln.is_para_start_line else "Z:L2_START"
            elif idx == L - 1:
                zk = "Z:FINAL"
            elif idx <= L // 2:
                zk = "Z:EARLY"
            else:
                zk = "Z:LATE"
            X[row, f2i[zk]] += 1.0

    # Row-normalize each feature block (left-end, right-ons, zone) to probability distributions, then center & L2-norm!
    b1, b2 = len(e_feats), len(e_feats) + len(o_feats)
    X[:, :b1] /= np.maximum(X[:, :b1].sum(axis=1, keepdims=True), 1.0)
    X[:, b1:b2] /= np.maximum(X[:, b1:b2].sum(axis=1, keepdims=True), 1.0)
    X[:, b2:] /= np.maximum(X[:, b2:].sum(axis=1, keepdims=True), 1.0)
    return vocab, wc, X


def run_exp34():
    print("\n=== EXP 34: UNSUPERVISED CURRIER A <-> B CONTEXTUAL ALIGNMENT & TRANSLATION PAIRS ===")
    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    p_A = [ln for ln in lines if ln.locus_class == "P" and fmeta.get(ln.folio, {}).get("L") == "A" and len(ln.tokens) >= 1]
    p_B = [ln for ln in lines if ln.locus_class == "P" and fmeta.get(ln.folio, {}).get("L") == "B" and len(ln.tokens) >= 1]

    vac_A, wc_A, XA = build_context_vectors(p_A, min_freq=12)
    vac_B, wc_B, XB = build_context_vectors(p_B, min_freq=12)

    # Center each dialect's context space separately (removing dialect-level marginal shifts!) then L2-normalize
    XAc = XA - XA.mean(axis=0, keepdims=True)
    XBc = XB - XB.mean(axis=0, keepdims=True)
    XAu = XAc / (np.linalg.norm(XAc, axis=1, keepdims=True) + 1e-12)
    XBu = XBc / (np.linalg.norm(XBc, axis=1, keepdims=True) + 1e-12)

    idxA = {w: i for i, w in enumerate(vac_A)}
    idxB = {w: i for i, w in enumerate(vac_B)}

    # 1. Shared-Vocabulary Contextual Invariance (`2,000x` permutation of word identities)
    shared = [w for w in vac_A if w in idxB]
    Ns = len(shared)
    SA = np.array([XAu[idxA[w]] for w in shared], dtype=np.float64)
    SB = np.array([XBu[idxB[w]] for w in shared], dtype=np.float64)
    sim_shared = SA @ SB.T

    obs_diag_cos = float(np.diag(sim_shared).mean())
    ranks = []
    top1_hits = top5_hits = 0
    for i in range(Ns):
        r = 1 + int(np.sum(sim_shared[i] > sim_shared[i, i]))
        ranks.append(r)
        if r == 1:
            top1_hits += 1
        if r <= 5:
            top5_hits += 1
    mrr = float(np.mean([1.0 / r for r in ranks]))

    rng = np.random.default_rng(3401)
    null_cos = np.empty(2000, dtype=np.float64)
    ar = np.arange(Ns)
    for r in range(2000):
        pm = rng.permutation(Ns)
        null_cos[r] = float(sim_shared[ar, pm].mean())
    z_cos = (obs_diag_cos - float(null_cos.mean())) / (float(null_cos.std()) + 1e-12)
    p_cos = float((1 + int(np.sum(null_cos >= obs_diag_cos - 1e-12))) / 2001.0)

    # 2. Dialect-Specific Top Contextual Equivalents (A-enriched -> B-enriched mutual nearest neighbors!)
    totA = max(sum(wc_A.values()), 1)
    totB = max(sum(wc_B.values()), 1)
    a_dom = [w for w in vac_A if wc_A[w] >= 18 and (wc_A[w] / totA) / max(wc_B[w] / totB, 1e-6) >= 2.5]
    b_dom = [w for w in vac_B if wc_B[w] >= 25 and (wc_B[w] / totB) / max(wc_A[w] / totA, 1e-6) >= 2.5]

    MA = np.array([XAu[idxA[w]] for w in a_dom], dtype=np.float64)
    MB = np.array([XBu[idxB[w]] for w in b_dom], dtype=np.float64)
    sim_ab = MA @ MB.T

    best_b_for_a = np.argmax(sim_ab, axis=1)
    best_a_for_b = np.argmax(sim_ab, axis=0)
    mutual_pairs = []
    for i, wa in enumerate(a_dom):
        j = int(best_b_for_a[i])
        if int(best_a_for_b[j]) == i:
            mutual_pairs.append({
                "currier_A_word": wa,
                "freq_A": int(wc_A[wa]),
                "currier_B_word": b_dom[j],
                "freq_B": int(wc_B[b_dom[j]]),
                "context_cosine": round(float(sim_ab[i, j]), 4),
            })
    mutual_pairs.sort(key=lambda d: -d["context_cosine"])

    # Also top-1 B match for the 10 most frequent A-dominant words
    top_a_translations = []
    for i, wa in enumerate(a_dom[:12]):
        j = int(best_b_for_a[i])
        top_a_translations.append({
            "currier_A_word": wa,
            "freq_A": int(wc_A[wa]),
            "best_B_context_match": b_dom[j],
            "freq_B": int(wc_B[b_dom[j]]),
            "context_cosine": round(float(sim_ab[i, j]), 4),
        })

    print(
        f"  [34] Shared-Vocab Contextual Invariance (n={Ns} shared words >=12x in both A & B):\n"
        f"       Self-Cosine={obs_diag_cos:.4f} vs null {float(null_cos.mean()):.4f} (z={z_cos:+.2f}, p={p_cos:.4f}) | "
        f"Top-1={top1_hits}/{Ns} ({100*top1_hits/Ns:.1f}%), Top-5={top5_hits}/{Ns} ({100*top5_hits/Ns:.1f}%), MRR={mrr:.3f}\n"
        f"       Mutual Nearest Neighbors ({len(mutual_pairs)} pairs among {len(a_dom)} A-dom x {len(b_dom)} B-dom): "
        + ", ".join(f"{p['currier_A_word']}↔{p['currier_B_word']}({p['context_cosine']:.2f})" for p in mutual_pairs[:8])
    )

    out = {
        "34A_shared_vocab_contextual_invariance": {
            "n_shared_words_ge12_both": Ns,
            "obs_self_context_cosine": round(obs_diag_cos, 4),
            "perm_null_cosine": round(float(null_cos.mean()), 4),
            "z_score": round(z_cos, 2),
            "perm_p": round(p_cos, 5),
            "top1_self_retrieval_pct": round(100.0 * top1_hits / max(Ns, 1), 2),
            "top5_self_retrieval_pct": round(100.0 * top5_hits / max(Ns, 1), 2),
            "mean_reciprocal_rank": round(mrr, 4),
            "methodological_note": (
                "Lag-1 neighbor edge features (L_end, R_ons) combine shared positional distribution with shared "
                "domino valence across A and B; non-cognate heteromorphic MNN pairs in 34B (e.g., dchor<->sain, "
                "qokchy<->yteedy) and strictly domino-free Lag-2+Zone controls in exp38 isolate non-domino slot equivalence."
            ),
        },
        "34B_dialect_specific_contextual_alignment": {
            "n_A_dominant_words": len(a_dom),
            "n_B_dominant_words": len(b_dom),
            "n_mutual_nearest_neighbors": len(mutual_pairs),
            "top_mutual_nearest_neighbors": mutual_pairs[:12],
            "top12_frequent_A_dominant_matches": top_a_translations,
        },
    }
    (ROOT / "results/exp34_currier_ab_alignment.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp34()
