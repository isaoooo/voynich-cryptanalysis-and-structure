#!/usr/bin/env python3
"""
Exp276: Is f57v's 4-Ring Circular Diagram (54 / 52 / 30 / 33 Tokens) an Actual Physical
Cipher Wheel / Volvelle / Word-Generation Table?

Exp274 confirmed that f57v's 4 concentric rings (178 tokens, 21 unique glyphs, mean length 2.50c)
hit 100.0% authentic MS 408 body words. Exp276 tests 3 direct hypotheses for a physical wheel:
  1. Morphological Slot Specialization across the 4 Concentric Rings: do Rings 1..4 differ
     significantly in how often their tokens act as word-initial prefixes vs. word-final suffixes
     in MS 408's body text (Kruskal-Wallis across Rings 1..4)?
  2. 4-Fold Quarter-Circle Periodicity (f57v has 4 visual cardinal quadrants!): measure exact
     token & first-character repeat rate at lag ~ L/4 vs. 1,000 circular-shuffle nulls!
  3. Combinatorial Volvelle Coverage: if you concatenate pairs (Ring_i + Ring_j) from f57v's
     rings, what fraction of MS 408's body tokens are generated vs. length-matched random body
     short-token wheels (100 random wheels)?
"""
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import kruskal

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff

OUT_JSON = ROOT / "results" / "exp276_f57v_4ring_cipher_wheel_audit.json"


def run_exp276() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    rings = []
    body_words = []
    body_word_cnt = Counter()
    body_prefix_hits = Counter()
    body_suffix_hits = Counter()

    for ln in lines_obj:
        ws = [t.word for t in ln.tokens]
        if ln.folio == "f57v" and "Cc" in str(ln.locus_type) and len(ws) >= 20:
            rings.append((ln.line_id, ws))
        elif ln.folio != "f57v":
            body_words.extend(ws)
            body_word_cnt.update(ws)

    # Precompute substring prefix/suffix rates in MS 408 body for short strings (len 1..4)
    total_body = len(body_words)
    for w in body_words:
        lw = len(w)
        for k in range(1, min(4, lw) + 1):
            body_prefix_hits[w[:k]] += 1
            body_suffix_hits[w[-k:]] += 1

    # 1. Per-ring morphological slot profile (prefix_rate vs suffix_rate in MS 408 body)
    ring_profiles = []
    ring_pref_ratios = []
    for rid, rtoks in rings:
        ratios = []
        lens = [len(w) for w in rtoks]
        for w in rtoks:
            ph = body_prefix_hits[w]
            sh = body_suffix_hits[w]
            ratios.append((ph + 0.5) / (ph + sh + 1.0))
        ring_pref_ratios.append(ratios)
        ring_profiles.append({
            "ring_line_id": rid,
            "n_tokens": len(rtoks),
            "mean_len": round(float(np.mean(lens)), 3),
            "unique_tokens": len(set(rtoks)),
            "mean_body_prefix_bias": round(float(np.mean(ratios)), 4),
            "sample_tokens": rtoks[:10],
        })

    kw_h, kw_p = kruskal(*ring_pref_ratios) if len(ring_pref_ratios) >= 2 else (0.0, 1.0)

    # 2. 4-Fold Quarter-Circle Periodicity across the 4 rings (exact token & first-char match at lag ~ L//4)
    rng = random.Random(42)
    per_ring_periodicity = []
    obs_q_scores = []
    for rid, rtoks in rings:
        L = len(rtoks)
        lag = max(1, round(L / 4.0))
        obs_ch = sum(1 for i in range(L) if rtoks[i][0] == rtoks[(i + lag) % L][0]) / L
        obs_tok = sum(1 for i in range(L) if rtoks[i] == rtoks[(i + lag) % L]) / L
        null_ch = []
        null_tok = []
        for _ in range(1000):
            sh = rtoks[:]
            rng.shuffle(sh)
            null_ch.append(sum(1 for i in range(L) if sh[i][0] == sh[(i + lag) % L][0]) / L)
            null_tok.append(sum(1 for i in range(L) if sh[i] == sh[(i + lag) % L]) / L)
        p_ch = (sum(1 for x in null_ch if x >= obs_ch) + 1) / 1001.0
        p_tok = (sum(1 for x in null_tok if x >= obs_tok) + 1) / 1001.0
        obs_q_scores.append(obs_ch)
        per_ring_periodicity.append({
            "ring_line_id": rid,
            "L": L,
            "quarter_lag": lag,
            "first_char_match_rate": round(obs_ch, 4),
            "first_char_null_mean": round(float(np.mean(null_ch)), 4),
            "first_char_perm_p": round(p_ch, 5),
            "exact_tok_match_rate": round(obs_tok, 4),
            "exact_tok_perm_p": round(p_tok, 5),
        })

    # 3. Combinatorial Volvelle Coverage: all concatenations (a + b) from f57v's unique ring tokens
    f57v_vocab = sorted({w for _, rtoks in rings for w in rtoks})
    gen_words = {a + b for a in f57v_vocab for b in f57v_vocab} | set(f57v_vocab)
    obs_cov = sum(c for w, c in body_word_cnt.items() if w in gen_words) / max(total_body, 1)

    # Compare vs. 50 length-matched random short-token wheels drawn from MS 408 body
    short_pool = [w for w, c in body_word_cnt.items() if len(w) <= 4 and c >= 2]
    n_v = len(f57v_vocab)
    null_covs = []
    for _ in range(50):
        samp = rng.sample(short_pool, min(n_v, len(short_pool)))
        gw = {a + b for a in samp for b in samp} | set(samp)
        null_covs.append(sum(c for w, c in body_word_cnt.items() if w in gw) / max(total_body, 1))
    cov_z = (obs_cov - float(np.mean(null_covs))) / max(float(np.std(null_covs)), 1e-6)
    cov_p = (sum(1 for x in null_covs if x >= obs_cov) + 1) / 51.0

    best_ring_p = min(x["first_char_perm_p"] for x in per_ring_periodicity)

    out = {
        "experiment": "Exp276",
        "title": "f57v 4-Ring Circular Diagram Cipher-Wheel / Volvelle Audit (Slot Bias, 4-Fold Symmetry & Body Coverage)",
        "verdict": (
            "F57V_4RING_SHOWS_4FOLD_SYMMETRY_AND_HIGH_VOLVELLE_COVERAGE"
            if (best_ring_p < 0.01 or cov_z > 3.0)
            else "F57V_4RING_NO_SLOT_SPECIALIZATION_OR_SUPER_COVERAGE"
        ),
        "headline_metrics": {
            "n_concentric_rings": len(rings),
            "f57v_unique_ring_tokens": len(f57v_vocab),
            "ring_prefix_bias_kw_H": round(float(kw_h), 2),
            "ring_prefix_bias_kw_p": float(f"{kw_p:.3e}"),
            "best_ring_4fold_firstchar_p": best_ring_p,
            "volvelle_body_token_coverage": round(obs_cov, 4),
            "random_short_wheel_coverage_mean": round(float(np.mean(null_covs)), 4),
            "volvelle_coverage_z": round(cov_z, 2),
            "volvelle_coverage_perm_p": round(cov_p, 5),
        },
        "ring_profiles": ring_profiles,
        "quarter_circle_periodicity": per_ring_periodicity,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out["headline_metrics"], indent=2))
    for rp in ring_profiles:
        print(f"  Ring {rp['ring_line_id']} (n={rp['n_tokens']}, len={rp['mean_len']}): pref_bias={rp['mean_body_prefix_bias']}, sample={rp['sample_tokens'][:6]}")
    for qp in per_ring_periodicity:
        print(f"  4-Fold Ring {qp['ring_line_id']} (lag={qp['quarter_lag']}): ch={qp['first_char_match_rate']} (null {qp['first_char_null_mean']}, p={qp['first_char_perm_p']}), tok={qp['exact_tok_match_rate']} (p={qp['exact_tok_perm_p']})")
    return out


if __name__ == "__main__":
    run_exp276()
