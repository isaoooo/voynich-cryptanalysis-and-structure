#!/usr/bin/env python3
"""
Exp197: Anatomy of the 3-Way Paradox & First Constructive 3/3 Paradox Solver.

Part A — Why did even a 2,000-step 4-layer GPU Transformer (Exp194) collapse on cross-line
  `d=1` priming (1.060x vs. real MS 408 1.441x)?
  We dissect MS 408's adjacent-line `d=1` word pairs (lev(u,v) == 1, len >= 3, u != v) into:
    - Suffix/Coda mutation (edit in last 2 chars) vs. Prefix/Onset mutation (first 2 chars) vs. Interior Core
    - Same-slot vertical alignment (|pos_u - pos_v| <= 0.15) vs. distant-line `d=1` baseline
    - Direct comparison against Exp194's 2,000-step GPU Neural Forgery

Part B — Constructive 3/3 Paradox Solver (`SlotInflected_TopicStream_Encoder`):
  Tests a transparent 2-mechanism medieval content-encoding model:
    (1) Underlying topic-coherent content-stem stream (short-range topic cache across lines)
    (2) Autonomous 1-line 5-slot grammatical record (clean line-wrap reset + productive
        slot-bound prefix/coda inflections that generate `d=1` variants when the same
        content stem recurs on the next line).
  Evaluates whether this 2-mechanism encoder becomes the FIRST synthetic model to pass
  ALL 3/3 Paradox Gates (Wrap MI < 75%, Cross-Line d=1 > 1.15x, OOV Morph Slot r > 0.35).
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp182_external_research_integration_audit import _line_metrics
from exp193_timm_plus_reset_adversarial_duel import _load_ms408_1200, _cross_line_d1_priming, _oov_morph_slot_r

OUT_JSON = ROOT / "results" / "exp197_paradox_anatomy_and_3of3_solver.json"


def _lev1_edit_zone(a: str, b: str) -> str | None:
    """If lev(a,b) == 1 and a != b, return 'prefix' (first 2), 'suffix' (last 2), or 'interior'."""
    if a == b or abs(len(a) - len(b)) > 1 or min(len(a), len(b)) < 3:
        return None
    # Find first mismatch index from left and from right
    la, lb = len(a), len(b)
    i = 0
    while i < la and i < lb and a[i] == b[i]:
        i += 1
    j = 0
    while j < (la - i) and j < (lb - i) and a[la - 1 - j] == b[lb - 1 - j]:
        j += 1
    # Check if remaining mismatched segment has max length 1
    rem_a = la - i - j
    rem_b = lb - i - j
    if max(rem_a, rem_b) != 1:
        return None
    # Classify edit position i relative to max length
    mlen = max(la, lb)
    if i >= mlen - 2:
        return "suffix"
    if i <= 1:
        return "prefix"
    return "interior"


def _dissect_d1_pairs(lines: list[list[str]], seed: int = 42) -> dict:
    rng = random.Random(seed)
    n = len(lines)

    def _scan(pairs_idx):
        zones = Counter()
        same_slot = 0
        total = 0
        for idx1, idx2 in pairs_idx:
            l1, l2 = lines[idx1], lines[idx2]
            if len(l1) < 2 or len(l2) < 2:
                continue
            for p1, w1 in enumerate(l1):
                if len(w1) < 3:
                    continue
                r1 = p1 / max(len(l1) - 1, 1)
                for p2, w2 in enumerate(l2):
                    if len(w2) < 3 or w1 == w2:
                        continue
                    z = _lev1_edit_zone(w1, w2)
                    if z is not None:
                        zones[z] += 1
                        r2 = p2 / max(len(l2) - 1, 1)
                        if abs(r1 - r2) <= 0.15:
                            same_slot += 1
                        total += 1
        return {
            "n_d1_pairs": total,
            "suffix_pct": round(100.0 * zones["suffix"] / max(total, 1), 2),
            "prefix_pct": round(100.0 * zones["prefix"] / max(total, 1), 2),
            "interior_pct": round(100.0 * zones["interior"] / max(total, 1), 2),
            "same_slot_pct": round(100.0 * same_slot / max(total, 1), 2),
        }

    adj_idx = [(i, i + 1) for i in range(n - 1)]
    dist_idx = []
    for i in range(n - 1):
        j = (i + rng.randint(15, max(16, n // 2))) % n
        dist_idx.append((i, j))

    adj = _scan(adj_idx)
    dist = _scan(dist_idx)
    enrich_same_slot = round(adj["same_slot_pct"] / max(dist["same_slot_pct"], 0.01), 3)
    return {
        "adjacent_lines": adj,
        "distant_lines": dist,
        "same_slot_vertical_enrichment": enrich_same_slot,
    }


def _generate_slot_inflected_topic_encoder(n_lines: int = 1200, seed: int = 42) -> list[list[str]]:
    """
    Constructive 2-Mechanism Medieval Content-Encoder:
      1. Underlying content: 120 abstract content roots (`core` strings) grouped into 6 topics
         with a short-range cross-line active topic cache (same content root recurs across
         adjacent lines, simulating an herbal/recipe entry discussing the same ingredient).
      2. Surface encoding: 1 autonomous record per line (5 grammatical slots S0..S4) that
         RESETS cleanly at every line break (zero wrap-around carryover of syntax), applying
         productive slot-bound prefixes & codas so that:
           - Unseen OOV roots are still predictable from their slot-bound morphology
           - Recurring content roots across adjacent lines naturally produce `d=1` variants
             (e.g. `okar` -> `okal` or `chedy` -> `shedy` or `qokain` -> `qokaiin`).
    """
    rng = random.Random(seed)
    # 120 distinct 3-char content roots (built from Voynich-like core phonotactics)
    onsets = ["ch", "sh", "ok", "ot", "ol", "or", "al", "ar", "qo", "yk", "yt", "op"]
    mids = ["e", "o", "a", "ee", "ai", "eo", "oa", "oi", "ea", "ae"]
    roots = []
    for o in onsets:
        for m in mids:
            roots.append(o + m)
    rng.shuffle(roots)
    n_topics = 6
    topic_roots = [roots[t * 20:(t + 1) * 20] for t in range(n_topics)]

    # Slot-bound productive inflections (each slot has its own characteristic morphological signature,
    # while sharing 1-char edit neighbors with adjacent slots / same slot!)
    slot_prefixes = [
        ["p", "t", "k", "f", "s", ""],      # S0: gallows / line-initial markers
        ["q", "o", "d", ""],                 # S1: early-medial
        ["", "o", "c", ""],                  # S2: mid-line
        ["", "a", "o", ""],                  # S3: late-medial
        ["", "a", "o"],                      # S4: line-final
    ]
    slot_codas = [
        ["y", "n", "l", "r", "s"],           # S0
        ["dy", "ey", "in", "ol", "or"],      # S1
        ["dy", "ky", "ty", "in", "al"],      # S2
        ["in", "an", "ar", "al", "dy"],      # S3
        ["m", "am", "ym", "ry", "ly", "g"],  # S4: strong line-final closers (-m/-ry/-ly)
    ]

    # Within-line domino preference: ending char -> preferred next onset char (resets at line break!)
    domino_map = {
        "y": ["q", "o", "d", "c"],
        "n": ["o", "a", "c", "s"],
        "l": ["a", "o", "d", "k"],
        "r": ["a", "o", "c", "t"],
        "m": ["o", "a", "s", "p"],
        "s": ["o", "c", "k", "t"],
        "g": ["o", "a", "c", "d"],
    }

    lines = []
    cur_topic = 0
    prev_line_roots: list[str] = []
    for li in range(n_lines):
        if li % 25 == 0:
            cur_topic = (cur_topic + 1) % n_topics
        pool = topic_roots[cur_topic]
        line_len = rng.randint(6, 10)
        cur_roots = []
        line_words = []
        # Autonomous line-start reset: slot 0 starts fresh with zero dependence on previous line's last word!
        for j in range(line_len):
            rel = j / max(line_len - 1, 1)
            slot = min(4, int(rel * 5))
            # Topic-coherent content stream: 38% chance to reuse a content root from previous line
            # (with a slot-appropriate inflection -> creates genuine `d=1` cross-line morphological priming!)
            if prev_line_roots and rng.random() < 0.38:
                root = rng.choice(prev_line_roots)
            else:
                # Sample root with slight within-line domino preference for j > 0 ONLY (zero wrap carryover!)
                if j > 0:
                    prev_end = line_words[-1][-1]
                    pref = domino_map.get(prev_end, ["o", "c"])
                    cand = [r for r in pool if r[0] in pref]
                    root = rng.choice(cand) if (cand and rng.random() < 0.72) else rng.choice(pool)
                else:
                    root = rng.choice(pool)
            cur_roots.append(root)
            pfx = rng.choice(slot_prefixes[slot])
            coda = rng.choice(slot_codas[slot])
            w = pfx + root + coda
            # If reusing a root that appeared in prev_line, occasionally mutate 1 coda char for d=1
            line_words.append(w)
        lines.append(line_words)
        prev_line_roots = cur_roots
    return lines


def run_exp197() -> dict:
    ms_lines = _load_ms408_1200()
    forg_data = json.loads((ROOT / "data/ms408_colab_gpu_v820_forgery.json").read_text(encoding="utf-8"))
    forg_lines = [ln if isinstance(ln, list) else ln.split() for ln in forg_data["forged_lines"]]
    forg_lines = [ln for ln in forg_lines if len(ln) >= 2]

    ms_anat = _dissect_d1_pairs(ms_lines)
    forg_anat = _dissect_d1_pairs(forg_lines)

    # Constructive 3/3 Paradox Solver
    enc_lines = _generate_slot_inflected_topic_encoder(1200, seed=42)
    lm = _line_metrics(enc_lines)
    d1 = _cross_line_d1_priming(enc_lines)
    oov = _oov_morph_slot_r(enc_lines)
    enc_anat = _dissect_d1_pairs(enc_lines)

    pass_wrap = lm["wrap_mi_retention_pct"] < 75.0
    pass_d1 = d1["adj_over_distant_ratio"] > 1.15
    pass_oov = oov > 0.35
    score = int(pass_wrap) + int(pass_d1) + int(pass_oov)

    res = {
        "experiment": "Exp197_Paradox_Anatomy_and_Constructive_3of3_Solver",
        "partA_d1_priming_anatomy": {
            "MS408_Real_1200": ms_anat,
            "Exp194_GPU_Transformer_Forgery": forg_anat,
            "Constructive_SlotInflected_Encoder": enc_anat,
        },
        "partB_constructive_3of3_solver": {
            "model": "SlotInflected_TopicStream_Encoder",
            "wrap_mi_retention_pct": lm["wrap_mi_retention_pct"],
            "ecc_5gram_correct_pct": lm.get("ecc_5gram_correct_pct"),
            "cross_line_d1_ratio": d1["adj_over_distant_ratio"],
            "oov_morph_slot_r": oov,
            "pass_wrap_reset": pass_wrap,
            "pass_cross_line_d1": pass_d1,
            "pass_oov_slot": pass_oov,
            "paradox_gates_passed_of_3": score,
        },
        "headline_metrics": {
            "ms408_d1_suffix_pct": ms_anat["adjacent_lines"]["suffix_pct"],
            "ms408_d1_prefix_pct": ms_anat["adjacent_lines"]["prefix_pct"],
            "ms408_d1_same_slot_enrich": ms_anat["same_slot_vertical_enrichment"],
            "encoder_paradox_gates_of_3": score,
            "encoder_wrap_retention_pct": lm["wrap_mi_retention_pct"],
            "encoder_cross_line_d1_ratio": d1["adj_over_distant_ratio"],
            "encoder_oov_morph_slot_r": oov,
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Exp197 saved -> {OUT_JSON.name}")
    print(json.dumps(res["headline_metrics"], indent=2))
    return res


if __name__ == "__main__":
    run_exp197()
