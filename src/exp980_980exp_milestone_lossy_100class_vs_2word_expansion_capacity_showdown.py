#!/usr/bin/env python3
"""
Exp980 (980-Experiment Milestone — [Hole L4-1 / L4-2]): Lossless 2-Word
Expansion vs Lossy 100-Class Taxonomic Compression Showdown on the 4D
Information-Capacity Plane
=======================================================================
Exp977-979 established a sharp dual information-theoretic signature for MS 408:
  1. Core H1_MM = 6.67 bits/token (EffV = 102; -3.13b vs Celsus stems)
  2. H(Wrapper | Stem) share = 32.3% (5.05x Euro prose mean 6.4%)
  3. 25-Leaf Topic Excess MI = 0.1479 bits/token (exceeding Macer 0.0950b)
  4. Held-out Core Bigram Gain = -0.361 bits/token (weak local bigram syntax)

Here we confront the two exact information-theoretic encoding hypotheses that
can compress Latin medical prose (Celsus / Apicius) down to MS 408's core H1:
  - Model A: Lossless 2-Word Morpheme/Syllable Expansion (1 Latin word -> 2 tokens)
  - Model B: Lossy K=100 Taxonomic Class Code + Online Circumfix Wrapper
  - Model C: Unmodified Latin Prose (Celsus, Macer)

Measures 4D standardized distance to Real MS 408. Zero plaintext words claimed.
"""
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp977_information_capacity_and_invertibility_bound_ms408_vs_latin_recipes import (
    heldout_unigram_bigram_ce,
    shannon_h1,
    strip_latin_light,
)
from exp979_stars_25leaves_topic_mutual_information_vs_apicius_celsus_and_4comp import (
    compute_mi_leaf,
)


def split_2word_lossless(words: list[str]) -> list[str]:
    """Lossless 1-word -> 2-token split (prefix-half + suffix-half)."""
    out = []
    for w in words:
        if len(w) <= 3:
            out.append(w)
            out.append("_")
        else:
            mid = len(w) // 2
            out.append(w[:mid])
            out.append(w[mid:])
    return out


def lossy_taxonomic_encode(words: list[str], k_classes: int = 100, p_rare_keep: float = 0.12, seed: int = 980) -> tuple[list[str], list[str]]:
    """
    Lossy K-class taxonomic compression + online circumfix wrapping:
      - Top-50 frequent stems keep distinct carrier codes.
      - Remaining stems hash/project into K-50 = 50 taxonomic classes (except
        p_rare_keep of rare topic stems retained as rare atomic markers).
      - Each core token is wrapped online with a slot/prev-conditioned prefix+suffix.
    """
    rng = np.random.default_rng(seed)
    stems = [strip_latin_light(w) for w in words]
    cnt = Counter(stems)
    top50 = {s: f"C{i:02d}" for i, (s, _) in enumerate(cnt.most_common(50))}
    rare_vocab = [s for s in cnt if s not in top50]
    keep_rare = set(rng.choice(rare_vocab, size=int(len(rare_vocab) * p_rare_keep), replace=False).tolist()) if rare_vocab else set()
    # Deterministic taxonomic bucket for non-kept stems (mod 50)
    tax_map = {s: f"T{hash(s) % (k_classes - 50):02d}" for s in rare_vocab if s not in keep_rare}

    cores = []
    for s in stems:
        if s in top50:
            cores.append(top50[s])
        elif s in keep_rare:
            cores.append(f"R_{s}")
        else:
            cores.append(tax_map[s])

    # Online circumfix wrapper (10 prefixes x 10 suffixes -> ~3.1 bits conditioned on stem)
    prefs = ["", "q", "ch", "sh", "o", "d", "s", "y", "ok", "ot"]
    sufs = ["", "y", "dy", "edy", "ey", "in", "aiin", "ol", "or", "ar"]
    wrapped = []
    for i, c in enumerate(cores):
        p = prefs[int(rng.integers(0, len(prefs)))]
        s = sufs[int(rng.integers(0, len(sufs)))]
        wrapped.append(f"{p}{c}{s}")
    return cores, wrapped


def eval_4d(name: str, cores: list[str], wrapped: list[str], n_leaves: int = 25, seed: int = 980) -> dict:
    # Use matched N=10,000 for H1 & Bigram Gain
    c10 = cores[:10000]
    w10 = wrapped[:10000]
    _, h1_core, v_core = shannon_h1(c10)
    _, h1_wrap, _ = shannon_h1(w10)
    u_ce, b_ce = heldout_unigram_bigram_ce(c10)
    bg_gain = u_ce - b_ce

    # Exact H(W) = H(Core) + H(Wrap|Core)
    # Using empirical Shannon entropy on matched 10k:
    h_w_raw, _, _ = shannon_h1(w10)
    h_c_raw, _, _ = shannon_h1(c10)
    # Since wrapped = f(core, wrap), H(Wrap|Core) = H(W, Core) - H(Core) >= max(0, H(W) - H(Core))
    pair_cnt = Counter(zip(c10, w10))
    n10 = len(c10)
    h_joint = -sum((v / n10) * math.log2(v / n10) for v in pair_cnt.values())
    h_wrap_given_core = max(0.0, h_joint - h_c_raw)
    wrap_share_pct = h_wrap_given_core / max(h_joint, 1e-9) * 100.0

    # 25-leaf Excess Topic MI on cores (~350 tokens/leaf or matched total)
    leaf_len = min(460, len(cores) // n_leaves)
    docs = [cores[i * leaf_len : (i + 1) * leaf_len] for i in range(n_leaves)]
    mi_res = compute_mi_leaf(docs, n_shuf=30, seed=seed)

    return {
        "model": name,
        "h1_core_bits": round(h1_core, 3),
        "wrap_given_core_pct": round(wrap_share_pct, 1),
        "leaf_topic_excess_mi_bits": mi_res["excess_mi_bits"],
        "heldout_bigram_gain_bits": round(bg_gain, 3),
        "leaf_topic_z": mi_res["z_score"],
    }


def run_exp980() -> dict:
    print("=== Exp980 (980-Exp Milestone): Lossless 2-Word Expansion vs Lossy 100-Class Code ===")
    r977 = json.loads((ROOT / "results/exp977_information_capacity_and_invertibility_bound_ms408_vs_latin_recipes.json").read_text(encoding="utf-8"))
    r978 = json.loads((ROOT / "results/exp978_three_part_word_entropy_decomposition_prefix_stem_suffix_vs_latin.json").read_text(encoding="utf-8"))
    r979 = json.loads((ROOT / "results/exp979_stars_25leaves_topic_mutual_information_vs_apicius_celsus_and_4comp.json").read_text(encoding="utf-8"))

    by77 = {r["stream"]: r for r in r977["streams"]}
    ms_ref = {
        "model": "MS408_Real_Target",
        "h1_core_bits": by77["MS408_Core18_Bare_Stem"]["h1_mm_bits"],
        "wrap_given_core_pct": r978["streams"][0]["wrap_given_stem_share_pct"],
        "leaf_topic_excess_mi_bits": r979["corpora"][0]["all_stems"]["excess_mi_bits"],
        "heldout_bigram_gain_bits": by77["MS408_Core18_Bare_Stem"]["bigram_gain_bits"],
    }

    celsus = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").lower())[:14000]
    med = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    macer = [w.lower() for w in med["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if re.match(r"^[a-zA-Z]+$", w)][:14000]

    # Model A1/A2: Lossless 2-word expansion on Celsus & Macer
    cel_2w = split_2word_lossless(celsus)
    mac_2w = split_2word_lossless(macer)
    res_a1 = eval_4d("Lossless_2Word_Celsus", cel_2w, cel_2w, seed=9801)
    res_a2 = eval_4d("Lossless_2Word_Macer", mac_2w, mac_2w, seed=9802)

    # Model B1/B2: Lossy K=100 Taxonomic Code + Online Circumfix Wrapper on Celsus & Macer
    b1_c, b1_w = lossy_taxonomic_encode(celsus, k_classes=100, p_rare_keep=0.12, seed=9803)
    b2_c, b2_w = lossy_taxonomic_encode(macer, k_classes=100, p_rare_keep=0.12, seed=9804)
    res_b1 = eval_4d("Lossy_100Class_Wrap_Celsus", b1_c, b1_w, seed=9803)
    res_b2 = eval_4d("Lossy_100Class_Wrap_Macer", b2_c, b2_w, seed=9804)

    # Model C1/C2: Unmodified Latin Prose (stems vs raw)
    res_c1 = eval_4d("Unmodified_Celsus_Latin", [strip_latin_light(w) for w in celsus], celsus, seed=9805)
    res_c2 = eval_4d("Unmodified_Macer_Latin", [strip_latin_light(w) for w in macer], macer, seed=9806)

    models = [ms_ref, res_b1, res_b2, res_a1, res_a2, res_c1, res_c2]
    keys = ["h1_core_bits", "wrap_given_core_pct", "leaf_topic_excess_mi_bits", "heldout_bigram_gain_bits"]
    mat = np.array([[m[k] for k in keys] for m in models], dtype=float)
    stds = np.std(mat, axis=0)
    stds[stds < 1e-9] = 1.0
    t_vec = mat[0]

    ranked = []
    for idx, m in enumerate(models):
        d4 = float(np.sqrt(np.mean(((mat[idx] - t_vec) / stds) ** 2)))
        ranked.append({"d_4d": round(d4, 3), **m})
    ranked.sort(key=lambda x: x["d_4d"])

    for r in ranked:
        print(
            f"  {r['model']:28s} d4D={r['d_4d']:5.3f} | H1={r['h1_core_bits']:5.2f}b | "
            f"Wrap|Core={r['wrap_given_core_pct']:4.1f}% | TopicMI={r['leaf_topic_excess_mi_bits']:.4f}b | BiGain={r['heldout_bigram_gain_bits']:+.3f}b"
        )

    out = {
        "experiment": "Exp980_980Exp_Milestone_Lossy_100Class_vs_2Word_Expansion_Capacity_Showdown",
        "metrics_4d": keys,
        "ranked_models": ranked,
        "plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp980_980exp_milestone_lossy_100class_vs_2word_expansion_capacity_showdown.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_path}")
    return out


if __name__ == "__main__":
    run_exp980()
