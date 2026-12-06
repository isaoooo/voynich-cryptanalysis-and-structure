#!/usr/bin/env python3
"""
Exp584: Context Equivalence Test — Are Two-Word `[or/ar/ol/al/s] + aiin` Phrases Split Variants
of Single-Word `daiin`, or a Distinct Grammatical Slot?

Prior-check context (src/check_prior_experiments.py):
  - Attacks W4 (deciphering the exact functional grammar of the closed `-in` class).
  - Exp581 proved `aiin` is 0.0% line-initial and preceded by `or/ol/ar/al` 8.12x more often
    than `daiin` (21.1% vs 3.2%, p=6.69e-14; plus `s aiin` 49x).

Tests across Currier-B/Other prose:
  Compare 3 units:
    - `PAIR_AIIN`: 2-word unit `[P, aiin]` where `P in {or, ar, ol, al, s}`
    - `DAIIN`: single-word `daiin`
    - `BARE_AIIN`: `aiin` NOT preceded by `{or, ar, ol, al, s}`
  1. Relative line position of `PAIR_AIIN` vs `DAIIN` (Mann-Whitney U + Odd/Even).
  2. Left-neighbor suffix distribution (word BEFORE `P` vs word BEFORE `daiin`) -> JSD + 500x perm + cosine.
  3. Right-neighbor prefix/suffix distribution (word AFTER `aiin` vs word AFTER `daiin`) -> JSD + 500x perm + cosine.
  4. Same-folio correlation between `PAIR_AIIN` rate and `DAIIN` rate (substitution vs co-occurrence).
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import CLOSE_SUFS, _fnum

OUT_JSON = ROOT / "results" / "exp584_two_word_particle_aiin_phrases_vs_daiin_context_equivalence.json"
PARTICLES = {"or", "ar", "ol", "al", "s"}
PREFS = ["qo", "ch", "sh", "ok", "ot", "da", "ol", "o", "d", "s", "l", "y"]


def _suf(w: str) -> str:
    for s in CLOSE_SUFS:
        if w.endswith(s) and len(w) > len(s) + 1:
            return s
    return "other"


def _pref(w: str) -> str:
    for p in PREFS:
        if w.startswith(p) and len(w) > len(p) + 1:
            return p
    return "other"


def _jsd(c1: Counter, c2: Counter, vocab: list[str]) -> float:
    p = np.array([c1[k] for k in vocab], dtype=float) + 0.5
    q = np.array([c2[k] for k in vocab], dtype=float) + 0.5
    p /= p.sum()
    q /= q.sum()
    m = 0.5 * (p + q)
    return float(0.5 * np.sum(p * np.log2(p / m)) + 0.5 * np.sum(q * np.log2(q / m)))


def _cos(c1: Counter, c2: Counter, vocab: list[str]) -> float:
    v1 = np.array([c1[k] for k in vocab], dtype=float)
    v2 = np.array([c2[k] for k in vocab], dtype=float)
    return float(np.dot(v1, v2) / max(np.linalg.norm(v1) * np.linalg.norm(v2), 1e-9))


def _perm_jsd(list_a: list[str], list_b: list[str], vocab: list[str], rng: random.Random, n_perm: int = 500) -> tuple[float, float, float]:
    ca, cb = Counter(list_a), Counter(list_b)
    obs = _jsd(ca, cb, vocab)
    cs = _cos(ca, cb, vocab)
    pool = list_a + list_b
    na = len(list_a)
    ge = 0
    for _ in range(n_perm):
        rng.shuffle(pool)
        if _jsd(Counter(pool[:na]), Counter(pool[na:]), vocab) >= obs - 1e-12:
            ge += 1
    return round(obs, 5), round((ge + 1) / (n_perm + 1), 4), round(cs, 4)


def run_exp584() -> dict:
    rng = random.Random(584)
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    pos_pair, pos_daiin, pos_bare = [], [], []
    pos_pair_o, pos_daiin_o, pos_pair_e, pos_daiin_e = [], [], [], []
    left_pair, left_daiin, left_bare = [], [], []
    right_pair, right_daiin, right_bare = [], [], []
    fol_pair, fol_daiin, fol_tot = Counter(), Counter(), Counter()

    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3:
            continue
        if ln.section == "H" and str(ln.language) == "A":
            continue
        odd = _fnum(ln.folio) % 2 == 1
        words = [t.word for t in ln.tokens]
        L = len(words)
        fol_tot[ln.folio] += L
        for i, w in enumerate(words):
            if w == "daiin":
                fol_daiin[ln.folio] += 1
                p = i / max(L - 1, 1)
                pos_daiin.append(p)
                (pos_daiin_o if odd else pos_daiin_e).append(p)
                if i > 0:
                    left_daiin.append(_suf(words[i - 1]))
                if i + 1 < L:
                    right_daiin.append(_pref(words[i + 1]))
            elif w == "aiin":
                if i > 0 and words[i - 1] in PARTICLES:
                    fol_pair[ln.folio] += 1
                    # Position of the 2-word unit centered at i-0.5 (or at P = i-1)
                    p = (i - 1) / max(L - 1, 1)
                    pos_pair.append(p)
                    (pos_pair_o if odd else pos_pair_e).append(p)
                    if i - 2 >= 0:
                        left_pair.append(_suf(words[i - 2]))
                    if i + 1 < L:
                        right_pair.append(_pref(words[i + 1]))
                else:
                    p = i / max(L - 1, 1)
                    pos_bare.append(p)
                    if i > 0:
                        left_bare.append(_suf(words[i - 1]))
                    if i + 1 < L:
                        right_bare.append(_pref(words[i + 1]))

    _, p_pos = mannwhitneyu(pos_pair, pos_daiin)
    _, p_pos_o = mannwhitneyu(pos_pair_o, pos_daiin_o)
    _, p_pos_e = mannwhitneyu(pos_pair_e, pos_daiin_e)

    left_vocab = sorted(set(left_pair) | set(left_daiin) | set(left_bare))
    right_vocab = sorted(set(right_pair) | set(right_daiin) | set(right_bare))

    l_jsd_pd, l_p_pd, l_cos_pd = _perm_jsd(left_pair, left_daiin, left_vocab, rng)
    r_jsd_pd, r_p_pd, r_cos_pd = _perm_jsd(right_pair, right_daiin, right_vocab, rng)
    l_jsd_pb, l_p_pb, l_cos_pb = _perm_jsd(left_pair, left_bare, left_vocab, rng)
    r_jsd_pb, r_p_pb, r_cos_pb = _perm_jsd(right_pair, right_bare, right_vocab, rng)

    # Same-folio correlation (folios with >= 50 tokens)
    fols = [f for f, n in fol_tot.items() if n >= 50]
    r_fol, p_fol = spearmanr(
        [100.0 * fol_pair[f] / fol_tot[f] for f in fols],
        [100.0 * fol_daiin[f] / fol_tot[f] for f in fols],
    )

    out = {
        "experiment": "Exp584: Context Equivalence Test — [or/ar/ol/al/s]+aiin Phrases vs Single-Word daiin",
        "counts": {"n_pair_aiin": len(pos_pair), "n_daiin": len(pos_daiin), "n_bare_aiin": len(pos_bare)},
        "line_position": {
            "pair_aiin_start_mean": round(float(np.mean(pos_pair)), 4),
            "daiin_mean": round(float(np.mean(pos_daiin)), 4),
            "bare_aiin_mean": round(float(np.mean(pos_bare)), 4),
            "pair_vs_daiin_mwu_p": float(f"{p_pos:.3e}"),
            "odd_pair_vs_daiin": [round(float(np.mean(pos_pair_o)), 3), round(float(np.mean(pos_daiin_o)), 3)],
            "odd_p": float(f"{p_pos_o:.3e}"),
            "even_pair_vs_daiin": [round(float(np.mean(pos_pair_e)), 3), round(float(np.mean(pos_daiin_e)), 3)],
            "even_p": float(f"{p_pos_e:.3e}"),
        },
        "left_context_suffix_comparison": {
            "pair_vs_daiin": {"jsd_bits": l_jsd_pd, "perm_p": l_p_pd, "cosine": l_cos_pd},
            "pair_vs_bare_aiin": {"jsd_bits": l_jsd_pb, "perm_p": l_p_pb, "cosine": l_cos_pb},
        },
        "right_context_prefix_comparison": {
            "pair_vs_daiin": {"jsd_bits": r_jsd_pd, "perm_p": r_p_pd, "cosine": r_cos_pd},
            "pair_vs_bare_aiin": {"jsd_bits": r_jsd_pb, "perm_p": r_p_pb, "cosine": r_cos_pb},
        },
        "same_folio_pair_vs_daiin_correlation": {
            "n_folios": len(fols),
            "spearman_r": round(float(r_fol), 4),
            "p": float(f"{p_fol:.3e}"),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp584 (n_pair={len(pos_pair)}, n_daiin={len(pos_daiin)}, n_bare={len(pos_bare)}):")
    print(f"  Line Pos: [P+aiin]={np.mean(pos_pair):.3f} vs daiin={np.mean(pos_daiin):.3f} (p={p_pos:.2e}; Odd p={p_pos_o:.2e}, Even p={p_pos_e:.2e}) | bare_aiin={np.mean(pos_bare):.3f}")
    print(f"  Left  Context [P+aiin] vs daiin: JSD={l_jsd_pd}b (p={l_p_pd}), cos={l_cos_pd} | vs bare: JSD={l_jsd_pb}b (p={l_p_pb}), cos={l_cos_pb}")
    print(f"  Right Context [P+aiin] vs daiin: JSD={r_jsd_pd}b (p={r_p_pd}), cos={r_cos_pd} | vs bare: JSD={r_jsd_pb}b (p={r_p_pb}), cos={r_cos_pb}")
    print(f"  Same-Folio [P+aiin] vs daiin: r={r_fol:+.4f} (p={p_fol:.2e})")
    return out


if __name__ == "__main__":
    run_exp584()
