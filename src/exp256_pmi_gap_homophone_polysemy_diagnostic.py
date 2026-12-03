#!/usr/bin/env python3
"""
Exp256: Diagnosing the Stage-2 Bigram PMI Gap (MS 408 r = +0.563 vs. Celsus Latin r = +0.952) —
Homophonic Root Splitting vs. Polysemous Merging vs. Line-Wrap Scrambling + Blind Stage-2H
De-Homophonization Litmus Test!

Exp251 revealed a sharp quantitative clue: MS 408's Stage-2 root bigrams replicate strongly
blindly Odd->Even (r = +0.5632, p = 1.65e-47), yet remain markedly weaker than Celsus Latin
(r = +0.9521). Why?
Exp256 tests 4 calibrated transformations on token-matched real Latin (Celsus + Macer):
  - Baseline: Authentic Latin (matched to MS 408's ~35,000 tokens & line lengths),
  - (A) Homophonic 1-to-2 & 1-to-3 root splitting (1 Latin word randomly split into k codewords),
  - (B) Polysemous 2-to-1 & 3-to-1 root merging (random codeword collisions),
  - (C) Within-line word-order scrambling (50% / 100% line-internal permutation),
and compares 3 joint fingerprints against MS 408 Stage-2 roots:
  1. Blind Odd->Even shared bigram PMI Spearman r,
  2. Top-50 bigram enrichment vs. within-line shuffle null,
  3. Distributional nearest-neighbor twin cosine (homophones share near-identical left/right contexts!).

Finally, Exp256 runs an actionable decipherment test: cluster MS 408 Odd-Folio Stage-2 roots
with high distributional cosine similarity into Stage-2H (De-Homophonized) Super-Roots and test
BLINDLY on unseen Even Folios whether bigram PMI replication jumps toward natural language!
"""
import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp245_root_internal_allomorph_homophone_discovery import _skeletonize_core

OUT_JSON = ROOT / "results" / "exp256_pmi_gap_homophone_polysemy_diagnostic.json"


def _fnum(folio: str) -> int:
    m = re.search(r"(\d+)", folio)
    return int(m.group(1)) if m else 0


def _stage2_root(tok: str, sub_map: dict[str, str]) -> str:
    core = _peel_voynich_core(tok)
    if not core:
        core = tok
    return _skeletonize_core(core, sub_map)


def _compute_pmi_dict(lines: list[list[str]], min_bg: int = 3) -> dict[tuple[str, str], float]:
    uni = Counter()
    bi = Counter()
    tot_u = 0
    tot_b = 0
    for ln in lines:
        for w in ln:
            uni[w] += 1
            tot_u += 1
        for i in range(len(ln) - 1):
            bi[(ln[i], ln[i + 1])] += 1
            tot_b += 1
    pmi = {}
    for (a, b), c in bi.items():
        if c >= min_bg:
            p_ab = c / max(tot_b, 1)
            p_a = uni[a] / max(tot_u, 1)
            p_b = uni[b] / max(tot_u, 1)
            pmi[(a, b)] = math.log2(p_ab / max(p_a * p_b, 1e-12))
    return pmi


def _distributional_nn_cosine(lines: list[list[str]], top_k: int = 80) -> tuple[float, list[tuple[str, str, float]]]:
    uni = Counter(w for ln in lines for w in ln)
    vocab = [w for w, _ in uni.most_common(top_k)]
    vset = set(vocab)
    v2i = {w: i for i, w in enumerate(vocab)}
    # Left + right context vector over top_k vocab
    mat = np.zeros((top_k, 2 * top_k), dtype=float)
    for ln in lines:
        for i, w in enumerate(ln):
            if w not in vset:
                continue
            wi = v2i[w]
            if i > 0 and ln[i - 1] in vset:
                mat[wi, v2i[ln[i - 1]]] += 1.0
            if i + 1 < len(ln) and ln[i + 1] in vset:
                mat[wi, top_k + v2i[ln[i + 1]]] += 1.0
    # Log-transform & L2-normalize
    mat = np.log1p(mat)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    mat /= norms
    sim = mat @ mat.T
    np.fill_diagonal(sim, -1.0)
    nn_vals = np.max(sim, axis=1)
    pairs = []
    seen = set()
    for i in range(top_k):
        j = int(np.argmax(sim[i]))
        key = tuple(sorted((vocab[i], vocab[j])))
        if key not in seen:
            seen.add(key)
            pairs.append((vocab[i], vocab[j], float(sim[i, j])))
    pairs.sort(key=lambda x: -x[2])
    return float(np.mean(nn_vals)), pairs[:15]


def _profile_corpus(odd_lines: list[list[str]], even_lines: list[list[str]], label: str) -> dict:
    p_odd = _compute_pmi_dict(odd_lines, min_bg=3)
    p_even = _compute_pmi_dict(even_lines, min_bg=3)
    shared = sorted(set(p_odd.keys()) & set(p_even.keys()))
    if len(shared) >= 10:
        xs = [p_odd[k] for k in shared]
        ys = [p_even[k] for k in shared]
        rho, pv = spearmanr(xs, ys)
    else:
        rho, pv = 0.0, 1.0

    # Top-50 enrichment vs within-line shuffle null
    all_lines = odd_lines + even_lines
    obs_bi = Counter((ln[i], ln[i + 1]) for ln in all_lines for i in range(len(ln) - 1))
    obs_top50 = sum(c for _, c in obs_bi.most_common(50))
    rng = random.Random(42)
    null_top50s = []
    for _ in range(30):
        nb = Counter()
        for ln in all_lines:
            sh = ln[:]
            rng.shuffle(sh)
            for i in range(len(sh) - 1):
                nb[(sh[i], sh[i + 1])] += 1
        null_top50s.append(sum(c for _, c in nb.most_common(50)))
    enr50 = obs_top50 / max(float(np.mean(null_top50s)), 1.0)

    nn_cos, top_twins = _distributional_nn_cosine(odd_lines, top_k=80)
    return {
        "label": label,
        "n_shared_bigrams": len(shared),
        "odd_even_pmi_r": round(float(rho), 4),
        "odd_even_pmi_p": float(f"{pv:.3e}"),
        "top50_vs_shuffle_enr": round(float(enr50), 3),
        "mean_top80_nn_cosine": round(float(nn_cos), 4),
        "top5_distributional_twins": [(a, b, round(c, 3)) for a, b, c in top_twins[:5]],
    }


def _apply_homophone_split(lines: list[list[str]], k: int, seed: int) -> list[list[str]]:
    rng = random.Random(seed)
    return [[f"{w}_h{rng.randrange(k)}" for w in ln] for ln in lines]


def _apply_polysemy_merge_pair(odd_lines: list[list[str]], even_lines: list[list[str]], merge_factor: int, seed: int) -> tuple[list[list[str]], list[list[str]]]:
    rng = random.Random(seed)
    vocab = sorted({w for ln in (odd_lines + even_lines) for w in ln})
    rng.shuffle(vocab)
    n_buckets = max(1, len(vocab) // merge_factor)
    wmap = {w: f"m{i % n_buckets}" for i, w in enumerate(vocab)}
    return [[wmap[w] for w in ln] for ln in odd_lines], [[wmap[w] for w in ln] for ln in even_lines]


def _apply_line_scramble(lines: list[list[str]], frac: float, seed: int) -> list[list[str]]:
    rng = random.Random(seed)
    out = []
    for ln in lines:
        row = ln[:]
        if rng.random() < frac:
            rng.shuffle(row)
        out.append(row)
    return out


def run_exp256() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    ms_odd, ms_even = [], []
    for ln in lines_obj:
        roots = [_stage2_root(t.word, sub_map) for t in ln.tokens]
        if len(roots) < 2:
            continue
        if _fnum(ln.folio) % 2 == 1:
            ms_odd.append(roots)
        else:
            ms_even.append(roots)

    ms_prof = _profile_corpus(ms_odd, ms_even, "MS408_Stage2_Roots")

    # Token-matched real Latin (Celsus) with identical line-length distribution
    celsus = [w.lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if w.isalpha()]
    lat_odd, lat_even = [], []
    idx = 0
    for ln in ms_odd:
        L = len(ln)
        lat_odd.append(celsus[idx:idx + L])
        idx += L
    for ln in ms_even:
        L = len(ln)
        lat_even.append(celsus[idx:idx + L])
        idx += L

    poly2_o, poly2_e = _apply_polysemy_merge_pair(lat_odd, lat_even, 2, 31)
    poly3_o, poly3_e = _apply_polysemy_merge_pair(lat_odd, lat_even, 3, 41)
    models = [
        _profile_corpus(lat_odd, lat_even, "Latin_Baseline_TokenMatched"),
        _profile_corpus(_apply_homophone_split(lat_odd, 2, 11), _apply_homophone_split(lat_even, 2, 12), "Latin_Homophone_1to2"),
        _profile_corpus(_apply_homophone_split(lat_odd, 3, 21), _apply_homophone_split(lat_even, 3, 22), "Latin_Homophone_1to3"),
        _profile_corpus(poly2_o, poly2_e, "Latin_Polysemy_2to1"),
        _profile_corpus(poly3_o, poly3_e, "Latin_Polysemy_3to1"),
        _profile_corpus(_apply_line_scramble(lat_odd, 0.5, 51), _apply_line_scramble(lat_even, 0.5, 52), "Latin_LineScramble_50pct"),
        _profile_corpus(_apply_line_scramble(lat_odd, 1.0, 61), _apply_line_scramble(lat_even, 1.0, 62), "Latin_LineScramble_100pct"),
    ]

    # Distance to MS 408 in standardized 3D space (pmi_r, top50_enr, nn_cos)
    feats = np.array([[m["odd_even_pmi_r"], m["top50_vs_shuffle_enr"], m["mean_top80_nn_cosine"]] for m in models])
    ms_vec = np.array([ms_prof["odd_even_pmi_r"], ms_prof["top50_vs_shuffle_enr"], ms_prof["mean_top80_nn_cosine"]])
    sd = np.std(feats, axis=0)
    sd[sd == 0] = 1.0
    for i, m in enumerate(models):
        m["std_3d_dist_to_ms408"] = round(float(np.linalg.norm((feats[i] - ms_vec) / sd)), 3)
    models_ranked = sorted(models, key=lambda x: x["std_3d_dist_to_ms408"])

    # Actionable Decipherment Test: Greedy Odd-Folio Distributional Homophone Clustering -> Blind Even Test
    _, odd_twins = _distributional_nn_cosine(ms_odd, top_k=120)
    # Build union-find merging pairs with cosine >= 0.72 strictly from Odd Folios
    parent = {}
    def _find(x):
        while parent.get(x, x) != x:
            x = parent[x]
        return x
    merged_pairs = []
    for a, b, sim in odd_twins:
        if sim >= 0.72:
            ra, rb = _find(a), _find(b)
            if ra != rb:
                parent[rb] = ra
                merged_pairs.append((a, b, round(sim, 3)))

    def _remap(lines):
        return [[_find(w) for w in ln] for ln in lines]

    ms_2h_prof = _profile_corpus(_remap(ms_odd), _remap(ms_even), "MS408_Stage2H_DeHomophonized")
    pmi_delta = round(ms_2h_prof["odd_even_pmi_r"] - ms_prof["odd_even_pmi_r"], 4)

    out = {
        "experiment": "Exp256",
        "title": "Diagnosing the Stage-2 Bigram PMI Gap (Homophone Splitting vs. Polysemy vs. Line-Scramble + Blind Stage-2H Test)",
        "verdict": f"CLOSEST_MECHANISM_{models_ranked[0]['label'].upper()}",
        "headline_metrics": {
            "ms408_stage2_pmi_r": ms_prof["odd_even_pmi_r"],
            "ms408_stage2_top50_enr": ms_prof["top50_vs_shuffle_enr"],
            "ms408_stage2_nn_cosine": ms_prof["mean_top80_nn_cosine"],
            "latin_baseline_pmi_r": models[0]["odd_even_pmi_r"],
            "closest_model": models_ranked[0]["label"],
            "closest_model_3d_dist": models_ranked[0]["std_3d_dist_to_ms408"],
            "runner_up_model": models_ranked[1]["label"],
            "runner_up_3d_dist": models_ranked[1]["std_3d_dist_to_ms408"],
            "stage2h_merged_pairs": len(merged_pairs),
            "stage2h_blind_pmi_r": ms_2h_prof["odd_even_pmi_r"],
            "stage2h_pmi_delta": pmi_delta,
        },
        "ms408_stage2_profile": ms_prof,
        "ms408_stage2h_dehomophonized": ms_2h_prof,
        "odd_discovered_homophone_merges": merged_pairs,
        "calibrated_latin_models_ranked": models_ranked,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out["headline_metrics"], indent=2))
    print("Top-3 closest models:")
    for m in models_ranked[:3]:
        print(f"  {m['label']}: d3D={m['std_3d_dist_to_ms408']}, pmi_r={m['odd_even_pmi_r']}, enr50={m['top50_vs_shuffle_enr']}, nn_cos={m['mean_top80_nn_cosine']}")
    return out


if __name__ == "__main__":
    run_exp256()
