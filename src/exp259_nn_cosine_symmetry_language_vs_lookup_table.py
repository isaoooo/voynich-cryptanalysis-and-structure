#!/usr/bin/env python3
"""
Exp259: Solving the Top-80 NN Context Cosine = 0.761 Mystery (ch/sh = 0.954, ca/ch = 0.939) —
Natural Languages (Latin, Old Italian, Classical Chinese) vs. Rigid Slot-Template Prose vs.
Hierarchical Attribute / Lookup-Table Codes!

Exp256 uncovered a striking structural anomaly: MS 408's Top-80 Stage-2 roots have mean
nearest-neighbor left+right context cosine = 0.7605, far exceeding EVERY Latin transformation
(Baseline 0.518, Homophone 0.456-0.509, Polysemy 0.502-0.519, Line-Scramble 0.526-0.535),
and merging high-cosine twins drops blind PMI (-0.139).

Why does MS 408 have such extreme paradigmatic context symmetry? Exp259 benchmarks 6 matched
corpora (~35,000 tokens, identical line-length distribution to MS 408):
  1. Medieval Latin Prose (Celsus)
  2. Old Italian Prose (italian_old_words.txt)
  3. Classical Chinese Herbal/Medical Prose (Bencao — isolating/analytic language!)
  4. Structured 4-Slot Attribute / Lookup-Table Code (4 fixed slots x 20 distinct Zipfian codes/slot,
     modeling a medieval humoral/botanical classification table!)
  5. Hybrid Natural-Language Slot-Template Ledger (Celsus Latin words forced into fixed 4-class
     syntactic record templates: [Func/Prep] [Noun] [Mod] [Verb])
  6. MS 408 Stage-2 Roots (plus MS 408 Raw Tokens)

Measures 4 joint distributional-symmetry invariants:
  - mean_top80_nn_cosine (nearest-neighbor left+right context cosine),
  - frac_twins_ge_080 (fraction of Top-80 roots with a twin cos >= 0.80),
  - context_eff_rank (SVD Shannon effective rank of the 80x160 log-context matrix),
  - same_folio_cooccurrence_ratio (do high-cosine MS 408 twins co-occur on the SAME folio
    [functional/attribute modifiers] or in DIFFERENT folios [topic-specific synonyms]?).
"""
import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp245_root_internal_allomorph_homophone_discovery import _skeletonize_core

OUT_JSON = ROOT / "results" / "exp259_nn_cosine_symmetry_language_vs_lookup_table.json"


def _stage2_root(tok: str, sub_map: dict[str, str]) -> str:
    core = _peel_voynich_core(tok)
    if not core:
        core = tok
    return _skeletonize_core(core, sub_map)


def _chunk_to_lengths(words: list[str], lengths: list[int]) -> list[list[str]]:
    out = []
    idx = 0
    n = len(words)
    for L in lengths:
        if idx + L > n:
            idx = 0
        out.append(words[idx:idx + L])
        idx += L
    return out


def _symmetry_metrics(lines: list[list[str]], label: str, top_k: int = 80) -> dict:
    uni = Counter(w for ln in lines for w in ln)
    vocab = [w for w, _ in uni.most_common(top_k)]
    K = len(vocab)
    v2i = {w: i for i, w in enumerate(vocab)}
    mat = np.zeros((K, 2 * K), dtype=float)
    for ln in lines:
        for i, w in enumerate(ln):
            wi = v2i.get(w)
            if wi is None:
                continue
            if i > 0 and ln[i - 1] in v2i:
                mat[wi, v2i[ln[i - 1]]] += 1.0
            if i + 1 < len(ln) and ln[i + 1] in v2i:
                mat[wi, K + v2i[ln[i + 1]]] += 1.0
    lmat = np.log1p(mat)
    # SVD effective rank (exp of Shannon entropy of squared singular values)
    _, s, _ = np.linalg.svd(lmat, full_matrices=False)
    p = (s ** 2) / max(float(np.sum(s ** 2)), 1e-12)
    p = p[p > 1e-12]
    eff_rank = float(math.exp(-float(np.sum(p * np.log(p)))))
    top3_var = float(np.sum(s[:3] ** 2) / max(float(np.sum(s ** 2)), 1e-12))

    norms = np.linalg.norm(lmat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    nmat = lmat / norms
    sim = nmat @ nmat.T
    np.fill_diagonal(sim, -1.0)
    nn_vals = np.max(sim, axis=1)
    frac_080 = float(np.mean(nn_vals >= 0.80))
    frac_085 = float(np.mean(nn_vals >= 0.85))
    return {
        "label": label,
        "mean_top80_nn_cosine": round(float(np.mean(nn_vals)), 4),
        "frac_twins_ge_080": round(frac_080, 4),
        "frac_twins_ge_085": round(frac_085, 4),
        "context_eff_rank": round(eff_rank, 2),
        "top3_svd_var_share": round(top3_var, 4),
    }


def _gen_lookup_table_code(lengths: list[int], n_slots: int = 4, codes_per_slot: int = 20, seed: int = 42) -> list[list[str]]:
    """Generate a structured n-slot attribute/lookup-table code with Zipfian within-slot codes."""
    rng = random.Random(seed)
    ranks = np.arange(1, codes_per_slot + 1, dtype=float)
    weights = (1.0 / (ranks ** 1.05))
    weights /= weights.sum()
    slot_vocabs = [[f"S{s}_C{c:02d}" for c in range(codes_per_slot)] for s in range(n_slots)]
    out = []
    for L in lengths:
        ln = []
        for pos in range(L):
            s = pos % n_slots
            w = rng.choices(slot_vocabs[s], weights=weights, k=1)[0]
            ln.append(w)
        out.append(ln)
    return out


def _gen_hybrid_slot_template_latin(celsus: list[str], lengths: list[int], seed: int = 77) -> list[list[str]]:
    """Force real Celsus Latin top-120 words into 4 fixed syntactic slot pools (template ledger)."""
    rng = random.Random(seed)
    top120 = [w for w, _ in Counter(celsus).most_common(120)]
    pools = [top120[i::4] for i in range(4)]
    freq = Counter(celsus)
    pweights = [[freq[w] for w in pool] for pool in pools]
    out = []
    for L in lengths:
        ln = []
        for pos in range(L):
            s = pos % 4
            ln.append(rng.choices(pools[s], weights=pweights[s], k=1)[0])
        out.append(ln)
    return out


def run_exp259() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    ms_stage2 = [[_stage2_root(t.word, sub_map) for t in ln.tokens] for ln in lines_obj if len(ln.tokens) >= 2]
    ms_raw = [[t.word for t in ln.tokens] for ln in lines_obj if len(ln.tokens) >= 2]
    lengths = [len(ln) for ln in ms_stage2]

    # Real natural language corpora matched to MS 408 lengths
    celsus = [w.lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if w.isalpha()]
    italian = [w.lower() for w in (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8").split() if w.isalpha()]
    bencao_txt = (ROOT / "data/corpora_compact/bencao_train.txt").read_text(encoding="utf-8")
    bencao_chars = [ch for ch in bencao_txt if "\u4e00" <= ch <= "\u9fff"]

    ms_s2_m = _symmetry_metrics(ms_stage2, "MS408_Stage2_Roots")
    ms_raw_m = _symmetry_metrics(ms_raw, "MS408_Raw_Tokens")

    benchmarks = [
        _symmetry_metrics(_chunk_to_lengths(celsus, lengths), "Natural_Latin_Celsus"),
        _symmetry_metrics(_chunk_to_lengths(italian, lengths), "Natural_Old_Italian"),
        _symmetry_metrics(_chunk_to_lengths(bencao_chars, lengths), "Natural_Classical_Chinese_Bencao"),
        _symmetry_metrics(_gen_hybrid_slot_template_latin(celsus, lengths, seed=77), "Hybrid_4Slot_Template_Latin"),
        _symmetry_metrics(_gen_lookup_table_code(lengths, n_slots=4, codes_per_slot=20, seed=42), "LookupTable_4Slot_Code"),
        _symmetry_metrics(_gen_lookup_table_code(lengths, n_slots=8, codes_per_slot=12, seed=43), "LookupTable_8Slot_Code"),
    ]

    # 4D standardized distance to MS 408 Stage-2 (nn_cos, frac_080, eff_rank, top3_var)
    def _vec(m):
        return np.array([m["mean_top80_nn_cosine"], m["frac_twins_ge_080"], m["context_eff_rank"], m["top3_svd_var_share"]])

    mat = np.array([_vec(m) for m in benchmarks])
    ms_v = _vec(ms_s2_m)
    sd = np.std(mat, axis=0)
    sd[sd == 0] = 1.0
    for i, m in enumerate(benchmarks):
        m["std_4d_dist_to_ms408_stage2"] = round(float(np.linalg.norm((mat[i] - ms_v) / sd)), 3)
    ranked = sorted(benchmarks, key=lambda x: x["std_4d_dist_to_ms408_stage2"])

    # Folio co-occurrence check for MS 408's Top-10 high-cosine twins:
    # Do they co-occur on the SAME folio (functional/attribute modifiers) or DIFFERENT folios?
    folio_sets = {}
    for ln in lines_obj:
        for t in ln.tokens:
            r = _stage2_root(t.word, sub_map)
            folio_sets.setdefault(r, set()).add(ln.folio)

    # Recompute top-10 MS408 twins
    uni = Counter(w for ln in ms_stage2 for w in ln)
    vocab80 = [w for w, _ in uni.most_common(80)]
    v2i = {w: i for i, w in enumerate(vocab80)}
    cmat = np.zeros((80, 160), dtype=float)
    for ln in ms_stage2:
        for i, w in enumerate(ln):
            if w not in v2i:
                continue
            wi = v2i[w]
            if i > 0 and ln[i - 1] in v2i:
                cmat[wi, v2i[ln[i - 1]]] += 1.0
            if i + 1 < len(ln) and ln[i + 1] in v2i:
                cmat[wi, 80 + v2i[ln[i + 1]]] += 1.0
    lmat = np.log1p(cmat)
    lmat /= np.maximum(np.linalg.norm(lmat, axis=1, keepdims=True), 1e-9)
    sim = lmat @ lmat.T
    np.fill_diagonal(sim, -1.0)
    top_twins = []
    seen = set()
    for i in range(80):
        j = int(np.argmax(sim[i]))
        key = tuple(sorted((vocab80[i], vocab80[j])))
        if key not in seen:
            seen.add(key)
            fa, fb = folio_sets.get(vocab80[i], set()), folio_sets.get(vocab80[j], set())
            jacc = len(fa & fb) / max(len(fa | fb), 1)
            top_twins.append({
                "pair": f"{vocab80[i]} <-> {vocab80[j]}",
                "context_cosine": round(float(sim[i, j]), 3),
                "folio_jaccard": round(jacc, 3),
            })
    top_twins.sort(key=lambda x: -x["context_cosine"])
    mean_twin_folio_jacc = round(float(np.mean([t["folio_jaccard"] for t in top_twins[:10]])), 3)

    nat_mean_d = round(float(np.mean([m["std_4d_dist_to_ms408_stage2"] for m in benchmarks if m["label"].startswith("Natural_")])), 3)
    slot_mean_d = round(float(np.mean([m["std_4d_dist_to_ms408_stage2"] for m in benchmarks if not m["label"].startswith("Natural_")])), 3)

    out = {
        "experiment": "Exp259",
        "title": "Solving the Top-80 NN Cosine = 0.761 Mystery: Natural Languages vs. Slot-Template & Lookup-Table Codes",
        "verdict": f"CLOSEST_TO_{ranked[0]['label'].upper()}",
        "headline_metrics": {
            "ms408_stage2_nn_cosine": ms_s2_m["mean_top80_nn_cosine"],
            "ms408_stage2_eff_rank": ms_s2_m["context_eff_rank"],
            "ms408_stage2_top3_svd_var": ms_s2_m["top3_svd_var_share"],
            "ms408_raw_nn_cosine": ms_raw_m["mean_top80_nn_cosine"],
            "ms408_raw_eff_rank": ms_raw_m["context_eff_rank"],
            "closest_benchmark": ranked[0]["label"],
            "closest_4d_dist": ranked[0]["std_4d_dist_to_ms408_stage2"],
            "runner_up_benchmark": ranked[1]["label"],
            "runner_up_4d_dist": ranked[1]["std_4d_dist_to_ms408_stage2"],
            "natural_languages_mean_4d_dist": nat_mean_d,
            "slot_template_lookup_mean_4d_dist": slot_mean_d,
            "top10_twins_mean_folio_jaccard": mean_twin_folio_jacc,
        },
        "ms408_stage2": ms_s2_m,
        "ms408_raw": ms_raw_m,
        "benchmarks_ranked": ranked,
        "top10_ms408_twins_folio_overlap": top_twins[:10],
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out["headline_metrics"], indent=2))
    print("MS408 Stage-2:", ms_s2_m)
    print("MS408 Raw:", ms_raw_m)
    for m in ranked:
        print(f"  {m['label']}: d4D={m['std_4d_dist_to_ms408_stage2']}, nn_cos={m['mean_top80_nn_cosine']}, frac80={m['frac_twins_ge_080']}, eff_rank={m['context_eff_rank']}, top3var={m['top3_svd_var_share']}")
    return out


if __name__ == "__main__":
    run_exp259()
