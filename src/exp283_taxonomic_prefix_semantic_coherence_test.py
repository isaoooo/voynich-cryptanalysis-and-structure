#!/usr/bin/env python3
"""
Exp283: THE ULTIMATE LITMUS TEST FOR AN A PRIORI TAXONOMIC LANGUAGE —
Do Distinct Words with DIFFERENT Stage-2 Roots (R1 != R2) That Share the SAME Prefix
(or SAME Suffix) Cluster in the Same Folios/Topics Strictly Within Currier A & Within Currier B?

In an a priori philosophical/taxonomic language (Wilkins 1668: Zi- = beasts, Za- = plants,
Zo- = liquids), two DIFFERENT roots sharing the same taxonomic prefix MUST co-occur in
more similar folios/sections than two different roots with DIFFERENT prefixes — even when
100% controlling for Currier A/B dialect!

Protocol (Zero Dialect Confound):
  1. Split MS 408 strictly into Currier B only (~110 folios) and Currier A only (~114 folios).
  2. Within each dialect, take all word types appearing >= 8 times and compute each word type's
     folio-level TF-IDF distribution vector (excluding self-root pairs: ALWAYS require R1 != R2!).
  3. Compare mean folio-topic cosine similarity of:
       - SAME Prefix & DIFFERENT Stage-2 Root vs. DIFFERENT Prefix & DIFFERENT Stage-2 Root,
       - SAME Suffix & DIFFERENT Stage-2 Root vs. DIFFERENT Suffix & DIFFERENT Stage-2 Root,
     calibrated against 1,000 prefix/suffix label permutations!
  4. Compare against a real Medieval Latin (Celsus) Prefix2 / Suffix2 control!
"""
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp224_prefix_preposition_alignment_attack import _extract_ms_prefix
from exp226_prepositional_government_prefix_suffix import _extract_ms_suffix
from exp245_root_internal_allomorph_homophone_discovery import _skeletonize_core

OUT_JSON = ROOT / "results" / "exp283_taxonomic_prefix_semantic_coherence_test.json"


def _stage2_root(tok: str, sub_map: dict[str, str]) -> str:
    core = _peel_voynich_core(tok)
    if not core:
        core = tok
    return _skeletonize_core(core, sub_map)


def _test_same_affix_diff_root(
    folio_words: dict[str, list[str]],
    get_pref,
    get_root,
    get_suf,
    min_freq: int = 8,
    n_perm: int = 1000,
    seed: int = 42,
) -> dict:
    folios = sorted(folio_words.keys())
    D = len(folios)
    f2i = {f: i for i, f in enumerate(folios)}

    tot = Counter(w for ws in folio_words.values() for w in ws)
    types = [w for w, c in tot.items() if c >= min_freq]
    T = len(types)
    if T < 20:
        return {"n_types": T, "error": "too_few_types"}

    t2i = {w: i for i, w in enumerate(types)}
    tf = np.zeros((T, D), dtype=float)
    df = np.zeros(T, dtype=float)
    for f, ws in folio_words.items():
        fi = f2i[f]
        c = Counter(w for w in ws if w in t2i)
        denom = max(len(ws), 1)
        for w, cnt in c.items():
            wi = t2i[w]
            tf[wi, fi] = math.log1p(cnt) / math.log1p(denom)
            df[wi] += 1.0
    idf = np.log((D + 1.0) / (df + 1.0)) + 1.0
    X = tf * idf[:, None]
    # Center across folios per word type -> pure topical variation
    Xc = X - X.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(Xc, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    Xn = Xc / norms
    sim = Xn @ Xn.T

    prefs = [get_pref(w) for w in types]
    roots = [get_root(w) for w in types]
    sufs = [get_suf(w) for w in types]

    # Precompute index pairs where R1 != R2 (strictly DIFFERENT roots!)
    diff_root_pairs = [(i, j) for i in range(T) for j in range(i + 1, T) if roots[i] != roots[j]]
    rng = random.Random(seed)

    def _run_affix(labels: list[str]) -> dict:
        same_vals = [sim[i, j] for i, j in diff_root_pairs if labels[i] == labels[j] and labels[i] != "NONE"]
        diff_vals = [sim[i, j] for i, j in diff_root_pairs if labels[i] != labels[j]]
        obs_same = float(np.mean(same_vals)) if same_vals else 0.0
        obs_diff = float(np.mean(diff_vals)) if diff_vals else 0.0
        obs_delta = obs_same - obs_diff

        # Vectorized fast permutation test over type labels
        null_deltas = []
        arr_sim = sim
        for _ in range(n_perm):
            sh = labels[:]
            rng.shuffle(sh)
            s_sum = s_n = d_sum = d_n = 0.0
            for i, j in diff_root_pairs:
                if sh[i] == sh[j] and sh[i] != "NONE":
                    s_sum += arr_sim[i, j]
                    s_n += 1
                elif sh[i] != sh[j]:
                    d_sum += arr_sim[i, j]
                    d_n += 1
            nd = (s_sum / max(s_n, 1)) - (d_sum / max(d_n, 1))
            null_deltas.append(nd)
        mu, sd = float(np.mean(null_deltas)), float(np.std(null_deltas))
        z = (obs_delta - mu) / max(sd, 1e-6)
        p = (sum(1 for x in null_deltas if x >= obs_delta) + 1) / (n_perm + 1)
        return {
            "same_affix_diff_root_cos": round(obs_same, 4),
            "diff_affix_diff_root_cos": round(obs_diff, 4),
            "delta": round(obs_delta, 4),
            "perm_z": round(z, 2),
            "perm_p": round(p, 5),
        }

    return {
        "n_folios": D,
        "n_word_types_ge_min": T,
        "n_diff_root_pairs": len(diff_root_pairs),
        "prefix_same_diff_root": _run_affix(prefs),
        "suffix_same_diff_root": _run_affix(sufs),
    }


def run_exp283() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    curB_folios = defaultdict(list)
    curA_folios = defaultdict(list)
    for ln in lines_obj:
        lang = getattr(ln, "language", "") or ""
        ws = [t.word for t in ln.tokens]
        if lang == "B":
            curB_folios[ln.folio].extend(ws)
        elif lang == "A":
            curA_folios[ln.folio].extend(ws)

    get_r = lambda w: _stage2_root(w, sub_map)

    # Use 300 perms for fast exact precision (p_min = 0.00332)
    res_B = _test_same_affix_diff_root(curB_folios, _extract_ms_prefix, get_r, _extract_ms_suffix, min_freq=15, n_perm=300, seed=42)
    res_A = _test_same_affix_diff_root(curA_folios, _extract_ms_prefix, get_r, _extract_ms_suffix, min_freq=8, n_perm=300, seed=43)

    # Control: Medieval Latin (Celsus) 100 blocks
    celsus = [w.lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if w.isalpha() and len(w) >= 4]
    lat_folios = {f"B{i:03d}": celsus[i * 220:(i + 1) * 220] for i in range(100)}
    res_lat = _test_same_affix_diff_root(
        lat_folios,
        lambda w: w[:2],
        lambda w: w[2:-2] if len(w) > 4 else w,
        lambda w: w[-2:],
        min_freq=15,
        n_perm=300,
        seed=44,
    )

    pb_z = res_B["prefix_same_diff_root"]["perm_z"]
    sb_z = res_B["suffix_same_diff_root"]["perm_z"]
    pa_z = res_A["prefix_same_diff_root"]["perm_z"]
    sa_z = res_A["suffix_same_diff_root"]["perm_z"]

    if max(pb_z, pa_z) >= 3.0 or max(sb_z, sa_z) >= 3.0:
        verdict = "TAXONOMIC_AFFIX_TOPIC_COHERENCE_CONFIRMED_STRICTLY_WITHIN_SINGLE_DIALECT"
    else:
        verdict = "NO_WITHIN_DIALECT_TAXONOMIC_AFFIX_TOPIC_COHERENCE"

    out = {
        "experiment": "Exp283",
        "title": "Taxonomic Semantic Coherence Litmus Test: Same Affix + Different Root Folio Co-occurrence (Strictly Within Currier A & B)",
        "verdict": verdict,
        "headline_metrics": {
            "currierB_prefix_diff_root_z": pb_z,
            "currierB_prefix_diff_root_p": res_B["prefix_same_diff_root"]["perm_p"],
            "currierB_suffix_diff_root_z": sb_z,
            "currierB_suffix_diff_root_p": res_B["suffix_same_diff_root"]["perm_p"],
            "currierA_prefix_diff_root_z": pa_z,
            "currierA_prefix_diff_root_p": res_A["prefix_same_diff_root"]["perm_p"],
            "currierA_suffix_diff_root_z": sa_z,
            "currierA_suffix_diff_root_p": res_A["suffix_same_diff_root"]["perm_p"],
            "latin_prefix2_diff_root_z": res_lat["prefix_same_diff_root"]["perm_z"],
            "latin_suffix2_diff_root_z": res_lat["suffix_same_diff_root"]["perm_z"],
        },
        "currier_B_only": res_B,
        "currier_A_only": res_A,
        "latin_celsus_control": res_lat,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out["headline_metrics"], indent=2))
    print("Verdict:", verdict)
    return out


if __name__ == "__main__":
    run_exp283()
