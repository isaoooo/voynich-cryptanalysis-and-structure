#!/usr/bin/env python3
"""
Experiment 32: Deep Root-by-Suffix Paradigm Anatomy of Peeled Core Stems
(Combinatorial Product Table vs. Selective Inflectional Paradigms).

Following `exp23` (which peeled boundary `p/f` & `-m` allomorphs and productive commutation
prefixes to reduce MS 408 from `7,015` surface types to `4,876` core stems), this experiment
peels one layer deeper via an **unsupervised Greenberg/Harris suffix commutation splitter**:
  1. Discovers productive terminal suffixes (`len 1..3`) that attach to `>= 25` distinct
     roots (`len >= 2`) where the root combines with `>= 3` distinct suffixes (including null
     suffix `""`).
  2. Measures **Final Root Inventory Compression**: Does MS 408 collapse into a tiny
     `< 300`-root combinatorial table, or retain thousands of distinct roots?
  3. Measures **Root-Suffix Paradigm Selectivity** over the top-`40` roots x top-`12`
     suffixes (`480` cells):
       - **Matrix Fill Density (`%` of cells occupied)**
       - **Bias-Corrected Root-Suffix Mutual Information `I(Root; Suffix)`** and **Normalized
         Uncertainty Coefficient `U(Suffix | Root) = Excess_MI / H(Suffix)`** (`1,000x`
         marginal-preserving permutation null).
       - Compares MS 408 Peeled Core Stems identically against **Celsus Latin**, **Dante
         Old Italian**, **`Gen_LineReset_Domino_FST`**, and a **Synthetic Free-Product
         Combinatorial Table** (where roots and suffixes combine independently)!
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp6_transition_matrix_memory_and_dialects import mi_from_2d_counts
from exp16_structural_fingerprint_and_cipher_generators import synthesize_benchmark_streams
from exp23_canonical_stem_peeling_and_reanalysis import (
    extract_ms408_lines_with_gaps,
    learn_unsupervised_commutation_peeler,
)


def unsupervised_root_suffix_audit(tokens: list[str], name: str, seed=32) -> dict:
    rng = np.random.default_rng(seed)
    fc = Counter(tokens)
    types = list(fc.keys())

    # Step 1: Discover productive suffixes (`len 1..3`) via Greenberg/Harris commutation
    suf_roots = defaultdict(set)
    root_sufs = defaultdict(set)
    for w in types:
        if len(w) >= 2:
            root_sufs[w].add("")
            suf_roots[""].add(w)
        for k in (1, 2, 3):
            if len(w) >= k + 2:
                rt, sf = w[:-k], w[-k:]
                suf_roots[sf].add(rt)
                root_sufs[rt].add(sf)

    prod_sufs = sorted(
        [sf for sf, rts in suf_roots.items() if sf != "" and len(rts) >= 25],
        key=lambda s: (-len(s), -len(suf_roots[s]), s),
    )
    prod_suf_set = set(prod_sufs)

    # Split each token by longest productive suffix ONLY if the root combines with >= 3 productive suffixes (or is attested standalone)
    valid_roots = {
        rt for rt, sfs in root_sufs.items()
        if len(sfs & (prod_suf_set | {""})) >= 3
    }

    split_pairs = []
    for w in tokens:
        chosen_rt, chosen_sf = w, ""
        for k in (3, 2, 1):
            if len(w) >= k + 2:
                rt, sf = w[:-k], w[-k:]
                if sf in prod_suf_set and rt in valid_roots:
                    chosen_rt, chosen_sf = rt, sf
                    break
        split_pairs.append((chosen_rt, chosen_sf))

    root_cnt = Counter(rt for rt, _ in split_pairs)
    suf_cnt = Counter(sf for _, sf in split_pairs)

    # Step 2: Paradigm Selectivity on Top-40 Roots x Top-12 Suffixes
    top_roots = [rt for rt, _ in root_cnt.most_common(40)]
    top_sufs = [sf for sf, _ in suf_cnt.most_common(12)]
    r2i = {r: i for i, r in enumerate(top_roots)}
    s2i = {s: i for i, s in enumerate(top_sufs)}
    Kr, Ks = len(top_roots), len(top_sufs)

    sub_r, sub_s = [], []
    for rt, sf in split_pairs:
        if rt in r2i and sf in s2i:
            sub_r.append(r2i[rt])
            sub_s.append(s2i[sf])
    sub_r = np.array(sub_r, dtype=np.int32)
    sub_s = np.array(sub_s, dtype=np.int32)

    M = np.bincount(sub_r * Ks + sub_s, minlength=Kr * Ks).reshape(Kr, Ks)
    fill_density_pct = 100.0 * float(np.sum(M > 0)) / max(Kr * Ks, 1)
    obs_mi = mi_from_2d_counts(M)

    # Entropy of suffix marginal inside the 40x12 submatrix
    s_marg = M.sum(axis=0)
    tot_sub = float(s_marg.sum())
    h_suf = -sum((c / tot_sub) * math.log2(c / tot_sub) for c in s_marg if c > 0) if tot_sub > 0 else 1.0

    null_mis = np.empty(1000, dtype=np.float64)
    sp = sub_s.copy()
    for r in range(1000):
        rng.shuffle(sp)
        null_mis[r] = mi_from_2d_counts(np.bincount(sub_r * Ks + sp, minlength=Kr * Ks).reshape(Kr, Ks))
    ex_mi = obs_mi - float(null_mis.mean())
    norm_selectivity = ex_mi / max(h_suf, 1e-9)
    p_mi = float((1 + int(np.sum(null_mis >= obs_mi - 1e-12))) / 1001.0)

    # Mean number of distinct suffixes taken per top-40 root
    mean_sufs_per_top_root = float(np.mean(np.sum(M > 0, axis=1)))

    res = {
        "n_tokens": len(tokens),
        "n_input_stem_types": len(fc),
        "n_discovered_productive_suffixes": len(prod_sufs),
        "top10_productive_suffixes": [sf for sf, _ in suf_cnt.most_common(12) if sf != ""][:10],
        "n_final_unique_roots": len(root_cnt),
        "root_compression_pct": round(100.0 * (1.0 - len(root_cnt) / max(len(fc), 1)), 2),
        "top40x12_submatrix_tokens": int(tot_sub),
        "top40x12_fill_density_pct": round(fill_density_pct, 2),
        "mean_distinct_suffixes_per_top40_root": round(mean_sufs_per_top_root, 2),
        "obs_root_suffix_mi_bits": round(obs_mi, 4),
        "excess_root_suffix_mi_bits": round(ex_mi, 4),
        "suffix_entropy_bits": round(h_suf, 4),
        "normalized_paradigm_selectivity_U": round(norm_selectivity, 4),
        "perm_p": round(p_mi, 5),
    }
    print(
        f"  {name:34s} | Stems={len(fc):4d} -> Roots={len(root_cnt):4d} (-{res['root_compression_pct']:4.1f}%) | "
        f"40x12 Fill={fill_density_pct:5.1f}% ({mean_sufs_per_top_root:.1f} sufs/root) | "
        f"Excess MI={ex_mi:.3f}b | Selectivity U={norm_selectivity:.3f}"
    )
    return res


def run_exp32():
    print("\n=== EXP 32: DEEP ROOT-BY-SUFFIX PARADIGM ANATOMY (COMBINATORIAL TABLE VS. INFLECTION) ===")
    ms_lines = extract_ms408_lines_with_gaps()
    _, peel_ms, _ = learn_unsupervised_commutation_peeler([(f, isp, pg, ws) for f, isp, _, pg, ws in ms_lines])
    ms_peeled = [
        peel_ms(w, isp and idx == 0, (idx == len(ws) - 1) or (idx in pg))
        for _, isp, _, pg, ws in ms_lines
        for idx, w in enumerate(ws)
    ]

    streams16 = synthesize_benchmark_streams()
    lat_toks = [w for ln in streams16["Natural_Latin_Celsus"] for w in ln]
    ita_toks = [w for ln in streams16["Natural_OldItalian_Dante"] for w in ln]
    fst_toks = [w for ln in streams16["Gen_LineReset_Domino_FST"] for w in ln]

    # Synthetic Free-Product Combinatorial Table Control (same token count as MS 408, 200 roots x 15 suffixes chosen independently!)
    rng = np.random.default_rng(3299)
    fake_roots = [f"r{i:03d}" for i in range(200)]
    fake_sufs = ["", "y", "dy", "ey", "in", "iin", "ol", "or", "al", "ar", "am", "an", "hy", "ky", "ty"]
    r_w = np.arange(1, 201, dtype=np.float64) ** (-1.1)
    r_w /= r_w.sum()
    s_w = np.arange(1, 16, dtype=np.float64) ** (-0.9)
    s_w /= s_w.sum()
    free_prod_toks = [
        fake_roots[int(rng.choice(200, p=r_w))] + fake_sufs[int(rng.choice(15, p=s_w))]
        for _ in range(len(ms_peeled))
    ]

    out = {
        "Voynich_MS408_Peeled_Core_Stems": unsupervised_root_suffix_audit(ms_peeled, "Voynich_MS408_Peeled_Core_Stems", seed=321),
        "Voynich_MS408_Peeled_Matched16497w": unsupervised_root_suffix_audit(ms_peeled[:16497], "Voynich_MS408_Peeled_Matched16497w", seed=326),
        "Natural_Celsus_Latin": unsupervised_root_suffix_audit(lat_toks, "Natural_Celsus_Latin", seed=322),
        "Natural_Dante_Old_Italian": unsupervised_root_suffix_audit(ita_toks, "Natural_Dante_Old_Italian", seed=323),
        "Gen_LineReset_Domino_FST": unsupervised_root_suffix_audit(fst_toks, "Gen_LineReset_Domino_FST", seed=324),
        "Synth_FreeProduct_Combinatorial": unsupervised_root_suffix_audit(free_prod_toks, "Synth_FreeProduct_Combinatorial", seed=325),
    }
    (ROOT / "results/exp32_root_suffix_paradigms.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp32()
