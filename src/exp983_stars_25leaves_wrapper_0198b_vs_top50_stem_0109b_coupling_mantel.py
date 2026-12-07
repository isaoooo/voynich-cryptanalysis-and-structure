#!/usr/bin/env python3
"""
Exp983 ([Hole L4-1 / L4-2]): Stars 25-Leaf Coupling Test — Are Wrapper
(0.198b) and Top-50 Stems (0.109b) One Unified Mode or Two Orthogonal Axes?
===========================================================================
Exp981 discovered that inside Stars (25 leaves), the circumfix wrapper carries
0.1982 bits/tok of leaf-level MI (z=+35.6), and Exp982 showed Top-50 carrier
stems carry 73.5% (0.1091b) of stem leaf MI.

Direct coupling test across all 25 Stars folios (300 folio pairs):
  1. Mantel 2,000x permutation between 25x25 folio cosine matrices:
       - M_wrap <-> M_top50
       - M_wrap <-> M_rare (Non-Top50 stems)
       - M_top50 <-> M_rare
  2. Folio-order drift check: does sequential folio index (1..25, f103r->f116r)
     correlate with PC1 of M_wrap or M_top50?
  3. Same-leaf R/V vs different-leaf check on M_wrap and M_top50!

Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)


def cosine_sim_matrix(fol_cnts: dict[str, Counter], fols: list[str], vocab: list[str]) -> np.ndarray:
    mat = np.array([[fol_cnts[f][v] for v in vocab] for f in fols], dtype=float)
    # Row-normalize to relative frequencies, then L2 normalize for cosine
    row_sums = mat.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    mat = mat / row_sums
    # Center columns to measure folio-to-folio deviation similarity
    mat = mat - mat.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    M = (mat @ mat.T) / (norms @ norms.T)
    np.fill_diagonal(M, 0.0)
    return M


def mantel_test(A: np.ndarray, B: np.ndarray, n_perm: int = 2000, seed: int = 983) -> dict:
    n = A.shape[0]
    iu = np.triu_indices(n, 1)
    ua, ub = A[iu], B[iu]
    obs_r = float(np.corrcoef(ua, ub)[0, 1])
    rng = np.random.default_rng(seed)
    nulls = []
    for _ in range(n_perm):
        p = rng.permutation(n)
        Bp = B[np.ix_(p, p)]
        nulls.append(float(np.corrcoef(ua, Bp[iu])[0, 1]))
    arr = np.array(nulls)
    p_pos = (int(np.sum(arr >= obs_r)) + 1) / (n_perm + 1)
    z = (obs_r - float(np.mean(arr))) / max(float(np.std(arr)), 1e-6)
    return {"r": round(obs_r, 4), "z": round(z, 2), "perm_p": round(p_pos, 5)}


def run_exp983() -> dict:
    print("=== Exp983 ([Hole L4-1/L4-2]): Stars 25-Leaf Wrapper vs Top-50 Stem Coupling Test ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def ms_split(w: str) -> tuple[str, str, str]:
        p, rem, s = strip_with_rings(w, r1_s, r3_s)
        return p, (rem if rem else w), s

    s_stems = defaultdict(Counter)
    s_wraps = defaultdict(Counter)
    tot_stems = Counter()
    tot_wraps = Counter()
    for r in lines:
        if r.locus_class == "P" and r.section == "S":
            for t in r.tokens:
                if re.match(r"^[a-z]+$", t.word):
                    p, st, s = ms_split(t.word)
                    wr = f"{p}|{s}"
                    s_stems[r.folio][st] += 1
                    s_wraps[r.folio][wr] += 1
                    tot_stems[st] += 1
                    tot_wraps[wr] += 1

    fols = [f for f in sorted(s_stems) if sum(s_stems[f].values()) >= 100][:25]
    top50 = [st for st, _ in tot_stems.most_common(50)]
    rare_v = [st for st, c in tot_stems.items() if st not in set(top50) and c >= 2]
    wrap_v = [wr for wr, c in tot_wraps.most_common(80) if c >= 5]

    M_top50 = cosine_sim_matrix(s_stems, fols, top50)
    M_rare = cosine_sim_matrix(s_stems, fols, rare_v)
    M_wrap = cosine_sim_matrix(s_wraps, fols, wrap_v)

    m_wt = mantel_test(M_wrap, M_top50, n_perm=2000, seed=9831)
    m_wr = mantel_test(M_wrap, M_rare, n_perm=2000, seed=9832)
    m_tr = mantel_test(M_top50, M_rare, n_perm=2000, seed=9833)

    # Check PC1 vs folio sequential index (1..25)
    def pc1_order_corr(M: np.ndarray) -> tuple[float, float]:
        vals, vecs = np.linalg.eigh(M)
        pc1 = vecs[:, -1]
        r, p = spearmanr(np.arange(len(fols)), pc1)
        return round(float(abs(r)), 4), round(float(p), 5)

    ord_wrap_r, ord_wrap_p = pc1_order_corr(M_wrap)
    ord_top50_r, ord_top50_p = pc1_order_corr(M_top50)

    # Same-leaf R/V vs Different-leaf cosine similarity
    def rv_check(M: np.ndarray) -> dict:
        same, diff = [], []
        for i in range(len(fols)):
            for j in range(i + 1, len(fols)):
                if fols[i][:-1] == fols[j][:-1]:
                    same.append(M[i, j])
                else:
                    diff.append(M[i, j])
        _, p = mannwhitneyu(same, diff, alternative="greater")
        return {"same_leaf_mean": round(float(np.mean(same)), 4), "diff_leaf_mean": round(float(np.mean(diff)), 4), "mw_p": round(float(p), 5)}

    rv_wrap = rv_check(M_wrap)
    rv_top50 = rv_check(M_top50)
    rv_rare = rv_check(M_rare)

    print(f"  Mantel 2,000x (25 Stars folios, 300 pairs):")
    print(f"    Wrapper <-> Top-50 Stems : r={m_wt['r']:+.4f} (z={m_wt['z']:+.2f}, p={m_wt['perm_p']:.5f})")
    print(f"    Wrapper <-> Rare Stems   : r={m_wr['r']:+.4f} (z={m_wr['z']:+.2f}, p={m_wr['perm_p']:.5f})")
    print(f"    Top-50  <-> Rare Stems   : r={m_tr['r']:+.4f} (z={m_tr['z']:+.2f}, p={m_tr['perm_p']:.5f})")
    print(f"  Sequential Folio-Order |r| with PC1: Wrapper={ord_wrap_r:.3f} (p={ord_wrap_p:.4f}) | Top-50={ord_top50_r:.3f} (p={ord_top50_p:.4f})")
    print(f"  Same-Leaf R/V Coherence: Wrapper {rv_wrap['same_leaf_mean']:+.3f} vs {rv_wrap['diff_leaf_mean']:+.3f} (p={rv_wrap['mw_p']:.4f}) | Top-50 {rv_top50['same_leaf_mean']:+.3f} (p={rv_top50['mw_p']:.4f}) | Rare {rv_rare['same_leaf_mean']:+.3f} (p={rv_rare['mw_p']:.4f})")

    out = {
        "experiment": "Exp983_Stars_25Leaves_Wrapper_vs_Top50_Stem_Coupling_Mantel",
        "n_stars_folios": len(fols),
        "mantel_2000x": {
            "wrapper_vs_top50": m_wt,
            "wrapper_vs_rare": m_wr,
            "top50_vs_rare": m_tr,
        },
        "folio_order_pc1_spearman": {
            "wrapper_abs_r": ord_wrap_r,
            "wrapper_p": ord_wrap_p,
            "top50_abs_r": ord_top50_r,
            "top50_p": ord_top50_p,
        },
        "same_leaf_rv_coherence": {
            "wrapper": rv_wrap,
            "top50": rv_top50,
            "rare": rv_rare,
        },
        "plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp983_stars_25leaves_wrapper_0198b_vs_top50_stem_0109b_coupling_mantel.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_path}")
    return out


if __name__ == "__main__":
    run_exp983()
