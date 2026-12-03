#!/usr/bin/env python3
"""
Exp428: Q20 MAT / 3-Section Triangle Lf Words vs. Scribe-1 Herbal-A 16D Objective Beinecke Visual Profiles.

Directly tests whether the 38 Herbal<->Pharma<->Q20 triangle Lf words (Exp423/Exp425) map onto
distinct objective Beinecke PDF 16D visual traits (root/canopy/foliage/blossom/pigment/edge)
within the controlled Scribe-1 Currier-A Herbal subcorpus (n=87 folios):
  1. Per-word standardized visual effect (Cohen's d + Mann-Whitney U) for every triangle Lf word
     appearing on >= 4 Scribe-1 Herbal-A folios across 10 core botanical visual features,
     with BH-FDR correction across all tested (word x trait) pairs.
  2. Omnibus 2,000x folio-label permutation test of the mean |d| across the word x trait matrix.
  3. Blind Odd -> Even Scribe-1 Herbal-A folio replication of the word x trait Cohen's d matrix.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff

OUT_JSON = ROOT / "results" / "exp428_q20_mat_lf_words_vs_herbal_16d_visual_profiles.json"

CORE_TRAITS = [
    "root_to_canopy_ratio",
    "bot_root_paint_pct",
    "top_canopy_paint_pct",
    "green_foliage_pct",
    "blue_pigment_pct",
    "red_crimson_pct",
    "dark_root_umber_pct",
    "canopy_blossom_color_pct",
    "leaf_edge_serration_ratio",
    "root_branching_edge_ratio",
]


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or len(b) < 2:
        return 0.0
    v = ((len(a) - 1) * np.var(a, ddof=1) + (len(b) - 1) * np.var(b, ddof=1)) / (len(a) + len(b) - 2)
    return float((np.mean(a) - np.mean(b)) / np.sqrt(v)) if v > 1e-12 else 0.0


def _bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    q = np.empty(m, dtype=float)
    prev = 1.0
    for rank_rev, idx in enumerate(order[::-1]):
        rank = m - rank_rev
        val = min(prev, pvals[idx] * m / rank)
        q[idx] = val
        prev = val
    return [float(x) for x in q]


def run_exp428() -> dict:
    vdesc = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))
    v_folios = vdesc.get("folios", {})
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    lf_set, q20_set = set(), set()
    herbal_s1 = defaultdict(set)
    herbal_s1_len = defaultdict(int)
    global_cnt = defaultdict(int)

    for ln in lines_obj:
        fn = _fnum(ln.folio)
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        for w in ws:
            global_cnt[w] += 1
        if 88 <= fn <= 102 and "Lf" in lt:
            lf_set.update(ws)
        elif 103 <= fn <= 116 and "P" in lt:
            q20_set.update(ws)
        elif ln.section == "H" and "P" in lt and str(ln.language) == "A" and str(ln.hand) == "1":
            herbal_s1[ln.folio].update(ws)
            herbal_s1_len[ln.folio] += len(ws)

    # Controlled Scribe-1 Currier-A Herbal folios with visual descriptors
    folios = sorted(f for f in herbal_s1 if f in v_folios and herbal_s1_len[f] >= 20)
    n_f = len(folios)
    tri_lf = sorted(lf_set & q20_set)

    # Keep triangle Lf words present on >= 4 and <= n_f - 4 Scribe-1 Herbal-A folios
    tested_words = []
    word_masks = {}
    for w in tri_lf:
        mask = np.array([w in herbal_s1[f] for f in folios], dtype=bool)
        c = int(mask.sum())
        if 4 <= c <= n_f - 4:
            tested_words.append(w)
            word_masks[w] = mask

    # Build trait matrix (n_f x n_traits)
    X = np.array([[float(v_folios[f]["features_16d"][tr]) for tr in CORE_TRAITS] for f in folios], dtype=float)
    n_w, n_t = len(tested_words), len(CORE_TRAITS)

    # 1. Compute full word x trait Cohen's d & Mann-Whitney U
    d_mat = np.zeros((n_w, n_t), dtype=float)
    p_mat = np.ones((n_w, n_t), dtype=float)
    pairs = []
    for wi, w in enumerate(tested_words):
        m = word_masks[w]
        for ti, tr in enumerate(CORE_TRAITS):
            a, b = X[m, ti], X[~m, ti]
            d_val = _cohens_d(a, b)
            _, pv = mannwhitneyu(a, b, alternative="two-sided")
            d_mat[wi, ti] = d_val
            p_mat[wi, ti] = float(pv)
            pairs.append({
                "word": w,
                "global_cnt": int(global_cnt[w]),
                "n_herbal_s1_folios": int(m.sum()),
                "trait": tr,
                "cohens_d": round(d_val, 3),
                "mw_p": round(float(pv), 5),
            })

    qvals = _bh_fdr([p["mw_p"] for p in pairs])
    for p, qv in zip(pairs, qvals):
        p["bh_q"] = round(qv, 4)

    n_raw_sig = sum(1 for p in pairs if p["mw_p"] < 0.05)
    n_fdr_sig = sum(1 for p in pairs if p["bh_q"] < 0.05)
    obs_mean_abs_d = float(np.mean(np.abs(d_mat)))
    obs_max_abs_d = float(np.max(np.abs(d_mat))) if d_mat.size else 0.0

    # 2. Omnibus 2,000x folio-row permutation test (preserves both word co-occurrence and trait covariance!)
    rng = np.random.default_rng(428)
    null_mean_abs_d = []
    null_max_abs_d = []
    M_mat = np.array([word_masks[w] for w in tested_words], dtype=float)  # n_w x n_f
    n1 = M_mat.sum(axis=1, keepdims=True)
    n0 = n_f - n1
    # Standardize X columns to fast z-score approximation for exact permutation null
    Xz = (X - X.mean(axis=0, keepdims=True)) / np.where(X.std(axis=0, ddof=1, keepdims=True) > 1e-12, X.std(axis=0, ddof=1, keepdims=True), 1.0)
    obs_zdiff = (M_mat @ Xz) / n1 - ((1.0 - M_mat) @ Xz) / n0
    obs_mean_abs_z = float(np.mean(np.abs(obs_zdiff)))
    obs_max_abs_z = float(np.max(np.abs(obs_zdiff)))
    for _ in range(2000):
        perm = rng.permutation(n_f)
        Xp = Xz[perm]
        zd = (M_mat @ Xp) / n1 - ((1.0 - M_mat) @ Xp) / n0
        null_mean_abs_z = float(np.mean(np.abs(zd)))
        null_mean_abs_d.append(null_mean_abs_z)
        null_max_abs_d.append(float(np.max(np.abs(zd))))

    perm_p_mean = (1 + sum(v >= obs_mean_abs_z - 1e-12 for v in null_mean_abs_d)) / 2001.0
    perm_p_max = (1 + sum(v >= obs_max_abs_z - 1e-12 for v in null_max_abs_d)) / 2001.0

    # 3. Blind Odd -> Even folio replication of word x trait Cohen's d
    odd_idx = np.array([_fnum(f) % 2 == 1 for f in folios], dtype=bool)
    even_idx = ~odd_idx
    d_odd, d_even = [], []
    for wi, w in enumerate(tested_words):
        m = word_masks[w]
        mo, me = m[odd_idx], m[even_idx]
        if mo.sum() < 2 or (~mo).sum() < 2 or me.sum() < 2 or (~me).sum() < 2:
            continue
        for ti in range(n_t):
            d_odd.append(_cohens_d(X[odd_idx][mo, ti], X[odd_idx][~mo, ti]))
            d_even.append(_cohens_d(X[even_idx][me, ti], X[even_idx][~me, ti]))

    r_oe, p_oe = spearmanr(d_odd, d_even) if len(d_odd) >= 10 else (0.0, 1.0)

    # Top strongest word-trait associations sorted by |Cohen's d|
    top_pairs = sorted(pairs, key=lambda x: abs(x["cohens_d"]), reverse=True)[:12]

    result = {
        "experiment": "Exp428",
        "n_scribe1_herbalA_folios": n_f,
        "n_tested_triangle_Lf_words": n_w,
        "n_core_visual_traits": n_t,
        "n_total_word_trait_pairs": len(pairs),
        "raw_p_lt_005_pairs": n_raw_sig,
        "bh_fdr_lt_005_pairs": n_fdr_sig,
        "omnibus_2000x_permutation": {
            "obs_mean_abs_cohens_d": round(obs_mean_abs_d, 4),
            "obs_max_abs_cohens_d": round(obs_max_abs_d, 4),
            "obs_mean_abs_zdiff": round(obs_mean_abs_z, 4),
            "null_mean_abs_zdiff": round(float(np.mean(null_mean_abs_d)), 4),
            "perm_p_mean": round(float(perm_p_mean), 4),
            "perm_p_max": round(float(perm_p_max), 4),
        },
        "blind_odd_even_replication": {
            "n_replicated_pairs": len(d_odd),
            "spearman_r": round(float(r_oe), 4),
            "p_value": round(float(p_oe), 5),
        },
        "top_word_trait_associations": top_pairs,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp428 (Q20 MAT/Triangle Lf vs Herbal 16D Visual Profiles) saved to {OUT_JSON}")
    print(f"  Tested {n_w} Lf words x {n_t} traits = {len(pairs)} pairs (n={n_f} S1-A folios)")
    print(f"  Raw p<0.05: {n_raw_sig}/{len(pairs)} | BH-FDR<0.05: {n_fdr_sig}/{len(pairs)}")
    print(f"  Omnibus 2,000x perm: mean|z|={obs_mean_abs_z:.4f} vs null {np.mean(null_mean_abs_d):.4f} (p={perm_p_mean:.4f}) | max|z| p={perm_p_max:.4f}")
    print(f"  Blind Odd->Even ({len(d_odd)} pairs): Spearman r={r_oe:+.4f} (p={p_oe:.5f})")
    return result


if __name__ == "__main__":
    run_exp428()
