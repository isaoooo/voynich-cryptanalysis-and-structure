#!/usr/bin/env python3
"""
Exp505: Pure Right-Half Content Block B vs. Herbal-A 16D Objective Visual Descriptors!

Tests whether stripping Left Grammar Block A (leaving ONLY Rightmost Atomic Content
Blocks) reveals ANY visual-to-lexical correlation on Herbal-A folios (n=87):
  1. Pairwise Mantel correlation (1,000x perm) between Block-B cosine similarity and
     16D visual similarity — BOTH across all pairs AND strictly distant pairs (|df| >= 10)
     to block quire/scribe layout confounds!
  2. Exhaustive 240-test BH-FDR scan: Top-30 Block-B content blocks x 8 visual features.
     Honest reporting of exact FDR survivor count!
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp491_core_stem_all_char_contrasts_grammar_vs_lexical_scan import _bh_fdr
from exp494_core_stem_strict_char_dag_topological_order_audit import _learn_dag_order
from exp502_atomic_dag_block_vocabulary_compression_and_typology import _split_atomic

OUT_JSON = ROOT / "results" / "exp505_pure_blockB_herbalA_16d_visual_mantel_and_trait_scan.json"


def run_exp505() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    vis_data = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))["folios"]

    odd_core = []
    for ln in lines_obj:
        if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and _fnum(ln.folio) % 2 == 1:
            for t in ln.tokens:
                odd_core.append(_peel(t.word, ROT_PREFS, CLOSE_SUFS))
    order = _learn_dag_order([list(w) for w in odd_core], max_chars=16)
    pos = {c: i for i, c in enumerate(order)}
    cset = set(order)

    fol_blocks = defaultdict(Counter)
    tot_blocks = Counter()
    for ln in lines_obj:
        if ln.section == "H" and str(ln.language) == "A" and "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3:
            if ln.folio not in vis_data:
                continue
            for t in ln.tokens:
                pl = _peel(t.word, ROT_PREFS, CLOSE_SUFS)
                blk = _split_atomic(pl, pos, cset)[-1]
                fol_blocks[ln.folio][blk] += 1
                tot_blocks[blk] += 1

    folios = sorted(f for f in fol_blocks if sum(fol_blocks[f].values()) >= 20)
    n_f = len(folios)
    fnums = np.array([_fnum(f) for f in folios], dtype=int)

    # Visual matrix (16D standardized)
    feat_names = sorted(vis_data[folios[0]]["features_16d"].keys())
    V = np.array([[float(vis_data[f]["features_16d"][k]) for k in feat_names] for f in folios], dtype=float)
    V_z = (V - V.mean(axis=0)) / np.where(V.std(axis=0) > 1e-9, V.std(axis=0), 1.0)
    V_norm = V_z / np.maximum(np.linalg.norm(V_z, axis=1, keepdims=True), 1e-9)
    sim_vis = V_norm @ V_norm.T

    # Lexical Block-B matrix (TF-IDF over blocks with count >= 3)
    vocab = [b for b, c in tot_blocks.items() if c >= 3]
    L = np.zeros((n_f, len(vocab)), dtype=float)
    for i, f in enumerate(folios):
        tot = max(sum(fol_blocks[f].values()), 1)
        for j, b in enumerate(vocab):
            L[i, j] = fol_blocks[f][b] / tot
    df = (L > 0).sum(axis=0)
    idf = np.log((n_f + 1.0) / (df + 1.0)) + 1.0
    L_w = L * idf
    L_norm = L_w / np.maximum(np.linalg.norm(L_w, axis=1, keepdims=True), 1e-9)
    sim_lex = L_norm @ L_norm.T

    def _mantel(mask: np.ndarray, n_perm: int = 1000, seed: int = 505) -> dict:
        x = sim_vis[mask]
        y = sim_lex[mask]
        obs_r = float(spearmanr(x, y).statistic)
        rng = np.random.default_rng(seed)
        ge = 0
        for _ in range(n_perm):
            perm = rng.permutation(n_f)
            yp = sim_lex[np.ix_(perm, perm)][mask]
            if float(spearmanr(x, yp).statistic) >= obs_r:
                ge += 1
        return {
            "n_pairs": int(mask.sum()),
            "spearman_r": round(obs_r, 4),
            "perm_p_gt": round((ge + 1) / (n_perm + 1), 5),
        }

    iu, ju = np.triu_indices(n_f, k=1)
    mask_all = np.zeros((n_f, n_f), dtype=bool)
    mask_all[iu, ju] = True
    mask_dist = np.zeros((n_f, n_f), dtype=bool)
    for a, b in zip(iu, ju):
        if abs(fnums[a] - fnums[b]) >= 10:
            mask_dist[a, b] = True

    m_all = _mantel(mask_all, n_perm=1000, seed=505)
    m_dist = _mantel(mask_dist, n_perm=1000, seed=506)

    # 2. Exhaustive 240-test BH-FDR scan: Top-30 Block B x 8 key visual features
    top30_b = [b for b, _ in tot_blocks.most_common(30)]
    key_vis = feat_names[:8]
    scan_rows = []
    for b in top30_b:
        y_b = np.array([fol_blocks[f][b] / max(sum(fol_blocks[f].values()), 1) for f in folios], dtype=float)
        for fk in key_vis:
            x_v = np.array([float(vis_data[f]["features_16d"][fk]) for f in folios], dtype=float)
            r_val, p_val = spearmanr(x_v, y_b)
            scan_rows.append({"block": b, "visual_feat": fk, "spearman_r": round(float(r_val), 4), "p_value": float(p_val)})

    qs = _bh_fdr([row["p_value"] for row in scan_rows])
    for row, q in zip(scan_rows, qs):
        row["bh_fdr_q"] = round(q, 5)
        row["p_value"] = round(row["p_value"], 6)
    scan_rows.sort(key=lambda d: d["p_value"])
    n_fdr = sum(1 for row in scan_rows if row["bh_fdr_q"] < 0.05)

    out = {
        "experiment": "Exp505",
        "n_herbalA_folios": n_f,
        "mantel_all_pairs": m_all,
        "mantel_distant_ge10_folios": m_dist,
        "trait_scan_30x8_240tests": {
            "n_tests": len(scan_rows),
            "n_surviving_bh_fdr_005": n_fdr,
            "min_bh_fdr_q": scan_rows[0]["bh_fdr_q"] if scan_rows else 1.0,
            "top5_pairs": scan_rows[:5],
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp505 (Pure Block B vs Herbal-A 16D Visuals, n={n_f}) saved to {OUT_JSON}")
    print(f"  Mantel All pairs: r={m_all['spearman_r']:+.4f} (p={m_all['perm_p_gt']}) | Distant |df|>=10: r={m_dist['spearman_r']:+.4f} (p={m_dist['perm_p_gt']})")
    print(f"  240-Test Scan: {n_fdr}/240 BH-FDR < 0.05 (min q={out['trait_scan_30x8_240tests']['min_bh_fdr_q']}) | top1={scan_rows[0]}")
    return out


if __name__ == "__main__":
    run_exp505()
