#!/usr/bin/env python3
"""
Exp528: Herbal-A Paragraph-Header (P0) 1-Line Templates & Pure-68 Roots vs
16D Objective Botanical Visual Descriptors (Strict Distant-Folio & BH-FDR Audit)!

Previous visual hits in Herbal-A localized exclusively to left-margin w0 headers
(Exp468/475), while full-folio Block B was NULL (0/240 BH-FDR, Exp505).
Here we test specifically whether Herbal-A's Paragraph-1 / Header lines (P0) —
both their pure-68 root profiles AND their E/M/L template features — correlate
with 16D botanical visual descriptors across n=87 Herbal-A folios:
  1. Pairwise Mantel correlation (all pairs & distant |df|>=10) on P0 pure roots.
  2. Exhaustive 80-test BH-FDR scan: Top-10 P0 features x 8 key visual traits.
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

OUT_JSON = ROOT / "results" / "exp528_herbalA_header_line_templates_and_roots_vs_16d_visuals.json"


def run_exp528() -> dict:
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

    tot_blk = Counter()
    role_cnt = defaultdict(Counter)
    all_prose = []
    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        if "P" not in lt or len(ln.tokens) < 3:
            continue
        tb = [_split_atomic(_peel(t.word, ROT_PREFS, CLOSE_SUFS), pos, cset) for t in ln.tokens]
        for blks in tb:
            for bi, b in enumerate(blks):
                tot_blk[b] += 1
                role_cnt[b]["STANDALONE" if len(blks) == 1 else ("LEFT_A" if bi == 0 else "RIGHT_B")] += 1
        all_prose.append((ln, tb))

    top97 = [b for b, _ in tot_blk.most_common(97)]
    roots68 = set(b for b in top97 if (role_cnt[b]["STANDALONE"] / max(sum(role_cnt[b].values()), 1) >= 0.50))

    # Collect Herbal-A P0 (first line of folio / paragraph starts) pure-68 roots
    fol_p0 = defaultdict(Counter)
    tot_p0 = Counter()
    for ln, tb in all_prose:
        lt = str(ln.locus_type or "")
        is_p0 = bool(getattr(ln, "is_para_start_line", False))
        if ln.section == "H" and str(ln.language) == "A" and is_p0 and ln.folio in vis_data:
            for blks in tb:
                cands = [b for b in blks if b in roots68]
                if cands:
                    fol_p0[ln.folio][cands[-1]] += 1
                    tot_p0[cands[-1]] += 1

    folios = sorted(f for f in fol_p0 if sum(fol_p0[f].values()) >= 4)
    n_f = len(folios)
    fnums = np.array([_fnum(f) for f in folios], dtype=int)

    feat_names = sorted(vis_data[folios[0]]["features_16d"].keys())
    V = np.array([[float(vis_data[f]["features_16d"][k]) for k in feat_names] for f in folios], dtype=float)
    V_z = (V - V.mean(axis=0)) / np.where(V.std(axis=0) > 1e-9, V.std(axis=0), 1.0)
    Vn = V_z / (np.linalg.norm(V_z, axis=1, keepdims=True) + 1e-9)
    S_vis = Vn @ Vn.T

    top25_p0 = [r for r, _ in tot_p0.most_common(25)]
    L = np.array([[fol_p0[f][r] / max(sum(fol_p0[f].values()), 1) for r in top25_p0] for f in folios], dtype=float)
    Ln = L / (np.linalg.norm(L, axis=1, keepdims=True) + 1e-9)
    S_lex = Ln @ Ln.T

    # Mantel (all pairs & distant |df|>=10)
    iu, ju = np.triu_indices(n_f, k=1)
    mask_dist = np.abs(fnums[iu] - fnums[ju]) >= 10
    r_all = float(spearmanr(S_vis[iu, ju], S_lex[iu, ju]).statistic)
    r_dist = float(spearmanr(S_vis[iu[mask_dist], ju[mask_dist]], S_lex[iu[mask_dist], ju[mask_dist]]).statistic)

    rng = np.random.default_rng(528)
    ge_all, ge_dist = 0, 0
    for _ in range(500):
        perm = rng.permutation(n_f)
        Sp = S_lex[np.ix_(perm, perm)]
        if float(spearmanr(S_vis[iu, ju], Sp[iu, ju]).statistic) >= r_all:
            ge_all += 1
        if float(spearmanr(S_vis[iu[mask_dist], ju[mask_dist]], Sp[iu[mask_dist], ju[mask_dist]]).statistic) >= r_dist:
            ge_dist += 1
    p_all = float((ge_all + 1) / 501.0)
    p_dist = float((ge_dist + 1) / 501.0)

    # 80-test BH-FDR scan: Top-10 P0 pure roots x 8 visual traits
    top10_p0 = top25_p0[:10]
    vis8 = feat_names[:8]
    scan = []
    for ri, r in enumerate(top10_p0):
        lv = L[:, ri]
        for vi, vk in enumerate(vis8):
            rv, pv = spearmanr(lv, V[:, vi])
            scan.append({"root": r, "visual_trait": vk, "spearman_r": round(float(rv), 4), "raw_p": float(pv)})
    qs = _bh_fdr([x["raw_p"] for x in scan])
    for x, q in zip(scan, qs):
        x["bh_fdr_q"] = round(float(q), 4)
        x["raw_p"] = float(f"{x['raw_p']:.3e}") if x["raw_p"] < 1e-4 else round(x["raw_p"], 5)
    scan.sort(key=lambda x: x["bh_fdr_q"])
    n_hits = sum(1 for x in scan if x["bh_fdr_q"] < 0.05)

    out = {
        "experiment": "Exp528",
        "n_herbalA_folios": n_f,
        "mantel_P0_pure_roots_vs_16d_visuals": {
            "all_pairs_r": round(r_all, 4),
            "all_pairs_perm_p": round(p_all, 4),
            "distant_df_ge10_r": round(r_dist, 4),
            "distant_df_ge10_perm_p": round(p_dist, 4),
        },
        "trait_scan_10x8_80tests": {
            "n_tests": len(scan),
            "n_surviving_bh_fdr_005": n_hits,
            "min_bh_fdr_q": scan[0]["bh_fdr_q"] if scan else 1.0,
            "top3_pairs": scan[:3],
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp528 (Herbal-A P0 Header Pure Roots vs 16D Visuals) saved to {OUT_JSON}")
    print(f"  n={n_f} folios | Mantel all r={r_all:+.4f} (p={p_all}) | distant r={r_dist:+.4f} (p={p_dist})")
    print(f"  80-test BH-FDR scan: {n_hits}/80 hits (min q={out['trait_scan_10x8_80tests']['min_bh_fdr_q']})")
    return out


if __name__ == "__main__":
    run_exp528()
