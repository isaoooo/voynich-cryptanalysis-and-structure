#!/usr/bin/env python3
"""
Exp347: Uncovering the Hidden Structure of Balneo Quire 13 (20 Folios, 100% Scribe 2, f75r..f84v).

Resolves the Balneo Paradox: Exp314 showed Scribe-2 Balneo has the STRONGEST within-5-slot
folio locking (z = +7.19), yet Exp302 found 0/50 visual correlations with bath/water drawings!
So WHAT is varying across the 20 Balneo pages (`f75r` -> `f84v`)?
  1. Part A — Sequential Page-Order Continuity vs. Conjoint Bifolio Control (Quire 13):
     Tests whether adjacent Balneo pages (`|folio_idx_i - folio_idx_j| == 1` or `<= 2`) are
     more similar in (i) 5-Slot profiles AND (ii) Stage-2 Peeled Roots than distant pages
     (Mantel 2,000x permutation), BOTH globally AND strictly excluding conjoint bifolio pairs!
  2. Part B — Unsupervised Sub-Clustering (K = 2, 3) with Split-Half Folio Reliability:
     Splits each of the 20 Balneo folios into Top Half vs. Bottom Half to test whether
     Balneo splits into reproducible topic sub-genres (e.g., High-Fluid `qo+edy` vs.
     High-Botanical/Nominal `ch+o` pages)!
  3. Part C — Exact Feature Drivers of Balneo Between-Folio Variance:
     Ranks the 5-slot features with the highest split-half folio reliability (`r_top_vs_bot`)
     across all 20 Balneo folios (100% Scribe 2, same quire!).
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp245_root_internal_allomorph_homophone_discovery import _skeletonize_core
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots
from exp313_90fig_milestone_unified_5slot_physical_functional_rulebook import RULEBOOK_22

OUT_JSON = ROOT / "results" / "exp347_balneo_20folios_hidden_subclusters_and_sequential_structure.json"


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def run_exp347() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    feats_22 = [r[1] for r in RULEBOOK_22]
    f2i = {ft: i for i, ft in enumerate(feats_22)}

    def _skel(w: str) -> str:
        return _skeletonize_core(_peel_voynich_core(w), sub_map)

    # Preserve exact folio order in Balneo (Quire M = Quire 13, f75r..f84v)
    bal_folios = []
    fol_lines = defaultdict(list)
    for ln in lines_obj:
        if ln.section == "B" and "P" in str(ln.locus_type or ""):
            if ln.folio not in fol_lines:
                bal_folios.append(ln.folio)
            fol_lines[ln.folio].append([t.word for t in ln.tokens])

    n = len(bal_folios)
    # Build 22D 5-slot matrix (Full, Top-Half, Bot-Half) + Top-100 Stage-2 root matrix
    M_full = np.zeros((n, len(feats_22)), dtype=float)
    M_top = np.zeros((n, len(feats_22)), dtype=float)
    M_bot = np.zeros((n, len(feats_22)), dtype=float)

    all_skels = Counter()
    fol_skels_full, fol_skels_top, fol_skels_bot = [], [], []
    for i, f in enumerate(bal_folios):
        lns = fol_lines[f]
        mid = len(lns) // 2
        w_full = [w for ln in lns for w in ln]
        w_top = [w for ln in lns[:mid] for w in ln]
        w_bot = [w for ln in lns[mid:] for w in ln]
        for mat, ws in ((M_full, w_full), (M_top, w_top), (M_bot, w_bot)):
            nw = max(1, len(ws))
            for w in ws:
                for ft in _extract_5slots(w, sub_map):
                    if ft in f2i:
                        mat[i, f2i[ft]] += 1.0 / nw
        cf = Counter(_skel(w) for w in w_full if len(_skel(w)) >= 2)
        ct = Counter(_skel(w) for w in w_top if len(_skel(w)) >= 2)
        cb = Counter(_skel(w) for w in w_bot if len(_skel(w)) >= 2)
        all_skels.update(cf)
        fol_skels_full.append(cf)
        fol_skels_top.append(ct)
        fol_skels_bot.append(cb)

    top100_sk = [sk for sk, _ in all_skels.most_common(100)]
    R_full = np.zeros((n, len(top100_sk)), dtype=float)
    R_top = np.zeros((n, len(top100_sk)), dtype=float)
    R_bot = np.zeros((n, len(top100_sk)), dtype=float)
    for i in range(n):
        for mat, cnt in ((R_full, fol_skels_full[i]), (R_top, fol_skels_top[i]), (R_bot, fol_skels_bot[i])):
            tot = max(1, sum(cnt.values()))
            for j, sk in enumerate(top100_sk):
                mat[i, j] = cnt[sk] / tot

    # Part A: Sequential Page-Order Continuity (excluding conjoint bifolio pairs!)
    # Conjoint bifolia in Quire 13 (5 bifolia, 10 leaves = 20 pages): leaf k pairs with leaf (9-k)
    def _leaf_idx(fi: int) -> int:
        return fi // 2

    def _is_conjoint_or_same_leaf(i: int, j: int) -> bool:
        li, lj = _leaf_idx(i), _leaf_idx(j)
        return (li == lj) or (li + lj == (n // 2 - 1))

    Mc = M_full - M_full.mean(axis=0, keepdims=True)
    Rc = R_full - R_full.mean(axis=0, keepdims=True)

    def _seq_test(mat: np.ndarray, exclude_conjoint: bool) -> dict:
        dists, sims = [], []
        for i in range(n):
            for j in range(i + 1, n):
                if exclude_conjoint and _is_conjoint_or_same_leaf(i, j):
                    continue
                dists.append(abs(i - j))
                sims.append(_cos(mat[i], mat[j]))
        obs_r = float(spearmanr(dists, sims)[0])
        rng = random.Random(347)
        null_r = []
        order = list(range(n))
        for _ in range(2000):
            rng.shuffle(order)
            dp = []
            for i in range(n):
                for j in range(i + 1, n):
                    if exclude_conjoint and _is_conjoint_or_same_leaf(i, j):
                        continue
                    dp.append(abs(order[i] - order[j]))
            null_r.append(float(spearmanr(dp, sims)[0]))
        p_val = (sum(1 for v in null_r if v <= obs_r + 1e-12) + 1) / 2001.0
        return {"n_pairs": len(dists), "spearman_r_dist_vs_sim": round(obs_r, 4), "mantel_p": float(p_val)}

    part_a = {
        "5slot_all_pairs": _seq_test(Mc, exclude_conjoint=False),
        "5slot_non_conjoint_only": _seq_test(Mc, exclude_conjoint=True),
        "stage2_root_all_pairs": _seq_test(Rc, exclude_conjoint=False),
        "stage2_root_non_conjoint_only": _seq_test(Rc, exclude_conjoint=True),
    }

    # Part B: Split-Half Folio Reliability of PC1 (Top-Half PC1 vs Bottom-Half PC1!)
    Mtc = M_top - M_top.mean(axis=0, keepdims=True)
    Mbc = M_bot - M_bot.mean(axis=0, keepdims=True)
    _, _, vt_t = np.linalg.svd(Mtc, full_matrices=False)
    pc1_top = Mtc @ vt_t[0]
    pc1_bot = Mbc @ vt_t[0]  # project Bottom Half onto Top-Half PC1 (zero leakage!)
    r_pc1_slot, p_pc1_slot = spearmanr(pc1_top, pc1_bot)

    Rtc = R_top - R_top.mean(axis=0, keepdims=True)
    Rbc = R_bot - R_bot.mean(axis=0, keepdims=True)
    _, _, vt_rt = np.linalg.svd(Rtc, full_matrices=False)
    rpc1_top = Rtc @ vt_rt[0]
    rpc1_bot = Rbc @ vt_rt[0]
    r_pc1_root, p_pc1_root = spearmanr(rpc1_top, rpc1_bot)

    # Part C: Per-Feature Split-Half Folio Reliability across the 20 Balneo Folios
    feat_rel = []
    for j, ft in enumerate(feats_22):
        if np.std(M_top[:, j]) < 1e-12 or np.std(M_bot[:, j]) < 1e-12:
            continue
        r_f, p_f = spearmanr(M_top[:, j], M_bot[:, j])
        r_ord, p_ord = spearmanr(np.arange(n), M_full[:, j])
        feat_rel.append({
            "feature": ft,
            "mean_rate_pct": round(float(M_full[:, j].mean()) * 100.0, 2),
            "split_half_r": round(float(r_f), 4),
            "split_half_p": float(p_f),
            "page_order_r": round(float(r_ord), 4),
            "page_order_p": float(p_ord),
        })
    feat_rel.sort(key=lambda x: x["split_half_r"], reverse=True)

    out = {
        "experiment": "Exp347_Balneo_20Folios_Hidden_Subclusters_And_Sequential_Structure",
        "n_balneo_folios": n,
        "folios": bal_folios,
        "partA_sequential_page_continuity": part_a,
        "partB_blind_top_to_bottom_pc1_reliability": {
            "5slot_pc1_top_vs_bot_r": round(float(r_pc1_slot), 4),
            "5slot_pc1_top_vs_bot_p": float(p_pc1_slot),
            "stage2_root_pc1_top_vs_bot_r": round(float(r_pc1_root), 4),
            "stage2_root_pc1_top_vs_bot_p": float(p_pc1_root),
        },
        "partC_top_8_folio_reliable_5slot_features": feat_rel[:8],
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON.relative_to(ROOT)}")
    print(f"\n=== PART A: BALNEO ({n} FOLIOS) SEQUENTIAL PAGE CONTINUITY ===")
    for k, v in part_a.items():
        print(f"  {k:32s}: r={v['spearman_r_dist_vs_sim']:+.4f} (Mantel p={v['mantel_p']:.4f}, n_pairs={v['n_pairs']})")
    print("\n=== PART B: BLIND TOP-HALF -> BOTTOM-HALF PC1 RELIABILITY ===")
    print(f"  5-Slot PC1  Top->Bot: r={r_pc1_slot:+.4f} (p={p_pc1_slot:.4f})")
    print(f"  Stage2 Root Top->Bot: r={r_pc1_root:+.4f} (p={p_pc1_root:.4f})")
    print("\n=== PART C: TOP 8 FOLIO-RELIABLE 5-SLOT FEATURES IN BALNEO (100% SCRIBE 2) ===")
    for r in feat_rel[:8]:
        print(f"  {r['feature']:8s} (mean {r['mean_rate_pct']:5.1f}%): split-half r={r['split_half_r']:+.4f} (p={r['split_half_p']:.4f}) | page-order r={r['page_order_r']:+.4f} (p={r['page_order_p']:.4f})")
    return out


if __name__ == "__main__":
    run_exp347()
