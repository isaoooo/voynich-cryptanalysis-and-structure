#!/usr/bin/env python3
"""
Exp1072 (Layer-4 Pivot — Overfitting-Guarded Test of Herbal-A's True Physical Lock Unit:
Conjoint Bifolium [4-page sheet] vs Same-Leaf Recto/Verso [2-page leaf] Across All 4 Spaces):
In Exp1068, Herbal-A's post-confound Bifolium-in-Quire share was borderline (20.3%, p=0.0365),
while conjoint correlation itself was NULL (q-dm r=+0.078, p=0.724) and same-leaf R/V was much
stronger (r=+0.404). Meanwhile Exp992 had found 8/8 discrete K=2 bifolio concordance in intact
8-leaf quires.

Before subdividing local affixes/quires, we strictly decide Herbal-A's TRUE physical lock unit
across ALL 4 feature spaces (Right-18, Left-18, Top-50, All-86D) x 2 confound regimes (Raw vs
Post-5-Confound Residual):
  Part A (Full-Dimensional Multivariate Cosine Within-Quire 3-Tier Contrast — Zero PC1 Loss):
    After quire-demeaning every feature vector (so between-quire drift is 0%), compares exact
    multivariate cosine similarity of:
      1) Same-Leaf R/V (2-page unit),
      2) Conjoint Diff-Leaf (4-page bifolium partner in same quire),
      3) Non-Conjoint Diff-Leaf (different bifolium in same quire),
    with 2,000x within-quire leaf-block permutations testing:
      - H1: Same-Leaf R/V > Non-Conjoint (2-page leaf lock),
      - H2: Conjoint Diff-Leaf > Non-Conjoint (4-page bifolium lock),
      - H3: Same-Leaf R/V > Conjoint Diff-Leaf (leaf lock strictly stronger than bifolium).
    Also reports 1D PC1 nested SS variance decomposition for every space x regime!
  Part B (Reconciling Exp992's 8/8 Intact-Quire Discrete K=2 Lock vs Exp1068's Continuous Null):
    Compares continuous multivariate Conjoint vs Non-Conjoint cosine on BOTH all 95 folios AND
    Exp992's intact 8-leaf quire subset, testing whether the apparent 4-page bifolium signal is
    genuine in full 86D space or restricted to discrete K=2 / intact-quire thresholding.
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings
from exp1068_herbalA_orthogonal_r18_scale_variance_decomp_and_confound_audit import (
    leaf_num,
    nested_variance_decomp,
)


def residualize_matrix(Y: np.ndarray, X_conf: np.ndarray) -> np.ndarray:
    A = np.column_stack([np.ones(len(Y)), X_conf])
    beta, _, _, _ = np.linalg.lstsq(A, Y, rcond=None)
    return Y - A @ beta


def eval_multivariate_3tier(folios: list[str], M: np.ndarray, fmeta: dict, n_perm: int = 2000, seed: int = 1072) -> dict:
    """Quire-demeaned multivariate cosine comparison: Same-Leaf R/V vs Conjoint Diff-Leaf vs Non-Conjoint."""
    f_to_i = {f: i for i, f in enumerate(folios)}
    qs = [fmeta[f].get("Q", "?") for f in folios]
    bs = [fmeta[f].get("B", "?") for f in folios]
    lfs = [leaf_num(f) for f in folios]

    # Quire-demean M
    M_dm = M.copy()
    by_q = defaultdict(list)
    for i, q in enumerate(qs):
        by_q[q].append(i)
    for q, idxs in by_q.items():
        M_dm[idxs] -= M_dm[idxs].mean(axis=0, keepdims=True)

    norms = np.linalg.norm(M_dm, axis=1, keepdims=True)
    U = M_dm / np.where(norms > 1e-12, norms, 1.0)
    C = U @ U.T

    rv_vals, conj_vals, non_vals = [], [], []
    for i in range(len(folios)):
        for j in range(i + 1, len(folios)):
            if qs[i] != qs[j]:
                continue
            c_ij = float(C[i, j])
            if lfs[i] == lfs[j]:
                rv_vals.append(c_ij)
            elif bs[i] == bs[j]:
                conj_vals.append(c_ij)
            else:
                non_vals.append(c_ij)

    obs_rv = float(np.mean(rv_vals)) if rv_vals else 0.0
    obs_conj = float(np.mean(conj_vals)) if conj_vals else 0.0
    obs_non = float(np.mean(non_vals)) if non_vals else 0.0

    # Permutation 1: For Conjoint vs Non-Conjoint (permute bifolio labels across leaves within each quire!)
    rng = np.random.default_rng(seed)
    q_leaf_groups = defaultdict(list)
    leaf_to_idxs = defaultdict(list)
    for i, (q, b, lf) in enumerate(zip(qs, bs, lfs)):
        leaf_to_idxs[(q, b, lf)].append(i)
    for (q, b, lf), idxs in leaf_to_idxs.items():
        q_leaf_groups[q].append((b, idxs))

    obs_conj_gap = obs_conj - obs_non
    null_conj_gaps = []
    for _ in range(n_perm):
        c_sum = c_cnt = n_sum = n_cnt = 0.0
        for q, llist in q_leaf_groups.items():
            b_orig = [x[0] for x in llist]
            b_perm = [b_orig[k] for k in rng.permutation(len(b_orig))]
            for a in range(len(llist)):
                for b_i in range(a + 1, len(llist)):
                    sub = C[np.ix_(llist[a][1], llist[b_i][1])]
                    s_val = float(sub.sum())
                    cnt = sub.size
                    if b_perm[a] == b_perm[b_i]:
                        c_sum += s_val
                        c_cnt += cnt
                    else:
                        n_sum += s_val
                        n_cnt += cnt
        null_conj_gaps.append((c_sum / max(1, c_cnt)) - (n_sum / max(1, n_cnt)))
    null_conj_gaps = np.array(null_conj_gaps)
    p_conj_gt_non = float((np.sum(null_conj_gaps >= obs_conj_gap) + 1) / (n_perm + 1))

    # Permutation 2: For Same-Leaf R/V > Non-Conjoint (permute pages across leaves within each quire!)
    obs_rv_gap = obs_rv - obs_non
    null_rv_gaps = []
    for _ in range(n_perm):
        r_sum = r_cnt = n_sum = n_cnt = 0.0
        for q, idxs in by_q.items():
            perm_idxs = rng.permutation(idxs)
            # Assign permuted folios to original leaf slots
            for a in range(len(idxs)):
                for b_i in range(a + 1, len(idxs)):
                    val = float(C[perm_idxs[a], perm_idxs[b_i]])
                    if lfs[idxs[a]] == lfs[idxs[b_i]]:
                        r_sum += val
                        r_cnt += 1
                    elif bs[idxs[a]] != bs[idxs[b_i]]:
                        n_sum += val
                        n_cnt += 1
        null_rv_gaps.append((r_sum / max(1, r_cnt)) - (n_sum / max(1, n_cnt)))
    null_rv_gaps = np.array(null_rv_gaps)
    p_rv_gt_non = float((np.sum(null_rv_gaps >= obs_rv_gap) + 1) / (n_perm + 1))

    # Also 1D PC1 nested variance decomp
    _, _, Vt = np.linalg.svd(M - M.mean(0, keepdims=True), full_matrices=False)
    pc1 = (M - M.mean(0, keepdims=True)) @ Vt[0]
    sc_map = {f: float(pc1[i]) for i, f in enumerate(folios)}
    vd_pc1 = nested_variance_decomp(folios, sc_map, fmeta, n_perm=1000, seed=seed + 1)

    return {
        "n_rv_pairs": len(rv_vals),
        "n_conjoint_pairs": len(conj_vals),
        "n_nonconjoint_pairs": len(non_vals),
        "cos_same_leaf_rv": round(obs_rv, 4),
        "cos_conjoint_diff_leaf": round(obs_conj, 4),
        "cos_nonconjoint_bg": round(obs_non, 4),
        "rv_minus_bg": round(obs_rv_gap, 4),
        "p_rv_gt_bg": float(f"{p_rv_gt_non:.4e}"),
        "conjoint_minus_bg": round(obs_conj_gap, 4),
        "p_conjoint_gt_bg": float(f"{p_conj_gt_non:.4e}"),
        "rv_minus_conjoint": round(obs_rv - obs_conj, 4),
        "pc1_vd": {
            "pct_quire": vd_pc1["pct_between_quire"],
            "pct_bif_in_q": vd_pc1["pct_within_quire_between_bifolium"],
            "p_bif_in_q": vd_pc1["within_quire_bifolium_perm_p"],
            "pct_leaf_in_bif": vd_pc1["pct_within_bifolium_between_leaf"],
            "pct_rv": vd_pc1["pct_within_leaf_rv"],
            "conjoint_qdm_r": vd_pc1["conjoint_quire_demeaned_r"],
            "same_leaf_rv_r": vd_pc1["same_leaf_rv_r"],
        },
    }


def run_exp1072() -> dict:
    print("=== Exp1072 (Layer-4 Pivot): Herbal-A True Physical Lock Unit — Bifolium (4p) vs Same-Leaf R/V (2p) ===")
    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    pref_list = sorted(list(r1_set), key=lambda x: (x == "", x))
    suf_list = sorted(list(r3_set), key=lambda x: (x == "", x))
    p_idx = {p: i for i, p in enumerate(pref_list)}
    s_idx = {s: i for i, s in enumerate(suf_list)}

    stem_cnt = Counter()
    for w in all_p_ws:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        stem_cnt[rem if rem else w] += 1
    top50 = [st for st, _ in stem_cnt.most_common(50)]
    top50_set = set(top50)
    t50_idx = {st: i for i, st in enumerate(top50)}

    ha_ws = defaultdict(list)
    ha_lines = defaultdict(int)
    for r in lines:
        if r.locus_class == "P" and r.section == "H" and r.language == "A":
            ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
            if ws:
                ha_ws[r.folio].extend(ws)
                ha_lines[r.folio] += 1
    ha_fols = sorted(ha_ws.keys(), key=lambda f: (leaf_num(f), f))

    M_l18, M_t50, M_r18, X_conf = [], [], [], []
    for f in ha_fols:
        ws = ha_ws[f]
        n = max(1, len(ws))
        vl, vt, vr = np.zeros(18), np.zeros(50), np.zeros(18)
        stems = []
        for w in ws:
            pr, rem, sf = strip_with_rings(w, r1_s, r3_s)
            st = rem if rem else w
            stems.append(st)
            vl[p_idx[pr] if pr in p_idx else p_idx[""]] += 1.0 / n
            vr[s_idx[sf] if sf in s_idx else s_idx[""]] += 1.0 / n
            if st in t50_idx:
                vt[t50_idx[st]] += 1.0 / n
        st_c = Counter(stems)
        M_l18.append(vl)
        M_t50.append(vt)
        M_r18.append(vr)
        X_conf.append([
            float(np.mean([len(w) for w in ws])),
            float(len(ws)),
            float(len(ws) / max(1, ha_lines[f])),
            float(sum(st not in top50_set for st in stems) / n),
            float(sum(1 for _, c in st_c.items() if c == 1) / max(1, len(st_c))),
        ])
    M_l18, M_t50, M_r18, X_conf = map(np.array, (M_l18, M_t50, M_r18, X_conf))
    M_86 = np.hstack([M_l18, M_t50, M_r18])

    spaces = {
        "Right_18": M_r18,
        "Left_18": M_l18,
        "Top_50": M_t50,
        "All_86D": M_86,
    }

    part_a = {"Raw": {}, "Post_5Confound_Residual": {}}
    for reg_name, do_resid in [("Raw", False), ("Post_5Confound_Residual", True)]:
        print(f"  [Part A: {reg_name}]")
        for sname, mat in spaces.items():
            M_use = residualize_matrix(mat, X_conf) if do_resid else mat
            res = eval_multivariate_3tier(ha_fols, M_use, fmeta, n_perm=2000, seed=1072)
            part_a[reg_name][sname] = res
            print(
                f"    {sname:8s}: R/V={res['cos_same_leaf_rv']:+.4f} (vs BG p={res['p_rv_gt_bg']:.3e}) | "
                f"Conj={res['cos_conjoint_diff_leaf']:+.4f} (vs BG p={res['p_conjoint_gt_bg']:.3e}) | "
                f"BG={res['cos_nonconjoint_bg']:+.4f} | R/V-Conj={res['rv_minus_conjoint']:+.4f} | "
                f"PC1 Bif={res['pc1_vd']['pct_bif_in_q']:.1f}% (p={res['pc1_vd']['p_bif_in_q']:.3e}), R/V_r={res['pc1_vd']['same_leaf_rv_r']:+.3f}"
            )

    # Part B: Reconciling Intact 8-Leaf Quires (Exp992 subset: Qs with 4 intact conjoint bifolia in Herbal-A)
    by_qb_leaves = defaultdict(set)
    for f in ha_fols:
        by_qb_leaves[(fmeta[f].get("Q", "?"), fmeta[f].get("B", "?"))].add(leaf_num(f))
    q_intact_bifs = defaultdict(int)
    for (q, b), lset in by_qb_leaves.items():
        if len(lset) == 2:
            q_intact_bifs[q] += 1
    intact_qs = sorted([q for q, cnt in q_intact_bifs.items() if cnt >= 3])
    intact_idx = [i for i, f in enumerate(ha_fols) if fmeta[f].get("Q") in intact_qs]
    intact_fols = [ha_fols[i] for i in intact_idx]
    res_intact_raw = eval_multivariate_3tier(intact_fols, M_86[intact_idx], fmeta, n_perm=2000, seed=10725)
    res_intact_res = eval_multivariate_3tier(intact_fols, residualize_matrix(M_86[intact_idx], X_conf[intact_idx]), fmeta, n_perm=2000, seed=10726)
    print(
        f"  [Part B Intact Quires {intact_qs}, n={len(intact_fols)}] "
        f"All86D Raw: R/V={res_intact_raw['cos_same_leaf_rv']:+.4f} (p={res_intact_raw['p_rv_gt_bg']:.3e}) vs Conj={res_intact_raw['cos_conjoint_diff_leaf']:+.4f} (p={res_intact_raw['p_conjoint_gt_bg']:.3e}) | "
        f"Post-Conf: R/V={res_intact_res['cos_same_leaf_rv']:+.4f} (p={res_intact_res['p_rv_gt_bg']:.3e}) vs Conj={res_intact_res['cos_conjoint_diff_leaf']:+.4f} (p={res_intact_res['p_conjoint_gt_bg']:.3e})"
    )

    out = {
        "experiment": "Exp1072",
        "title": "Herbal-A True Physical Lock Unit — Conjoint Bifolium (4p) vs Same-Leaf R/V (2p) Across All 4 Spaces & Confounds",
        "part_a_4spaces_raw_vs_post_confound": part_a,
        "part_b_intact_quires_reconciliation": {
            "intact_quires": intact_qs,
            "n_folios": len(intact_fols),
            "all86d_raw": res_intact_raw,
            "all86d_post_5confound": res_intact_res,
        },
    }
    out_path = ROOT / "results/exp1072_herbalA_true_physical_unit_bifolium_4p_vs_same_leaf_2p_all_spaces.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")
    return out


if __name__ == "__main__":
    run_exp1072()
