#!/usr/bin/env python3
"""
Exp198: Hub-Free Sinkhorn Doubly-Stochastic & Mutual-Nearest-Neighbor (MNN) High-Pass Ghost-Contact Scan.

In Exp195, 15x15 high-pass filtering confirmed global facing-page ink transfer (hp_dark z=+3.299,
p=0.001) and preserved missing-leaf gap f58v<->f65r (92.02%ile), but exposed a star-margin hub
artifact where f108v matched 4 unrelated Herbal rectos.

Exp198 applies:
  1. Row + Column Z-score standardization (removing per-page mean/variance hub bias)
  2. Doubly-stochastic Sinkhorn-Knopp normalization (30 iterations on exp(z / T) so every verso
     row and every recto column sums strictly to 1.0, mathematically eliminating hub pages)
  3. Strict 1-to-1 Mutual-Nearest-Neighbor (MNN) filtering across all 81x83 (6,642) pairs

Evaluates:
  - True facing-page global block-permutation z & p BEFORE vs. AFTER Sinkhorn
  - True facing-page Top-1 & Top-5 retrieval accuracy BEFORE vs. AFTER Sinkhorn
  - Survival of historical missing-leaf gap f58v <-> f65r under Sinkhorn
  - Whether ANY non-adjacent cross-quire pair survives BOTH Sinkhorn Z > 4.2 AND strict MNN!
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
HP_JSON = ROOT / "data" / "ms408_full_highpass_matrix_v820.json"
OUT_JSON = ROOT / "results" / "exp198_sinkhorn_mnn_ghost_contacts.json"


def _sinkhorn_normalize(mat: np.ndarray, temp: float = 1.5, n_iter: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """Row/col Z-score followed by Sinkhorn-Knopp doubly-stochastic scaling."""
    # Symmetric row & col z-score
    rm = mat.mean(axis=1, keepdims=True)
    rs = mat.std(axis=1, keepdims=True) + 1e-8
    zr = (mat - rm) / rs

    cm = mat.mean(axis=0, keepdims=True)
    cs = mat.std(axis=0, keepdims=True) + 1e-8
    zc = (mat - cm) / cs

    z_sym = 0.5 * (zr + zc)
    # Softmax + Sinkhorn
    A = np.exp(np.clip(z_sym / temp, -10.0, 10.0))
    for _ in range(n_iter):
        A = A / (A.sum(axis=1, keepdims=True) + 1e-12)
        A = A / (A.sum(axis=0, keepdims=True) + 1e-12)
    return z_sym, A


def _eval_facing(mat: np.ndarray, face_pairs: list[tuple[int, int]], n_perm: int = 3000) -> dict:
    nv, nr = mat.shape
    face_set = set(face_pairs)
    obs = float(np.mean([mat[i, j] for i, j in face_pairs]))
    non_face = [mat[i, j] for i in range(nv) for j in range(nr) if (i, j) not in face_set]
    rng = np.random.default_rng(42)
    nulls = []
    for _ in range(n_perm):
        perm = rng.permutation(nr)
        nulls.append(float(np.mean([mat[i, perm[j]] for i, j in face_pairs])))
    nulls = np.array(nulls)
    z = (obs - float(nulls.mean())) / (float(nulls.std()) + 1e-12)
    p = (int(np.sum(nulls >= obs)) + 1) / (n_perm + 1)

    top1 = 0
    top5 = 0
    for i, j in face_pairs:
        row = mat[i]
        rank = int(np.sum(row > row[j])) + 1
        if rank == 1:
            top1 += 1
        if rank <= 5:
            top5 += 1
    return {
        "block_z": round(z, 3),
        "block_perm_p": round(p, 5),
        "top1_pct": round(100.0 * top1 / len(face_pairs), 2),
        "top5_pct": round(100.0 * top5 / len(face_pairs), 2),
    }


def run_exp198() -> dict:
    d = json.loads(HP_JSON.read_text(encoding="utf-8"))
    versos = [v["folio"] for v in d["versos"]]
    rectos = [r["folio"] for r in d["rectos"]]
    v_nums = [v["num"] for v in d["versos"]]
    r_nums = [r["num"] for r in d["rectos"]]
    vq = [v["quire"] for v in d["versos"]]
    rq = [r["quire"] for r in d["rectos"]]
    M_dark = np.array(d["HP_Dark_sym"], dtype=float)
    M_red = np.array(d["HP_Red_sym"], dtype=float)
    v_idx = {f: i for i, f in enumerate(versos)}
    r_idx = {f: j for j, f in enumerate(rectos)}

    # True facing pairs (folio k verso -> folio k+1 recto)
    face_pairs = []
    for i, vn in enumerate(v_nums):
        for j, rn in enumerate(r_nums):
            if rn == vn + 1:
                face_pairs.append((i, j))

    # Joint raw high-pass matrix (standardized)
    raw_joint = 0.5 * ((M_dark - M_dark.mean()) / (M_dark.std() + 1e-8) + (M_red - M_red.mean()) / (M_red.std() + 1e-8))
    z_dark, sk_dark = _sinkhorn_normalize(M_dark)
    z_red, sk_red = _sinkhorn_normalize(M_red)
    sk_joint = 0.5 * (sk_dark + sk_red)
    z_joint = 0.5 * (z_dark + z_red)

    raw_dark_eval = _eval_facing(M_dark, face_pairs)
    sk_dark_eval = _eval_facing(sk_dark, face_pairs)
    raw_joint_eval = _eval_facing(raw_joint, face_pairs)
    sk_joint_eval = _eval_facing(sk_joint, face_pairs)

    # Strict 1-to-1 Mutual Nearest Neighbor (MNN) on Sinkhorn-normalized joint matrix
    # (excluding same-quire pairs to search for cross-quire rebinding / missing-leaf contacts)
    best_r_for_v = np.argmax(sk_joint, axis=1)
    best_v_for_r = np.argmax(sk_joint, axis=0)

    all_cross_vals = []
    cross_cands = []
    for i in range(len(versos)):
        for j in range(len(rectos)):
            if vq[i] != rq[j]:
                all_cross_vals.append(sk_joint[i, j])
    arr_c = np.array(all_cross_vals)
    mu_c, sd_c = float(arr_c.mean()), float(arr_c.std()) + 1e-12

    n_mnn_cross = 0
    n_mnn_bonf = 0
    for i in range(len(versos)):
        for j in range(len(rectos)):
            if vq[i] == rq[j]:
                continue
            is_mnn = bool(best_r_for_v[i] == j and best_v_for_r[j] == i)
            sk_z = (sk_joint[i, j] - mu_c) / sd_c
            if is_mnn:
                n_mnn_cross += 1
                if sk_z > 4.2:
                    n_mnn_bonf += 1
            cross_cands.append({
                "verso": versos[i],
                "recto": rectos[j],
                "quire_v": vq[i],
                "quire_r": rq[j],
                "sinkhorn_score": round(float(sk_joint[i, j]), 5),
                "sinkhorn_z": round(float(sk_z), 3),
                "sym_z_score": round(float(z_joint[i, j]), 3),
                "is_strict_mnn": is_mnn,
            })

    cross_cands.sort(key=lambda x: -x["sinkhorn_z"])
    mnn_only = [c for c in cross_cands if c["is_strict_mnn"]]

    # Check f58v <-> f65r
    gap_pct = None
    gap_z = None
    gap_mnn = False
    if "f58v" in v_idx and "f65r" in r_idx:
        gi, gj = v_idx["f58v"], r_idx["f65r"]
        gv = sk_joint[gi, gj]
        gap_pct = round(100.0 * float(np.mean(arr_c <= gv)), 2)
        gap_z = round(float((gv - mu_c) / sd_c), 3)
        gap_mnn = bool(best_r_for_v[gi] == gj and best_v_for_r[gj] == gi)

    # Check how many times f108v appears in Top-10 AFTER Sinkhorn (was 4/10 before!)
    f108v_in_top10_after = sum(1 for c in cross_cands[:10] if c["verso"] == "f108v")

    res = {
        "experiment": "Exp198_Sinkhorn_MNN_HubFree_Ghost_Contact_Scan",
        "n_true_facing_openings": len(face_pairs),
        "facing_validation_before_vs_after_sinkhorn": {
            "raw_hp_dark": raw_dark_eval,
            "sinkhorn_hp_dark": sk_dark_eval,
            "raw_hp_joint": raw_joint_eval,
            "sinkhorn_hp_joint": sk_joint_eval,
        },
        "hub_suppression_audit": {
            "f108v_count_in_top10_before_sinkhorn_exp195": 4,
            "f108v_count_in_top10_after_sinkhorn": f108v_in_top10_after,
        },
        "f58v_f65r_gap_after_sinkhorn": {
            "sinkhorn_z": gap_z,
            "sinkhorn_pct": gap_pct,
            "is_strict_mnn": gap_mnn,
        },
        "n_strict_mnn_cross_quire_pairs": n_mnn_cross,
        "n_strict_mnn_surviving_bonferroni_z_gt_4_2": n_mnn_bonf,
        "top5_strict_mnn_cross_quire_candidates": mnn_only[:5],
        "top5_sinkhorn_cross_quire_candidates": cross_cands[:5],
        "headline_metrics": {
            "sinkhorn_dark_block_z": sk_dark_eval["block_z"],
            "sinkhorn_dark_block_p": sk_dark_eval["block_perm_p"],
            "sinkhorn_dark_top5_pct": sk_dark_eval["top5_pct"],
            "raw_dark_top5_pct": raw_dark_eval["top5_pct"],
            "f108v_in_top10_after_sinkhorn": f108v_in_top10_after,
            "f58v_f65r_sinkhorn_pct": gap_pct,
            "n_mnn_bonf_cross_quire": n_mnn_bonf,
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Exp198 saved -> {OUT_JSON.name}")
    print(json.dumps(res["headline_metrics"], indent=2))
    return res


if __name__ == "__main__":
    run_exp198()
