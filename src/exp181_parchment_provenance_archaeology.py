#!/usr/bin/env python3
"""
Exp181: Parchment Provenance Archaeology — Self-Supervised DINOv2 + Physical Substrate
Fingerprinting Across 164 Verified Single-Leaf MS 408 Scans.

Performs:
  1. Ground-Truth Validation A (Recto <-> Verso same-leaf cosine similarity vs non-same-leaf).
  2. Ground-Truth Validation B (Conjoint Bifolio physical same-skin pairs vs within-quire
     non-conjoint pairs — controlling for quire-level preservation/lighting!).
  3. Cross-Quire Parchment Provenance Graph & Material Batch Clustering (k=5 spectral/k-means
     on L2-normalized DINOv2 384D + standardized 16D physical substrate features).
  4. Material Batch vs Currier A/B, Scribe Hand, Section, and Quire cross-tabulation (NMI,
     permutation p-values) + top cross-quire candidate same-batch folio pairs.

NOTE: Optical parchment fingerprinting narrows candidate material batches from public-domain
facsimile scans; definitive animal-species/individual-hide proof requires physical ZooMS/DNA.
"""
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_JSON = ROOT / "data" / "ms408_colab_gpu_v770_suite.json"
OUT_JSON = ROOT / "results" / "exp181_parchment_provenance_archaeology.json"


def _leaf_num(folio: str) -> str:
    m = re.match(r"^(f\d+)[rv]", folio)
    return m.group(1) if m else folio


def _perm_test_diff(vals_pos: np.ndarray, vals_neg: np.ndarray, n_perm: int = 5000, seed: int = 42):
    obs = float(vals_pos.mean() - vals_neg.mean())
    pooled = np.concatenate([vals_pos, vals_neg])
    n1 = len(vals_pos)
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        rng.shuffle(pooled)
        if float(pooled[:n1].mean() - pooled[n1:].mean()) >= obs:
            ge += 1
    sd = math.sqrt(0.5 * (float(vals_pos.var()) + float(vals_neg.var())) + 1e-12)
    return {
        "n_pos": int(len(vals_pos)),
        "n_neg": int(len(vals_neg)),
        "mean_pos": round(float(vals_pos.mean()), 5),
        "mean_neg": round(float(vals_neg.mean()), 5),
        "delta": round(obs, 5),
        "cohens_d": round(obs / sd, 4),
        "perm_p": round((ge + 1) / (n_perm + 1), 5),
    }


def _nmi(labels_a: list, labels_b: list) -> float:
    n = len(labels_a)
    if n == 0:
        return 0.0
    ca = Counter(labels_a)
    cb = Counter(labels_b)
    cab = Counter(zip(labels_a, labels_b))
    ha = -sum((v / n) * math.log(v / n) for v in ca.values())
    hb = -sum((v / n) * math.log(v / n) for v in cb.values())
    mi = sum((v / n) * math.log((v * n) / (ca[a] * cb[b])) for (a, b), v in cab.items())
    return float(2.0 * mi / max(ha + hb, 1e-12))


def _kmeans_cosine(X: np.ndarray, k: int = 5, seed: int = 42, iters: int = 40) -> np.ndarray:
    rng = np.random.default_rng(seed)
    N = X.shape[0]
    # k-means++ style init
    centers = [X[int(rng.integers(0, N))]]
    for _ in range(1, k):
        sims = np.max(X @ np.stack(centers, axis=0).T, axis=1)
        dists = np.maximum(1.0 - sims, 1e-6)
        probs = dists / dists.sum()
        centers.append(X[int(rng.choice(N, p=probs))])
    C = np.stack(centers, axis=0)
    labels = np.zeros(N, dtype=np.int32)
    for _ in range(iters):
        sims = X @ C.T
        new_labels = np.argmax(sims, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for ci in range(k):
            m = labels == ci
            if np.any(m):
                v = X[m].mean(axis=0)
                C[ci] = v / max(float(np.linalg.norm(v)), 1e-9)
    return labels


def run_exp181() -> dict:
    raw = json.loads(DATA_JSON.read_text(encoding="utf-8"))
    d = raw["exp181_parchment_dinov2"]
    fmeta = d["folios_meta"]
    embs = d["dinov2_embeddings_384d"]

    folios = sorted(embs.keys())
    N = len(folios)
    D_mat = np.array([embs[f] for f in folios], dtype=np.float64)
    D_mat /= np.maximum(np.linalg.norm(D_mat, axis=1, keepdims=True), 1e-9)

    P_raw = np.array([fmeta[f]["phys_16d"] for f in folios], dtype=np.float64)
    P_z = (P_raw - P_raw.mean(axis=0, keepdims=True)) / np.maximum(P_raw.std(axis=0, keepdims=True), 1e-6)
    P_mat = P_z / np.maximum(np.linalg.norm(P_z, axis=1, keepdims=True), 1e-9)

    # Combined L2-normalized substrate vector (70% DINOv2 + 30% physical texture/colorimetry)
    C_mat = np.concatenate([math.sqrt(0.7) * D_mat, math.sqrt(0.3) * P_mat], axis=1)
    C_mat /= np.maximum(np.linalg.norm(C_mat, axis=1, keepdims=True), 1e-9)

    S_dino = D_mat @ D_mat.T
    S_phys = P_mat @ P_mat.T
    S_comb = C_mat @ C_mat.T

    # 1. Ground-Truth Validation A: Recto <-> Verso (same leaf) vs different leaf
    rv_d, non_rv_d = [], []
    rv_c, non_rv_c = [], []
    # 2. Ground-Truth Validation B: Within-Quire Conjoint Bifolio vs Within-Quire Non-Conjoint (diff leaf)
    conj_d, non_conj_d = [], []
    conj_c, non_conj_c = [], []
    # 3. Within-Quire vs Cross-Quire (diff leaf)
    wq_c, xq_c = [], []
    cross_quire_pairs = []

    for i in range(N):
        fi = folios[i]
        mi = fmeta[fi]
        li = _leaf_num(fi)
        for j in range(i + 1, N):
            fj = folios[j]
            mj = fmeta[fj]
            lj = _leaf_num(fj)
            sd = float(S_dino[i, j])
            sc = float(S_comb[i, j])
            if li == lj:
                rv_d.append(sd)
                rv_c.append(sc)
            else:
                non_rv_d.append(sd)
                non_rv_c.append(sc)
                same_q = (mi["quire"] != "?" and mi["quire"] == mj["quire"])
                if same_q:
                    wq_c.append(sc)
                    if mi["bifolio"] != "?" and mi["bifolio"] == mj["bifolio"]:
                        conj_d.append(sd)
                        conj_c.append(sc)
                    else:
                        non_conj_d.append(sd)
                        non_conj_c.append(sc)
                else:
                    xq_c.append(sc)
                    cross_quire_pairs.append((sc, sd, fi, fj, mi["quire"], mj["quire"], mi["section"], mj["section"], mi["currier_lang"], mj["currier_lang"]))

    gt_rv_dino = _perm_test_diff(np.array(rv_d), np.array(non_rv_d), n_perm=5000, seed=42)
    gt_rv_comb = _perm_test_diff(np.array(rv_c), np.array(non_rv_c), n_perm=5000, seed=43)
    gt_conj_dino = _perm_test_diff(np.array(conj_d), np.array(non_conj_d), n_perm=5000, seed=44)
    gt_conj_comb = _perm_test_diff(np.array(conj_c), np.array(non_conj_c), n_perm=5000, seed=45)
    gt_quire_comb = _perm_test_diff(np.array(wq_c), np.array(xq_c), n_perm=5000, seed=46)

    # 4. Material Batch Clustering (k=5) + Cross-Analysis with Currier A/B, Scribe, Section, Quire
    batch_labels = _kmeans_cosine(C_mat, k=5, seed=42)
    rng = np.random.default_rng(42)

    def nmi_with_perm(attr_key: str):
        idx = [i for i, f in enumerate(folios) if fmeta[f].get(attr_key, "?") not in ("?", "", "X")]
        la = [int(batch_labels[i]) for i in idx]
        lb = [fmeta[folios[i]][attr_key] for i in idx]
        obs = _nmi(la, lb)
        ge = 0
        arr_b = np.array(lb)
        for _ in range(2000):
            rng.shuffle(arr_b)
            if _nmi(la, arr_b.tolist()) >= obs:
                ge += 1
        return {
            "n_folios": len(idx),
            "nmi": round(obs, 4),
            "perm_p": round((ge + 1) / 2001, 5),
        }

    cross_analysis = {
        "batch_vs_quire": nmi_with_perm("quire"),
        "batch_vs_section": nmi_with_perm("section"),
        "batch_vs_currier_lang": nmi_with_perm("currier_lang"),
        "batch_vs_scribe_hand": nmi_with_perm("scribe_hand"),
    }

    # Batch composition summaries
    batch_summaries = {}
    for bi in range(5):
        members = [folios[i] for i in range(N) if batch_labels[i] == bi]
        q_cnt = Counter(fmeta[f]["quire"] for f in members).most_common(4)
        s_cnt = Counter(fmeta[f]["section"] for f in members).most_common(3)
        l_cnt = Counter(fmeta[f]["currier_lang"] for f in members).most_common(3)
        batch_summaries[f"Batch_{bi}"] = {
            "n_folios": len(members),
            "top_quires": q_cnt,
            "top_sections": s_cnt,
            "currier_langs": l_cnt,
        }

    cross_quire_pairs.sort(key=lambda t: -t[0])
    top_xq = [
        {
            "folio_a": fi, "folio_b": fj,
            "quire_a": qa, "quire_b": qb,
            "section_a": sa, "section_b": sb,
            "lang_a": la, "lang_b": lb,
            "combined_cos": round(sc, 4),
            "dinov2_cos": round(sd, 4),
        }
        for sc, sd, fi, fj, qa, qb, sa, sb, la, lb in cross_quire_pairs[:12]
    ]

    out = {
        "experiment": "Exp181_Parchment_Provenance_Archaeology",
        "gpu_device": raw["gpu_device"],
        "vision_model": d["model"],
        "n_folios_analyzed": N,
        "mean_patch_impurity_frac": d["mean_impurity_across_folios"],
        "epistemic_scope_note": "Optical parchment fingerprinting narrows candidate material batches from public-domain Beinecke scans; definitive animal-species/individual-hide proof requires physical ZooMS/DNA.",
        "ground_truth_validations": {
            "recto_verso_same_leaf_dinov2": gt_rv_dino,
            "recto_verso_same_leaf_combined": gt_rv_comb,
            "conjoint_bifolio_within_quire_dinov2": gt_conj_dino,
            "conjoint_bifolio_within_quire_combined": gt_conj_comb,
            "within_quire_vs_cross_quire_combined": gt_quire_comb,
        },
        "material_batch_cross_analysis": cross_analysis,
        "material_batch_summaries": batch_summaries,
        "top_cross_quire_same_batch_candidates": top_xq,
        "headline_metrics": {
            "n_folios": N,
            "recto_verso_cohens_d": gt_rv_comb["cohens_d"],
            "recto_verso_perm_p": gt_rv_comb["perm_p"],
            "conjoint_bifolio_within_quire_cohens_d": gt_conj_comb["cohens_d"],
            "conjoint_bifolio_within_quire_perm_p": gt_conj_comb["perm_p"],
            "within_vs_cross_quire_cohens_d": gt_quire_comb["cohens_d"],
            "within_vs_cross_quire_perm_p": gt_quire_comb["perm_p"],
            "batch_vs_quire_nmi": cross_analysis["batch_vs_quire"]["nmi"],
            "batch_vs_quire_perm_p": cross_analysis["batch_vs_quire"]["perm_p"],
            "batch_vs_currier_nmi": cross_analysis["batch_vs_currier_lang"]["nmi"],
            "batch_vs_currier_perm_p": cross_analysis["batch_vs_currier_lang"]["perm_p"],
            "batch_vs_scribe_nmi": cross_analysis["batch_vs_scribe_hand"]["nmi"],
            "batch_vs_scribe_perm_p": cross_analysis["batch_vs_scribe_hand"]["perm_p"],
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Exp181 saved ->", OUT_JSON.name, out["headline_metrics"])
    return out


if __name__ == "__main__":
    run_exp181()
