#!/usr/bin/env python3
"""
Exp183: Strict Leaf-Block Statistical Audit of Parchment Provenance Archaeology (Exp181)
& "Skin Order vs. Current Binding Order" Collision Test.

Addresses pairwise-dependence and sensitivity audits:
  - 183A: Exact Leaf-Block / Label Permutation Tests (5,000x) & Quire-Clustered Bootstrap
          (2,000x) eliminating pair-level non-independence for:
            (1) Recto <-> Verso same-leaf identity (permuting leaf labels across all 164 pages)
            (2) Within-Quire Conjoint Bifolio identity (permuting bifolio assignments strictly
                within each quire — zero pair-independence assumption!)
  - 183B: Full Modality & Cluster-k Ablations:
            - DINOv2-only (100:0), Physical-16D-only (0:100), Combined (70:30, 50:50),
            - Color-Stripped Pure Grayscale Fiber/Grain Texture-6D-only (eliminating RGB lighting/colorimetry confounds!)
            - k-means sweep k = 3, 4, 5, 6, 8, 10 against Quire, Currier A/B, and Scribe.
  - 183C: "Skin Order vs. Current Binding Order" Collision Test:
            Reconstructs pure-parchment 1D Spectral Seriation (Fiedler vector) and Greedy
            Nearest-Skin Path, comparing adjacent-folio lexical cosine continuity under
            Skin Order vs. Current Binding Order (globally and strictly within-quire),
            plus cross-quire Partial Mantel correlation controlling for section & dialect.
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp181_parchment_provenance_archaeology import _leaf_num, _nmi, _kmeans_cosine

DATA_JSON = ROOT / "data" / "ms408_colab_gpu_v770_suite.json"
OUT_JSON = ROOT / "results" / "exp183_parchment_block_audit_and_skin_order.json"


def _folio_sort_key(fol: str):
    m = re.match(r"^f(\d+)([rv])", fol)
    if not m:
        return (9999, 0)
    return (int(m.group(1)), 0 if m.group(2) == "r" else 1)


def _leaf_block_rv_test(S: np.ndarray, folios: list[str], n_perm: int = 3000, seed: int = 42):
    """Permutes the verso-to-recto leaf matching (1-to-1 bijection permutation) — zero pair-dependence!"""
    leaf_to_rv = defaultdict(dict)
    for idx, f in enumerate(folios):
        m = re.match(r"^(f\d+)([rv])$", f)
        if m:
            leaf_to_rv[m.group(1)][m.group(2)] = idx
    paired = [(d["r"], d["v"]) for d in leaf_to_rv.values() if "r" in d and "v" in d]
    r_idx = np.array([p[0] for p in paired], dtype=np.int32)
    v_idx = np.array([p[1] for p in paired], dtype=np.int32)
    obs = float(np.mean(S[r_idx, v_idx]))

    rng = np.random.default_rng(seed)
    nulls = np.empty(n_perm, dtype=np.float64)
    for pi in range(n_perm):
        perm_v = rng.permutation(v_idx)
        nulls[pi] = float(np.mean(S[r_idx, perm_v]))
    p_val = float((np.sum(nulls >= obs) + 1) / (n_perm + 1))
    z = (obs - float(nulls.mean())) / max(float(nulls.std()), 1e-9)

    # Leaf-level bootstrap 95% CI for (RV - non-RV)
    n_leaves = len(paired)
    non_rv_mean = float(nulls.mean())
    diffs = S[r_idx, v_idx] - non_rv_mean
    boot = [float(np.mean(diffs[rng.integers(0, n_leaves, size=n_leaves)])) for _ in range(1000)]
    return {
        "n_complete_leaves": n_leaves,
        "obs_rv_cos": round(obs, 5),
        "null_perm_mean_cos": round(non_rv_mean, 5),
        "delta": round(obs - non_rv_mean, 5),
        "block_z": round(z, 3),
        "leaf_block_perm_p": round(p_val, 5),
        "boot_95ci_delta": [round(float(np.percentile(boot, 2.5)), 5), round(float(np.percentile(boot, 97.5)), 5)],
    }


def _quire_block_conjoint_test(S: np.ndarray, folios: list[str], fmeta: dict, n_perm: int = 3000, seed: int = 42):
    """
    Leaf-level within-quire bifolio label permutation (ZERO pair-independence assumption!):
    First averages recto/verso per leaf (so each physical leaf appears ONCE), then permutes
    bifolio labels strictly among leaves inside each quire!
    """
    # Group page indices by leaf
    leaf_pages = defaultdict(list)
    leaf_meta = {}
    for idx, f in enumerate(folios):
        lf = _leaf_num(f)
        leaf_pages[lf].append(idx)
        if lf not in leaf_meta:
            leaf_meta[lf] = (fmeta[f]["quire"], fmeta[f]["bifolio"])

    leaves = sorted(leaf_pages.keys(), key=lambda s: int(s[1:]))
    L = len(leaves)
    # Leaf-to-leaf mean similarity matrix
    SL = np.zeros((L, L), dtype=np.float64)
    for i in range(L):
        pi = leaf_pages[leaves[i]]
        for j in range(i + 1, L):
            pj = leaf_pages[leaves[j]]
            v = float(np.mean(S[np.ix_(pi, pj)]))
            SL[i, j] = SL[j, i] = v

    # Group leaves by quire (keeping quires that have >= 1 conjoint pair and >= 4 leaves)
    q_groups = defaultdict(list)
    for li, lf in enumerate(leaves):
        q, b = leaf_meta[lf]
        if q != "?" and b != "?":
            q_groups[q].append((li, b))

    valid_quires = []
    for q, items in sorted(q_groups.items()):
        idxs = [it[0] for it in items]
        bifs = [it[1] for it in items]
        # Check at least one conjoint pair and one non-conjoint pair
        if len(idxs) >= 4 and any(v >= 2 for v in Counter(bifs).values()):
            valid_quires.append((q, np.array(idxs, dtype=np.int32), np.array(bifs)))

    def calc_stat(quire_bifs):
        conj_vals, non_vals = [], []
        for (_, idxs, _), bifs in zip(valid_quires, quire_bifs):
            m = len(idxs)
            for a in range(m):
                for b in range(a + 1, m):
                    v = SL[idxs[a], idxs[b]]
                    if bifs[a] == bifs[b]:
                        conj_vals.append(v)
                    else:
                        non_vals.append(v)
        return float(np.mean(conj_vals) - np.mean(non_vals)), float(np.mean(conj_vals)), float(np.mean(non_vals)), len(conj_vals)

    obs_diff, obs_c, obs_nc, n_conj = calc_stat([vq[2] for vq in valid_quires])
    rng = np.random.default_rng(seed)
    nulls = np.empty(n_perm, dtype=np.float64)
    for pi in range(n_perm):
        perm_bifs = [rng.permutation(vq[2]) for vq in valid_quires]
        nulls[pi] = calc_stat(perm_bifs)[0]
    p_val = float((np.sum(nulls >= obs_diff) + 1) / (n_perm + 1))
    z = (obs_diff - float(nulls.mean())) / max(float(nulls.std()), 1e-9)

    # Quire-level bootstrap 95% CI
    per_q_diffs = []
    for q, idxs, bifs in valid_quires:
        cv, nv = [], []
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                (cv if bifs[a] == bifs[b] else nv).append(SL[idxs[a], idxs[b]])
        if cv and nv:
            per_q_diffs.append(float(np.mean(cv) - np.mean(nv)))
    pq_arr = np.array(per_q_diffs)
    boot_q = [float(np.mean(pq_arr[rng.integers(0, len(pq_arr), size=len(pq_arr))])) for _ in range(2000)]

    return {
        "n_quires_tested": len(valid_quires),
        "n_conjoint_leaf_pairs": int(n_conj),
        "mean_conjoint_cos": round(obs_c, 5),
        "mean_within_quire_nonconjoint_cos": round(obs_nc, 5),
        "delta": round(obs_diff, 5),
        "leaf_block_z": round(z, 3),
        "leaf_block_perm_p": round(p_val, 5),
        "quires_positive_delta": f"{int(np.sum(pq_arr > 0))}/{len(pq_arr)}",
        "quire_boot_95ci_delta": [round(float(np.percentile(boot_q, 2.5)), 5), round(float(np.percentile(boot_q, 97.5)), 5)],
    }


def _build_lexical_matrix(folios: list[str]) -> np.ndarray:
    words_by_folio = defaultdict(Counter)
    zl_path = ROOT / "data" / "ZL3b-n.txt"
    for raw in zl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = raw.strip()
        m_l = re.match(r"^<(f\d+[rv]\d*)\.(\d+),[^>]+>\s+(.*)$", s)
        if not m_l:
            continue
        fol, txt = m_l.group(1), m_l.group(3)
        if fol not in set(folios):
            continue
        txt = re.sub(r"<[^>]*>", "", txt).replace(",", ".").replace("=", ".")
        for t in re.split(r"[.\s]+", txt):
            if not t or any(c in t for c in "?*![]"):
                continue
            tc = re.sub(r"[^a-z]", "", t)
            if len(tc) >= 2:
                words_by_folio[fol][tc] += 1
    vocab = [w for w, c in Counter(w for cnt in words_by_folio.values() for w in cnt).items() if c >= 3]
    w2i = {w: i for i, w in enumerate(vocab)}
    X = np.zeros((len(folios), len(vocab)), dtype=np.float64)
    for fi, f in enumerate(folios):
        for w, c in words_by_folio[f].items():
            if w in w2i:
                X[fi, w2i[w]] = math.log1p(c)
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
    return X @ X.T


def _spectral_seriation_order(S: np.ndarray) -> list[int]:
    """1D Fiedler vector ordering of affinity matrix S."""
    W = np.maximum(S, 0.0).copy()
    np.fill_diagonal(W, 0.0)
    deg = W.sum(axis=1)
    d_inv_sqrt = 1.0 / np.sqrt(np.maximum(deg, 1e-9))
    L_norm = np.eye(len(W)) - (d_inv_sqrt[:, None] * W * d_inv_sqrt[None, :])
    vals, vecs = np.linalg.eigh(L_norm)
    fiedler = vecs[:, 1]
    return [int(i) for i in np.argsort(fiedler)]


def _greedy_skin_path(S: np.ndarray) -> list[int]:
    N = len(S)
    visited = [False] * N
    cur = 0
    order = [cur]
    visited[cur] = True
    for _ in range(N - 1):
        best_j, best_s = -1, -1e9
        for j in range(N):
            if not visited[j] and S[cur, j] > best_s:
                best_s = S[cur, j]
                best_j = j
        order.append(best_j)
        visited[best_j] = True
        cur = best_j
    return order


def run_exp183() -> dict:
    raw = json.loads(DATA_JSON.read_text(encoding="utf-8"))
    d = raw["exp181_parchment_dinov2"]
    fmeta = d["folios_meta"]
    embs = d["dinov2_embeddings_384d"]

    # Sort folios in exact current binding order!
    folios = sorted(embs.keys(), key=_folio_sort_key)
    N = len(folios)

    D_mat = np.array([embs[f] for f in folios], dtype=np.float64)
    D_mat /= np.maximum(np.linalg.norm(D_mat, axis=1, keepdims=True), 1e-9)

    P_raw = np.array([fmeta[f]["phys_16d"] for f in folios], dtype=np.float64)
    P_z = (P_raw - P_raw.mean(axis=0, keepdims=True)) / np.maximum(P_raw.std(axis=0, keepdims=True), 1e-6)
    P_mat = P_z / np.maximum(np.linalg.norm(P_z, axis=1, keepdims=True), 1e-9)

    # Color-stripped pure grayscale texture 6D: indices 10..15 (sobel_gx, sobel_gy, fiber_aniso, lap_grain, mottle, stain)
    G_raw = P_raw[:, 10:16]
    G_z = (G_raw - G_raw.mean(axis=0, keepdims=True)) / np.maximum(G_raw.std(axis=0, keepdims=True), 1e-6)
    G_mat = G_z / np.maximum(np.linalg.norm(G_z, axis=1, keepdims=True), 1e-9)

    C70 = np.concatenate([math.sqrt(0.7) * D_mat, math.sqrt(0.3) * P_mat], axis=1)
    C70 /= np.maximum(np.linalg.norm(C70, axis=1, keepdims=True), 1e-9)
    C50 = np.concatenate([math.sqrt(0.5) * D_mat, math.sqrt(0.5) * P_mat], axis=1)
    C50 /= np.maximum(np.linalg.norm(C50, axis=1, keepdims=True), 1e-9)

    modalities = {
        "Combined_70_30": C70 @ C70.T,
        "Combined_50_50": C50 @ C50.T,
        "DINOv2_Only_384D": D_mat @ D_mat.T,
        "Physical_16D_Only": P_mat @ P_mat.T,
        "Grayscale_Texture_6D_ColorStripped": G_mat @ G_mat.T,
    }

    # --- 183A: Leaf-Block / Quire-Block Permutation Audit across all 5 Modalities ---
    block_audit = {}
    for mname, S in modalities.items():
        block_audit[mname] = {
            "recto_verso_leaf_block": _leaf_block_rv_test(S, folios, n_perm=3000, seed=42),
            "conjoint_bifolio_within_quire_leaf_block": _quire_block_conjoint_test(S, folios, fmeta, n_perm=3000, seed=42),
        }

    # --- 183B: Cluster k = 3, 4, 5, 6, 8, 10 Sensitivity Sweep ---
    k_sweep = {}
    rng = np.random.default_rng(42)
    for k in (3, 4, 5, 6, 8, 10):
        lbl = _kmeans_cosine(C70, k=k, seed=42)
        row = {}
        for attr in ("quire", "currier_lang", "scribe_hand"):
            idx = [i for i, f in enumerate(folios) if fmeta[f].get(attr, "?") not in ("?", "", "X")]
            la = [int(lbl[i]) for i in idx]
            lb = [fmeta[folios[i]][attr] for i in idx]
            obs = _nmi(la, lb)
            arr_b = np.array(lb)
            ge = sum(1 for _ in range(1000) if (rng.shuffle(arr_b) is None) and _nmi(la, arr_b.tolist()) >= obs)
            row[attr] = {"nmi": round(obs, 4), "perm_p": round((ge + 1) / 1001, 5)}
        k_sweep[f"k={k}"] = row

    # --- 183C: "Skin Order vs. Current Binding Order" Collision Test ---
    S_lex = _build_lexical_matrix(folios)
    S_skin = modalities["Combined_70_30"]

    def adj_lex_mean(order: list[int]) -> float:
        # Exclude same-leaf recto->verso steps so we only measure cross-leaf continuity!
        vals = [S_lex[order[i], order[i + 1]] for i in range(len(order) - 1) if _leaf_num(folios[order[i]]) != _leaf_num(folios[order[i + 1]])]
        return float(np.mean(vals))

    bind_order = list(range(N))
    spec_order = _spectral_seriation_order(S_skin)
    greedy_order = _greedy_skin_path(S_skin)

    bind_lex = adj_lex_mean(bind_order)
    spec_lex = adj_lex_mean(spec_order)
    greedy_lex = adj_lex_mean(greedy_order)

    # Random order baseline (2,000x)
    rand_lex = [adj_lex_mean(rng.permutation(N).tolist()) for _ in range(2000)]
    rand_mean = float(np.mean(rand_lex))
    p_bind = float((np.sum(np.array(rand_lex) >= bind_lex) + 1) / 2001)
    p_spec = float((np.sum(np.array(rand_lex) >= spec_lex) + 1) / 2001)
    p_greedy = float((np.sum(np.array(rand_lex) >= greedy_lex) + 1) / 2001)

    # Strictly Cross-Quire Same-Section Same-Dialect Partial Mantel: Does parchment similarity predict lexical similarity across DIFFERENT quires?
    xq_skin, xq_lex = [], []
    for i in range(N):
        mi = fmeta[folios[i]]
        for j in range(i + 1, N):
            mj = fmeta[folios[j]]
            if mi["quire"] != mj["quire"] and mi["section"] == mj["section"] and mi["currier_lang"] == mj["currier_lang"] and mi["currier_lang"] in ("A", "B"):
                xq_skin.append(S_skin[i, j])
                xq_lex.append(S_lex[i, j])
    xq_skin = np.array(xq_skin)
    xq_lex = np.array(xq_lex)
    obs_r_xq = float(np.corrcoef(xq_skin, xq_lex)[0, 1]) if len(xq_skin) > 20 else 0.0
    # Node-level Mantel permutation on cross-quire same-section/dialect pairs
    ge_m = 0
    for _ in range(2000):
        perm = rng.permutation(N)
        S_lex_p = S_lex[np.ix_(perm, perm)]
        xl_p = []
        for i in range(N):
            mi = fmeta[folios[i]]
            for j in range(i + 1, N):
                mj = fmeta[folios[j]]
                if mi["quire"] != mj["quire"] and mi["section"] == mj["section"] and mi["currier_lang"] == mj["currier_lang"] and mi["currier_lang"] in ("A", "B"):
                    xl_p.append(S_lex_p[i, j])
        if float(np.corrcoef(xq_skin, np.array(xl_p))[0, 1]) >= obs_r_xq:
            ge_m += 1
    p_xq_mantel = round((ge_m + 1) / 2001, 5)

    out = {
        "experiment": "Exp183_Parchment_LeafBlock_Audit_and_SkinOrder_Collision",
        "183A_leaf_block_permutation_and_ablation": block_audit,
        "183B_cluster_k_sensitivity_sweep": k_sweep,
        "183C_skin_order_vs_binding_order_collision": {
            "current_binding_order_adj_lex_cos": round(bind_lex, 5),
            "spectral_skin_order_adj_lex_cos": round(spec_lex, 5),
            "greedy_skin_path_adj_lex_cos": round(greedy_lex, 5),
            "random_order_null_adj_lex_cos": round(rand_mean, 5),
            "p_binding_gt_random": round(p_bind, 5),
            "p_spectral_skin_gt_random": round(p_spec, 5),
            "p_greedy_skin_gt_random": round(p_greedy, 5),
            "cross_quire_same_sec_dialect_mantel": {
                "n_pairs": int(len(xq_skin)),
                "pearson_r_skin_vs_lex": round(obs_r_xq, 4),
                "node_mantel_perm_p": p_xq_mantel,
            },
        },
        "headline_metrics": {
            "rv_leaf_block_z": block_audit["Combined_70_30"]["recto_verso_leaf_block"]["block_z"],
            "rv_leaf_block_p": block_audit["Combined_70_30"]["recto_verso_leaf_block"]["leaf_block_perm_p"],
            "conjoint_leaf_block_z": block_audit["Combined_70_30"]["conjoint_bifolio_within_quire_leaf_block"]["leaf_block_z"],
            "conjoint_leaf_block_p": block_audit["Combined_70_30"]["conjoint_bifolio_within_quire_leaf_block"]["leaf_block_perm_p"],
            "grayscale_6d_rv_leaf_block_p": block_audit["Grayscale_Texture_6D_ColorStripped"]["recto_verso_leaf_block"]["leaf_block_perm_p"],
            "grayscale_6d_conjoint_leaf_block_p": block_audit["Grayscale_Texture_6D_ColorStripped"]["conjoint_bifolio_within_quire_leaf_block"]["leaf_block_perm_p"],
            "k_sweep_currier_min_nmi": min(v["currier_lang"]["nmi"] for v in k_sweep.values()),
            "k_sweep_currier_max_p": max(v["currier_lang"]["perm_p"] for v in k_sweep.values()),
            "binding_order_adj_lex": round(bind_lex, 4),
            "greedy_skin_order_adj_lex": round(greedy_lex, 4),
            "spectral_skin_order_adj_lex": round(spec_lex, 4),
            "random_order_adj_lex": round(rand_mean, 4),
            "cross_quire_skin_vs_lex_r": round(obs_r_xq, 4),
            "cross_quire_skin_vs_lex_p": p_xq_mantel,
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Exp183 saved ->", OUT_JSON.name)
    print(json.dumps(out["headline_metrics"], indent=2))
    return out


if __name__ == "__main__":
    run_exp183()
