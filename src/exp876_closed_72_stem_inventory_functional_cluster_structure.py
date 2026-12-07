#!/usr/bin/env python3
"""
Exp876 (Solid 2 — Track B): Functional Cluster Structure of MS 408's Closed
72-Stem Ring-2 Inventory (Silhouette Sweep K=2..12 & Blind Odd->Even ARI)
=============================================================================
Exp873 proved that MS 408's 5D volvelle fingerprint requires a CLOSED-CLASS
~72-stem Ring-2 inventory (even mapping open-class Latin onto MS 408's exact
18x72x18 glyphs fails 0/5).

Here we audit the internal organization of MS 408's 72 Ring-2 stems:
  1. Build a 10D functional profile for every Ring-2 stem (6 section shares:
     Herbal_A, Herbal_B, Pharma, Balneo, Stars, Astro/Zodiac + Class L Label
     share + mean_line_pos + W_0 share + W_last share) separately on ALL,
     Odd-Quire, and Even-Quire data.
  2. Sweep K = 2..12 with Ward hierarchical clustering, computing Silhouette
     score and blind Odd->Even Adjusted Rand Index (ARI) + permutation p.
  3. Compare MS 408's 72-stem functional cluster separability against matched
     pseudo-sectioned Celsus Latin top-72 stems.
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist, squareform
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    load_latin_benchmark,
    split_latin_3ring,
    strip_with_rings,
)

SECS_6 = ["Herbal_A", "Herbal_B", "Pharma", "Balneo", "Stars", "AstroZod"]


def map_sec6(sec: str, lang: str) -> str:
    if sec == "H":
        return "Herbal_A" if lang == "A" else "Herbal_B"
    if sec in ("A", "Z", "C"):
        return "AstroZod"
    return {"P": "Pharma", "B": "Balneo", "S": "Stars"}.get(sec, "Herbal_A")


def silhouette_score_np(X: np.ndarray, labels: np.ndarray) -> float:
    D = squareform(pdist(X, metric="euclidean"))
    n = len(labels)
    uniq = np.unique(labels)
    if len(uniq) < 2 or len(uniq) >= n:
        return 0.0
    s_vals = []
    for i in range(n):
        c_i = labels[i]
        same = np.where(labels == c_i)[0]
        if len(same) <= 1:
            s_vals.append(0.0)
            continue
        a_i = float(np.sum(D[i, same]) / (len(same) - 1))
        b_i = min(
            float(np.mean(D[i, labels == c_j]))
            for c_j in uniq
            if c_j != c_i
        )
        s_vals.append((b_i - a_i) / max(a_i, b_i, 1e-9))
    return float(np.mean(s_vals))


def adjusted_rand_index(l1: np.ndarray, l2: np.ndarray) -> float:
    n = len(l1)
    if n < 2:
        return 0.0
    u1, idx1 = np.unique(l1, return_inverse=True)
    u2, idx2 = np.unique(l2, return_inverse=True)
    cont = np.zeros((len(u1), len(u2)), dtype=float)
    for a, b in zip(idx1, idx2):
        cont[a, b] += 1.0
    comb2 = lambda x: x * (x - 1.0) / 2.0
    sum_nij = float(np.sum(comb2(cont)))
    sum_ai = float(np.sum(comb2(cont.sum(axis=1))))
    sum_bj = float(np.sum(comb2(cont.sum(axis=0))))
    tot = comb2(float(n))
    exp = (sum_ai * sum_bj) / max(tot, 1.0)
    max_idx = 0.5 * (sum_ai + sum_bj)
    return (sum_nij - exp) / max(max_idx - exp, 1e-12)


def build_stem_profiles(records: list[tuple[str, str, int, int, str]], stems: list[str]) -> np.ndarray:
    """records: list of (stem, sec6, is_label, pos_bin_0_1_2, pos_float)."""
    sec_c = {s: Counter() for s in stems}
    tot_c = Counter()
    lab_c = Counter()
    w0_c = Counter()
    wl_c = Counter()
    pos_l = {s: [] for s in stems}
    s_set = set(stems)
    for st, sc, is_l, ptag, pf in records:
        if st not in s_set:
            continue
        tot_c[st] += 1
        sec_c[st][sc] += 1
        if is_l:
            lab_c[st] += 1
        if ptag == 0:
            w0_c[st] += 1
        elif ptag == 2:
            wl_c[st] += 1
        pos_l[st].append(pf)

    X = np.zeros((len(stems), 10), dtype=float)
    for i, st in enumerate(stems):
        n = max(tot_c[st], 1)
        for j, sc in enumerate(SECS_6):
            X[i, j] = sec_c[st][sc] / n
        X[i, 6] = lab_c[st] / n
        X[i, 7] = float(np.mean(pos_l[st])) if pos_l[st] else 0.5
        X[i, 8] = w0_c[st] / n
        X[i, 9] = wl_c[st] / n
    # Z-score columns
    mu = X.mean(axis=0, keepdims=True)
    sd = np.where(X.std(axis=0, keepdims=True) > 1e-8, X.std(axis=0, keepdims=True), 1.0)
    return (X - mu) / sd


def run_exp876() -> dict:
    print("=== Exp876 (Solid 2 — Track B): Functional Cluster Structure of Closed 72-Stem Ring-2 Inventory ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_ws = [t.word for r in lines for t in r.tokens]
    r1_set, r2_set, r3_set, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    stems_72 = sorted(r2_set)

    recs_all, recs_odd, recs_evn = [], [], []
    for r in lines:
        if not r.tokens:
            continue
        sc = map_sec6(r.section, r.language)
        is_l = 1 if r.locus_class == "L" else 0
        q_num = (ord(r.quire[0]) - ord("A") + 1) if r.quire and r.quire[0].isalpha() else 0
        n = len(r.tokens)
        for j, t in enumerate(r.tokens):
            _, st, _ = strip_with_rings(t.word, r1_s, r3_s)
            ptag = 0 if j == 0 else (2 if j == n - 1 else 1)
            pf = j / max(n - 1, 1)
            rec = (st, sc, is_l, ptag, pf)
            recs_all.append(rec)
            if q_num % 2 == 1:
                recs_odd.append(rec)
            elif q_num > 0:
                recs_evn.append(rec)

    X_all = build_stem_profiles(recs_all, stems_72)
    X_odd = build_stem_profiles(recs_odd, stems_72)
    X_evn = build_stem_profiles(recs_evn, stems_72)

    Z_all = linkage(X_all, method="ward")
    Z_odd = linkage(X_odd, method="ward")
    Z_evn = linkage(X_evn, method="ward")

    # Latin control: 33,000 Celsus words partitioned into 6 equal pseudo-sections & 8-word lines
    _, lat_ws = load_latin_benchmark(max_tokens=33000)
    lat_tr = [split_latin_3ring(w) for w in lat_ws]
    lat_top72 = [st for st, _ in Counter(st for _, st, _ in lat_tr).most_common(72)]
    lat_recs = []
    chunk_sz = len(lat_tr) // 6
    for idx, (_, st, _) in enumerate(lat_tr):
        sc = SECS_6[min(idx // max(chunk_sz, 1), 5)]
        pos_i = idx % 8
        ptag = 0 if pos_i == 0 else (2 if pos_i == 7 else 1)
        lat_recs.append((st, sc, 0, ptag, pos_i / 7.0))
    X_lat = build_stem_profiles(lat_recs, lat_top72)
    Z_lat = linkage(X_lat, method="ward")

    rng = np.random.default_rng(876)
    sweep = []
    best_k, best_sil = 2, -1.0
    for k in range(2, 13):
        la = fcluster(Z_all, k, criterion="maxclust")
        lo = fcluster(Z_odd, k, criterion="maxclust")
        le = fcluster(Z_evn, k, criterion="maxclust")
        ll = fcluster(Z_lat, k, criterion="maxclust")
        sil_ms = silhouette_score_np(X_all, la)
        sil_lat = silhouette_score_np(X_lat, ll)
        ari_oe = adjusted_rand_index(lo, le)
        # Permutation p for ARI
        ge = sum(1 for _ in range(500) if adjusted_rand_index(lo, rng.permutation(le)) >= ari_oe)
        p_ari = (ge + 1) / 501.0
        if sil_ms > best_sil:
            best_sil, best_k = sil_ms, k
        sweep.append({
            "k": k,
            "ms408_silhouette": round(sil_ms, 4),
            "latin_silhouette": round(sil_lat, 4),
            "ms408_odd_even_ari": round(ari_oe, 4),
            "ms408_ari_p": round(p_ari, 4),
        })
        print(f"  K={k:2d} | MS408 Sil={sil_ms:.4f} vs Latin Sil={sil_lat:.4f} | Blind O->E ARI={ari_oe:+.4f} (p={p_ari:.4f})")

    # Describe optimal K* clusters
    la_best = fcluster(Z_all, best_k, criterion="maxclust")
    clusters = {}
    for cid in range(1, best_k + 1):
        members = [stems_72[i] for i in range(len(stems_72)) if la_best[i] == cid]
        clusters[f"C{cid}"] = {"n_stems": len(members), "sample_stems": members[:10]}

    best_row = next(r for r in sweep if r["k"] == best_k)
    print(f"  Optimal K*={best_k}: MS408 Sil={best_row['ms408_silhouette']:.4f} vs Latin {best_row['latin_silhouette']:.4f}, O->E ARI={best_row['ms408_odd_even_ari']:+.4f} (p={best_row['ms408_ari_p']:.4f})")

    out = {
        "experiment": "Exp876_Closed_72_Stem_Inventory_Functional_Cluster_Structure",
        "optimal_k": best_k,
        "optimal_ms408_silhouette": best_row["ms408_silhouette"],
        "optimal_latin_silhouette": best_row["latin_silhouette"],
        "optimal_odd_even_ari": best_row["ms408_odd_even_ari"],
        "optimal_ari_p": best_row["ms408_ari_p"],
        "k_sweep": sweep,
        "optimal_clusters": clusters,
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp876_closed_72_stem_inventory_functional_cluster_structure.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp876()
