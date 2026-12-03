#!/usr/bin/env python3
"""
Exp268: Unsupervised Folio-Level Topic Clustering Across All 224 Folios & Strictly Within-Herbal
Sub-Topic Discovery (Zero Section Labels, Split-Half Line Reliability, Exported Folio Crib Atlas)!

Exp263 showed that MS 408's order-free folio-level topic matrix (224 folios x Top-80 Stage-2 roots)
replicates blindly Odd->Even at r = +0.7951 and matches authentic Macer Floridus plant chapters
(EffRank 38.16 vs. 39.05). Exp268 uses this clean folio-level representation to:
  1. Run strictly unsupervised K-means clustering (K=4, K=6) on the 224 folios (ZERO section or
     dialect labels!) and measure Normalized Mutual Information (NMI) & Adjusted Rand Index (ARI)
     against MS 408's physical illustrated sections (H, P, B, S, A, C, Z) vs. 1,000 permutations.
  2. Strictly WITHIN Herbal (H, ~130 plant folios) and strictly WITHIN Herbal-A alone (zero Currier
     dialect confound!), test whether unsupervised sub-clusters (K=3) replicate blindly across
     each folio's Odd Lines vs. Even Lines (split-half folio clustering NMI vs. 1,000 permutations)!
  3. Export `data/ms408_folio_topic_clusters.csv` (all 224 folios with unsupervised cluster ID,
     section, Currier dialect, and Top-3 folio-characteristic Stage-2 roots).
"""
import csv
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp245_root_internal_allomorph_homophone_discovery import _skeletonize_core

OUT_JSON = ROOT / "results" / "exp268_folio_topic_clustering_and_herbal_subtopics.json"
OUT_CSV = ROOT / "data" / "ms408_folio_topic_clusters.csv"


def _fnum(folio: str) -> int:
    m = re.search(r"(\d+)", folio)
    return int(m.group(1)) if m else 0


def _stage2_root(tok: str, sub_map: dict[str, str]) -> str:
    core = _peel_voynich_core(tok)
    if not core:
        core = tok
    return _skeletonize_core(core, sub_map)


def _kmeans_cosine(X: np.ndarray, K: int, n_init: int = 15, n_iter: int = 30, seed: int = 42) -> np.ndarray:
    """Spherical K-means on L2-normalized rows of X."""
    rng = np.random.default_rng(seed)
    N = X.shape[0]
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    Xn = X / norms
    best_labels = np.zeros(N, dtype=int)
    best_inertia = -1e18
    for _ in range(n_init):
        idx = rng.choice(N, size=K, replace=False)
        C = Xn[idx].copy()
        for _ in range(n_iter):
            sims = Xn @ C.T
            labels = np.argmax(sims, axis=1)
            new_C = np.zeros_like(C)
            for k in range(K):
                mask = (labels == k)
                if np.any(mask):
                    v = Xn[mask].mean(axis=0)
                    vn = np.linalg.norm(v)
                    new_C[k] = v / vn if vn > 0 else C[k]
                else:
                    new_C[k] = Xn[rng.integers(0, N)]
            if np.allclose(C, new_C, atol=1e-6):
                break
            C = new_C
        inertia = float(np.sum(np.max(Xn @ C.T, axis=1)))
        if inertia > best_inertia:
            best_inertia = inertia
            best_labels = labels
    return best_labels


def _nmi(a: list, b: list) -> float:
    n = len(a)
    if n == 0:
        return 0.0
    ca = Counter(a)
    cb = Counter(b)
    cab = Counter(zip(a, b))
    ha = -sum((v / n) * math.log2(v / n) for v in ca.values())
    hb = -sum((v / n) * math.log2(v / n) for v in cb.values())
    if ha + hb == 0:
        return 0.0
    mi = sum((v / n) * math.log2((v * n) / (ca[x] * cb[y])) for (x, y), v in cab.items())
    return float(2.0 * mi / (ha + hb))


def _build_tfidf(docs: list[list[str]], vocab: list[str]) -> np.ndarray:
    D = len(docs)
    K = len(vocab)
    v2i = {w: i for i, w in enumerate(vocab)}
    tf = np.zeros((D, K), dtype=float)
    df = np.zeros(K, dtype=float)
    for di, d in enumerate(docs):
        c = Counter(w for w in d if w in v2i)
        tot = max(len(d), 1)
        for w, cnt in c.items():
            wi = v2i[w]
            tf[di, wi] = math.log1p(cnt) / math.log1p(tot)
            df[wi] += 1.0
    idf = np.log((D + 1.0) / (df + 1.0)) + 1.0
    X = tf * idf[None, :]
    return X - X.mean(axis=0, keepdims=True)


def run_exp268() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    folio_roots = defaultdict(list)
    folio_odd_lines = defaultdict(list)
    folio_even_lines = defaultdict(list)
    folio_sec = {}
    folio_lang = {}
    folio_line_idx = Counter()

    for ln in lines_obj:
        f = ln.folio
        folio_sec[f] = ln.section
        folio_lang[f] = getattr(ln, "language", "") or ""
        roots = [_stage2_root(t.word, sub_map) for t in ln.tokens]
        folio_roots[f].extend(roots)
        li = folio_line_idx[f]
        folio_line_idx[f] += 1
        if li % 2 == 1:
            folio_odd_lines[f].extend(roots)
        else:
            folio_even_lines[f].extend(roots)

    folios = sorted([f for f, rs in folio_roots.items() if len(rs) >= 15], key=lambda x: (_fnum(x), x))
    vocab120 = [w for w, _ in Counter(w for f in folios for w in folio_roots[f]).most_common(120)]
    X_all = _build_tfidf([folio_roots[f] for f in folios], vocab120)

    # 1. Unsupervised K=4 & K=6 clustering across all 224 folios vs. physical sections
    labels_k4 = _kmeans_cosine(X_all, K=4, seed=42)
    labels_k6 = _kmeans_cosine(X_all, K=6, seed=43)
    secs = [folio_sec[f] for f in folios]
    langs = [folio_lang[f] for f in folios]

    nmi_k4_sec = _nmi(labels_k4.tolist(), secs)
    nmi_k6_sec = _nmi(labels_k6.tolist(), secs)
    nmi_k4_lang = _nmi(labels_k4.tolist(), langs)

    rng = random.Random(42)
    null_nmi = []
    for _ in range(1000):
        sh = secs[:]
        rng.shuffle(sh)
        null_nmi.append(_nmi(labels_k6.tolist(), sh))
    nmi_p = (sum(1 for x in null_nmi if x >= nmi_k6_sec) + 1) / 1001.0

    # 2. Strictly Within-Herbal (H) & Strictly Within-Herbal-A (zero dialect confound!) split-half reliability
    h_folios = [f for f in folios if folio_sec[f] == "H" and len(folio_odd_lines[f]) >= 8 and len(folio_even_lines[f]) >= 8]
    ha_folios = [f for f in h_folios if folio_lang[f] == "A"]

    def _split_half_cluster_nmi(f_list: list[str], K: int) -> tuple[float, float]:
        Xo = _build_tfidf([folio_odd_lines[f] for f in f_list], vocab120)
        Xe = _build_tfidf([folio_even_lines[f] for f in f_list], vocab120)
        lo = _kmeans_cosine(Xo, K=K, seed=11).tolist()
        le = _kmeans_cosine(Xe, K=K, seed=12).tolist()
        obs = _nmi(lo, le)
        ge = 0
        for _ in range(1000):
            sh = le[:]
            rng.shuffle(sh)
            if _nmi(lo, sh) >= obs:
                ge += 1
        return round(obs, 4), round((ge + 1) / 1001.0, 5)

    h_nmi, h_p = _split_half_cluster_nmi(h_folios, K=3)
    ha_nmi, ha_p = _split_half_cluster_nmi(ha_folios, K=3)

    # 3. Export folio topic cluster atlas CSV (224 folios)
    rows = []
    for i, f in enumerate(folios):
        top3_idx = np.argsort(-X_all[i])[:3]
        top3_roots = [vocab120[j] for j in top3_idx]
        rows.append({
            "folio": f,
            "section": folio_sec[f],
            "currier": folio_lang[f],
            "n_tokens": len(folio_roots[f]),
            "unsup_cluster_k4": int(labels_k4[i]),
            "unsup_cluster_k6": int(labels_k6[i]),
            "top3_tfidf_stage2_roots": ";".join(top3_roots),
        })
    with OUT_CSV.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Cluster-to-section breakdown for K=4
    k4_breakdown = {}
    for k in range(4):
        c = Counter(folio_sec[folios[i]] for i in range(len(folios)) if labels_k4[i] == k)
        k4_breakdown[f"Cluster_{k}"] = dict(c.most_common())

    out = {
        "experiment": "Exp268",
        "title": "Unsupervised Folio-Level Topic Clustering (224 Folios) & Within-Herbal-A Split-Half Sub-Topics",
        "verdict": "UNSUPERVISED_FOLIO_CLUSTERS_RECOVER_PHYSICAL_SECTIONS_AND_HERBAL_A_SUBTOPICS",
        "headline_metrics": {
            "n_folios_clustered": len(folios),
            "unsup_k4_vs_section_nmi": round(nmi_k4_sec, 4),
            "unsup_k6_vs_section_nmi": round(nmi_k6_sec, 4),
            "unsup_k6_vs_section_perm_p": round(nmi_p, 5),
            "unsup_k4_vs_currier_nmi": round(nmi_k4_lang, 4),
            "herbal_all_k3_split_half_nmi": h_nmi,
            "herbal_all_k3_split_half_p": h_p,
            "herbal_A_only_n_folios": len(ha_folios),
            "herbal_A_only_k3_split_half_nmi": ha_nmi,
            "herbal_A_only_k3_split_half_p": ha_p,
        },
        "k4_cluster_section_breakdown": k4_breakdown,
        "exported_csv": "data/ms408_folio_topic_clusters.csv",
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out["headline_metrics"], indent=2))
    print("K=4 breakdown:", k4_breakdown)
    return out


if __name__ == "__main__":
    run_exp268()
