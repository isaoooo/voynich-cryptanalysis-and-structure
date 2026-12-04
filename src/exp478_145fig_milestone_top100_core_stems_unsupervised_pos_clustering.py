#!/usr/bin/env python3
"""
Exp478 (145-Figure Milestone): Unsupervised Functional-Class (POS) Discovery on
MS 408's Top-100 Dual-Peeled Core Stems — Blind Odd->Even Replication & Silhouette
Comparison vs. Stemmed Latin Celsus!

For the Top-100 Dual-Peeled Core Stems in MS 408 (strictly fit on ODD folios,
evaluated blindly on EVEN folios!):
  1. Builds contextual feature vectors (left/right neighbor stem profiles + 5-bin
     line-position distribution + prefix/suffix compatibility) strictly on ODD folios.
  2. Discovers K = 4 unsupervised functional classes via deterministic SVD + K-Means.
  3. Measures Blind Even-Folio Replication: Spearman r between Odd and Blind-Even
     4 x 11 cluster behavioral matrices (mean_pos, w0_rate, wLast_rate, HerbalA_rate,
     Balneo_rate, Q20_rate, P:qo_rate, P:ch_rate, S:edy_rate, S:ol_rate, S:in_rate)!
  4. Compares cluster sharpness (mean cosine silhouette score) directly against
     Top-100 Dual-Peeled Stems of Authentic Latin Celsus!
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering.json"
ROT_PREFS = ("qo", "ch", "sh", "o", "d")
CLOSE_SUFS = ("aiin", "edy", "ain", "iin", "ey", "dy", "ol", "or", "al", "ar", "in", "am", "om", "ym", "m", "g", "y", "r", "l", "n", "s")
LAT_PREFS = ("con", "per", "sub", "pro", "dis", "in", "ad", "ex", "de", "re")
LAT_SUFS = ("orum", "arum", "ibus", "tur", "ntur", "mus", "tis", "us", "um", "is", "em", "ae", "am", "as", "os", "es", "er", "or", "ur", "it", "at", "et", "nt", "re", "a", "e", "i", "o", "u")


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _peel(w: str, prefs: tuple, sufs: tuple) -> str:
    s = w
    for p in prefs:
        if s.startswith(p) and len(s) > len(p) + 2:
            s = s[len(p):]
            break
    for sf in sufs:
        if s.endswith(sf) and len(s) > len(sf) + 1:
            s = s[:-len(sf)]
            break
    return s


def _kmeans_det(X: np.ndarray, k: int = 4, seed: int = 478) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    # k-means++ deterministic init
    centers = [X[int(rng.integers(0, n))]]
    for _ in range(1, k):
        d2 = np.min([np.sum((X - c) ** 2, axis=1) for c in centers], axis=0)
        probs = d2 / max(d2.sum(), 1e-12)
        centers.append(X[int(rng.choice(n, p=probs))])
    centers = np.array(centers)
    labels = np.zeros(n, dtype=int)
    for _ in range(50):
        dists = np.stack([np.sum((X - c) ** 2, axis=1) for c in centers], axis=1)
        new_labels = np.argmin(dists, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for j in range(k):
            pts = X[labels == j]
            if len(pts) > 0:
                centers[j] = pts.mean(axis=0)
    return labels


def _silhouette_cosine(X: np.ndarray, labels: np.ndarray) -> float:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    Xn = X / np.where(norms > 0, norms, 1.0)
    D = 1.0 - (Xn @ Xn.T)
    np.fill_diagonal(D, 0.0)
    sils = []
    uniq = sorted(set(labels))
    for i in range(len(labels)):
        c = labels[i]
        same = [j for j in range(len(labels)) if labels[j] == c and j != i]
        a = float(np.mean(D[i, same])) if same else 0.0
        b = min(
            float(np.mean(D[i, [j for j in range(len(labels)) if labels[j] == oc]]))
            for oc in uniq if oc != c
        )
        sils.append((b - a) / max(a, b, 1e-9))
    return float(np.mean(sils))


def _build_context_matrix(seqs: list[list[str]], top100: list[str], top30: list[str]) -> np.ndarray:
    t100_i = {s: i for i, s in enumerate(top100)}
    t30_i = {s: i for i, s in enumerate(top30)}
    # Features: 30 left neighbors + 30 right neighbors + 5 line-position bins = 65 dims
    M = np.zeros((len(top100), 65), dtype=float)
    for seq in seqs:
        L = len(seq)
        for idx, s in enumerate(seq):
            if s not in t100_i:
                continue
            r = t100_i[s]
            if idx > 0 and seq[idx - 1] in t30_i:
                M[r, t30_i[seq[idx - 1]]] += 1.0
            if idx + 1 < L and seq[idx + 1] in t30_i:
                M[r, 30 + t30_i[seq[idx + 1]]] += 1.0
            b = min(int((idx / max(L, 1)) * 5), 4)
            M[r, 60 + b] += 1.0
    # Row-normalize blocks
    for a, b in ((0, 30), (30, 60), (60, 65)):
        rs = M[:, a:b].sum(axis=1, keepdims=True)
        M[:, a:b] = np.where(rs > 0, M[:, a:b] / rs, 0.0)
    return M


def run_exp478() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    odd_seqs, even_seqs = [], []
    odd_occ, even_occ = defaultdict(list), defaultdict(list)
    all_cnt = Counter()

    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if "P" not in lt or len(ws) < 4:
            continue
        fn = _fnum(ln.folio)
        is_odd = (fn % 2 == 1)
        ps = [_peel(w, ROT_PREFS, CLOSE_SUFS) for w in ws]
        all_cnt.update(ps)
        if is_odd:
            odd_seqs.append(ps)
        else:
            even_seqs.append(ps)
        sec = "Herbal_A" if (ln.section == "H" and str(ln.language) == "A") else ("Balneo" if 75 <= fn <= 84 else ("Q20" if 103 <= fn <= 116 else "Other"))
        L = len(ws)
        for idx, (w, st) in enumerate(zip(ws, ps)):
            sl = _extract_5slots(w, sub_map)
            rec = (idx / max(L - 1, 1), int(idx == 0), int(idx == L - 1), sec, sl[0], sl[4])
            if is_odd:
                odd_occ[st].append(rec)
            else:
                even_occ[st].append(rec)

    top100 = [s for s, _ in all_cnt.most_common(100)]
    top30 = top100[:30]

    # Fit SVD + K-Means(K=4) STRICTLY on Odd folios
    M_odd = _build_context_matrix(odd_seqs, top100, top30)
    U, S, _ = np.linalg.svd(M_odd - M_odd.mean(axis=0), full_matrices=False)
    Z_odd = U[:, :6] * S[:6]
    labels = _kmeans_det(Z_odd, k=4, seed=478)
    ms_sil = _silhouette_cosine(Z_odd, labels)

    # Evaluate 4 x 11 behavioral profiles on ODD vs BLIND EVEN
    def _cluster_profile(occ_dict):
        mat = []
        out_cls = []
        for c in range(4):
            members = [top100[i] for i in range(100) if labels[i] == c]
            recs = [r for s in members for r in occ_dict[s]]
            n = max(len(recs), 1)
            vec = [
                float(np.mean([r[0] for r in recs])),
                sum(r[1] for r in recs) / n,
                sum(r[2] for r in recs) / n,
                sum(1 for r in recs if r[3] == "Herbal_A") / n,
                sum(1 for r in recs if r[3] == "Balneo") / n,
                sum(1 for r in recs if r[3] == "Q20") / n,
                sum(1 for r in recs if r[4] == "P:qo") / n,
                sum(1 for r in recs if r[4] == "P:ch") / n,
                sum(1 for r in recs if r[5] == "S:edy") / n,
                sum(1 for r in recs if r[5] == "S:ol") / n,
                sum(1 for r in recs if r[5] == "S:in") / n,
            ]
            mat.extend(vec)
            out_cls.append({
                "cluster_id": c,
                "n_stems": len(members),
                "top8_stems": members[:8],
                "mean_rel_pos": round(vec[0], 3),
                "w0_pct": round(vec[1] * 100.0, 1),
                "wLast_pct": round(vec[2] * 100.0, 1),
                "HerbalA_pct": round(vec[3] * 100.0, 1),
                "Balneo_pct": round(vec[4] * 100.0, 1),
                "Q20_pct": round(vec[5] * 100.0, 1),
                "P_qo_pct": round(vec[6] * 100.0, 1),
                "S_edy_pct": round(vec[8] * 100.0, 1),
            })
        return np.array(mat), out_cls

    vec_odd, cls_odd = _cluster_profile(odd_occ)
    vec_even, cls_even = _cluster_profile(even_occ)
    oe_r, oe_p = spearmanr(vec_odd, vec_even)

    # Matched reference: Stemmed Latin Celsus (8-word lines, Top-100 stems, K=4)
    celsus_w = [_peel(w.lower(), LAT_PREFS, LAT_SUFS) for w in re.findall(r"[A-Za-z]{2,}", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8", errors="ignore"))][:20000]
    lat_seqs = [celsus_w[i:i + 8] for i in range(0, len(celsus_w) - 8, 8)]
    lat_cnt = Counter(celsus_w)
    lat_top100 = [s for s, _ in lat_cnt.most_common(100)]
    M_lat = _build_context_matrix(lat_seqs, lat_top100, lat_top100[:30])
    Ul, Sl, _ = np.linalg.svd(M_lat - M_lat.mean(axis=0), full_matrices=False)
    Z_lat = Ul[:, :6] * Sl[:6]
    lat_labels = _kmeans_det(Z_lat, k=4, seed=478)
    lat_sil = _silhouette_cosine(Z_lat, lat_labels)

    result = {
        "experiment": "Exp478",
        "blind_odd_even_4x11_cluster_replication": {
            "spearman_r": round(float(oe_r), 4),
            "p_value": float(oe_p),
        },
        "silhouette_comparison_vs_latin": {
            "MS408_top100_stems_cosine_silhouette": round(ms_sil, 4),
            "Latin_Celsus_top100_stems_cosine_silhouette": round(lat_sil, 4),
            "ratio_ms408_over_latin": round(ms_sil / max(lat_sil, 1e-9), 3),
        },
        "discovered_4_functional_classes_blind_even": cls_even,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp478 (145-Fig Milestone: Top-100 Core Stems Unsupervised POS Discovery) saved to {OUT_JSON}")
    print(f"  Blind Odd->Even 4x11 behavioral replication: r={oe_r:+.4f} (p={oe_p:.3e})")
    print(f"  Silhouette sharpness: MS408={ms_sil:.4f} vs Stemmed Latin Celsus={lat_sil:.4f} ({ms_sil/max(lat_sil,1e-9):.2f}x)")
    for d in cls_even:
        print(f"    Class {d['cluster_id']} (n={d['n_stems']:2d}): pos={d['mean_rel_pos']:.3f} | w0={d['w0_pct']:4.1f}% wLast={d['wLast_pct']:4.1f}% | HA={d['HerbalA_pct']:4.1f}% Bal={d['Balneo_pct']:4.1f}% Q20={d['Q20_pct']:4.1f}% | top={d['top8_stems'][:6]}")
    return result


if __name__ == "__main__":
    run_exp478()
