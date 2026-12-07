#!/usr/bin/env python3
"""
Exp1022 (Layer-4 Pivot — 3-Dial Paragraph Decoding Probe):
Stars All 292 Paragraphs 42D 3-Dial State Clustering (Raw vs Within-Folio Demeaned).

Research Question:
  Using our frozen 3-Independent-Dial specification (18 Left Prefixes + 6 Center Paradigm Classes
  + 18 Right Suffixes = 42D), do the 292 Stars paragraphs split into DISCRETE paragraph record
  types (e.g., distinct recipe/procedure subtypes) STRICTLY WITHIN THE SAME FOLIO (after removing
  100% of folio/bifolium Mode 1 vs Mode 2 variance), or do within-folio paragraphs vary continuously?

  We sweep K=2..6 (Ward clustering on 42D Z-scored vectors) against 100x column-permuted nulls
  for BOTH:
    A. Raw 292 Paragraphs (capturing folio Mode 1 vs Mode 2 + within-folio variation)
    B. Strictly Within-Folio Demeaned 292 Paragraphs (zero folio-mode confound!)
  and also measure per-dial variance decomposition (Between-Folio vs Within-Folio Paragraph)
  across Left-18, Center-6, and Right-18.
  Zero historical plaintext words are claimed.
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist, squareform
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings


def mean_silhouette(D: np.ndarray, labels: np.ndarray) -> float:
    n = len(labels)
    uniq = np.unique(labels)
    if len(uniq) < 2:
        return 0.0
    sils = []
    for i in range(n):
        c = labels[i]
        same = (labels == c)
        same[i] = False
        a = float(D[i, same].mean()) if np.any(same) else 0.0
        b = min(float(D[i, labels == oc].mean()) for oc in uniq if oc != c)
        denom = max(a, b)
        sils.append((b - a) / denom if denom > 1e-12 else 0.0)
    return float(np.mean(sils))


def sweep_k_silhouette(X: np.ndarray, ks=(2, 3, 4, 5), n_perm: int = 80, seed: int = 1022) -> list[dict]:
    mu = X.mean(axis=0)
    sd = np.where(X.std(axis=0) > 1e-9, X.std(axis=0), 1.0)
    Z = (X - mu) / sd
    D = squareform(pdist(Z, metric="euclidean"))
    link = linkage(Z, method="ward")

    rng = np.random.default_rng(seed)
    null_Z_list = []
    for _ in range(n_perm):
        Zn = Z.copy()
        for col in range(Zn.shape[1]):
            rng.shuffle(Zn[:, col])
        Dn = squareform(pdist(Zn, metric="euclidean"))
        ln = linkage(Zn, method="ward")
        null_Z_list.append((Dn, ln))

    out = []
    for k in ks:
        labs = fcluster(link, t=k, criterion="maxclust")
        obs = mean_silhouette(D, labs)
        nulls = [mean_silhouette(Dn, fcluster(ln, t=k, criterion="maxclust")) for Dn, ln in null_Z_list]
        nm, ns = float(np.mean(nulls)), max(float(np.std(nulls)), 1e-6)
        sizes = sorted(Counter(labs).values(), reverse=True)
        out.append({
            "k": k,
            "obs_sil": round(obs, 4),
            "null_sil": round(nm, 4),
            "z": round((obs - nm) / ns, 2),
            "p": round((1 + sum(1 for v in nulls if v >= obs)) / (n_perm + 1.0), 4),
            "cluster_sizes": [int(x) for x in sizes],
        })
    return out


def run_exp1022() -> dict:
    print("=== Exp1022 (Layer-4 Pivot): Stars 292 Paragraphs 42D 3-Dial Clustering (Raw vs Demeaned) ===")
    r1007 = json.loads((ROOT / "results/exp1007_top50_core_and_affix_distributional_paradigm_substitution_classes.json").read_text(encoding="utf-8"))
    r988 = json.loads((ROOT / "results/exp988_stars_25leaves_unified_mode_discrete_clusters_vs_continuous_gradient.json").read_text(encoding="utf-8"))
    m1_fols = set(r988["k2_clusters"]["cluster_1_folios"])
    m2_fols = set(r988["k2_clusters"]["cluster_2_folios"])

    stem_to_cls = {m: c["class_id"] for c in r1007["stem_paradigm_classes"] for m in c["members"]}
    cls_list = ["C1", "C2", "C3", "C4", "C5", "C6"]

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    pref_list = sorted(list(r1_set), key=lambda x: (x == "", x))
    suf_list = sorted(list(r3_set), key=lambda x: (x == "", x))
    p_idx = {p: i for i, p in enumerate(pref_list)}
    c_idx = {c: i for i, c in enumerate(cls_list)}
    s_idx = {s: i for i, s in enumerate(suf_list)}

    paras = []
    cur = None
    for r in lines:
        if r.locus_class != "P" or r.section != "S":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.is_para_start_line or cur is None or cur["folio"] != r.folio:
            if cur is not None:
                paras.append(cur)
            cur = {"folio": r.folio, "toks": []}
        for w in ws:
            p, rem, s = strip_with_rings(w, r1_s, r3_s)
            st = rem if rem else w
            cur["toks"].append((p if p in p_idx else "", stem_to_cls.get(st, "RARE"), s if s in s_idx else ""))
    if cur is not None:
        paras.append(cur)

    valid = [pr for pr in paras if len(pr["toks"]) >= 12]
    n_p = len(valid)

    X_p = np.zeros((n_p, 18), dtype=float)
    X_c = np.zeros((n_p, 6), dtype=float)
    X_s = np.zeros((n_p, 18), dtype=float)
    by_fol = defaultdict(list)
    for i, pr in enumerate(valid):
        by_fol[pr["folio"]].append(i)
        n = len(pr["toks"])
        for p, c, s in pr["toks"]:
            X_p[i, p_idx[p]] += 1.0 / n
            if c in c_idx:
                X_c[i, c_idx[c]] += 1.0 / n
            X_s[i, s_idx[s]] += 1.0 / n

    X_raw = np.hstack([X_p, X_c, X_s])  # 42D
    X_dm = X_raw.copy()
    for fol, idxs in by_fol.items():
        if len(idxs) >= 2:
            X_dm[idxs] -= X_raw[idxs].mean(axis=0, keepdims=True)
        else:
            X_dm[idxs] = 0.0

    # Variance decomposition: Between-Folio R^2 per dial
    def between_folio_r2(mat):
        tot_ss = float(np.sum((mat - mat.mean(axis=0, keepdims=True)) ** 2))
        w_ss = 0.0
        for idxs in by_fol.values():
            sub = mat[idxs]
            w_ss += float(np.sum((sub - sub.mean(axis=0, keepdims=True)) ** 2))
        return round(100.0 * (1.0 - w_ss / max(tot_ss, 1e-12)), 1)

    r2_p = between_folio_r2(X_p)
    r2_c = between_folio_r2(X_c)
    r2_s = between_folio_r2(X_s)

    raw_sweep = sweep_k_silhouette(X_raw, ks=(2, 3, 4, 5), n_perm=80, seed=10221)
    dm_sweep = sweep_k_silhouette(X_dm, ks=(2, 3, 4, 5), n_perm=80, seed=10222)

    # Check how well Raw K=2 recovers Folio Mode 1 vs Mode 2
    Z_raw = (X_raw - X_raw.mean(axis=0)) / np.where(X_raw.std(axis=0) > 1e-9, X_raw.std(axis=0), 1.0)
    raw_k2 = fcluster(linkage(Z_raw, method="ward"), t=2, criterion="maxclust")
    a = sum(1 for pr, lb in zip(valid, raw_k2) if pr["folio"] in m1_fols and lb == 1)
    b = sum(1 for pr, lb in zip(valid, raw_k2) if pr["folio"] in m1_fols and lb == 2)
    c_ = sum(1 for pr, lb in zip(valid, raw_k2) if pr["folio"] in m2_fols and lb == 1)
    d_ = sum(1 for pr, lb in zip(valid, raw_k2) if pr["folio"] in m2_fols and lb == 2)
    mode_acc = max(a + d_, b + c_) / max(1, a + b + c_ + d_)
    or_m, p_m = fisher_exact([[a, b], [c_, d_]])

    print(f"  Stars Paragraphs (N={n_p}) Between-Folio R^2: Left-18={r2_p:.1f}% | Center-6={r2_c:.1f}% | Right-18={r2_s:.1f}%")
    print(f"  Raw 42D K=2 vs Folio Mode 1/2: Concordance={100*mode_acc:.1f}% (OR={or_m:.2f}, p={p_m:.2e})")
    print("  Raw 42D K-Sweep:")
    for r in raw_sweep:
        print(f"    K={r['k']}: Sil={r['obs_sil']:.4f} vs null={r['null_sil']:.4f} (z={r['z']:+5.2f}, p={r['p']:.4f}) sizes={r['cluster_sizes']}")
    print("  Within-Folio Demeaned 42D K-Sweep (Zero Folio-Mode Confound):")
    for r in dm_sweep:
        print(f"    K={r['k']}: Sil={r['obs_sil']:.4f} vs null={r['null_sil']:.4f} (z={r['z']:+5.2f}, p={r['p']:.4f}) sizes={r['cluster_sizes']}")

    out = {
        "experiment": "Exp1022_Stars_292_Paragraphs_3Dial_State_Clustering_Discrete_vs_Continuous",
        "n_paragraphs": n_p,
        "between_folio_r2_pct": {
            "left_prefix_18": r2_p,
            "center_class_6": r2_c,
            "right_suffix_18": r2_s,
        },
        "raw_k2_vs_folio_mode": {
            "concordance_pct": round(100.0 * mode_acc, 1),
            "fisher_p": float(f"{p_m:.3e}"),
        },
        "raw_42d_k_sweep": raw_sweep,
        "within_folio_demeaned_42d_k_sweep": dm_sweep,
        "plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp1022_stars_292_paragraphs_3dial_state_clustering_discrete_vs_continuous.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    return out


if __name__ == "__main__":
    run_exp1022()
