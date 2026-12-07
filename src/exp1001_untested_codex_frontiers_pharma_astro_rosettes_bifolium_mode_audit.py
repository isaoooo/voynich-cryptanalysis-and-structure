#!/usr/bin/env python3
"""
Exp1001 ([Hole L4-1 / L3-2]): Untested Codex Frontiers — Discrete K=2 Mode &
Same-Leaf R/V / Bifolium Lock Audit on Pharma (f88-102), Astro+Zodiac (f67-73)
& Cosmo/Rosettes (f85-86)
==============================================================================
Exp990 & Exp996 established the Conjoint Bifolium Mode Lock Law (88.3%,
p=1.93e-13) across the 4 major prose sections (Stars, Herbal-A, Herbal-B, Balneo).

Here we complete the FULL 7-SECTION CODEX CENSUS by running the exact same
Ward-Euclidean K=2 + 200x feature-perm Silhouette + Ashman's D + Same-Leaf R/V
protocol on the 3 remaining untested manuscript frontiers:
  1. Pharma (`P`, f88r-f102v) — Prose+Labels AND Prose-only
  2. Astro + Zodiac (`A`+`Z`, f67r-f73v) — All text (Rings+Labels) + Astro vs Zodiac split
  3. Cosmo / Rosettes (`C`, f85r-f86v) — All panels/folios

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
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)
from exp988_stars_25leaves_unified_mode_discrete_clusters_vs_continuous_gradient import (
    ashman_d_1d,
    silhouette_score_dist,
)


def audit_frontier(name: str, fols: list[str], fol_st: dict, fol_wr: dict, seed: int, n_perm: int = 200) -> dict:
    tot_s = Counter(w for f in fols for w in fol_st[f])
    tot_w = Counter(w for f in fols for w in fol_wr[f])
    top50_s = [w for w, _ in tot_s.most_common(50)]
    top30_w = [w for w, _ in tot_w.most_common(30)]

    X = np.array([
        [fol_st[f].count(k) / max(1, len(fol_st[f])) for k in top50_s]
        + [fol_wr[f].count(k) / max(1, len(fol_wr[f])) for k in top30_w]
        for f in fols
    ], dtype=float)
    X = X - X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    sd[sd < 1e-9] = 1.0
    X = X / sd

    D_cos = squareform(pdist(X, metric="cosine"))
    lab = fcluster(linkage(pdist(X, metric="euclidean"), method="ward"), 2, criterion="maxclust")
    obs_sil = silhouette_score_dist(D_cos, lab)

    rng = np.random.default_rng(seed)
    nulls = []
    for _ in range(n_perm):
        Xp = X.copy()
        for c in range(Xp.shape[1]):
            rng.shuffle(Xp[:, c])
        Dp = squareform(pdist(Xp, metric="cosine"))
        lp = fcluster(linkage(pdist(Xp, metric="euclidean"), method="ward"), 2, criterion="maxclust")
        nulls.append(silhouette_score_dist(Dp, lp))

    mu = float(np.mean(nulls))
    sd_n = max(float(np.std(nulls)), 1e-6)
    z_sil = (obs_sil - mu) / sd_n
    p_sil = (sum(1 for v in nulls if v >= obs_sil) + 1) / (n_perm + 1)

    U, S, _ = np.linalg.svd(X, full_matrices=False)
    ash_d, _, _ = ashman_d_1d(U[:, 0] * S[0])

    # Physical leaf id (strip r/v and any trailing panel digit like f70v1 -> f70)
    def leaf_id(f: str) -> str:
        m = re.match(r"^(f\d+)", f)
        return m.group(1) if m else f

    same_m = same_t = diff_m = diff_t = 0
    for i in range(len(fols)):
        for j in range(i + 1, len(fols)):
            same_c = (lab[i] == lab[j])
            if leaf_id(fols[i]) == leaf_id(fols[j]):
                same_t += 1
                if same_c:
                    same_m += 1
            else:
                diff_t += 1
                if same_c:
                    diff_m += 1

    if same_t > 0 and diff_t > 0:
        orr, fp = fisher_exact([[same_m, same_t - same_m], [diff_m, diff_t - diff_m]], alternative="greater")
    else:
        orr, fp = 1.0, 1.0

    sizes = sorted([int(np.sum(lab == c)) for c in np.unique(lab)], reverse=True)
    return {
        "name": name,
        "n_folios": len(fols),
        "cluster_sizes_k2": sizes,
        "k2_silhouette": round(obs_sil, 4),
        "null_silhouette": round(mu, 4),
        "sil_z": round(z_sil, 2),
        "sil_p": round(p_sil, 4),
        "pc1_ashman_d": ash_d,
        "same_leaf_rv_match": same_m,
        "same_leaf_rv_total": same_t,
        "same_leaf_rv_pct": round(100.0 * same_m / max(1, same_t), 1),
        "diff_leaf_pct": round(100.0 * diff_m / max(1, diff_t), 1),
        "rv_fisher_or": round(float(orr), 2) if math.isfinite(orr) else "Infinity",
        "rv_fisher_p": float(f"{fp:.4g}"),
        "clusters": {
            "c1": [f for f, c in zip(fols, lab) if c == 1],
            "c2": [f for f, c in zip(fols, lab) if c == 2],
        },
    }


def run_exp1001() -> dict:
    print("=== Exp1001 ([Hole L4-1/L3-2]): Untested Codex Frontiers — Pharma, Astro/Zodiac & Cosmo/Rosettes ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def ms_split(w: str) -> tuple[str, str]:
        p, rem, s = strip_with_rings(w, r1_s, r3_s)
        return (rem if rem else w), f"{p}|{s}"

    ph_all_st, ph_all_wr = defaultdict(list), defaultdict(list)
    ph_p_st, ph_p_wr = defaultdict(list), defaultdict(list)
    az_st, az_wr = defaultdict(list), defaultdict(list)
    co_st, co_wr = defaultdict(list), defaultdict(list)

    for r in lines:
        for t in r.tokens:
            if not re.match(r"^[a-z]+$", t.word):
                continue
            st, wr = ms_split(t.word)
            if r.section == "P":
                ph_all_st[r.folio].append(st)
                ph_all_wr[r.folio].append(wr)
                if r.locus_class == "P":
                    ph_p_st[r.folio].append(st)
                    ph_p_wr[r.folio].append(wr)
            elif r.section in ("A", "Z"):
                az_st[r.folio].append(st)
                az_wr[r.folio].append(wr)
            elif r.section == "C":
                co_st[r.folio].append(st)
                co_wr[r.folio].append(wr)

    ph_all_f = [f for f in sorted(ph_all_st) if len(ph_all_st[f]) >= 40]
    ph_p_f = [f for f in sorted(ph_p_st) if len(ph_p_st[f]) >= 35]
    az_f = [f for f in sorted(az_st) if len(az_st[f]) >= 30]
    co_f = [f for f in sorted(co_st) if len(co_st[f]) >= 30]

    frontiers = [
        audit_frontier("Pharma_All_Text", ph_all_f, ph_all_st, ph_all_wr, seed=1001),
        audit_frontier("Pharma_Prose_Only", ph_p_f, ph_p_st, ph_p_wr, seed=1002),
        audit_frontier("Astro_Zodiac_All", az_f, az_st, az_wr, seed=1003),
        audit_frontier("Cosmo_Rosettes", co_f, co_st, co_wr, seed=1004),
    ]

    for row in frontiers:
        print(
            f"  {row['name']:18s}: n={row['n_folios']:2d} sizes={str(row['cluster_sizes_k2']):8s} "
            f"Sil={row['k2_silhouette']:.3f} (z={row['sil_z']:+5.2f}, p={row['sil_p']:.4f}) AshD={row['pc1_ashman_d']:.2f} "
            f"| SameLeaf={row['same_leaf_rv_match']}/{row['same_leaf_rv_total']} ({row['same_leaf_rv_pct']:5.1f}% vs {row['diff_leaf_pct']:4.1f}%, p={row['rv_fisher_p']})"
        )

    out = {
        "experiment": "Exp1001_Untested_Codex_Frontiers_Pharma_Astro_Rosettes_Bifolium_Mode_Audit",
        "frontiers": frontiers,
        "plaintext_words_claimed": 0,
    }
    res_path = ROOT / "results/exp1001_untested_codex_frontiers_pharma_astro_rosettes_bifolium_mode_audit.json"
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {res_path}")
    return out


if __name__ == "__main__":
    run_exp1001()
