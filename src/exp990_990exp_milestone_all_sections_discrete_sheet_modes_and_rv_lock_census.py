#!/usr/bin/env python3
"""
Exp990 ([990-Experiment Milestone — Hole L4-1]): Codex-Wide Census of Discrete
Sheet Modes (K=2 Silhouette, Ashman's D & Same-Leaf R/V Lock) Across All MS 408
Prose Sections vs Matched European Controls
================================================================================
Exp988 discovered that MS 408 Stars' 25 leaves split into sharp K=2 discrete
modes (Sil=0.191, z=+15.30, Ashman D=4.479) with 12/12 (100.0%) Same-Leaf R/V
concordance (Fisher p=0.00043).

Is this sheet-locked discrete bimodality unique to Stars, or does it appear in
Balneo, Herbal-B, Herbal-A, and matched Latin controls (Celsus, Macer)?
We apply the EXACT unified Exp988 protocol (Top-50 stems + Top-30 wrappers ->
z-scored Ward cosine K=2 -> 200x feature-perm Silhouette z/p, PC1 Ashman's D,
and Same-Leaf R/V vs Diff-Leaf Fisher exact test) across all 4 major prose
sections plus 2 matched 25-leaf European controls.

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
from exp978_three_part_word_entropy_decomposition_prefix_stem_suffix_vs_latin import (
    LAT_PREFS,
    LAT_SUFS,
    split_affixes,
)
from exp988_stars_25leaves_unified_mode_discrete_clusters_vs_continuous_gradient import (
    ashman_d_1d,
    silhouette_score_dist,
)


def audit_section_modes(
    name: str,
    fols: list[str],
    fol_st: dict[str, list[str]],
    fol_wr: dict[str, list[str]],
    leaf_fn,
    seed: int,
    n_perm: int = 200,
) -> dict:
    tot_s = Counter(w for f in fols for w in fol_st[f])
    tot_w = Counter(w for f in fols for w in fol_wr[f])
    top50_s = [w for w, _ in tot_s.most_common(50)]
    top30_w = [w for w, _ in tot_w.most_common(30)]

    rows = []
    for f in fols:
        ns, nw = max(1, len(fol_st[f])), max(1, len(fol_wr[f]))
        cs, cw = Counter(fol_st[f]), Counter(fol_wr[f])
        rows.append([cs[k] / ns for k in top50_s] + [cw[k] / nw for k in top30_w])
    X = np.array(rows, dtype=float)
    X = X - X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    sd[sd < 1e-9] = 1.0
    X = X / sd

    D_cos = squareform(pdist(X, metric="cosine"))
    Z = linkage(pdist(X, metric="euclidean"), method="ward")
    lab = fcluster(Z, 2, criterion="maxclust")
    obs_sil = silhouette_score_dist(D_cos, lab)

    rng = np.random.default_rng(seed)
    null_sils = []
    for _ in range(n_perm):
        Xp = X.copy()
        for c in range(Xp.shape[1]):
            rng.shuffle(Xp[:, c])
        Dp = squareform(pdist(Xp, metric="cosine"))
        Zp = linkage(pdist(Xp, metric="euclidean"), method="ward")
        lp = fcluster(Zp, 2, criterion="maxclust")
        null_sils.append(silhouette_score_dist(Dp, lp))

    mu = float(np.mean(null_sils))
    sd_n = max(float(np.std(null_sils)), 1e-6)
    z_sil = (obs_sil - mu) / sd_n
    p_sil = (sum(1 for v in null_sils if v >= obs_sil) + 1) / (n_perm + 1)

    U, S, _ = np.linalg.svd(X, full_matrices=False)
    pc1 = U[:, 0] * S[0]
    ash_d, _, _ = ashman_d_1d(pc1)

    # Same-Leaf R/V concordance
    same_m, same_t, diff_m, diff_t = 0, 0, 0, 0
    for i in range(len(fols)):
        for j in range(i + 1, len(fols)):
            is_same_c = (lab[i] == lab[j])
            if leaf_fn(fols[i]) == leaf_fn(fols[j]):
                same_t += 1
                if is_same_c:
                    same_m += 1
            else:
                diff_t += 1
                if is_same_c:
                    diff_m += 1

    if same_t > 0 and diff_t > 0:
        orr, fp = fisher_exact([[same_m, same_t - same_m], [diff_m, diff_t - diff_m]], alternative="greater")
    else:
        orr, fp = 1.0, 1.0

    c_sizes = sorted([int(np.sum(lab == c)) for c in np.unique(lab)], reverse=True)
    return {
        "name": name,
        "n_folios": len(fols),
        "cluster_sizes_k2": c_sizes,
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
    }


def run_exp990() -> dict:
    print("=== Exp990 ([990-Exp Milestone — Hole L4-1]): All-Sections Discrete Sheet Modes & R/V Lock Census ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def ms_split(w: str) -> tuple[str, str]:
        p, rem, s = strip_with_rings(w, r1_s, r3_s)
        return (rem if rem else w), f"{p}|{s}"

    sec_st = defaultdict(lambda: defaultdict(list))
    sec_wr = defaultdict(lambda: defaultdict(list))
    for r in lines:
        if r.locus_class != "P":
            continue
        key = None
        if r.section == "S":
            key = "MS408_Stars"
        elif r.section == "B":
            key = "MS408_Balneo"
        elif r.section == "H" and r.language == "B":
            key = "MS408_Herbal_B"
        elif r.section == "H" and r.language == "A":
            key = "MS408_Herbal_A"
        if not key:
            continue
        for t in r.tokens:
            if re.match(r"^[a-z]+$", t.word):
                st, wr = ms_split(t.word)
                sec_st[key][r.folio].append(st)
                sec_wr[key][r.folio].append(wr)

    results = []
    for idx, (sec_name, min_tok) in enumerate([
        ("MS408_Stars", 100),
        ("MS408_Balneo", 80),
        ("MS408_Herbal_B", 60),
        ("MS408_Herbal_A", 50),
    ]):
        fols = [f for f in sorted(sec_st[sec_name]) if len(sec_st[sec_name][f]) >= min_tok]
        if sec_name == "MS408_Stars":
            fols = fols[:25]
        res = audit_section_modes(
            sec_name, fols, sec_st[sec_name], sec_wr[sec_name],
            leaf_fn=lambda f: f[:-1], seed=990 + idx * 10
        )
        results.append(res)

    # Matched 25-leaf European controls (consecutive pairs = synthetic R/V leaves)
    celsus = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").lower())[:10000]
    med = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    macer = [w.lower() for w in med["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if re.match(r"^[a-zA-Z]+$", w)][:10000]

    for idx, (cname, ws) in enumerate([("Ctrl_Celsus_25", celsus), ("Ctrl_Macer_25", macer)]):
        fst, fwr = {}, {}
        fols = []
        for k in range(25):
            fn = f"L{k // 2:02d}{'r' if k % 2 == 0 else 'v'}"
            fols.append(fn)
            chunk = ws[k * 400 : (k + 1) * 400]
            sts, wrs = [], []
            for w in chunk:
                p, st, s = split_affixes(w, LAT_PREFS, LAT_SUFS)
                sts.append(st)
                wrs.append(f"{p}|{s}")
            fst[fn] = sts
            fwr[fn] = wrs
        res = audit_section_modes(
            cname, fols, fst, fwr, leaf_fn=lambda f: f[:-1], seed=9950 + idx * 10
        )
        results.append(res)

    for r in results:
        print(
            f"  {r['name']:18s}: n={r['n_folios']:2d} sizes={str(r['cluster_sizes_k2']):8s} "
            f"Sil={r['k2_silhouette']:.3f} (z={r['sil_z']:+5.2f}, p={r['sil_p']:.4f}) "
            f"AshD={r['pc1_ashman_d']:.2f} | RV={r['same_leaf_rv_match']}/{r['same_leaf_rv_total']} "
            f"({r['same_leaf_rv_pct']:5.1f}% vs {r['diff_leaf_pct']:4.1f}%, p={r['rv_fisher_p']})"
        )

    out = {
        "experiment": "Exp990_990Exp_Milestone_All_Sections_Discrete_Sheet_Modes_and_RV_Lock_Census",
        "sections_and_controls": results,
        "plaintext_words_claimed": 0,
    }
    res_path = ROOT / "results/exp990_990exp_milestone_all_sections_discrete_sheet_modes_and_rv_lock_census.json"
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {res_path}")
    return out


if __name__ == "__main__":
    run_exp990()
