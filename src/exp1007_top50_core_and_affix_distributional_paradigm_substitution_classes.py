#!/usr/bin/env python3
"""
Exp1007 ([Layer-4 Breakthrough Phase]): Distributional Substitution Classes
(Paradigm Table / Attribute-Value Candidates) of MS 408's Top-50 Core Stems
& Top-25 Circumfix Wrappers
===========================================================================
MS 408 stores 73%-94% of its folio/sheet information in its closed Top-50
core stems and circumfix wrappers (Exp982/984), NOT in rare open-class nouns.

Here we extract the internal PARADIGM TABLE (Attribute-Value structure) of
the Top-50 Core Stems and Top-25 Wrappers:
  1. Build each Top-50 stem's full distributional signature:
     - Left-neighbor profile (Top-25 preceding stems)
     - Right-neighbor profile (Top-25 following stems)
     - 5-bin line-slot profile (W_0, Early, Mid, Late, W_last) + Line-0 rate
     - Section & Stars Mode-1/Mode-2 occupancy profile
  2. Sweep K=3..9 (Ward hierarchical clustering on distributional vectors)
     against 200x feature-permuted null to identify the natural number of
     distributional substitution classes (Attributes) K*.
  3. Mutual Exclusivity Acid Test (Attribute-Value Criterion):
     If members of the same class are alternative VALUES of one ATTRIBUTE
     (e.g., Hot vs Cold, Grade 1 vs 2 vs 3), they share the same syntactic
     context YET mutually repel each other adjacently (Within-Class Bigram
     PMI < Cross-Class Bigram PMI!).
  4. Export the complete Paradigm Table of K* Stem Classes + Top-25 Wrapper
     Classes for direct downstream template mapping in Exp1008.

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
from scipy.stats import mannwhitneyu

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
    silhouette_score_dist,
)


def slot5(i: int, n: int) -> int:
    if n <= 1:
        return 0
    if i == 0:
        return 0
    if i == n - 1:
        return 4
    rel = i / (n - 1)
    if rel < 0.35:
        return 1
    if rel < 0.65:
        return 2
    return 3


def run_exp1007() -> dict:
    print("=== Exp1007 ([Layer-4 Pivot]): Distributional Paradigm Substitution Classes (Top-50 Core & Top-25 Wrappers) ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def ms_split(w: str) -> tuple[str, str]:
        p, rem, s = strip_with_rings(w, r1_s, r3_s)
        return (rem if rem else w), f"{p}|{s}"

    r988 = json.loads((ROOT / "results/exp988_stars_25leaves_unified_mode_discrete_clusters_vs_continuous_gradient.json").read_text(encoding="utf-8"))
    stars_m1 = set(r988["k2_clusters"]["cluster_1_folios"])
    stars_m2 = set(r988["k2_clusters"]["cluster_2_folios"])

    # Parse all prose lines into stem & wrapper sequences
    prose_lines = []
    st_cnt, wr_cnt = Counter(), Counter()
    for r in lines:
        if r.locus_class != "P":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        sts, wrs = [], []
        for w in ws:
            st, wr = ms_split(w)
            sts.append(st)
            wrs.append(wr)
            st_cnt[st] += 1
            wr_cnt[wr] += 1
        prose_lines.append((r.folio, r.section, r.language, r.is_para_start_line, sts, wrs))

    top50 = [w for w, _ in st_cnt.most_common(50)]
    top25_ctx = top50[:25]
    top25_w = [w for w, _ in wr_cnt.most_common(25)]
    top50_set = set(top50)
    top25_w_set = set(top25_w)

    # Collect context counts & adjacent bigram counts for Top-50 stems
    left_c = {s: Counter() for s in top50}
    right_c = {s: Counter() for s in top50}
    slot_c = {s: np.zeros(5, dtype=float) for s in top50}
    l0_c = Counter()
    sec_c = {s: Counter() for s in top50}
    m_c = {s: [0, 0] for s in top50}
    pos_sum = Counter()
    tok_tot = Counter()
    adj_bg = Counter()
    tot_adj = 0

    for fol, sec, lang, is_l0, sts, wrs in prose_lines:
        n = len(sts)
        for i, s in enumerate(sts):
            if s in top50_set:
                tok_tot[s] += 1
                pos_sum[s] += (i / max(1, n - 1)) if n > 1 else 0.5
                slot_c[s][slot5(i, n)] += 1.0
                if is_l0:
                    l0_c[s] += 1
                sec_c[s][sec] += 1
                if fol in stars_m1:
                    m_c[s][0] += 1
                elif fol in stars_m2:
                    m_c[s][1] += 1
                if i > 0:
                    left_c[s][sts[i - 1]] += 1
                else:
                    left_c[s]["<BOS>"] += 1
                if i + 1 < n:
                    right_c[s][sts[i + 1]] += 1
                else:
                    right_c[s]["<EOS>"] += 1
            if i + 1 < n:
                tot_adj += 1
                if s in top50_set and sts[i + 1] in top50_set:
                    adj_bg[(s, sts[i + 1])] += 1

    # Build distributional feature matrix for Top-50 stems
    ctx_keys = ["<BOS>"] + top25_ctx
    r_keys = ["<EOS>"] + top25_ctx
    secs = ["H", "P", "B", "S"]
    X_rows = []
    for s in top50:
        nt = max(1, tok_tot[s])
        lv = [left_c[s][k] / nt for k in ctx_keys]
        rv = [right_c[s][k] / nt for k in r_keys]
        sv = (slot_c[s] / nt).tolist()
        l0v = [l0_c[s] / nt]
        secv = [sec_c[s][k] / nt for k in secs]
        X_rows.append(lv + rv + sv + l0v + secv)
    X = np.array(X_rows, dtype=float)
    X_z = (X - X.mean(axis=0, keepdims=True)) / np.maximum(X.std(axis=0, keepdims=True), 1e-9)

    D_cos = squareform(pdist(X_z, metric="cosine"))
    Z = linkage(pdist(X_z, metric="euclidean"), method="ward")

    # Sweep K=3..8 vs 200x feature-permuted null
    rng = np.random.default_rng(1007)
    sweep = []
    best_k = 5
    best_z = -999.0
    for k in range(3, 9):
        lab = fcluster(Z, k, criterion="maxclust")
        obs_s = silhouette_score_dist(D_cos, lab)
        nulls = []
        for _ in range(150):
            Xp = X_z.copy()
            for c in range(Xp.shape[1]):
                rng.shuffle(Xp[:, c])
            Dp = squareform(pdist(Xp, metric="cosine"))
            lp = fcluster(linkage(pdist(Xp, metric="euclidean"), method="ward"), k, criterion="maxclust")
            nulls.append(silhouette_score_dist(Dp, lp))
        mu, sd = float(np.mean(nulls)), max(float(np.std(nulls)), 1e-6)
        zv = (obs_s - mu) / sd
        pv = (sum(1 for v in nulls if v >= obs_s) + 1) / 151.0
        sweep.append({"k": k, "obs_sil": round(obs_s, 4), "null_sil": round(mu, 4), "z": round(zv, 2), "p": round(pv, 4)})
        if zv > best_z:
            best_z = zv
            best_k = k

    lab_star = fcluster(Z, best_k, criterion="maxclust")
    stem_to_class = {s: int(c) for s, c in zip(top50, lab_star)}

    # Mutual Exclusivity Acid Test: Within-Class Adjacent PMI vs Cross-Class Adjacent PMI
    all_tok_n = sum(st_cnt.values())
    within_pmis, cross_pmis = [], []
    within_cos, cross_cos = [], []
    for i, a in enumerate(top50):
        for j, b in enumerate(top50):
            if i == j:
                continue
            pa = st_cnt[a] / all_tok_n
            pb = st_cnt[b] / all_tok_n
            pab = (adj_bg[(a, b)] + 0.25) / (tot_adj + 0.25 * 2500)
            pmi = math.log2(pab / max(pa * pb, 1e-12))
            cos_ab = 1.0 - D_cos[i, j]
            if stem_to_class[a] == stem_to_class[b]:
                within_pmis.append(pmi)
                within_cos.append(cos_ab)
            else:
                cross_pmis.append(pmi)
                cross_cos.append(cos_ab)

    _, p_excl = mannwhitneyu(within_pmis, cross_pmis, alternative="less")
    _, p_ctx = mannwhitneyu(within_cos, cross_cos, alternative="greater")

    # Build Paradigm Table summary sorted by mean line slot
    classes = []
    for cid in range(1, best_k + 1):
        members = [s for s in top50 if stem_to_class[s] == cid]
        tot_m = sum(tok_tot[s] for s in members)
        mean_slot = float(sum(pos_sum[s] for s in members) / max(1, tot_m))
        w0_pct = 100.0 * float(sum(slot_c[s][0] for s in members) / max(1, tot_m))
        wlast_pct = 100.0 * float(sum(slot_c[s][4] for s in members) / max(1, tot_m))
        l0_pct = 100.0 * float(sum(l0_c[s] for s in members) / max(1, tot_m))
        m1_tot = sum(m_c[s][0] for s in members)
        m2_tot = sum(m_c[s][1] for s in members)
        m2_share = 100.0 * m2_tot / max(1, m1_tot + m2_tot)
        # Within-class mean PMI
        wp = []
        for a in members:
            for b in members:
                if a == b:
                    continue
                pa, pb = st_cnt[a] / all_tok_n, st_cnt[b] / all_tok_n
                pab = (adj_bg[(a, b)] + 0.25) / (tot_adj + 0.25 * 2500)
                wp.append(math.log2(pab / max(pa * pb, 1e-12)))
        classes.append({
            "raw_id": cid,
            "n_members": len(members),
            "token_share_pct": round(100.0 * tot_m / all_tok_n, 2),
            "mean_line_slot": round(mean_slot, 3),
            "w0_pct": round(w0_pct, 1),
            "wlast_pct": round(wlast_pct, 1),
            "line0_pct": round(l0_pct, 1),
            "stars_mode2_share_pct": round(m2_share, 1),
            "within_class_mean_pmi": round(float(np.mean(wp)), 3) if wp else 0.0,
            "members": members,
        })
    classes.sort(key=lambda x: x["mean_line_slot"])
    for new_i, cl in enumerate(classes, 1):
        cl["class_id"] = f"C{new_i}"
        for s in cl["members"]:
            stem_to_class[s] = cl["class_id"]

    # Also cluster Top-25 Wrappers by slot + section + neighbor profile (K=4)
    w_slot = {w: np.zeros(5, dtype=float) for w in top25_w}
    w_sec = {w: Counter() for w in top25_w}
    w_tot = Counter()
    for fol, sec, lang, is_l0, sts, wrs in prose_lines:
        n = len(wrs)
        for i, wr in enumerate(wrs):
            if wr in top25_w_set:
                w_tot[wr] += 1
                w_slot[wr][slot5(i, n)] += 1.0
                w_sec[wr][sec] += 1
    Xw = np.array([(w_slot[w] / max(1, w_tot[w])).tolist() + [w_sec[w][k] / max(1, w_tot[w]) for k in secs] for w in top25_w], dtype=float)
    Xw_z = (Xw - Xw.mean(axis=0, keepdims=True)) / np.maximum(Xw.std(axis=0, keepdims=True), 1e-9)
    w_lab = fcluster(linkage(pdist(Xw_z, metric="euclidean"), method="ward"), 4, criterion="maxclust")
    wrap_classes = []
    for cid in range(1, 5):
        ms = [w for w, c in zip(top25_w, w_lab) if int(c) == cid]
        wt = sum(w_tot[w] for w in ms)
        w0p = 100.0 * sum(w_slot[w][0] for w in ms) / max(1, wt)
        wlp = 100.0 * sum(w_slot[w][4] for w in ms) / max(1, wt)
        wrap_classes.append({"class_id": f"W{cid}", "n_members": len(ms), "w0_pct": round(w0p, 1), "wlast_pct": round(wlp, 1), "members": ms})

    print(f"  Optimal K*={best_k} (Sil z={best_z:+.2f}) | Sweep: {[(x['k'], x['obs_sil'], x['z']) for x in sweep]}")
    print(f"  Substitution Acid Test: Context Cos Within={np.mean(within_cos):+.3f} vs Cross={np.mean(cross_cos):+.3f} (MW p={p_ctx:.4g})")
    print(f"  Mutual Exclusivity    : Adj PMI Within={np.mean(within_pmis):+.3f} vs Cross={np.mean(cross_pmis):+.3f} (MW p={p_excl:.4g})")
    for cl in classes:
        print(
            f"    {cl['class_id']} (n={cl['n_members']:2d}, {cl['token_share_pct']:5.1f}%): slot={cl['mean_line_slot']:.3f} "
            f"W0={cl['w0_pct']:4.1f}% Wlast={cl['wlast_pct']:4.1f}% L0={cl['line0_pct']:4.1f}% "
            f"InPMI={cl['within_class_mean_pmi']:+.2f} | {cl['members'][:7]}"
        )

    out = {
        "experiment": "Exp1007_Top50_Core_and_Affix_Distributional_Paradigm_Substitution_Classes",
        "k_sweep": sweep,
        "optimal_k": best_k,
        "optimal_sil_z": round(best_z, 2),
        "substitution_acid_test": {
            "within_context_cos": round(float(np.mean(within_cos)), 4),
            "cross_context_cos": round(float(np.mean(cross_cos)), 4),
            "context_mw_p": float(f"{p_ctx:.4g}"),
            "within_adj_pmi": round(float(np.mean(within_pmis)), 4),
            "cross_adj_pmi": round(float(np.mean(cross_pmis)), 4),
            "exclusivity_mw_p": float(f"{p_excl:.4g}"),
            "delta_pmi_cross_minus_within": round(float(np.mean(cross_pmis) - np.mean(within_pmis)), 4),
        },
        "stem_paradigm_classes": classes,
        "stem_to_class": stem_to_class,
        "wrapper_paradigm_classes": wrap_classes,
        "plaintext_words_claimed": 0,
    }
    res_path = ROOT / "results/exp1007_top50_core_and_affix_distributional_paradigm_substitution_classes.json"
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {res_path}")
    return out


if __name__ == "__main__":
    run_exp1007()
