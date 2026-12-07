#!/usr/bin/env python3
"""
Exp1019 (Layer-4 Pivot — Left Prefix Dial 18 Within-Paragraph Topic Clusters):
Dissecting Pure Within-Folio Paragraph-Level Prefix Competition & Burstiness in Stars (292 Paragraphs).

Research Question:
  Exp1016-Exp1017 proved that the Left Prefix Dial (18 prefixes) drives within-paragraph wrapper
  coherence (SamePara OR=1.37, p=2.0e-5) and Stars 25-leaf Topic MI (1.44x Suffix), while being
  91.9%-96.2% independent of Suffix.
  Here we isolate PURE within-folio paragraph-to-paragraph prefix variation across all Stars
  paragraphs (controlling 100% for folio/bifolium mode by demeaning each folio!):
    1. Which of the 18 prefixes are genuinely bursty/clustered across paragraphs WITHIN the same
       folio (Fano dispersion > 1, tested against 200x within-folio token shuffles)?
    2. What is the within-folio demeaned 18 x 18 prefix correlation matrix (which prefixes
       co-occur in the same paragraph vs mutually trade off across paragraphs on the same page)?
    3. Does this 18 x 18 within-folio paragraph prefix trade-off matrix replicate blindly from
       Odd paragraphs to Even paragraphs?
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
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings


def run_exp1019() -> dict:
    print("=== Exp1019 (Layer-4 Pivot): Left Prefix Dial (18) Within-Paragraph Topic Clusters (Stars) ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    pref_list = sorted(list(r1_set), key=lambda x: (x == "", x))  # 18 prefixes (incl. '')
    p_idx = {p: i for i, p in enumerate(pref_list)}

    # Group Stars tokens by paragraph (keeping paragraphs with >= 12 tokens)
    paras = []
    cur_para = None
    for r in lines:
        if r.locus_class != "P" or r.section != "S":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.is_para_start_line or cur_para is None or cur_para["folio"] != r.folio:
            if cur_para is not None:
                paras.append(cur_para)
            cur_para = {"folio": r.folio, "prefs": []}
        for w in ws:
            p, _, _ = strip_with_rings(w, r1_s, r3_s)
            cur_para["prefs"].append(p if p in p_idx else "")
    if cur_para is not None:
        paras.append(cur_para)

    valid_paras = [pr for pr in paras if len(pr["prefs"]) >= 12]
    n_p = len(valid_paras)

    # Build raw (n_p x 18) rate matrix + within-folio demeaned matrix
    by_fol = defaultdict(list)
    for i, pr in enumerate(valid_paras):
        by_fol[pr["folio"]].append(i)

    X = np.zeros((n_p, len(pref_list)), dtype=float)
    C_raw = np.zeros((n_p, len(pref_list)), dtype=int)
    for i, pr in enumerate(valid_paras):
        cnt = Counter(pr["prefs"])
        tot = len(pr["prefs"])
        for p, v in cnt.items():
            X[i, p_idx[p]] = v / tot
            C_raw[i, p_idx[p]] = v

    X_dm = X.copy()
    for fol, idxs in by_fol.items():
        if len(idxs) >= 2:
            X_dm[idxs] -= X[idxs].mean(axis=0, keepdims=True)
        else:
            X_dm[idxs] = 0.0

    # 1. Within-folio paragraph overdispersion (variance of demeaned rates vs 200x within-folio token shuffle)
    obs_var = X_dm.var(axis=0)
    rng = np.random.default_rng(1019)
    null_vars = np.zeros((200, len(pref_list)), dtype=float)
    for it in range(200):
        Xn = np.zeros_like(X)
        for fol, idxs in by_fol.items():
            pool = [p for idx in idxs for p in valid_paras[idx]["prefs"]]
            rng.shuffle(pool)
            pos = 0
            for idx in idxs:
                L = len(valid_paras[idx]["prefs"])
                sub = pool[pos : pos + L]
                pos += L
                cnt = Counter(sub)
                for p, v in cnt.items():
                    Xn[idx, p_idx[p]] = v / L
            if len(idxs) >= 2:
                Xn[idxs] -= Xn[idxs].mean(axis=0, keepdims=True)
            else:
                Xn[idxs] = 0.0
        null_vars[it] = Xn.var(axis=0)

    pref_stats = []
    for j, p in enumerate(pref_list):
        nm = float(null_vars[:, j].mean())
        ns = max(float(null_vars[:, j].std()), 1e-12)
        ratio = float(obs_var[j] / max(nm, 1e-12))
        z = float((obs_var[j] - nm) / ns)
        pv = float((1 + np.sum(null_vars[:, j] >= obs_var[j])) / 201.0)
        pref_stats.append({
            "prefix": p if p else "BARE",
            "total_count": int(C_raw[:, j].sum()),
            "mean_pct": round(100.0 * float(X[:, j].mean()), 2),
            "within_folio_var_ratio": round(ratio, 3),
            "perm_z": round(z, 2),
            "perm_p": round(pv, 4),
        })
    pref_stats.sort(key=lambda x: -x["within_folio_var_ratio"])

    # 2. Blind Odd-vs-Even paragraph replication of the 18x18 demeaned correlation matrix
    def corr_upper(mat):
        # Use active prefixes with total_count >= 50
        active = [j for j in range(len(pref_list)) if C_raw[:, j].sum() >= 50]
        sub = mat[:, active]
        cm = np.corrcoef(sub.T)
        cm = np.nan_to_num(cm, 0.0)
        tri = cm[np.triu_indices(len(active), k=1)]
        return cm, tri, active

    cm_all, _, active_idx = corr_upper(X_dm)
    _, tri_odd, _ = corr_upper(X_dm[0::2])
    _, tri_even, _ = corr_upper(X_dm[1::2])
    oe_r, oe_p = spearmanr(tri_odd, tri_even)

    # Top negative (mutually exclusive across paragraphs!) & positive pairs
    act_names = [pref_list[j] if pref_list[j] else "BARE" for j in active_idx]
    pair_corrs = []
    for a in range(len(active_idx)):
        for b in range(a + 1, len(active_idx)):
            pair_corrs.append({
                "pair": f"{act_names[a]} <-> {act_names[b]}",
                "r_within_folio": round(float(cm_all[a, b]), 3),
            })
    pair_corrs.sort(key=lambda x: x["r_within_folio"])

    # Ward K=3 clustering of active prefixes on correlation distance
    dist_m = np.clip(1.0 - cm_all, 0.0, 2.0)
    dist_m = 0.5 * (dist_m + dist_m.T)
    np.fill_diagonal(dist_m, 0.0)
    from scipy.spatial.distance import squareform
    Z = linkage(squareform(dist_m), method="ward")
    labs = fcluster(Z, t=3, criterion="maxclust")
    clusters = defaultdict(list)
    for nm, lb in zip(act_names, labs):
        clusters[f"PCluster_{lb}"].append(nm)

    n_sig_bursty = sum(1 for x in pref_stats if x["perm_p"] < 0.05)
    print(f"  Stars Paragraphs (>=12 tok): N={n_p} | Sig Bursty Prefixes (p<0.05): {n_sig_bursty}/18")
    print("  Top-6 Within-Folio Paragraph-Bursty Prefixes:")
    for x in pref_stats[:6]:
        print(f"    {x['prefix']:6s} (n={x['total_count']:4d}, {x['mean_pct']:5.2f}%): VarRatio={x['within_folio_var_ratio']:.3f}x | z={x['perm_z']:+5.2f} | p={x['perm_p']:.4f}")
    print(f"  Blind Odd->Even 18x18 Demeaned Para-Prefix Correlation Matrix: r={oe_r:+.3f} (p={oe_p:.3e}, n_pairs={len(tri_odd)})")
    print(f"  Top-5 Mutually Trading-Off Pairs: {pair_corrs[:5]}")
    print(f"  Top-5 Co-Occurring Pairs        : {pair_corrs[-5:][::-1]}")
    print(f"  K=3 Prefix Paragraph Guilds     : {dict(clusters)}")

    out = {
        "experiment": "Exp1019_Left_Prefix_Dial_18_Within_Paragraph_Topic_Clusters_Stars",
        "n_stars_paragraphs": n_p,
        "n_sig_bursty_prefixes_p05": n_sig_bursty,
        "prefix_burstiness_ranked": pref_stats,
        "blind_odd_even_corr_matrix": {
            "n_active_prefixes": len(active_idx),
            "n_pairs": len(tri_odd),
            "spearman_r": round(float(oe_r), 4),
            "p_value": float(f"{oe_p:.3e}"),
        },
        "top5_tradeoff_pairs": pair_corrs[:5],
        "top5_cooccurring_pairs": pair_corrs[-5:][::-1],
        "k3_prefix_guilds": dict(clusters),
        "plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp1019_left_prefix_dial_18_within_paragraph_topic_clusters_stars.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    return out


if __name__ == "__main__":
    run_exp1019()
