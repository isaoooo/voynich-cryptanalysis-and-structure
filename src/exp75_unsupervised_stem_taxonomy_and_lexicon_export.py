#!/usr/bin/env python3
"""
Experiment 75: Model-Free Multi-Feature Stem Vector Taxonomy (`K = 2..10` GMM/BIC & Silhouette)
and Open Machine-Readable Lexicon Export (`data/ms408_stem_role_lexicon.csv`) (`AI1` `Exp76`, `AI2` #4).

Addresses two key structural questions:
  [75A] Model-Free Stem Vector Taxonomy (`K = 2..10` Without Pre-Fixing `K = 5` or `K = 6`):
    - Represents every peeled `@P` stem (`count >= 10`) as a standardized `8-D` distributional and
      morphological vector (`mean_rel_pos, sd_rel_pos, p0_rate, end_rate, left_ctx_norm_H,
      right_ctx_norm_H, suffix_H_bits, stem_char_len`).
    - Deliberately withholds four external codicological/layout modalities (`@L` diagram-label share,
      `@R/@C` circular-ring share, thematic section Herfindahl concentration, and Currier `B` share).
    - Sweeps `K = 2..10` using Diagonal Gaussian Mixture EM (`BIC` & `AIC`) and K-Means (`Silhouette`
      & `50x` subsample Adjusted Rand Index stability), then tests out-of-view external separation
      on the withheld modalities via Kruskal-Wallis `H` and Spearman rank tests.

  [75B] Public Machine-Readable Stem-Role Lexicon (`data/ms408_stem_role_lexicon.csv`):
    - Exports all peeled `@P` stems (`count >= 5`) with their continuous positional moments,
      5-zone quantile role (`R0_OPENER..R4_CLOSER`), BIC-optimal unsupervised GMM cluster ID,
      affix paradigm entropy, Currier `A/B` split, scribe dispersion, `@L` & `@R/@C` counts,
      dominant illustration section, and top surface wordforms.
"""
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import kruskal, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp23_canonical_stem_peeling_and_reanalysis import learn_unsupervised_commutation_peeler


def _shannon_bits(cnt: Counter) -> float:
    tot = sum(cnt.values())
    if tot <= 1 or len(cnt) <= 1:
        return 0.0
    val = -sum((v / tot) * math.log2(v / tot) for v in cnt.values() if v > 0)
    return float(val) if val > 1e-12 else 0.0


def _adjusted_rand_index(a: np.ndarray, b: np.ndarray) -> float:
    n = len(a)
    if n < 2:
        return 0.0
    ca = np.unique(a, return_inverse=True)[1]
    cb = np.unique(b, return_inverse=True)[1]
    ka, kb = int(ca.max()) + 1, int(cb.max()) + 1
    tab = np.zeros((ka, kb), dtype=np.float64)
    for i in range(n):
        tab[ca[i], cb[i]] += 1.0
    sum_comb = float(np.sum(tab * (tab - 1.0) / 2.0))
    sa = float(np.sum(tab.sum(axis=1) * (tab.sum(axis=1) - 1.0) / 2.0))
    sb = float(np.sum(tab.sum(axis=0) * (tab.sum(axis=0) - 1.0) / 2.0))
    tot_pairs = n * (n - 1.0) / 2.0
    expected = (sa * sb) / max(tot_pairs, 1.0)
    max_idx = 0.5 * (sa + sb)
    denom = max_idx - expected
    return float((sum_comb - expected) / denom) if abs(denom) > 1e-12 else 0.0


def _fit_diag_gmm(X: np.ndarray, K: int, n_restarts: int = 25, max_iter: int = 120, seed: int = 7501) -> tuple[np.ndarray, float, float, float]:
    """Fits a K-component Diagonal Gaussian Mixture Model via EM and returns (labels, logL, BIC, AIC)."""
    rng = np.random.default_rng(seed + K * 97)
    N, D = X.shape
    best_ll = -np.inf
    best_labels = np.zeros(N, dtype=np.int64)

    for _ in range(n_restarts):
        # k-means++ style initialization
        centers = np.empty((K, D), dtype=np.float64)
        centers[0] = X[rng.integers(0, N)]
        for k in range(1, K):
            d2 = np.min(np.sum((X[:, None, :] - centers[None, :k, :]) ** 2, axis=2), axis=1)
            probs = d2 / max(float(np.sum(d2)), 1e-12)
            centers[k] = X[rng.choice(N, p=probs)]

        means = centers.copy()
        vars_ = np.ones((K, D), dtype=np.float64)
        weights = np.full(K, 1.0 / K, dtype=np.float64)
        prev_ll = -np.inf

        for _it in range(max_iter):
            log_prob = np.empty((N, K), dtype=np.float64)
            for k in range(K):
                v = np.maximum(vars_[k], 0.04)
                diff = X - means[k]
                log_prob[:, k] = (
                    math.log(max(weights[k], 1e-12))
                    - 0.5 * float(np.sum(np.log(2.0 * math.pi * v)))
                    - 0.5 * np.sum((diff * diff) / v, axis=1)
                )
            mmax = np.max(log_prob, axis=1, keepdims=True)
            ll_vec = mmax[:, 0] + np.log(np.sum(np.exp(log_prob - mmax), axis=1))
            ll = float(np.sum(ll_vec))

            resp = np.exp(log_prob - ll_vec[:, None])
            nk = np.maximum(np.sum(resp, axis=0), 1e-8)
            weights = nk / N
            means = (resp.T @ X) / nk[:, None]
            for k in range(K):
                diff = X - means[k]
                vars_[k] = np.maximum((resp[:, k] @ (diff * diff)) / nk[k], 0.04)

            if abs(ll - prev_ll) < 1e-5:
                break
            prev_ll = ll

        if ll > best_ll:
            best_ll = ll
            best_labels = np.argmax(resp, axis=1)

    # Free parameters in K-component diagonal GMM: (K - 1) weights + K*D means + K*D variances
    n_params = (K - 1) + 2 * K * D
    bic = -2.0 * best_ll + n_params * math.log(N)
    aic = -2.0 * best_ll + 2.0 * n_params
    return best_labels, best_ll, bic, aic


def _kmeans_and_silhouette(X: np.ndarray, K: int, n_restarts: int = 25, seed: int = 7550) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(seed + K * 31)
    N, D = X.shape
    best_inertia = np.inf
    best_lbl = np.zeros(N, dtype=np.int64)

    for _ in range(n_restarts):
        centers = np.empty((K, D), dtype=np.float64)
        centers[0] = X[rng.integers(0, N)]
        for k in range(1, K):
            d2 = np.min(np.sum((X[:, None, :] - centers[None, :k, :]) ** 2, axis=2), axis=1)
            probs = d2 / max(float(np.sum(d2)), 1e-12)
            centers[k] = X[rng.choice(N, p=probs)]
        for _ in range(60):
            dist2 = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)
            lbl = np.argmin(dist2, axis=1)
            new_c = centers.copy()
            for k in range(K):
                pts = X[lbl == k]
                if len(pts) > 0:
                    new_c[k] = np.mean(pts, axis=0)
            if np.allclose(new_c, centers):
                break
            centers = new_c
        inertia = float(np.sum((X - centers[lbl]) ** 2))
        if inertia < best_inertia:
            best_inertia = inertia
            best_lbl = lbl

    # Exact Euclidean silhouette score
    dmat = np.sqrt(np.maximum(np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=2), 0.0))
    sil_vals = []
    for i in range(N):
        ci = best_lbl[i]
        same = dmat[i, (best_lbl == ci) & (np.arange(N) != i)]
        a_i = float(np.mean(same)) if len(same) > 0 else 0.0
        b_i = np.inf
        for k in range(K):
            if k == ci:
                continue
            oth = dmat[i, best_lbl == k]
            if len(oth) > 0:
                b_i = min(b_i, float(np.mean(oth)))
        denom = max(a_i, b_i) if np.isfinite(b_i) else 1.0
        sil_vals.append((b_i - a_i) / denom if denom > 0 and np.isfinite(b_i) else 0.0)
    return best_lbl, float(np.mean(sil_vals))


def run_exp75() -> dict:
    print("=" * 72)
    print("EXP 75: MODEL-FREE STEM VECTOR TAXONOMY & OPEN LEXICON CSV EXPORT")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    p_lines = [
        (l.folio, bool(l.is_para_start_line), set(), [t.word for t in l.tokens])
        for l in lines if l.locus_class == "P" and len(l.tokens) >= 2
    ]
    _, peel_fn, _ = learn_unsupervised_commutation_peeler(p_lines)

    # Collect comprehensive stem statistics across @P, @L, and @R/@C
    p_pos = defaultdict(list)
    p_p0 = Counter()
    p_end = Counter()
    p_cnt = Counter()
    left_ctx = defaultdict(Counter)
    right_ctx = defaultdict(Counter)
    sfx_cnt = defaultdict(Counter)
    surf_cnt = defaultdict(Counter)
    lang_cnt = defaultdict(Counter)
    sec_cnt = defaultdict(Counter)
    scribe_cnt = defaultdict(Counter)

    for fol, is_ps, _, ws in p_lines:
        L = len(ws)
        fm = fmeta.get(fol, {})
        lg = fm.get("L", "U")
        sc = fm.get("I", "U")
        hb = fm.get("H", "U")
        stems_line = []
        for idx, w in enumerate(ws):
            st = peel_fn(w, bool(is_ps and idx == 0), idx == L - 1)
            stems_line.append(st)
            if len(st) < 2:
                continue
            p_cnt[st] += 1
            p_pos[st].append(idx / max(L - 1, 1))
            if idx == 0:
                p_p0[st] += 1
            if idx == L - 1:
                p_end[st] += 1
            pos_in_w = w.find(st)
            if pos_in_w >= 0:
                affix_pair = f"{w[:pos_in_w]}+{w[pos_in_w + len(st):]}"
            else:
                affix_pair = "+"
            sfx_cnt[st][affix_pair] += 1
            surf_cnt[st][w] += 1
            if lg in ("A", "B"):
                lang_cnt[st][lg] += 1
            sec_cnt[st][sc] += 1
            if hb in ("1", "2", "3", "4", "5"):
                scribe_cnt[st][hb] += 1

        for idx, st in enumerate(stems_line):
            if len(st) < 2:
                continue
            l_nb = stems_line[idx - 1] if idx > 0 else "<BOS>"
            r_nb = stems_line[idx + 1] if idx < L - 1 else "<EOS>"
            left_ctx[st][l_nb] += 1
            right_ctx[st][r_nb] += 1

    # Held-out non-prose loci (@L labels and @R/@C rings)
    l_cnt = Counter()
    rc_cnt = Counter()
    for l in lines:
        if l.locus_class == "L":
            for t in l.tokens:
                st = peel_fn(t.word, False, False)
                if len(st) >= 2:
                    l_cnt[st] += 1
        elif l.locus_class in ("R", "C"):
            for t in l.tokens:
                st = peel_fn(t.word, False, False)
                if len(st) >= 2:
                    rc_cnt[st] += 1

    # [75A] Model-Free K = 2..10 Clustering on stems with count >= 10
    tax_stems = sorted([st for st, c in p_cnt.items() if c >= 10], key=lambda s: (-p_cnt[s], s))
    feats = []
    ext_label_share = []
    ext_sec_hhi = []
    ext_currier_b = []

    for st in tax_stems:
        c = p_cnt[st]
        pl = p_pos[st]
        norm_div = max(math.log2(c), 1.0)
        feats.append([
            float(np.mean(pl)),
            float(np.std(pl)),
            p_p0[st] / c,
            p_end[st] / c,
            _shannon_bits(left_ctx[st]) / norm_div,
            _shannon_bits(right_ctx[st]) / norm_div,
            _shannon_bits(sfx_cnt[st]),
            float(len(st)),
        ])
        ext_label_share.append(l_cnt[st] / (c + l_cnt[st]))
        tot_s = max(sum(sec_cnt[st].values()), 1)
        ext_sec_hhi.append(sum((v / tot_s) ** 2 for v in sec_cnt[st].values()))
        ab_tot = lang_cnt[st]["A"] + lang_cnt[st]["B"]
        ext_currier_b.append(lang_cnt[st]["B"] / ab_tot if ab_tot > 0 else 0.5)

    X_raw = np.array(feats, dtype=np.float64)
    X_mean = np.mean(X_raw, axis=0)
    X_std = np.maximum(np.std(X_raw, axis=0), 1e-8)
    X = (X_raw - X_mean) / X_std

    ext_label_arr = np.array(ext_label_share, dtype=np.float64)
    ext_hhi_arr = np.array(ext_sec_hhi, dtype=np.float64)
    ext_b_arr = np.array(ext_currier_b, dtype=np.float64)

    sweep_rows = []
    gmm_models = {}
    rng_sub = np.random.default_rng(7599)
    N = len(tax_stems)

    for K in range(2, 11):
        g_lbl, ll, bic, aic = _fit_diag_gmm(X, K=K, n_restarts=25, seed=7501)
        km_lbl, sil = _kmeans_and_silhouette(X, K=K, n_restarts=25, seed=7550)

        # Subsample cluster stability ARI (30 x 80% subsamples vs full fit)
        aris = []
        for b in range(20):
            sub_idx = np.sort(rng_sub.choice(N, size=int(0.8 * N), replace=False))
            sub_lbl, _, _, _ = _fit_diag_gmm(X[sub_idx], K=K, n_restarts=8, max_iter=80, seed=7600 + K * 50 + b)
            aris.append(_adjusted_rand_index(g_lbl[sub_idx], sub_lbl))

        gmm_models[K] = g_lbl
        sweep_rows.append({
            "K": K,
            "gmm_logL": round(ll, 2),
            "gmm_BIC": round(bic, 2),
            "gmm_AIC": round(aic, 2),
            "kmeans_silhouette": round(sil, 4),
            "gmm_subsample_ARI_stability": round(float(np.mean(aris)), 4),
        })

    opt_bic_row = min(sweep_rows, key=lambda r: r["gmm_BIC"])
    opt_K_bic = int(opt_bic_row["K"])
    opt_lbl_raw = gmm_models[opt_K_bic]

    # Re-index optimal GMM clusters monotonically from earliest to latest mean_rel_pos (C0 .. C_{K-1})
    cl_means = {k: float(np.mean(X_raw[opt_lbl_raw == k, 0])) for k in range(opt_K_bic)}
    rank_map = {old_k: new_k for new_k, (old_k, _) in enumerate(sorted(cl_means.items(), key=lambda kv: kv[1]))}
    opt_lbl = np.array([rank_map[int(k)] for k in opt_lbl_raw], dtype=np.int64)

    # Out-of-view external validation on withheld features
    groups_lbl = [ext_label_arr[opt_lbl == k] for k in range(opt_K_bic) if np.sum(opt_lbl == k) >= 3]
    groups_hhi = [ext_hhi_arr[opt_lbl == k] for k in range(opt_K_bic) if np.sum(opt_lbl == k) >= 3]
    groups_b = [ext_b_arr[opt_lbl == k] for k in range(opt_K_bic) if np.sum(opt_lbl == k) >= 3]

    kw_label_H, kw_label_p = kruskal(*groups_lbl)
    kw_hhi_H, kw_hhi_p = kruskal(*groups_hhi)
    kw_b_H, kw_b_p = kruskal(*groups_b)

    # Also test continuous Spearman between stem mean_rel_pos and withheld @L label share
    r_pos_label, p_pos_label = spearmanr(X_raw[:, 0], ext_label_arr)

    cluster_profiles = []
    for k in range(opt_K_bic):
        mask = opt_lbl == k
        idxs = np.where(mask)[0]
        exemplars = [tax_stems[i] for i in idxs[:6]]
        cluster_profiles.append({
            "cluster_id": f"C{k}",
            "n_stems": int(np.sum(mask)),
            "mean_rel_pos": round(float(np.mean(X_raw[mask, 0])), 4),
            "p0_rate": round(float(np.mean(X_raw[mask, 2])), 4),
            "end_rate": round(float(np.mean(X_raw[mask, 3])), 4),
            "suffix_H_bits": round(float(np.mean(X_raw[mask, 6])), 4),
            "withheld_label_L_share": round(float(np.mean(ext_label_arr[mask])), 4),
            "withheld_section_HHI": round(float(np.mean(ext_hhi_arr[mask])), 4),
            "withheld_currier_B_share": round(float(np.mean(ext_b_arr[mask])), 4),
            "top_exemplars": exemplars,
        })

    print(f"\n[75A] Model-Free 8-D Stem Vector Taxonomy (n={N} peeled stems >=10 tokens, K=2..10):")
    for r in sweep_rows:
        mark = " <-- BIC OPTIMUM" if r["K"] == opt_K_bic else ""
        print(f"  K={r['K']:2d} | BIC={r['gmm_BIC']:8.2f} | Sil={r['kmeans_silhouette']:.4f} | Stability ARI={r['gmm_subsample_ARI_stability']:.4f}{mark}")
    print(f"  Out-of-View External Validation at K_opt={opt_K_bic}:")
    print(f"    Withheld @L Label Share Kruskal H={kw_label_H:.2f} (p={kw_label_p:.3e}) | Continuous Pos vs @L Share r={r_pos_label:+.4f} (p={p_pos_label:.3e})")
    print(f"    Withheld Section HHI    Kruskal H={kw_hhi_H:.2f} (p={kw_hhi_p:.3e}) | Currier B Share H={kw_b_H:.2f} (p={kw_b_p:.3e})")

    # [75B] Deterministic Export of Open Stem-Role Lexicon (`data/ms408_stem_role_lexicon.csv`)
    lex_stems = sorted([st for st, c in p_cnt.items() if c >= 5], key=lambda s: (-p_cnt[s], s))
    lex_means = np.array([float(np.mean(p_pos[s])) for s in lex_stems], dtype=np.float64)
    q_cuts = np.quantile(lex_means, [0.2, 0.4, 0.6, 0.8])
    role_names = ["R0_OPENER", "R1_EARLY", "R2_MEDIAL", "R3_LATE", "R4_CLOSER"]

    # Nearest standardized centroid assignment for stems with 5 <= count < 10
    opt_centroids = np.array([np.mean(X[opt_lbl == k], axis=0) for k in range(opt_K_bic)], dtype=np.float64)
    tax_map = {tax_stems[i]: f"C{opt_lbl[i]}" for i in range(N)}

    csv_path = ROOT / "data/ms408_stem_role_lexicon.csv"
    sec_names = {"H": "Herbal", "P": "Pharma", "B": "Balneo", "S": "StarredRecipes", "C": "Cosmo", "Z": "Zodiac", "A": "Astro", "T": "Text"}

    with open(csv_path, "w", encoding="utf-8", newline="\n") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow([
            "stem",
            "total_p_count",
            "label_L_count",
            "ring_RC_count",
            "mean_rel_pos",
            "sd_rel_pos",
            "p0_rate",
            "line_end_rate",
            "role_5class",
            "gmm_bic_cluster",
            "suffix_entropy_bits",
            "currier_a_pct",
            "currier_b_pct",
            "n_scribes",
            "dominant_section",
            "top_surface_forms",
        ])
        for st in lex_stems:
            c = p_cnt[st]
            pl = p_pos[st]
            mp = float(np.mean(pl))
            sp = float(np.std(pl))
            r5 = role_names[int(np.searchsorted(q_cuts, mp, side="right"))]
            if st in tax_map:
                cid = tax_map[st]
            else:
                norm_div = max(math.log2(c), 1.0)
                fv = np.array([
                    mp, sp, p_p0[st] / c, p_end[st] / c,
                    _shannon_bits(left_ctx[st]) / norm_div,
                    _shannon_bits(right_ctx[st]) / norm_div,
                    _shannon_bits(sfx_cnt[st]), float(len(st)),
                ], dtype=np.float64)
                z = (fv - X_mean) / X_std
                cid = f"C{int(np.argmin(np.sum((opt_centroids - z) ** 2, axis=1)))}"

            ab_tot = lang_cnt[st]["A"] + lang_cnt[st]["B"]
            a_pct = (100.0 * lang_cnt[st]["A"] / ab_tot) if ab_tot > 0 else 0.0
            b_pct = (100.0 * lang_cnt[st]["B"] / ab_tot) if ab_tot > 0 else 0.0
            dom_sc_code = sec_cnt[st].most_common(1)[0][0] if sec_cnt[st] else "U"
            dom_sc = sec_names.get(dom_sc_code, dom_sc_code)
            top_forms = "|".join(f"{w}:{cnt}" for w, cnt in sorted(surf_cnt[st].items(), key=lambda kv: (-kv[1], kv[0]))[:4])

            writer.writerow([
                st,
                c,
                l_cnt[st],
                rc_cnt[st],
                f"{mp:.4f}",
                f"{sp:.4f}",
                f"{p_p0[st] / c:.4f}",
                f"{p_end[st] / c:.4f}",
                r5,
                cid,
                f"{_shannon_bits(sfx_cnt[st]):.4f}",
                f"{a_pct:.1f}",
                f"{b_pct:.1f}",
                len(scribe_cnt[st]),
                dom_sc,
                top_forms,
            ])

    cov_tokens = sum(p_cnt[s] for s in lex_stems)
    tot_p_tokens = sum(p_cnt.values())
    print(f"\n[75B] Exported Open Machine-Readable Lexicon -> data/ms408_stem_role_lexicon.csv")
    print(f"  Lexicon entries (count>=5): {len(lex_stems)} stems covering {cov_tokens}/{tot_p_tokens} ({100.0*cov_tokens/tot_p_tokens:.1f}%) peeled @P tokens")

    out = {
        "75A_model_free_stem_vector_taxonomy": {
            "n_clustered_stems_ge10": N,
            "feature_names_8d": [
                "mean_rel_pos", "sd_rel_pos", "p0_rate", "end_rate",
                "left_ctx_norm_H", "right_ctx_norm_H", "suffix_H_bits", "stem_char_len",
            ],
            "optimal_K_by_GMM_BIC": opt_K_bic,
            "k_sweep_2_to_10": sweep_rows,
            "cluster_profiles_at_K_opt": cluster_profiles,
            "out_of_view_external_validation": {
                "withheld_label_L_share_kruskal_H": round(float(kw_label_H), 4),
                "withheld_label_L_share_kruskal_p": float(kw_label_p),
                "pos_vs_label_L_share_spearman_r": round(float(r_pos_label), 4),
                "pos_vs_label_L_share_spearman_p": float(p_pos_label),
                "withheld_section_HHI_kruskal_H": round(float(kw_hhi_H), 4),
                "withheld_section_HHI_kruskal_p": float(kw_hhi_p),
                "withheld_currier_B_share_kruskal_H": round(float(kw_b_H), 4),
                "withheld_currier_B_share_kruskal_p": float(kw_b_p),
            },
        },
        "75B_open_stem_role_lexicon_csv": {
            "path": "data/ms408_stem_role_lexicon.csv",
            "n_exported_stems_ge5": len(lex_stems),
            "covered_peeled_p_tokens": cov_tokens,
            "total_peeled_p_tokens": tot_p_tokens,
            "token_coverage_pct": round(100.0 * cov_tokens / tot_p_tokens, 2),
        },
    }

    out_path = ROOT / "results/exp75_stem_taxonomy_and_lexicon.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp75()
