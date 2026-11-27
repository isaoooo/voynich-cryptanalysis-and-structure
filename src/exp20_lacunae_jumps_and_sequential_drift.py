#!/usr/bin/env python3
"""
Experiment 20: Physical Missing-Folio (Lacunae) Discontinuities, Intra-Quire Leaf-Distance
Decay vs. Bifolio Sheet Structure, and Within-Section Sequential Drift (Theme 5).

  20A. Physical Lacunae Jump Audit & Intra-Quire Leaf-Distance Autocorrelation (`Delta_leaf = 1..7`):
       1. Evaluates all historical missing-leaf gaps in MS 408 (`f11v->f13r`, `f58v->f66r`,
          `f90v1->f93r`, `f96v->f99r`, `f108v->f111r`) AND isolates strictly intra-quire,
          same-dialect, same-scribe lacunae (`f11v->f13r` in Quire B [Scribe 1, A] and
          `f108v->f111r` in Quire 20 [Scribe 3, B]) against intact reading-order neighbors
          in the exact same quires.
       2. Computes the full intra-quire, same-dialect, same-scribe similarity curve across
          non-conjoint leaf distances `Delta_leaf = 1 (adjacent skin), 2, 3, 4+` vs. `Same Leaf`
          (`Delta_leaf = 0`, recto/verso) and `Conjoint Same Bifolio` (`$B1 == $B2`) — directly
          testing whether scribes wrote in continuous sequential reading order (`Delta=1 > Delta=2 > Delta=3`)
          or on unbound bifolio sheets (`Same-Sheet >> flat across Delta_leaf >= 1`)!

  20B. Sequential Folio-Order Drift & Recto-vs-Verso Directional Continuity:
       Within MS 408's three largest homogeneous single-scribe, single-dialect prose runs:
         - Herbal-A Scribe 1 (`f1r–f56v`, `n = 92` folios)
         - Quire 13 Balneological Scribe 2 (`f75r–f84v`, `n = 20` folios)
         - Quire 20 Starred Recipes Scribe 3 (`f103r–f116r`, `n = 23` folios)
       Tests monotonic folio-order drift (`PC1` & affix rates vs. physical page index, 5,000x
       permutation null) AND compares `recto -> verso` (front-to-back of same leaf) vs.
       `verso -> next recto` (crossing onto the next leaf in reading order).
"""
import json
import re
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu, rankdata, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp7_nested_cv_and_quire_generalization import build_unlabeled_affix_bank, featurize_words


def leaf_num(fol: str) -> int:
    m = re.match(r"^f(\d+)", fol)
    return int(m.group(1)) if m else -1


def leaf_id(fol: str) -> str:
    m = re.match(r"^(f\d+)", fol)
    return m.group(1) if m else fol


def run_exp20():
    print("\n=== EXP 20: LACUNAE DISCONTINUITIES, LEAF-LAG AUTOCORRELATION & SEQUENTIAL DRIFT ===")
    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    fol_p_words = defaultdict(list)
    fol_order = []
    seen_f = set()
    for ln in lines:
        if ln.locus_class == "P":
            fol_p_words[ln.folio].extend(t.word for t in ln.tokens)
            if ln.folio not in seen_f:
                seen_f.add(ln.folio)
                fol_order.append(ln.folio)

    # Filter to prose folios with >= 20 `@P` words (matching `exp14B` exactly!)
    valid_fols = [f for f in fol_order if len(fol_p_words[f]) >= 20]
    pres, sufs = build_unlabeled_affix_bank([fol_p_words[f] for f in valid_fols], n_pre=40, n_suf=40)
    raw_X = np.array([featurize_words(fol_p_words[f], pres, sufs) for f in valid_fols], dtype=np.float64)
    Xz = (raw_X - raw_X.mean(0)) / (raw_X.std(0) + 1e-9)
    norms = np.linalg.norm(Xz, axis=1, keepdims=True) + 1e-12
    X_unit = Xz / norms
    f2idx = {f: i for i, f in enumerate(valid_fols)}

    # Unsupervised PC1 score for each folio
    _, _, Vt = np.linalg.svd(Xz, full_matrices=False)
    pc1_scores = Xz @ Vt[0]
    if np.mean([pc1_scores[f2idx[f]] for f in valid_fols if fmeta[f].get("L") == "B"]) < np.mean(
        [pc1_scores[f2idx[f]] for f in valid_fols if fmeta[f].get("L") == "A"]
    ):
        pc1_scores = -pc1_scores

    def cos_sim(fa: str, fb: str) -> float:
        return float(np.dot(X_unit[f2idx[fa]], X_unit[f2idx[fb]]))

    # ---------- 20A: Physical Lacunae Jumps & Intra-Quire Leaf-Lag Curve ----------
    lacuna_pairs = []
    intact_same_q_adj = []
    for fa, fb in zip(valid_fols, valid_fols[1:]):
        na, nb = leaf_num(fa), leaf_num(fb)
        qa, qb = fmeta[fa].get("Q", "?"), fmeta[fb].get("Q", "?")
        la, lb = fmeta[fa].get("L", "?"), fmeta[fb].get("L", "?")
        ha, hb = fmeta[fa].get("H", "?"), fmeta[fb].get("H", "?")
        sim = cos_sim(fa, fb)
        if nb - na > 1:
            ba, bb = fmeta[fa].get("B", "?"), fmeta[fb].get("B", "?")
            lacuna_pairs.append({
                "before_folio": fa,
                "after_folio": fb,
                "missing_leaves_est": int(nb - na - 1),
                "same_quire": (qa == qb and qa != "?"),
                "same_dialect": (la == lb and la in ("A", "B")),
                "same_scribe": (ha == hb and ha != "?"),
                "conjoint_same_bifolio": (qa == qb and qa != "?" and ba == bb and ba != "?"),
                "bifolio_transition": f"{ba}->{bb}",
                "quire_transition": f"{qa}->{qb}",
                "dialect_transition": f"{la}->{lb}",
                "cosine_sim": round(sim, 4),
            })
        elif nb - na == 1 and qa == qb and la == lb and la in ("A", "B") and ha == hb:
            intact_same_q_adj.append((qa, fa, fb, sim))

    # Compare strictly intra-quire same-dialect same-scribe lacunae (`f11v->f13r` in Q=B, `f108v->f111r` in Q=T)
    # against intact cross-leaf adjacent pairs (`nb - na == 1`, non-conjoint) in those exact quires!
    strict_lacunae = [d for d in lacuna_pairs if d["same_quire"] and d["same_dialect"] and d["same_scribe"]]
    q_intact_lookup = defaultdict(list)
    for qa, fa, fb, sim in intact_same_q_adj:
        if fmeta[fa].get("B") != fmeta[fb].get("B"):
            q_intact_lookup[qa].append(sim)

    for d in strict_lacunae:
        q = d["quire_transition"].split("->")[0]
        peer_sims = q_intact_lookup[q]
        d["same_quire_intact_adj_mean_cos"] = round(float(np.mean(peer_sims)), 4) if peer_sims else None
        d["same_quire_intact_adj_n"] = len(peer_sims)

    # Full Intra-Quire, Same-Dialect, Same-Scribe Distance Decay Curve across Non-Conjoint Leaf Lags `Delta_leaf = 1, 2, 3, 4+`
    # Crucially, compute BOTH raw cosine AND within-quire-centered cosine (subtracting each quire-group's mean non-conjoint
    # similarity) so large homogeneous gatherings (e.g. 14-leaf Quire 20) cannot create Simpson's paradox at large leaf lags!
    quire_groups = defaultdict(list)
    for f in valid_fols:
        m = fmeta[f]
        if m.get("Q", "?") != "?" and m.get("B", "?") != "?" and m.get("L") in ("A", "B") and m.get("H", "?") != "?":
            quire_groups[(m["Q"], m["L"], m["H"])].append(f)

    lag_bins = defaultdict(list)
    lag_bins_centered = defaultdict(list)
    nc_lags, nc_sims_raw, nc_sims_centered = [], [], []
    for _, fols in quire_groups.items():
        nc_group = [
            cos_sim(fa, fb)
            for fa, fb in combinations(fols, 2)
            if abs(leaf_num(fa) - leaf_num(fb)) >= 1 and fmeta[fa]["B"] != fmeta[fb]["B"]
        ]
        if len(nc_group) < 2:
            continue
        q_nc_mean = float(np.mean(nc_group))
        for fa, fb in combinations(fols, 2):
            dl = abs(leaf_num(fa) - leaf_num(fb))
            same_bif = (fmeta[fa]["B"] == fmeta[fb]["B"])
            s = cos_sim(fa, fb)
            sc = s - q_nc_mean
            if dl == 0:
                key = "delta0_same_leaf_recto_verso"
            elif same_bif:
                key = "conjoint_same_bifolio_skin"
            elif dl == 1:
                key = "non_conjoint_leaf_lag_1"
            elif dl == 2:
                key = "non_conjoint_leaf_lag_2"
            elif dl == 3:
                key = "non_conjoint_leaf_lag_3"
            else:
                key = "non_conjoint_leaf_lag_4plus"
            lag_bins[key].append(s)
            lag_bins_centered[key].append(sc)
            if dl >= 1 and not same_bif:
                nc_lags.append(dl)
                nc_sims_raw.append(s)
                nc_sims_centered.append(sc)

    sp_lag_r, sp_lag_p = spearmanr(nc_lags, nc_sims_centered)
    sp_raw_r, sp_raw_p = spearmanr(nc_lags, nc_sims_raw)

    # Recto -> Verso (same leaf) vs. Verso -> Next Recto (next non-conjoint leaf in reading order, same quire/dialect/scribe)
    rv_sims = lag_bins["delta0_same_leaf_recto_verso"]
    vnr_sims = []
    for i in range(len(valid_fols) - 1):
        fa, fb = valid_fols[i], valid_fols[i + 1]
        ma, mb = fmeta[fa], fmeta[fb]
        if (
            "v" in fa
            and "r" in fb
            and leaf_num(fb) - leaf_num(fa) == 1
            and ma.get("Q") == mb.get("Q")
            and ma.get("L") == mb.get("L")
            and ma.get("H") == mb.get("H")
            and ma.get("B") != mb.get("B")
        ):
            vnr_sims.append(cos_sim(fa, fb))
    _, p_rv_vs_vnr = mannwhitneyu(rv_sims, vnr_sims, alternative="greater")

    # ---------- 20B: Within-Section Sequential Drift (5,000x Permutation Test) ----------
    def test_section_sequential_drift(sec_fols: list[str], seed=20):
        rng = np.random.default_rng(seed)
        n = len(sec_fols)
        order_idx = np.arange(n, dtype=np.float64)
        pc1_vec = np.array([pc1_scores[f2idx[f]] for f in sec_fols], dtype=np.float64)
        edy_vec = np.array(
            [100.0 * sum(w.endswith("edy") for w in fol_p_words[f]) / len(fol_p_words[f]) for f in sec_fols],
            dtype=np.float64,
        )
        qo_vec = np.array(
            [100.0 * sum(w.startswith("qo") for w in fol_p_words[f]) / len(fol_p_words[f]) for f in sec_fols],
            dtype=np.float64,
        )
        wlen_vec = np.array([float(np.mean([len(w) for w in fol_p_words[f]])) for f in sec_fols], dtype=np.float64)

        def perm_spearman(y_vec):
            r_obs = float(spearmanr(order_idx, y_vec)[0])
            if np.isnan(r_obs):
                return {"spearman_r": 0.0, "two_sided_perm_p": 1.0}
            # Exact midrank handling via `rankdata` so tied zeros never induce index-order artifacts!
            rx = rankdata(order_idx).astype(np.float64)
            ry = rankdata(y_vec).astype(np.float64)
            rx = (rx - rx.mean()) / (rx.std() + 1e-12)
            ry = (ry - ry.mean()) / (ry.std() + 1e-12)
            obs_c = abs(float(np.dot(rx, ry) / n))
            hits = 0
            ry_p = ry.copy()
            for _ in range(5000):
                rng.shuffle(ry_p)
                if abs(float(np.dot(rx, ry_p) / n)) >= obs_c - 1e-12:
                    hits += 1
            return {"spearman_r": round(r_obs, 4), "two_sided_perm_p": round((1 + hits) / 5001.0, 4)}

        # Also test Leaf-Level Order Permutation (bundling recto+verso of each leaf together so same-leaf pairing isn't broken!)
        leaf_groups = defaultdict(list)
        leaf_seq = []
        for f in sec_fols:
            lid = leaf_id(f)
            if lid not in leaf_groups:
                leaf_seq.append(lid)
            leaf_groups[lid].append(pc1_scores[f2idx[f]])
        leaf_means = np.array([float(np.mean(leaf_groups[lid])) for lid in leaf_seq], dtype=np.float64)
        leaf_order = np.arange(len(leaf_seq), dtype=np.float64)
        r_leaf = float(spearmanr(leaf_order, leaf_means)[0])
        rx_l = (leaf_order - leaf_order.mean()) / (leaf_order.std() + 1e-12)
        ry_l = rankdata(leaf_means).astype(np.float64)
        ry_l = (ry_l - ry_l.mean()) / (ry_l.std() + 1e-12)
        obs_lc = abs(float(np.dot(rx_l, ry_l) / len(leaf_seq)))
        lhits = 0
        ry_lp = ry_l.copy()
        for _ in range(5000):
            rng.shuffle(ry_lp)
            if abs(float(np.dot(rx_l, ry_lp) / len(leaf_seq))) >= obs_lc - 1e-12:
                lhits += 1

        return {
            "n_folios": n,
            "n_leaves": len(leaf_seq),
            "first_half_mean_pc1": round(float(pc1_vec[: n // 2].mean()), 3),
            "second_half_mean_pc1": round(float(pc1_vec[n // 2 :].mean()), 3),
            "folio_pc1_vs_page_order": perm_spearman(pc1_vec),
            "leaf_bundled_pc1_vs_leaf_order": {
                "spearman_r": round(r_leaf, 4),
                "two_sided_perm_p": round((1 + lhits) / 5001.0, 4),
            },
            "edy_pct_vs_page_order": perm_spearman(edy_vec),
            "qo_pct_vs_page_order": perm_spearman(qo_vec),
            "mean_word_len_vs_page_order": perm_spearman(wlen_vec),
        }

    herbal_a_s1 = [
        f for f in valid_fols
        if fmeta[f].get("L") == "A" and fmeta[f].get("H") == "1" and leaf_num(f) <= 56
    ]
    balneo_q13_s2 = [
        f for f in valid_fols
        if fmeta[f].get("Q") == "M" and fmeta[f].get("L") == "B" and fmeta[f].get("H") == "2"
    ]
    recipes_q20_s3 = [
        f for f in valid_fols
        if fmeta[f].get("Q") == "T" and fmeta[f].get("L") == "B" and fmeta[f].get("H") == "3"
    ]

    drift_res = {
        "Herbal_A_Scribe1_f1_to_f56": test_section_sequential_drift(herbal_a_s1, seed=201),
        "Balneo_Q13_Scribe2_f75_to_f84": test_section_sequential_drift(balneo_q13_s2, seed=202),
        "StarredRecipes_Q20_Scribe3_f103_to_f116": test_section_sequential_drift(recipes_q20_s3, seed=203),
    }

    curve_summary = {
        k: {
            "n_pairs": len(v),
            "mean_cos": round(float(np.mean(v)), 4),
            "within_quire_centered_diff": round(float(np.mean(lag_bins_centered[k])), 4),
        }
        for k, v in lag_bins.items()
    }

    print(
        f"  [20A] Within-Quire Centered Leaf-Lag Curve (vs non-conjoint baseline 0.000): "
        f"SameLeaf={curve_summary['delta0_same_leaf_recto_verso']['within_quire_centered_diff']:+.4f} | "
        f"ConjointSkin={curve_summary['conjoint_same_bifolio_skin']['within_quire_centered_diff']:+.4f} | "
        f"Lag1={curve_summary['non_conjoint_leaf_lag_1']['within_quire_centered_diff']:+.4f}, "
        f"Lag2={curve_summary['non_conjoint_leaf_lag_2']['within_quire_centered_diff']:+.4f}, "
        f"Lag3={curve_summary['non_conjoint_leaf_lag_3']['within_quire_centered_diff']:+.4f}, "
        f"Lag4+={curve_summary['non_conjoint_leaf_lag_4plus']['within_quire_centered_diff']:+.4f} "
        f"(Within-quire centered Spearman r={sp_lag_r:+.3f}, p={sp_lag_p:.4f}; uncentered pooled r={sp_raw_r:+.3f})"
    )
    print(
        f"  [20A] Recto->Verso (same leaf, n={len(rv_sims)}): {np.mean(rv_sims):.4f} vs Verso->NextRecto (diff skin, n={len(vnr_sims)}): {np.mean(vnr_sims):.4f} (Mann-Whitney p={p_rv_vs_vnr:.2e})"
    )
    for k, v in drift_res.items():
        print(
            f"  [20B] {k:40s} (n={v['n_folios']:2d} fols, {v['n_leaves']:2d} leaves) | "
            f"Leaf-PC1 drift r={v['leaf_bundled_pc1_vs_leaf_order']['spearman_r']:+.3f} (p={v['leaf_bundled_pc1_vs_leaf_order']['two_sided_perm_p']:.4f}) | "
            f"-edy r={v['edy_pct_vs_page_order']['spearman_r']:+.3f} (p={v['edy_pct_vs_page_order']['two_sided_perm_p']:.4f}) | "
            f"qo- r={v['qo_pct_vs_page_order']['spearman_r']:+.3f} (p={v['qo_pct_vs_page_order']['two_sided_perm_p']:.4f})"
        )

    out = {
        "20A_lacunae_and_leaf_lag_curve": {
            "all_prose_lacuna_transitions": lacuna_pairs,
            "strict_intra_quire_same_scribe_lacunae": strict_lacunae,
            "intra_quire_same_dialect_same_scribe_similarity_curve": curve_summary,
            "non_conjoint_leaf_distance_spearman": {
                "n_pairs": len(nc_lags),
                "within_quire_centered_spearman_r": round(float(sp_lag_r), 4),
                "within_quire_centered_p_value": float(sp_lag_p),
                "pooled_uncentered_spearman_r_simpson_confounded": round(float(sp_raw_r), 4),
                "pooled_uncentered_p_value": float(sp_raw_p),
            },
            "recto_to_verso_vs_verso_to_next_recto": {
                "recto_to_verso_same_leaf_n": len(rv_sims),
                "recto_to_verso_mean_cos": round(float(np.mean(rv_sims)), 4),
                "verso_to_next_recto_diff_skin_n": len(vnr_sims),
                "verso_to_next_recto_mean_cos": round(float(np.mean(vnr_sims)), 4),
                "mannwhitney_p_rv_gt_vnr": float(p_rv_vs_vnr),
            },
        },
        "20B_within_section_sequential_drift": drift_res,
    }
    (ROOT / "results/exp20_lacunae_and_drift.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp20()
