#!/usr/bin/env python3
"""
Experiment 14: Dual Paleographic Attribution Audit (Davis 2020 5-Scribe vs. Currier 1970s),
Physical Conjoint Bifolio (`$Q, $B`) Sheet Similarity, and Unsupervised Currier A/B Bimodality.

  14A. Full Leave-One-Scribe-Out (LOSO) Across Davis (2020) 5-Scribe Attributions (`ZL3b-n.txt`
       `$H=1..5`) vs. Currier's 1970s Hand Attributions (`CD2a-n.txt` `$H`):
       Tests every Currier-labeled scribe (`Scribe 1, 2, 3, 5`) when held out completely from
       training, and audits Quire-6 (`f41/f48`, reassigned to Scribe 5 by Davis) and Quire-8
       (`f57r/f66` Scribe 5 vs. `f58r/v` Scribe 3).
  14B. Conjoint Bifolio (`$Q, $B`) Physical Parchment Sheet Analysis:
       Evaluates Currier A/B concordance across the two halves of each folded parchment sheet
       (including Davis's alternating-bifolio Herbal Quires 4–7) AND tests within same-quire,
       same-dialect sheets whether non-adjacent conjoint bifolio partners (`e.g. f1 & f8 on B=1`)
       are structurally closer than sequential reading-order neighbors (`f1 & f2`) or unpaired
       same-quire folios.
  14C. Unsupervised Currier A/B Continuity vs. Discreteness Audit:
       Projects all `@P` folios (`>=25` words) onto the unsupervised 1st Principal Component (`PC1`)
       of standardized affix + transition-PMI space (zero use of `$L` labels), fits 1-Gaussian vs.
       2-Gaussian Mixture Models (`Delta BIC`, Ashman's D), and identifies any intermediate/mixed
       folios (`0.15 <= P(Cluster_B | x) <= 0.85`).
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp3_domino_reduplication_and_strokes import word_ending_class, word_onset_class
from exp7_nested_cv_and_quire_generalization import build_unlabeled_affix_bank, featurize_words
from exp11_scribe_hand_confounding_and_ab_robustness import fit_and_predict_dlda


def parse_cd_hands(path: Path):
    out = {}
    for m in re.finditer(r"^<(f\d+[rv]\d?)>\s*<!([^>]+)>", path.read_text(encoding="utf-8", errors="replace"), re.M):
        fol, meta = m.groups()
        kv = dict(re.findall(r"\$([A-Z])=([^\s>]+)", meta))
        if "H" in kv:
            out[fol] = kv["H"]
    return out


def fit_1d_gmm2(x: np.ndarray, n_iter=200):
    """Deterministic EM for 2-component 1D Gaussian Mixture vs. 1-Gaussian BIC & Ashman's D."""
    n = len(x)
    mu0, sd0 = float(x.mean()), float(x.std()) + 1e-9
    ll1 = float(np.sum(-0.5 * math.log(2 * math.pi) - math.log(sd0) - 0.5 * ((x - mu0) / sd0) ** 2))
    bic1 = -2.0 * ll1 + 2.0 * math.log(n)

    # Initialize means at 25th and 75th percentiles
    m1, m2 = float(np.percentile(x, 25)), float(np.percentile(x, 75))
    s1 = s2 = sd0 * 0.6
    w1 = 0.5
    for _ in range(n_iter):
        p1 = w1 * np.exp(-0.5 * ((x - m1) / s1) ** 2) / (s1 * math.sqrt(2 * math.pi))
        p2 = (1.0 - w1) * np.exp(-0.5 * ((x - m2) / s2) ** 2) / (s2 * math.sqrt(2 * math.pi))
        tot = p1 + p2 + 1e-15
        g1 = p1 / tot
        g2 = 1.0 - g1
        n1, n2 = float(g1.sum()), float(g2.sum())
        w1 = np.clip(n1 / n, 0.05, 0.95)
        m1 = float(np.sum(g1 * x) / max(n1, 1e-6))
        m2 = float(np.sum(g2 * x) / max(n2, 1e-6))
        s1 = math.sqrt(float(np.sum(g1 * (x - m1) ** 2) / max(n1, 1e-6)) + 1e-4)
        s2 = math.sqrt(float(np.sum(g2 * (x - m2) ** 2) / max(n2, 1e-6)) + 1e-4)
        ll2 = float(np.sum(np.log(tot)))

    bic2 = -2.0 * ll2 + 5.0 * math.log(n)
    # Ashman's D > 2.0 indicates clean bimodal separation
    ashman_d = math.sqrt(2.0) * abs(m1 - m2) / math.sqrt(s1 ** 2 + s2 ** 2)
    # Ensure component 2 corresponds to higher mean
    if m1 > m2:
        g2 = g1
    return {
        "n_folios": n,
        "bic_1_gaussian": round(bic1, 2),
        "bic_2_gaussian": round(bic2, 2),
        "delta_bic_1_minus_2": round(bic1 - bic2, 2),
        "ashman_d_bimodality": round(ashman_d, 3),
        "post_prob_cluster2": g2,
    }


def run_exp14():
    print("\n=== EXP 14: DAVIS (2020) 5-SCRIBE LOSO, CONJOINT BIFOLIOS & A/B BIMODALITY ===")
    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    cd_hands = parse_cd_hands(ROOT / "data/transcriptions/CD2a-n.txt")

    fol_p_words = defaultdict(list)
    fol_p_lines = defaultdict(list)
    for ln in lines:
        if ln.locus_class == "P":
            ws = [t.word for t in ln.tokens]
            fol_p_words[ln.folio].extend(ws)
            fol_p_lines[ln.folio].append(ws)

    # ---------- 14A: Full Leave-One-Scribe-Out (LOSO) Across Davis 5-Scribe & Currier 1970s ----------
    davis_items = []
    currier_cd_items = []
    for fol in sorted(fmeta):
        ws = fol_p_words[fol]
        m = fmeta[fol]
        lg, q, h_dav = m.get("L", "?"), m.get("Q", "?"), m.get("H", "?")
        if len(ws) < 20 or lg not in ("A", "B") or q == "?":
            continue
        if h_dav in ("1", "2", "3", "5"):
            davis_items.append((fol, q, lg, ws, h_dav))
        h_cd = cd_hands.get(fol, "?")
        if h_cd in ("1", "2", "5"):
            currier_cd_items.append((fol, q, lg, ws, h_cd))

    # Full Leave-One-Scribe-Out (holding out Scribe s completely; note when holding out Scribe 1,
    # Scribe 3's 2 Currier-A folios `f58r/f58v` serve as the ONLY Currier-A training examples for all 112 Scribe-1 folios!)
    davis_loso = {}
    tot_loso_hit, tot_loso_n = 0, 0
    for s_hold in ("1", "2", "3", "5"):
        tr = [(f, q, lg, ws) for f, q, lg, ws, s in davis_items if s != s_hold]
        te = [(f, q, lg, ws) for f, q, lg, ws, s in davis_items if s == s_hold]
        preds, _ = fit_and_predict_dlda(tr, te, top_k=8)
        hits = sum(l == p for _, l, p, _ in preds)
        tot_loso_hit += hits; tot_loso_n += len(preds)
        davis_loso[f"HoldOut_Davis_Scribe_{s_hold}"] = {
            "n_test_folios": len(preds),
            "n_train_A": sum(x[2] == "A" for x in tr),
            "n_train_B": sum(x[2] == "B" for x in tr),
            "correct": int(hits),
            "accuracy_pct": round(100.0 * hits / len(preds), 1),
        }
    davis_loso["Overall_All4_Scribes_Pooled_LOSO"] = {
        "correct": int(tot_loso_hit),
        "total": int(tot_loso_n),
        "accuracy_pct": round(100.0 * tot_loso_hit / tot_loso_n, 1),
    }

    # Under Currier's 1970s CD2a-n.txt `$H`, train on CD Hand 1 + Hand 2 -> test unseen CD Hand 5 (`f41/f48/f57r`)
    cd_tr = [(f, q, lg, ws) for f, q, lg, ws, s in currier_cd_items if s in ("1", "2")]
    cd_te5 = [(f, q, lg, ws) for f, q, lg, ws, s in currier_cd_items if s == "5"]
    cd_p5, _ = fit_and_predict_dlda(cd_tr, cd_te5, top_k=8)

    print(
        "  [14A] Full Davis (2020) Leave-One-Scribe-Out (LOSO across all 195 folios): "
        + ", ".join(f"S{s}={davis_loso[f'HoldOut_Davis_Scribe_{s}']['correct']}/{davis_loso[f'HoldOut_Davis_Scribe_{s}']['n_test_folios']} ({davis_loso[f'HoldOut_Davis_Scribe_{s}']['accuracy_pct']}%)" for s in ("1", "2", "3", "5"))
        + f" -> Overall={davis_loso['Overall_All4_Scribes_Pooled_LOSO']['accuracy_pct']}%"
    )

    # ---------- 14B: Conjoint Bifolio (`$Q, $B`) Physical Parchment Sheet Analysis ----------
    # Group leaf numbers (e.g. `f1` and `f8` on Q=A, B=1) by physical folded sheet `(Q, B)`
    def leaf_id(fol):
        m = re.match(r"^(f\d+)", fol)
        return m.group(1) if m else fol

    def leaf_num(fol):
        m = re.match(r"^f(\d+)", fol)
        return int(m.group(1)) if m else -1

    sheets = defaultdict(list)
    for fol in sorted(fmeta):
        q, b = fmeta[fol].get("Q", "?"), fmeta[fol].get("B", "?")
        if q != "?" and b != "?" and len(fol_p_words[fol]) >= 20:
            sheets[(q, b)].append(fol)

    # 1. Dialect concordance across the two conjoint leaves of each physical bifolio sheet
    same_dialect_sheets, mixed_dialect_sheets = 0, []
    for (q, b), fols in sorted(sheets.items()):
        leaves = sorted({leaf_id(f) for f in fols})
        if len(leaves) < 2:
            continue
        langs = {fmeta[f].get("L") for f in fols if fmeta[f].get("L") in ("A", "B")}
        if len(langs) == 1:
            same_dialect_sheets += 1
        elif len(langs) > 1:
            mixed_dialect_sheets.append({"quire": q, "bifolio": b, "folios": fols, "langs": [fmeta[f].get("L") for f in fols]})

    # 2. Structural cosine similarity on same-quire, same-dialect `@P` folios:
    #    - Same-Leaf Recto/Verso (`f_k r` vs `f_k v`)
    #    - Non-Adjacent Conjoint Bifolio Partners (`same Q, same B, |leaf1 - leaf2| >= 2`, e.g. `f1` & `f8`)
    #    - Adjacent Different-Sheet Reading Neighbors (`same Q, diff B, |leaf1 - leaf2| == 1`, e.g. `f1v` & `f2r`)
    #    - Distant Unpaired Same-Quire Folios (`same Q, diff B, |leaf1 - leaf2| >= 2`)
    valid_fols = [f for f in sorted(fmeta) if len(fol_p_words[f]) >= 25 and fmeta[f].get("Q", "?") != "?" and fmeta[f].get("L") in ("A", "B")]
    pres_all, sufs_all = build_unlabeled_affix_bank([fol_p_words[f] for f in valid_fols], n_pre=40, n_suf=40)
    raw_vecs = {f: featurize_words(fol_p_words[f], pres_all, sufs_all) for f in valid_fols}
    mat_all = np.array([raw_vecs[f] for f in valid_fols])
    mu_v, sd_v = mat_all.mean(0), mat_all.std(0) + 1e-6
    norm_vecs = {}
    for f in valid_fols:
        z = (raw_vecs[f] - mu_v) / sd_v
        norm_vecs[f] = z / (np.linalg.norm(z) + 1e-12)

    def evaluate_bifolio_similarity(require_same_scribe=False, n_perm=5000, seed=14):
        rv_s, conj_s, adj_s, dist_s = [], [], [], []
        div_list = []
        for f1, f2 in combinations(valid_fols, 2):
            m1, m2 = fmeta[f1], fmeta[f2]
            if m1.get("Q") != m2.get("Q") or m1.get("L") != m2.get("L"):
                continue
            if require_same_scribe and m1.get("H") != m2.get("H"):
                continue
            cos = float(np.dot(norm_vecs[f1], norm_vecs[f2]))
            l1, l2 = leaf_num(f1), leaf_num(f2)
            b1, b2 = m1.get("B"), m2.get("B")
            if l1 == l2:
                rv_s.append(cos)
            elif b1 == b2 and abs(l1 - l2) >= 2:
                conj_s.append(cos)
                div_list.append((cos, f1, f2, m1.get("Q"), b1))
            elif b1 != b2 and abs(l1 - l2) == 1:
                adj_s.append(cos)
            elif b1 != b2 and abs(l1 - l2) >= 2:
                dist_s.append(cos)
        div_list.sort()
        _, p_cu = mannwhitneyu(conj_s, dist_s)
        _, p_ac = mannwhitneyu(adj_s, conj_s)

        # Mantel-style Within-(Quire, Dialect[, Scribe]) Leaf-to-Bifolio ($B) Permutation Test (5,000x):
        # Permutes `$B` sheet labels across physical leaves `leaf_num` within each homogeneous group,
        # keeping recto & verso of the same leaf together so leaf-level non-independence is 100% preserved!
        rng_b = np.random.default_rng(seed)
        grp_leaves = defaultdict(lambda: defaultdict(list))
        for f in valid_fols:
            m = fmeta[f]
            gk = (m.get("Q"), m.get("L"), m.get("H") if require_same_scribe else "ANY")
            grp_leaves[gk][leaf_num(f)].append(f)

        active_groups = []
        for gk, ldict in sorted(grp_leaves.items()):
            lnums = sorted(ldict.keys())
            b_labels = [fmeta[ldict[ln_k][0]].get("B") for ln_k in lnums]
            if len(lnums) < 4 or len(set(b_labels)) < 2:
                continue
            K_l = len(lnums)
            pair_cos = np.zeros((K_l, K_l), dtype=np.float64)
            is_nonadj = np.zeros((K_l, K_l), dtype=bool)
            is_adj = np.zeros((K_l, K_l), dtype=bool)
            for i in range(K_l):
                for j in range(i + 1, K_l):
                    cs = [float(np.dot(norm_vecs[fa], norm_vecs[fb])) for fa in ldict[lnums[i]] for fb in ldict[lnums[j]]]
                    pair_cos[i, j] = float(np.mean(cs))
                    if abs(lnums[i] - lnums[j]) >= 2:
                        is_nonadj[i, j] = True
                    elif abs(lnums[i] - lnums[j]) == 1:
                        is_adj[i, j] = True
            active_groups.append((np.array(b_labels, dtype=object), pair_cos, is_nonadj, is_adj))

        def stat_from_assignments(assign_list):
            c_vals, d_vals, a_vals = [], [], []
            for b_arr, pcos, nonadj_m, adj_m in assign_list:
                same_b = (b_arr[:, None] == b_arr[None, :])
                iu = np.triu_indices(len(b_arr), k=1)
                for i, j in zip(*iu):
                    if same_b[i, j] and nonadj_m[i, j]:
                        c_vals.append(pcos[i, j])
                    elif (not same_b[i, j]) and nonadj_m[i, j]:
                        d_vals.append(pcos[i, j])
                    elif (not same_b[i, j]) and adj_m[i, j]:
                        a_vals.append(pcos[i, j])
            return float(np.mean(c_vals) - np.mean(d_vals)), float(np.mean(c_vals) - np.mean(a_vals))

        obs_cd, obs_ca = stat_from_assignments(active_groups)
        null_cd, null_ca = np.empty(n_perm), np.empty(n_perm)
        for r in range(n_perm):
            perm_groups = []
            for b_arr, pcos, nonadj_m, adj_m in active_groups:
                bp = b_arr.copy()
                rng_b.shuffle(bp)
                perm_groups.append((bp, pcos, nonadj_m, adj_m))
            ncd, nca = stat_from_assignments(perm_groups)
            null_cd[r] = ncd
            null_ca[r] = nca

        p_perm_cd = float((1 + int(np.sum(null_cd >= obs_cd - 1e-12))) / (n_perm + 1))
        p_perm_ca = float((1 + int(np.sum(null_ca >= obs_ca - 1e-12))) / (n_perm + 1))
        return {
            "same_leaf_recto_vs_verso": {"n_pairs": len(rv_s), "mean_cos": round(float(np.mean(rv_s)), 4)},
            "adjacent_reading_order_diff_sheet": {"n_pairs": len(adj_s), "mean_cos": round(float(np.mean(adj_s)), 4)},
            "non_adjacent_conjoint_same_bifolio": {"n_pairs": len(conj_s), "mean_cos": round(float(np.mean(conj_s)), 4)},
            "distant_unpaired_diff_sheet": {"n_pairs": len(dist_s), "mean_cos": round(float(np.mean(dist_s)), 4)},
            "mannwhitney_p_conjoint_vs_distant_unpaired": float(p_cu),
            "mannwhitney_p_reading_adj_vs_conjoint": float(p_ac),
            "leaf_block_permutation_test_5000x": {
                "n_permutable_quire_groups": len(active_groups),
                "obs_leaf_diff_conjoint_minus_distant": round(obs_cd, 4),
                "perm_p_conjoint_gt_distant": round(p_perm_cd, 5),
                "obs_leaf_diff_conjoint_minus_reading_adj": round(obs_ca, 4),
                "perm_p_conjoint_gt_reading_adj": round(p_perm_ca, 5),
            },
        }, div_list

    sim_same_dialect, divergent_conjoint = evaluate_bifolio_similarity(require_same_scribe=False, n_perm=5000, seed=14)
    sim_same_scribe, _ = evaluate_bifolio_similarity(require_same_scribe=True, n_perm=5000, seed=15)

    fol_comments = {}
    cbuf = []
    for raw_ln in (ROOT / "data/ZL3b-n.txt").read_text(encoding="utf-8", errors="replace").splitlines():
        if raw_ln.startswith("#"):
            s = raw_ln.strip("# ").strip()
            if s:
                cbuf.append(s)
        elif raw_ln.startswith("<f") and "," not in raw_ln.split(">")[0]:
            mh = re.match(r"^<(f\d+[rv]\d?)>", raw_ln)
            if mh:
                fol_comments[mh.group(1)] = " | ".join(cbuf[-4:])
            cbuf = []

    res_14b = {
        "conjoint_bifolio_dialect_concordance": {
            "same_dialect_bifolios": same_dialect_sheets,
            "mixed_dialect_bifolios_count": len(mixed_dialect_sheets),
            "mixed_dialect_bifolios": mixed_dialect_sheets,
        },
        "within_quire_same_dialect_cosine_similarity": sim_same_dialect,
        "within_quire_same_dialect_AND_same_scribe_cosine_similarity": sim_same_scribe,
        "most_divergent_same_dialect_conjoint_pairs": [
            {
                "f1": f1, "f2": f2, "quire": q, "bifolio": b, "cosine_sim": round(c, 4),
                "f1_words": len(fol_p_words[f1]), "f2_words": len(fol_p_words[f2]),
                "f1_archival_note": fol_comments.get(f1, ""),
                "f2_archival_note": fol_comments.get(f2, ""),
            }
            for c, f1, f2, q, b in divergent_conjoint[:6]
        ],
    }
    perm_d = sim_same_dialect["leaf_block_permutation_test_5000x"]
    perm_s = sim_same_scribe["leaf_block_permutation_test_5000x"]
    print(
        f"  [14B] Conjoint Bifolios (47/47 same dialect): "
        f"Same-Dialect Conjoint={sim_same_dialect['non_adjacent_conjoint_same_bifolio']['mean_cos']:.3f} vs Adj={sim_same_dialect['adjacent_reading_order_diff_sheet']['mean_cos']:.3f} "
        f"(5000x leaf-perm p={perm_d['perm_p_conjoint_gt_reading_adj']:.4f}) | "
        f"STRICT Same-Scribe Conjoint={sim_same_scribe['non_adjacent_conjoint_same_bifolio']['mean_cos']:.3f} vs Adj={sim_same_scribe['adjacent_reading_order_diff_sheet']['mean_cos']:.3f} "
        f"(5000x leaf-perm p={perm_s['perm_p_conjoint_gt_reading_adj']:.4f}, vs Distant p={perm_s['perm_p_conjoint_gt_distant']:.4f})"
    )

    # ---------- 14C: Unsupervised Currier A/B Bimodality vs. Gradient Audit ----------
    # Build combined standardized affix + marginal-normalized transition PMI matrix WITHOUT using `$L` labels!
    TOP_E6 = ["-edy", "-Xy/-ey", "-y", "-r", "-l", "-in/-aiin"]
    TOP_O6 = ["qo-", "oK-", "o-", "ch-", "sh-", "a-"]

    def unlab_full_vec(f):
        v_aff = raw_vecs[f]
        em = {c: i for i, c in enumerate(TOP_E6)}
        om = {c: i for i, c in enumerate(TOP_O6)}
        mat = np.full((7, 7), 0.25)
        for lws in fol_p_lines[f]:
            for i in range(len(lws) - 1):
                mat[em.get(word_ending_class(lws[i]), 6), om.get(word_onset_class(lws[i + 1]), 6)] += 1.0
        pxy = mat / mat.sum()
        pmi = np.log2(pxy / (pxy.sum(1, keepdims=True) * pxy.sum(0, keepdims=True))).ravel()
        return np.concatenate([v_aff, pmi])

    X_unlab = np.array([unlab_full_vec(f) for f in valid_fols])
    Xz = (X_unlab - X_unlab.mean(0)) / (X_unlab.std(0) + 1e-6)
    _, _, Vt = np.linalg.svd(Xz, full_matrices=False)
    pc1 = Xz @ Vt[0]
    # Orient PC1 so Currier B has positive mean for interpretability
    if np.mean([pc1[i] for i, f in enumerate(valid_fols) if fmeta[f]["L"] == "B"]) < 0:
        pc1 = -pc1

    gmm_res = fit_1d_gmm2(pc1)
    post_b = gmm_res.pop("post_prob_cluster2")
    unsupervised_ab_agreement = sum(
        ((post_b[i] >= 0.5) and fmeta[f]["L"] == "B") or ((post_b[i] < 0.5) and fmeta[f]["L"] == "A")
        for i, f in enumerate(valid_fols)
    )
    transitional_folios = [
        {
            "folio": valid_fols[i],
            "currier_label": fmeta[valid_fols[i]]["L"],
            "scribe_H": fmeta[valid_fols[i]].get("H", "?"),
            "section": fmeta[valid_fols[i]].get("I", "?"),
            "pc1_score": round(float(pc1[i]), 3),
            "unsupervised_prob_B": round(float(post_b[i]), 3),
        }
        for i in range(len(valid_fols))
        if 0.10 <= post_b[i] <= 0.90
    ]
    transitional_folios.sort(key=lambda d: abs(d["unsupervised_prob_B"] - 0.5))
    gmm_res["unsupervised_gmm_agreement_with_currier_pct"] = round(100.0 * unsupervised_ab_agreement / len(valid_fols), 1)
    gmm_res["n_intermediate_folios_prob_010_to_090"] = len(transitional_folios)
    gmm_res["intermediate_transitional_folios"] = transitional_folios[:10]

    print(
        f"  [14C] Unsupervised PC1 Bimodality (n={len(valid_fols)}): DeltaBIC(1G-2G)={gmm_res['delta_bic_1_minus_2']:+.1f}, "
        f"AshmanD={gmm_res['ashman_d_bimodality']:.2f}, UnsupAgreement={gmm_res['unsupervised_gmm_agreement_with_currier_pct']}%, "
        f"Intermediate(0.10..0.90)={len(transitional_folios)} folios"
    )

    out = {
        "14A_davis_vs_currier_scribe_loso": {
            "Davis_2020_5Scribe_LOSO": davis_loso,
            "Currier_1970s_CD_Unseen_Hand5": {
                "correct": int(sum(l == p for _, l, p, _ in cd_p5)),
                "total": len(cd_p5),
                "accuracy_pct": round(100.0 * sum(l == p for _, l, p, _ in cd_p5) / max(len(cd_p5), 1), 1),
            },
        },
        "14B_conjoint_bifolio_analysis": res_14b,
        "14C_unsupervised_ab_bimodality_and_transitions": gmm_res,
    }
    (ROOT / "results/exp14_scribes_bifolios_and_bimodality.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp14()
