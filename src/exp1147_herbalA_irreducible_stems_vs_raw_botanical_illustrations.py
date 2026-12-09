#!/usr/bin/env python3
"""
Exp1147 (v15.248.0): Herbal A Irreducible Stems (Exp1145) vs 150-dpi Raw-Image Botanical
Illustration Features Across All 87 Mapped Herbal A Folios (Mantel & CCA Permutation Audit).

Inverts Exp1143's verified parchment-safe RGB pigment + large-stroke botanical illustration
mask across all 87 mapped Herbal A folios (local_data/folio_pdf_map.json + pages_150dpi/)
to measure 10 direct physical features of the botanical illustration ITSELF (excluding text):
  1. illus_area_frac: total botanical illustration area fraction (pigment U large plant strokes)
  2. green_ratio: parchment-safe green pigment area fraction
  3. blue_ratio: parchment-safe blue pigment area fraction
  4. red_ratio: parchment-safe red/crimson pigment area fraction
  5. q1_top_share: top vertical quartile share of plant area (flower/crown)
  6. q2_upper_share: upper-middle vertical quartile share (upper leaves)
  7. q3_lower_share: lower-middle vertical quartile share (stem/lower leaves)
  8. q4_bottom_share: bottom vertical quartile share (root system)
  9. edge_complexity: illustration perimeter / sqrt(area) morphological complexity
 10. aspect_h_over_w: vertical-to-horizontal span ratio of the plant silhouette

Tests whether stripping Currier A/B suffix+prefix shells to isolate ONLY Exp1145's
Herbal A irreducible stems (N=82 stems, and high-specificity subset) reveals a genuine
text-to-illustration coupling via:
  - Mantel test (5,000x folio-shuffle null) + Partial Mantel controlling for folio/quire order
  - Canonical Correlation Analysis (CCA on standardized PCA subspaces, 5,000x permutation)
  - Control comparison against Herbal A shared core stems
  - Per-feature Spearman audit of irreducible-stem richness vs botanical features (BH-FDR)
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import find_objects, label, uniform_filter
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp935_paleographic_1glyph_collapse_of_623_atomic_lev1_giant_web import to_paleo_1glyph
from exp1141_currier_ab_minimal_10edge_rewiring_transducer_audit import CURA_TO_CURB_RULES, apply_rules
from exp1143_herbalA_all87_masked_dfa_equalized_and_scribe_pen_geometry import (
    FMAP_PATH,
    IMG_DIR,
    ZL_PATH,
    load_jpg_rgb,
)

EXP1145_JSON = ROOT / "results/exp1145_irreducible_stem_catalog.json"
OUT_JSON = ROOT / "results/exp1147_herbalA_irreducible_stems_vs_raw_botanical_illustrations.json"

BOT_FEAT_NAMES = [
    "illus_area_frac",
    "green_ratio",
    "blue_ratio",
    "red_ratio",
    "q1_top_share",
    "q2_upper_share",
    "q3_lower_share",
    "q4_bottom_share",
    "edge_complexity",
    "aspect_h_over_w",
]


def extract_botanical_illustration_features(jpg_path: Path) -> np.ndarray:
    """
    Invert Exp1143's parchment-safe RGB pigment + large-stroke mask to isolate the
    botanical illustration region (excluding horizontal text lines) and compute 10 features.
    """
    r, g, b, gray = load_jpg_rgb(jpg_path)
    H, W = gray.shape
    y0, y1 = int(0.08 * H), int(0.92 * H)
    x0, x1 = int(0.12 * W), int(0.88 * W)
    rc = r[y0:y1, x0:x1]
    gc = g[y0:y1, x0:x1]
    bc = b[y0:y1, x0:x1]
    gr = gray[y0:y1, x0:x1]
    ch, cw = gr.shape
    tot_px = float(ch * cw)

    # Parchment-safe RGB botanical pigments (exact Exp1143 criteria)
    green_paint = (gc > (rc - 3.0)) & (gc > (bc + 12.0)) & (gr < 200.0)
    blue_paint = (bc > (rc - 4.0)) & (gr < 195.0)
    red_paint = ((rc - gc) > 38.0) & (gr < 195.0)
    pigment_raw = green_paint | blue_paint | red_paint

    # Large non-text botanical outline strokes (bh > 44 or bw > 44 or area > 850)
    local_mean = uniform_filter(gr, size=31)
    ink = (gr < (local_mean - 18.0)) & (gr < 180.0)
    labeled, n_cc = label(ink, structure=np.ones((3, 3), dtype=np.int32))
    large_stroke = np.zeros_like(ink, dtype=bool)
    if n_cc > 0:
        for cid, sl in enumerate(find_objects(labeled), 1):
            if sl is None:
                continue
            ys, xs = sl
            bh = ys.stop - ys.start
            bw = xs.stop - xs.start
            if bh > 44 or bw > 44:
                large_stroke[sl] |= (labeled[sl] == cid)
            else:
                patch = (labeled[sl] == cid)
                if int(patch.sum()) > 850:
                    large_stroke[sl] |= patch

    # Combined botanical illustration mask (slightly smoothed to fill thin outline gaps)
    bot_raw = pigment_raw | large_stroke
    bot_mask = uniform_filter(bot_raw.astype(np.float32), size=7) > 0.15

    area_px = float(bot_mask.sum())
    illus_area_frac = area_px / max(1.0, tot_px)
    green_ratio = float(green_paint.sum()) / max(1.0, tot_px)
    blue_ratio = float(blue_paint.sum()) / max(1.0, tot_px)
    red_ratio = float(red_paint.sum()) / max(1.0, tot_px)

    # 4 vertical quartiles (top/flower -> upper/leaf -> lower/stem -> bottom/root)
    q_edges = [0, ch // 4, ch // 2, (3 * ch) // 4, ch]
    q_counts = [float(bot_mask[q_edges[i] : q_edges[i + 1], :].sum()) for i in range(4)]
    q_sum = max(1.0, sum(q_counts))
    q_shares = [c / q_sum for c in q_counts]

    # Perimeter / sqrt(area) edge complexity
    if area_px > 10.0:
        edges_h = np.abs(np.diff(bot_mask.astype(np.int8), axis=1)).sum()
        edges_v = np.abs(np.diff(bot_mask.astype(np.int8), axis=0)).sum()
        perim = float(edges_h + edges_v)
        edge_comp = perim / math.sqrt(area_px)
        ys_idx, xs_idx = np.where(bot_mask)
        span_h = float(ys_idx.max() - ys_idx.min() + 1)
        span_w = float(xs_idx.max() - xs_idx.min() + 1)
        aspect_hw = span_h / max(1.0, span_w)
    else:
        edge_comp = 0.0
        aspect_hw = 1.0

    return np.array(
        [
            illus_area_frac,
            green_ratio,
            blue_ratio,
            red_ratio,
            q_shares[0],
            q_shares[1],
            q_shares[2],
            q_shares[3],
            edge_comp,
            aspect_hw,
        ],
        dtype=np.float64,
    )


def pairwise_cosine_dist(X: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms < 1e-12] = 1.0
    Xn = X / norms
    sim = np.clip(Xn @ Xn.T, -1.0, 1.0)
    return 1.0 - sim


def pairwise_euclidean_dist(X: np.ndarray) -> np.ndarray:
    diff = X[:, None, :] - X[None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=2))


def upper_tri(D: np.ndarray) -> np.ndarray:
    iu = np.triu_indices(D.shape[0], k=1)
    return D[iu]


def mantel_and_partial_mantel(
    D_text: np.ndarray,
    D_img: np.ndarray,
    D_order: np.ndarray,
    n_perm: int = 5000,
    seed: int = 114701,
) -> dict:
    """
    Standard Mantel (Pearson r on upper-triangle distances) and Partial Mantel
    (controlling for folio page-index distance D_order) with n_perm matrix permutations.
    """
    n = D_text.shape[0]
    iu = np.triu_indices(n, k=1)
    vt = D_text[iu]
    vi = D_img[iu]
    vo = D_order[iu]

    def fast_corr(a: np.ndarray, b: np.ndarray) -> float:
        am = a - a.mean()
        bm = b - b.mean()
        den = math.sqrt(float(np.dot(am, am) * np.dot(bm, bm)))
        return float(np.dot(am, bm) / den) if den > 1e-12 else 0.0

    def resid(y: np.ndarray, x: np.ndarray) -> np.ndarray:
        xm = x - x.mean()
        ym = y - y.mean()
        slope = float(np.dot(xm, ym)) / max(1e-12, float(np.dot(xm, xm)))
        return ym - slope * xm

    r_obs = fast_corr(vt, vi)
    vi_res = resid(vi, vo)
    vt_res_obs = resid(vt, vo)
    r_part_obs = fast_corr(vt_res_obs, vi_res)

    # Pre-center vi and vi_res for fast permutation loop
    vi_c = vi - vi.mean()
    vi_c /= max(1e-12, math.sqrt(float(np.dot(vi_c, vi_c))))
    vir_c = vi_res - vi_res.mean()
    vir_c /= max(1e-12, math.sqrt(float(np.dot(vir_c, vir_c))))
    vo_c = vo - vo.mean()
    vo_var = max(1e-12, float(np.dot(vo_c, vo_c)))

    rng = np.random.default_rng(seed)
    null_r = np.empty(n_perm, dtype=np.float64)
    null_rp = np.empty(n_perm, dtype=np.float64)
    for k in range(n_perm):
        p = rng.permutation(n)
        vp = D_text[np.ix_(p, p)][iu]
        vp_c = vp - vp.mean()
        vp_norm = math.sqrt(float(np.dot(vp_c, vp_c)))
        null_r[k] = float(np.dot(vp_c, vi_c)) / max(1e-12, vp_norm)

        # Residualize permuted text distance against fixed folio-order distance
        vp_res = vp_c - (float(np.dot(vo_c, vp_c)) / vo_var) * vo_c
        vpr_norm = math.sqrt(float(np.dot(vp_res, vp_res)))
        null_rp[k] = float(np.dot(vp_res, vir_c)) / max(1e-12, vpr_norm)

    p_r = float((1 + np.sum(null_r >= r_obs)) / (n_perm + 1))
    p_rp = float((1 + np.sum(null_rp >= r_part_obs)) / (n_perm + 1))
    z_r = (r_obs - float(null_r.mean())) / max(1e-9, float(null_r.std(ddof=1)))
    z_rp = (r_part_obs - float(null_rp.mean())) / max(1e-9, float(null_rp.std(ddof=1)))

    return {
        "n_folios": n,
        "mantel_r": round(r_obs, 4),
        "mantel_z": round(z_r, 3),
        "mantel_perm_p_ge": round(p_r, 5),
        "partial_mantel_r_ctrl_order": round(r_part_obs, 4),
        "partial_mantel_z": round(z_rp, 3),
        "partial_mantel_perm_p_ge": round(p_rp, 5),
        "n_perm": n_perm,
    }


def cca_perm_test(
    X_text: np.ndarray,
    X_img: np.ndarray,
    k_pca: int = 5,
    n_perm: int = 5000,
    seed: int = 114710,
) -> dict:
    """
    Canonical Correlation Analysis between top k_pca principal components of X_text
    and top k_pca principal components of standardized X_img (preventing p~n overfitting),
    evaluated via 5,000x row-permutation test on 1st canonical correlation r1 and Pillai's trace.
    """
    def pca_orthonormal(M: np.ndarray, k: int) -> np.ndarray:
        Mc = M - M.mean(axis=0, keepdims=True)
        sd = Mc.std(axis=0, keepdims=True)
        sd[sd < 1e-9] = 1.0
        Mz = Mc / sd
        U, S, _ = np.linalg.svd(Mz, full_matrices=False)
        k_eff = min(k, U.shape[1], int(np.sum(S > 1e-8)))
        return U[:, :k_eff]

    U = pca_orthonormal(X_text, k_pca)
    V = pca_orthonormal(X_img, k_pca)
    # Since columns of U and V are orthonormal (U^T U = I, V^T V = I),
    # canonical correlations are simply singular values of U^T V!
    s_obs = np.linalg.svd(U.T @ V, compute_uv=False)
    r1_obs = float(s_obs[0])
    pillai_obs = float(np.sum(s_obs ** 2))

    rng = np.random.default_rng(seed)
    n = U.shape[0]
    null_r1 = np.empty(n_perm, dtype=np.float64)
    null_pil = np.empty(n_perm, dtype=np.float64)
    for idx in range(n_perm):
        Up = U[rng.permutation(n)]
        sv = np.linalg.svd(Up.T @ V, compute_uv=False)
        null_r1[idx] = float(sv[0])
        null_pil[idx] = float(np.sum(sv ** 2))

    p_r1 = float((1 + np.sum(null_r1 >= r1_obs)) / (n_perm + 1))
    p_pil = float((1 + np.sum(null_pil >= pillai_obs)) / (n_perm + 1))
    return {
        "k_pca_dims": [int(U.shape[1]), int(V.shape[1])],
        "cca_r1": round(r1_obs, 4),
        "cca_r1_null_mean": round(float(null_r1.mean()), 4),
        "cca_r1_perm_p": round(p_r1, 5),
        "pillai_trace": round(pillai_obs, 4),
        "pillai_null_mean": round(float(null_pil.mean()), 4),
        "pillai_perm_p": round(p_pil, 5),
        "n_perm": n_perm,
    }


def run_exp1147() -> dict:
    if not (IMG_DIR / "p184.jpg").exists() or not FMAP_PATH.exists():
        if OUT_JSON.exists():
            return json.loads(OUT_JSON.read_text(encoding="utf-8"))
        raise FileNotFoundError(f"Missing raw 150-dpi images in {IMG_DIR}")

    fmap = json.loads(FMAP_PATH.read_text(encoding="utf-8"))
    exp1145 = json.loads(EXP1145_JSON.read_text(encoding="utf-8"))
    lines, _, meta = parse_ivtff(str(ZL_PATH), exclude_uncertain=True)

    # Identify all 87 mapped Herbal A folios in page order
    ha_folios = []
    for fol, pnum in sorted(fmap.items(), key=lambda kv: kv[1]):
        fn = IMG_DIR / f"p{pnum:03d}.jpg"
        m = meta.get(fol, {})
        if fn.exists() and m.get("I") == "H" and m.get("L") == "A":
            ha_folios.append((fol, pnum, fn))

    # Extract per-folio Stage-1 paleo word counts for Herbal A
    fol_counts: dict[str, Counter] = defaultdict(Counter)
    for ln in lines:
        if ln.locus_class != "P":
            continue
        m = meta.get(ln.folio, {})
        if m.get("I") == "H" and m.get("L") == "A":
            for t in ln.tokens:
                if t.word and t.word.isalpha():
                    wp = to_paleo_1glyph(t.word)
                    if wp:
                        fol_counts[ln.folio][apply_rules(wp, CURA_TO_CURB_RULES[:3])] += 1

    # Irreducible stem sets from Exp1145
    ha_cat = exp1145["full_irreducible_stem_catalog"]["HerbalA"]
    irred_all = [r["stem_s1"] for r in ha_cat]
    irred_high_spec = [r["stem_s1"] for r in ha_cat if r["single_folio_max_share"] >= 0.25]

    # Shared core stems in Herbal A (control)
    s1_all = Counter()
    for c in fol_counts.values():
        s1_all.update(c)
    irred_set = set(irred_all)
    shared_core = [w for w, c in s1_all.items() if c >= 5 and w not in irred_set]

    # Extract 10D botanical illustration features across all 87 Herbal A folios
    bot_feats = []
    kept_folios = []
    for fol, pnum, fn in ha_folios:
        fv = extract_botanical_illustration_features(fn)
        bot_feats.append(fv)
        kept_folios.append((fol, pnum))

    X_img = np.vstack(bot_feats)
    pnums = np.array([p for _, p in kept_folios], dtype=np.float64)
    D_order = np.abs(pnums[:, None] - pnums[None, :])

    # Standardize botanical features for Euclidean distance
    X_img_z = (X_img - X_img.mean(axis=0)) / np.where(X_img.std(axis=0) > 1e-9, X_img.std(axis=0), 1.0)
    D_img = pairwise_euclidean_dist(X_img_z)

    def build_tfidf_matrix(vocab: list[str]) -> np.ndarray:
        n_f = len(kept_folios)
        M = np.zeros((n_f, len(vocab)), dtype=np.float64)
        for i, (fol, _) in enumerate(kept_folios):
            c = fol_counts[fol]
            for j, w in enumerate(vocab):
                M[i, j] = float(c.get(w, 0))
        # TF-IDF weighting
        df = np.sum(M > 0, axis=0)
        idf = np.log((n_f + 1.0) / (df + 1.0)) + 1.0
        row_sum = np.maximum(1.0, M.sum(axis=1, keepdims=True))
        return (M / row_sum) * idf

    # Evaluate: (1) All HerbalA Irreducible Stems, (2) High-Specificity Irreducible Stems, (3) Control Shared Core
    M_irred = build_tfidf_matrix(irred_all)
    M_hspec = build_tfidf_matrix(irred_high_spec)
    M_shared = build_tfidf_matrix(shared_core)

    # Filter to folios with >= 1 token in the target stem subset for cosine distance validity
    def eval_subset(M: np.ndarray, label_name: str, seed_base: int) -> dict:
        valid = M.sum(axis=1) > 0
        idx = np.where(valid)[0]
        D_t = pairwise_cosine_dist(M[idx])
        D_i = D_img[np.ix_(idx, idx)]
        D_o = D_order[np.ix_(idx, idx)]
        mantel = mantel_and_partial_mantel(D_t, D_i, D_o, n_perm=5000, seed=seed_base)
        cca = cca_perm_test(M[idx], X_img_z[idx], k_pca=5, n_perm=5000, seed=seed_base + 50)
        return {
            "subset": label_name,
            "n_stems": int(M.shape[1]),
            "n_valid_folios": int(len(idx)),
            "mantel": mantel,
            "cca_5d": cca,
        }

    res_irred_all = eval_subset(M_irred, "HerbalA_Irreducible_All", 114701)
    res_irred_hspec = eval_subset(M_hspec, "HerbalA_Irreducible_HighSpec_ge25pct", 114702)
    res_shared_ctrl = eval_subset(M_shared, "HerbalA_Shared_Core_Control", 114703)

    # Per-feature Spearman correlation: folio irreducible-stem token share vs each of the 10 botanical features
    irred_tok_share = np.array([
        sum(fol_counts[fol].get(w, 0) for w in irred_all) / max(1, sum(fol_counts[fol].values()))
        for fol, _ in kept_folios
    ])
    per_feat = {}
    pvals = []
    for j, fnm in enumerate(BOT_FEAT_NAMES):
        r_sp, p_sp = spearmanr(irred_tok_share, X_img[:, j])
        r_sp = 0.0 if math.isnan(r_sp) else float(r_sp)
        p_sp = 1.0 if math.isnan(p_sp) else float(p_sp)
        per_feat[fnm] = {
            "mean_across_87_folios": round(float(X_img[:, j].mean()), 4),
            "std_across_87_folios": round(float(X_img[:, j].std(ddof=1)), 4),
            "spearman_r_with_irred_share": round(r_sp, 4),
            "spearman_p": round(p_sp, 5),
        }
        pvals.append((fnm, p_sp))

    # BH-FDR q-values across 10 features
    pvals.sort(key=lambda x: x[1])
    m_tests = len(pvals)
    q_min = 1.0
    for rank_idx in range(m_tests - 1, -1, -1):
        fnm, pv = pvals[rank_idx]
        qv = min(q_min, pv * m_tests / (rank_idx + 1))
        q_min = qv
        per_feat[fnm]["bh_fdr_q"] = round(qv, 5)

    n_sig_fdr = sum(1 for v in per_feat.values() if v["bh_fdr_q"] < 0.05)
    m_all = res_irred_all["mantel"]
    c_all = res_irred_all["cca_5d"]

    if m_all["partial_mantel_perm_p_ge"] < 0.01 or c_all["cca_r1_perm_p"] < 0.01:
        verdict = "BOTANICAL_ILLUSTRATION_COUPLING_DETECTED_IN_IRREDUCIBLE_STEMS"
    elif m_all["mantel_perm_p_ge"] < 0.05 and m_all["partial_mantel_perm_p_ge"] >= 0.05:
        verdict = "RAW_MANTEL_CONFOUNDED_BY_FOLIO_ORDER_NULL_AFTER_PARTIAL_MANTEL"
    else:
        verdict = "NO_STATISTICAL_COUPLING_BETWEEN_IRREDUCIBLE_STEMS_AND_BOTANICAL_FEATURES"

    summary = {
        "n_herbalA_folios": len(kept_folios),
        "mean_botanical_illus_area_pct": round(100.0 * float(X_img[:, 0].mean()), 2),
        "mean_green_blue_red_pct": [
            round(100.0 * float(X_img[:, 1].mean()), 2),
            round(100.0 * float(X_img[:, 2].mean()), 2),
            round(100.0 * float(X_img[:, 3].mean()), 2),
        ],
        "irred_all_n_stems": len(irred_all),
        "irred_all_mantel_r_p": [m_all["mantel_r"], m_all["mantel_perm_p_ge"]],
        "irred_all_partial_mantel_r_p": [m_all["partial_mantel_r_ctrl_order"], m_all["partial_mantel_perm_p_ge"]],
        "irred_all_cca_r1_p": [c_all["cca_r1"], c_all["cca_r1_perm_p"]],
        "irred_all_pillai_p": [c_all["pillai_trace"], c_all["pillai_perm_p"]],
        "irred_highspec_n_stems": len(irred_high_spec),
        "irred_highspec_partial_mantel_r_p": [
            res_irred_hspec["mantel"]["partial_mantel_r_ctrl_order"],
            res_irred_hspec["mantel"]["partial_mantel_perm_p_ge"],
        ],
        "shared_ctrl_partial_mantel_r_p": [
            res_shared_ctrl["mantel"]["partial_mantel_r_ctrl_order"],
            res_shared_ctrl["mantel"]["partial_mantel_perm_p_ge"],
        ],
        "per_feature_bh_fdr_sig_count": n_sig_fdr,
        "verdict": verdict,
    }

    out = {
        "experiment": "Exp1147",
        "title": "Herbal A Irreducible Stems (Exp1145) vs 150-dpi Raw-Image Botanical Illustration Features (All 87 Folios, Mantel & CCA)",
        "data_provenance": {
            "text": "REAL_HISTORICAL_MANUSCRIPT (ZL3b-n.txt, Exp1145 Herbal A irreducible stems)",
            "images": "REAL_150DPI_SCANS (local_data/pages_150dpi/ mapped via local_data/folio_pdf_map.json, N=87 Herbal A folios)",
        },
        "botanical_feature_summary_and_spearman": per_feat,
        "coupling_tests": {
            "HerbalA_Irreducible_All": res_irred_all,
            "HerbalA_Irreducible_HighSpec": res_irred_hspec,
            "HerbalA_Shared_Core_Control": res_shared_ctrl,
        },
        "summary": summary,
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return out


if __name__ == "__main__":
    run_exp1147()
