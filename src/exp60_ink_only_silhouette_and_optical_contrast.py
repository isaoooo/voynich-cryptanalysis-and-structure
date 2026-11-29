#!/usr/bin/env python3
"""
Experiment 60: Paint-Stripped Pen-Ink Botanical Silhouette Mantel (`6,216` Pairs) &
Physical Text-Ink Optical Contrast / Fore-Edge vs. Gutter Audit (`AI2` #1–#2, `AI1` Exp61).

Resolves two critical multimodal questions raised after `v3.0.0` (`exp58`–`exp59`):
  60A. **Paint-Stripped Monochrome Botanical Shape Mantel (`ink_shape_24d`, `112` Herbal Scans)**:
       In `exp59A`, Currier-B Herbal illustrations exhibited `+51%` more red/crimson paint than
       Currier-A (`p = 0.0059`), consistent with post-hoc colorist batching. Here we strip `100%`
       of RGB hue identity (`blue/red/green` collapsed into colorless binary silhouette + non-prose
       pen-ink outlines, represented by `8` scale-invariant radial contour sectors, `8` unsigned
       contour orientation `HOG` bins, and `8` aspect/solidity/taper shape ratios) and re-run the
       `6,216`-pair Mantel hierarchy (`Naive`, `Dialect+Scribe`, and `Cross-Quire`).

  60B. **Physical Text-Ink Weber Contrast & Recto/Verso Doubt Symmetry (`137` Single-Leaf Scans)**:
       Measures local inter-glyph Weber ink contrast `(V_vellum85 - I_ink) / V_vellum85` across
       clean full-span prose bands outside a 13x13 illustration halo:
         1. Vertical `Bottom Half - Top Half` prose ink contrast (`paired Wilcoxon`), testing
            physically whether quills faded down the page (`exp30A`, `exp52A`).
         2. Horizontal `Right Margin (L-1) - Interior (Mid)` prose ink contrast overall and split
            by **Recto (`r`, outer fore-edge on right)** vs. **Verso (`v`, inner gutter on right)**,
            paired against `[x:y]` transcriber reading doubts on Rectos vs. Versos.
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp23_canonical_stem_peeling_and_reanalysis import (
    extract_ms408_lines_with_gaps,
    learn_unsupervised_commutation_peeler,
)


def run_exp60() -> dict:
    print("\n=== EXP 60: PAINT-STRIPPED INK-SHAPE MANTEL & PHYSICAL TEXT-INK CONTRAST AUDIT ===")
    vis_db = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))

    raw_lns = [(fol, isp, pg, ws) for fol, isp, _, pg, ws in extract_ms408_lines_with_gaps()]
    _, peel_fn, _ = learn_unsupervised_commutation_peeler(raw_lns)

    fol_stems = defaultdict(list)
    for fol, is_p0, _, ws in raw_lns:
        if len(ws) < 2:
            continue
        L = len(ws)
        for j, w in enumerate(ws):
            fol_stems[fol].append(peel_fn(w, is_p0 and j == 0, j == L - 1))

    # ---------- 60A: Paint-Stripped Ink-Shape Mantel (`112` Single-Plant Herbals) ----------
    herbal_fols = sorted([
        fol for fol, rec in vis_db["folios"].items()
        if rec["group"] == "Herbal_SinglePlant" and len(fol_stems[fol]) >= 25
    ])
    N = len(herbal_fols)

    V_ink = np.array([vis_db["folios"][f]["ink_shape_24d"] for f in herbal_fols], dtype=np.float64)
    V_ink_z = (V_ink - V_ink.mean(axis=0, keepdims=True)) / (V_ink.std(axis=0, keepdims=True) + 1e-9)
    V_ink_u = V_ink_z / np.maximum(np.linalg.norm(V_ink_z, axis=1, keepdims=True), 1e-9)
    S_ink = V_ink_u @ V_ink_u.T

    df_st = Counter()
    for f in herbal_fols:
        for st in set(fol_stems[f]):
            df_st[st] += 1
    vocab = sorted([st for st, df in df_st.items() if 2 <= df <= int(0.80 * N)])
    st2i = {st: i for i, st in enumerate(vocab)}
    idf = np.array([math.log((N + 1.0) / (df_st[st] + 1.0)) + 1.0 for st in vocab], dtype=np.float64)

    T_mat = np.zeros((N, len(vocab)), dtype=np.float64)
    for i, f in enumerate(herbal_fols):
        for st, c in Counter(fol_stems[f]).items():
            if st in st2i:
                T_mat[i, st2i[st]] = (1.0 + math.log(c)) * idf[st2i[st]]
    T_u = T_mat / np.maximum(np.linalg.norm(T_mat, axis=1, keepdims=True), 1e-9)
    S_txt = T_u @ T_u.T

    iu, ju = np.triu_indices(N, k=1)
    langs = [vis_db["folios"][f]["currier_lang"] for f in herbal_fols]
    scribes = [vis_db["folios"][f]["scribe_hand"] for f in herbal_fols]
    quires = [vis_db["folios"][f]["quire"] for f in herbal_fols]
    bifolios = [vis_db["folios"][f]["bifolio"] for f in herbal_fols]

    cross_quire_same_ds = np.array([
        (langs[i] == langs[j]) and (scribes[i] == scribes[j]) and (quires[i] != quires[j])
        for i, j in zip(iu, ju)
    ], dtype=bool)

    def _pearson_pairs(A: np.ndarray, B: np.ndarray, mask: np.ndarray | None = None) -> float:
        va = A[iu, ju] if mask is None else A[iu, ju][mask]
        vb = B[iu, ju] if mask is None else B[iu, ju][mask]
        va_c = va - va.mean()
        vb_c = vb - vb.mean()
        return float((va_c @ vb_c) / (math.sqrt(float(va_c @ va_c) * float(vb_c @ vb_c)) + 1e-12))

    def _mantel(S_v: np.ndarray, S_t: np.ndarray, strata: list | None, mask: np.ndarray | None, seed: int) -> dict:
        rng = np.random.default_rng(seed)
        obs_r = _pearson_pairs(S_v, S_t, mask)
        groups = defaultdict(list)
        if strata is None:
            groups["ALL"] = list(range(N))
        else:
            for idx, k in enumerate(strata):
                groups[k].append(idx)
        n_perm = 2500
        null_r = np.empty(n_perm, dtype=np.float64)
        perm = np.arange(N, dtype=np.int32)
        for r in range(n_perm):
            for ix_list in groups.values():
                if len(ix_list) > 1:
                    sh = rng.permutation(ix_list)
                    for dst, src in zip(ix_list, sh):
                        perm[dst] = src
                else:
                    perm[ix_list[0]] = ix_list[0]
            null_r[r] = _pearson_pairs(S_v, S_t[np.ix_(perm, perm)], mask)
        z = float((obs_r - null_r.mean()) / (null_r.std() + 1e-9))
        p_pos = float((1 + int(np.sum(null_r >= obs_r - 1e-12))) / (n_perm + 1))
        return {
            "n_pairs": int(len(iu) if mask is None else int(mask.sum())),
            "mantel_r": round(obs_r, 5),
            "null_mean_r": round(float(null_r.mean()), 5),
            "z_score": round(z, 2),
            "perm_p_one_sided_pos": round(p_pos, 5),
        }

    ds_keys = [(langs[i], scribes[i]) for i in range(N)]
    dsq_keys = [(langs[i], scribes[i], quires[i]) for i in range(N)]

    m_ink_naive = _mantel(S_ink, S_txt, None, None, seed=601)
    m_ink_ds = _mantel(S_ink, S_txt, ds_keys, None, seed=602)
    m_ink_cq = _mantel(S_ink, S_txt, dsq_keys, cross_quire_same_ds, seed=603)

    # Top-20 Paint-Stripped Shape Twins (`Same Dialect+Scribe, Different Bifolio Sheet`)
    med_stems = {st for st, df in df_st.items() if 2 <= df <= 25 and len(st) >= 3}
    fol_med_sets = [set(st for st in fol_stems[f] if st in med_stems) for f in herbal_fols]
    shape_pairs = []
    for i, j in zip(iu, ju):
        if langs[i] == langs[j] and scribes[i] == scribes[j] and not (quires[i] == quires[j] and bifolios[i] == bifolios[j]):
            jacc = 100.0 * len(fol_med_sets[i] & fol_med_sets[j]) / max(len(fol_med_sets[i] | fol_med_sets[j]), 1)
            shape_pairs.append((float(S_ink[i, j]), jacc, herbal_fols[i], herbal_fols[j]))
    shape_pairs.sort(key=lambda x: -x[0])
    obs_tw_jacc = float(np.mean([x[1] for x in shape_pairs[:20]]))
    bg_tw_jacc = float(np.mean([x[1] for x in shape_pairs[20:]]))
    rng_tw = np.random.default_rng(604)
    all_j = np.array([x[1] for x in shape_pairs], dtype=np.float64)
    null_tw = np.array([float(np.mean(rng_tw.choice(all_j, size=20, replace=False))) for _ in range(2500)])
    p_tw_shape = float((1 + int(np.sum(null_tw >= obs_tw_jacc - 1e-12))) / 2501.0)

    # ---------- 60B: Physical Text-Ink Weber Contrast & Recto/Verso Doubt Audit ----------
    rm_all, rm_recto, rm_verso, bt_all = [], [], [], []
    bt_by_scribe = defaultdict(list)
    l1_weber_vals, mid_weber_vals, lm1_weber_vals = [], [], []

    for fol, rec in sorted(vis_db["folios"].items()):
        opt = rec.get("text_ink_optics", {})
        if opt.get("n_clean_prose_bands", 0) >= 4 and opt.get("right_minus_mid_weber_pct") is not None:
            drm = float(opt["right_minus_mid_weber_pct"])
            dbt = float(opt["bot_minus_top_weber_pct"])
            rm_all.append(drm)
            bt_all.append(dbt)
            bt_by_scribe[rec.get("scribe_hand", "?")].append(dbt)
            l1_weber_vals.append(float(opt["left_l1_weber_pct"]))
            mid_weber_vals.append(float(opt["mid_weber_pct"]))
            lm1_weber_vals.append(float(opt["right_lm1_weber_pct"]))
            if fol.endswith("r"):
                rm_recto.append(drm)
            elif fol.endswith("v"):
                rm_verso.append(drm)

    _, p_rm_two = wilcoxon(rm_all)
    _, p_bt_two = wilcoxon(bt_all)

    # Recto vs Verso `[x:y]` reading doubts at `L-1` vs interior across standard single-leaf folios (`f\d+[rv]`)
    raw_zl = (ROOT / "data/ZL3b-n.txt").read_text(encoding="utf-8", errors="replace")
    rv_doubt = {}
    for side_key, suf in (("recto_fore_edge_right", "r"), ("verso_binding_gutter_right", "v")):
        mid_d = mid_n = end_d = end_n = 0
        pat = re.compile(r"^<(f\d+" + suf + r")\.([^,>]+),[@+]*P[^>]*>\s*(.*)$")
        for ln in raw_zl.splitlines():
            m = pat.match(ln)
            if not m:
                continue
            body = re.sub(r"<![^>]*>", "", m.group(3))
            toks = [t for t in re.split(r"[.\s,]+", body.strip()) if t and not t.startswith("<")]
            if len(toks) < 4:
                continue
            for t in toks[1:-1]:
                mid_n += 1
                if "[" in t and ":" in t:
                    mid_d += 1
            end_n += 1
            if "[" in toks[-1] and ":" in toks[-1]:
                end_d += 1
        odds, pv = fisher_exact([[end_d, end_n - end_d], [mid_d, mid_n - mid_d]])
        rv_doubt[side_key] = {
            "interior_doubt_pct": round(100.0 * mid_d / max(mid_n, 1), 3),
            "line_final_L1_doubt_pct": round(100.0 * end_d / max(end_n, 1), 3),
            "spike_ratio": round((end_d / max(end_n, 1)) / max(mid_d / max(mid_n, 1), 1e-9), 3),
            "odds_ratio": round(float(odds), 3),
            "fisher_p": float(pv),
            "counts_L1": [end_d, end_n],
            "counts_interior": [mid_d, mid_n],
        }

    r_c = rv_doubt["recto_fore_edge_right"]["counts_L1"]
    v_c = rv_doubt["verso_binding_gutter_right"]["counts_L1"]
    _, p_recto_vs_verso_l1 = fisher_exact([[r_c[0], r_c[1] - r_c[0]], [v_c[0], v_c[1] - v_c[0]]])

    print(
        f"  [60A] Paint-Stripped 24D Ink-Shape Mantel across {N} Herbal Scans ({len(iu)} pairs):\n"
        f"        Naive r={m_ink_naive['mantel_r']:+.4f} (z={m_ink_naive['z_score']:+.2f}, p={m_ink_naive['perm_p_one_sided_pos']:.4f}) -> "
        f"Dialect+Scribe r={m_ink_ds['mantel_r']:+.4f} (z={m_ink_ds['z_score']:+.2f}, p={m_ink_ds['perm_p_one_sided_pos']:.4f}) -> "
        f"Cross-Quire r={m_ink_cq['mantel_r']:+.4f} (z={m_ink_cq['z_score']:+.2f}, p={m_ink_cq['perm_p_one_sided_pos']:.4f})\n"
        f"        Top-20 Pure Ink-Shape Twins: Rare-Stem Jaccard = {obs_tw_jacc:.2f}% vs {bg_tw_jacc:.2f}% bg (perm p={p_tw_shape:.4f})\n"
        f"  [60B] Physical Text-Ink Weber Contrast ({len(rm_all)} folios with >=4 clean full-span prose bands):\n"
        f"        Horizontal (Right L-1 - Mid): {np.mean(rm_all):+.3f}% (Recto={np.mean(rm_recto):+.2f}%, Verso={np.mean(rm_verso):+.2f}%), Wilcoxon p={p_rm_two:.4f}\n"
        f"        Vertical (BottomHalf - TopHalf): {np.mean(bt_all):+.3f}%, Wilcoxon p={p_bt_two:.4f}\n"
        f"        [x:y] L-1 Doubt Symmetry: Recto={rv_doubt['recto_fore_edge_right']['line_final_L1_doubt_pct']:.2f}% ({rv_doubt['recto_fore_edge_right']['spike_ratio']:.2f}x) vs "
        f"Verso={rv_doubt['verso_binding_gutter_right']['line_final_L1_doubt_pct']:.2f}% ({rv_doubt['verso_binding_gutter_right']['spike_ratio']:.2f}x), Recto-vs-Verso p={p_recto_vs_verso_l1:.4f}"
    )

    out = {
        "60A_paint_stripped_ink_shape_mantel": {
            "n_herbal_folios": N,
            "n_pairs_total": int(len(iu)),
            "Regime0_Naive_Uncontrolled": m_ink_naive,
            "Regime1_Dialect_And_Scribe_Stratified": m_ink_ds,
            "Regime2_CrossQuire_Dialect_Scribe_Quire_Stratified": m_ink_cq,
            "top20_pure_shape_twins": {
                "top20_rare_stem_jaccard_pct": round(obs_tw_jacc, 3),
                "background_same_ds_jaccard_pct": round(bg_tw_jacc, 3),
                "perm_p_twins_gt_background": round(p_tw_shape, 5),
                "top6_shape_pairs": [
                    {"pair": f"{a}<->{b}", "shape_cos": round(sc, 4), "rare_stem_jaccard_pct": round(jc, 2)}
                    for sc, jc, a, b in shape_pairs[:6]
                ],
            },
        },
        "60B_physical_text_ink_weber_contrast_and_gutter_audit": {
            "n_folios_with_ge4_clean_prose_bands": len(rm_all),
            "zone_mean_weber_contrast_pct": {
                "left_L1_pct": round(float(np.mean(l1_weber_vals)), 3),
                "interior_mid_pct": round(float(np.mean(mid_weber_vals)), 3),
                "right_Lm1_pct": round(float(np.mean(lm1_weber_vals)), 3),
            },
            "horizontal_right_Lm1_minus_mid_weber_pct": {
                "all_folios_mean": round(float(np.mean(rm_all)), 4),
                "recto_fore_edge_mean": round(float(np.mean(rm_recto)), 4),
                "verso_gutter_mean": round(float(np.mean(rm_verso)), 4),
                "wilcoxon_p_two_sided": float(p_rm_two),
            },
            "vertical_bottom_minus_top_weber_pct": {
                "all_folios_mean": round(float(np.mean(bt_all)), 4),
                "scribe1_mean": round(float(np.mean(bt_by_scribe.get("1", [0.0]))), 4),
                "scribe2_mean": round(float(np.mean(bt_by_scribe.get("2", [0.0]))), 4),
                "wilcoxon_p_two_sided": float(p_bt_two),
            },
            "recto_vs_verso_L1_transcriber_doubt_symmetry": rv_doubt | {
                "fisher_p_recto_vs_verso_L1_rate": float(p_recto_vs_verso_l1),
            },
        },
    }
    (ROOT / "results/exp60_ink_silhouette_and_contrast.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp60()
