#!/usr/bin/env python3
"""
Experiment 85: Cross-Scribe Singulion Orthographic Drift (`Quire 13` Scribe 2 & `Herbal-A` Scribe 1
vs. `Quire 20` Scribe 3) and Zero-Text Inverse Visual Botanical Archetype -> Stem `LOQO` Test.

Addresses two complementary codicological and multimodal questions:
  [85A] Cross-Scribe Orthographic Micro-Habit Drift vs. Rare-Stem Topic Drift:
    - Applies `Exp81`'s zero-leakage Top-Half vs. Bottom-Half folio split across singulion
      permutations to:
        1. `Scribe2_Quire13_Balneo_5Singulions` (`$Q=M`, `5! = 120` permutations, Currier B)
        2. `Scribe1_HerbalA_6Singulions_Quire1_3` (`6! = 720` intact 4-page Scribe-1 Herbal-A singulions)
        3. `Scribe1_HerbalA_6Singulions_Quire4_7` (second disjoint block of `6` Scribe-1 Herbal-A singulions)
        4. Reference `Scribe3_Quire20_Recipes_6Singulions` (`Exp81`)
    - Tests whether Scribe 1's independent Herbal monographs exhibit hidden chronological spelling
      habit drift despite zero topic drift, or whether `Quire 20` is uniquely continuous.

  [85B] Inverse Visual Botanical Anatomy Classification -> Blind `LOQO` Stem & Archetype Test:
    - Classifies `112` Herbal folios **purely from text-erased grayscale `DINOv2` part-crops + `24D`
      pen-ink contours (`ZERO text access`)** into `4` discrete botanical archetypes (`K-means` fit
      strictly on training quires in each `LOQO` fold!) and evaluates:
        1. Blind `LOQO` multi-stem profile prediction from visual archetype within `(Dialect, Scribe)`.
        2. Systematic `BH-FDR` scan across all frequent Herbal stems (`count >= 15`) against
           blind visual root-to-canopy prominence (`controlling Currier A/B and Scribe`).
"""
import itertools
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp23_canonical_stem_peeling_and_reanalysis import learn_unsupervised_commutation_peeler
from exp81_quire20_singulion_drift_decomposition import _compute_orthographic_habit_vec, _norm_rows
from audit_fdr_and_checksums import benjamini_hochberg


def _parse_raw_folio_line_punct_and_doubt(path: Path) -> dict[str, list[tuple[int, int, int, int]]]:
    """Returns per-folio ordered `@P` line stats `(comma_cnt, sep_tot, doubt_cnt, tok_tot)` for zero-leakage Top/Bottom split."""
    out: dict[str, list[tuple[int, int, int, int]]] = defaultdict(list)
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        ml = re.match(r"^<(f\d+[rv]\d?)\.([^,>]+),([^>]+)>\s*(.*)$", ln)
        if not ml:
            continue
        fol, _, ltag, body = ml.groups()
        if not re.sub(r"^[@+*=~&]+", "", ltag).startswith("P"):
            continue
        s = re.sub(r"<!.*?>|<[^>]*>", " ", body)
        clean_sep = re.sub(r"\s+", ".", s.strip(". ,"))
        segs = re.split(r"([.,])", clean_sep)
        rws = [w for w in segs[::2] if w]
        if len(rws) < 2:
            continue
        seps = segs[1::2]
        c_cnt = sum(1 for sp in seps if sp == ",")
        s_tot = len(seps)
        d_cnt = sum(1 for rw in rws if ("[" in rw) or ("?" in rw) or ("@" in rw))
        out[fol].append((c_cnt, s_tot, d_cnt, len(rws)))
    return out


def _evaluate_singulion_block_drift(
    singulions: list[tuple[str, list[str]]],
    fol_p_lines: dict[str, list[tuple[bool, list[str]]]],
    peel_fn,
    raw_line_stats: dict[str, list[tuple[int, int, int, int]]],
) -> dict:
    """Evaluates Top-Half vs. Bottom-Half Topic & Orthographic Habit landscapes across K! permutations."""
    K = len(singulions)
    # Collect rare/medium stems (2..25 occurrences within this block)
    blk_cnt = Counter()
    for _, fols in singulions:
        for fol in fols:
            for is_ps, ws in fol_p_lines.get(fol, []):
                L = len(ws)
                for j, w in enumerate(ws):
                    blk_cnt[peel_fn(w, bool(is_ps and j == 0), j == L - 1)] += 1
    rare_vocab = sorted([st for st, c in blk_cnt.items() if 2 <= c <= 25])
    v_idx = {st: i for i, st in enumerate(rare_vocab)}

    top_topic = np.zeros((K, max(len(rare_vocab), 1)), dtype=np.float64)
    bot_topic = np.zeros((K, max(len(rare_vocab), 1)), dtype=np.float64)
    top_hab = np.zeros((K, 12), dtype=np.float64)
    bot_hab = np.zeros((K, 12), dtype=np.float64)

    for s_i, (_, fols) in enumerate(singulions):
        t_lines, b_lines = [], []
        tc_c = ts_c = td_c = tt_c = 0
        bc_c = bs_c = bd_c = bt_c = 0
        for fol in fols:
            fls = fol_p_lines.get(fol, [])
            mid = max(len(fls) // 2, 1)
            t_lines.extend(fls[:mid])
            b_lines.extend(fls[mid:] if len(fls) > 1 else fls)

            rls = raw_line_stats.get(fol, [])
            rmid = max(len(rls) // 2, 1)
            for cc, stot, dc, ttot in rls[:rmid]:
                tc_c += cc; ts_c += stot; td_c += dc; tt_c += ttot
            for cc, stot, dc, ttot in (rls[rmid:] if len(rls) > 1 else rls):
                bc_c += cc; bs_c += stot; bd_c += dc; bt_c += ttot

        for is_ps, ws in t_lines:
            L = len(ws)
            for j, w in enumerate(ws):
                st = peel_fn(w, bool(is_ps and j == 0), j == L - 1)
                if st in v_idx:
                    top_topic[s_i, v_idx[st]] += 1.0
        for is_ps, ws in b_lines:
            L = len(ws)
            for j, w in enumerate(ws):
                st = peel_fn(w, bool(is_ps and j == 0), j == L - 1)
                if st in v_idx:
                    bot_topic[s_i, v_idx[st]] += 1.0

        top_hab[s_i] = _compute_orthographic_habit_vec(t_lines, tc_c / max(ts_c, 1), td_c / max(tt_c, 1))
        bot_hab[s_i] = _compute_orthographic_habit_vec(b_lines, bc_c / max(bs_c, 1), bd_c / max(bt_c, 1))

    # Normalize & compute K x K cosine matrices
    def _tf_cos(X: np.ndarray) -> np.ndarray:
        Y = np.log1p(X)
        nrm = np.maximum(np.linalg.norm(Y, axis=1, keepdims=True), 1e-12)
        U = Y / nrm
        return U @ U.T

    S_top_t, S_bot_t = _tf_cos(top_topic), _tf_cos(bot_topic)
    H_top, H_bot = _norm_rows(top_hab), _norm_rows(bot_hab)
    S_top_h, S_bot_h = H_top @ H_top.T, H_bot @ H_bot.T

    perms = list(itertools.permutations(range(K)))
    sc_top_t = np.array([sum(S_top_t[p[i], p[i + 1]] for i in range(K - 1)) / (K - 1) for p in perms])
    sc_bot_t = np.array([sum(S_bot_t[p[i], p[i + 1]] for i in range(K - 1)) / (K - 1) for p in perms])
    sc_top_h = np.array([sum(S_top_h[p[i], p[i + 1]] for i in range(K - 1)) / (K - 1) for p in perms])
    sc_bot_h = np.array([sum(S_bot_h[p[i], p[i + 1]] for i in range(K - 1)) / (K - 1) for p in perms])

    r_t, p_t = spearmanr(sc_top_t, sc_bot_t)
    r_h, p_h = spearmanr(sc_top_h, sc_bot_h)
    r_xh, p_xh = spearmanr(0.5 * (sc_top_t + sc_bot_t), 0.5 * (sc_top_h + sc_bot_h))

    best_top_h_idx = int(np.argmax(sc_top_h))
    oos_hab_delta = float(sc_bot_h[best_top_h_idx] - sc_bot_h[0])
    return {
        "n_singulions": K,
        "n_permutations": len(perms),
        "n_rare_medium_stems": len(rare_vocab),
        "topic_top_vs_bot_spearman_r": round(float(r_t), 4),
        "topic_top_vs_bot_p": float(p_t),
        "habit_top_vs_bot_spearman_r": round(float(r_h), 4),
        "habit_top_vs_bot_p": float(p_h),
        "habit_oos_delta_over_current": round(oos_hab_delta, 4),
        "cross_view_topic_vs_habit_r": round(float(r_xh), 4),
        "cross_view_topic_vs_habit_p": float(p_xh),
    }


def run_exp85() -> dict:
    print("=" * 72)
    print("EXP 85: CROSS-SCRIBE DRIFT (Q13 / HERBAL-A) & INVERSE VISION -> STEM LOQO")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    raw_line_stats = _parse_raw_folio_line_punct_and_doubt(ROOT / "data/ZL3b-n.txt")

    p_lines_all = [
        (l.folio, bool(l.is_para_start_line), set(), [t.word for t in l.tokens])
        for l in lines if l.locus_class == "P" and len(l.tokens) >= 2
    ]
    _, peel_full, _ = learn_unsupervised_commutation_peeler(p_lines_all)

    fol_p_lines = defaultdict(list)
    fol_order = []
    for l in lines:
        if l.locus_class == "P" and len(l.tokens) >= 2:
            if l.folio not in fol_p_lines:
                fol_order.append(l.folio)
            fol_p_lines[l.folio].append((bool(l.is_para_start_line), [t.word for t in l.tokens]))

    # Group extant folios into singulions ($Q, $B) preserving reading order within each sheet
    bif_map = defaultdict(list)
    for fol in fol_order:
        m = fmeta.get(fol, {})
        if m.get("Q", "?") != "?" and m.get("B", "?") != "?":
            bif_map[(m["Q"], m["B"])].append(fol)

    # 1. Quire 13 ($Q=M, Balneological, Scribe 2, 5 intact 4-page singulions -> 5! = 120)
    q13_sings = sorted(
        [(f"{q}.{b}", fls) for (q, b), fls in bif_map.items() if q == "M" and len(fls) >= 4],
        key=lambda x: x[0],
    )
    # 2. Scribe 1 Herbal-A intact 4-page singulions (sorted by quire/bifolium -> two 6-singulion blocks)
    s1_herbal_sings = sorted(
        [
            (f"{q}.{b}", fls)
            for (q, b), fls in bif_map.items()
            if len(fls) == 4
            and all(fmeta[f].get("H") == "1" and fmeta[f].get("L") == "A" and fmeta[f].get("I") == "H" for f in fls)
        ],
        key=lambda x: (x[0].split(".")[0], int(re.sub(r"\D", "", x[0].split(".")[1]) or "0")),
    )
    q20_sings = sorted(
        [(f"{q}.{b}", fls) for (q, b), fls in bif_map.items() if q == "T" and len(fls) >= 3],
        key=lambda x: x[0],
    )

    blocks_85a = {
        "Scribe3_Quire20_StarredRecipes_6Sing": _evaluate_singulion_block_drift(q20_sings, fol_p_lines, peel_full, raw_line_stats),
        "Scribe2_Quire13_Balneological_5Sing": _evaluate_singulion_block_drift(q13_sings, fol_p_lines, peel_full, raw_line_stats),
        "Scribe1_HerbalA_EarlyQuires_6Sing": _evaluate_singulion_block_drift(s1_herbal_sings[:6], fol_p_lines, peel_full, raw_line_stats),
        "Scribe1_HerbalA_MidQuires_6Sing": _evaluate_singulion_block_drift(s1_herbal_sings[6:12], fol_p_lines, peel_full, raw_line_stats),
    }

    print("\n[85A] Cross-Scribe Singulion Topic vs. Closed-Class Orthographic Habit Drift:")
    for bname, res in blocks_85a.items():
        print(
            f"  {bname:38s} | Topic r={res['topic_top_vs_bot_spearman_r']:+.4f} (p={res['topic_top_vs_bot_p']:.2e}) | "
            f"Habit r={res['habit_top_vs_bot_spearman_r']:+.4f} (p={res['habit_top_vs_bot_p']:.2e}, OOS {res['habit_oos_delta_over_current']:+.3f}) | "
            f"Align r={res['cross_view_topic_vs_habit_r']:+.4f}"
        )

    # ------------------------------------------------------------------
    # [85B] Zero-Text Inverse Visual Botanical Classification -> Blind LOQO Stem Prediction
    # ------------------------------------------------------------------
    vis_db = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))
    dino_db = json.loads((ROOT / "data/ms408_line_margins_and_dinov2.json").read_text(encoding="utf-8"))
    feat16_names = vis_db["feature_names_16d"]

    herbal_fols = sorted(
        f for f, d in vis_db["folios"].items()
        if d.get("section") == "H" and f in dino_db["dinov2_folios"] and f in fol_p_lines
    )

    # Build purely visual feature matrix X_vis (text-erased grayscale DINOv2 root + foliage + ink_shape_24d)
    X_vis = []
    root_minus_canopy = []
    fol_stem_counts = []
    stem_totals_h = Counter()

    for f in herbal_fols:
        vd = vis_db["folios"][f]
        dd = dino_db["dinov2_folios"][f]
        v_vec = np.concatenate([
            np.array(dd["root_texterased_gray_dinov2_64d"][:16], dtype=np.float64),
            np.array(dd["foliage_texterased_gray_dinov2_64d"][:16], dtype=np.float64),
            np.array(vd["ink_shape_24d"], dtype=np.float64),
        ])
        X_vis.append(v_vec)
        ink24 = vd["ink_shape_24d"]
        # Pure color-free pen-ink lower-root contour share minus upper-canopy contour share (zero text/pigment input)
        r_score = float(ink24[20]) - float(ink24[18])
        root_minus_canopy.append(r_score)

        sc = Counter()
        for is_ps, ws in fol_p_lines[f]:
            L = len(ws)
            for j, w in enumerate(ws):
                st = peel_full(w, bool(is_ps and j == 0), j == L - 1)
                sc[st] += 1
                stem_totals_h[st] += 1
        fol_stem_counts.append(sc)

    X_vis = np.array(X_vis, dtype=np.float64)
    X_vis = (X_vis - X_vis.mean(axis=0, keepdims=True)) / np.maximum(X_vis.std(axis=0, keepdims=True), 1e-8)
    root_minus_canopy = np.array(root_minus_canopy, dtype=np.float64)

    cand_stems = sorted([st for st, c in stem_totals_h.items() if c >= 15])
    S_mat = np.zeros((len(herbal_fols), len(cand_stems)), dtype=np.float64)
    for i, sc in enumerate(fol_stem_counts):
        tot = max(sum(sc.values()), 1)
        for j, st in enumerate(cand_stems):
            S_mat[i, j] = sc[st] / tot

    # 1) Blind Leave-One-Quire-Out (LOQO) visual-archetype -> lexical stem-profile cosine vs. same-(Dialect,Scribe) baseline
    quires_h = [fmeta[f].get("Q", "?") for f in herbal_fols]
    strata_h = [(fmeta[f].get("L", "?"), fmeta[f].get("H", "?")) for f in herbal_fols]
    archetype_gains = []

    for q_hold in sorted(set(quires_h)):
        te_idx = [i for i, q in enumerate(quires_h) if q == q_hold]
        tr_idx = [i for i, q in enumerate(quires_h) if q != q_hold]
        if len(te_idx) < 2 or len(tr_idx) < 20:
            continue
        # Fit K=4 visual archetypes strictly on training quires (zero test or text leakage)
        rng = np.random.default_rng(8501)
        centers = X_vis[tr_idx[:4]].copy()
        for _ in range(15):
            dists = np.linalg.norm(X_vis[tr_idx, None, :] - centers[None, :, :], axis=2)
            lbls = np.argmin(dists, axis=1)
            for k in range(4):
                pts = X_vis[tr_idx][lbls == k]
                if len(pts) > 0:
                    centers[k] = pts.mean(axis=0)

        tr_lbls = np.argmin(np.linalg.norm(X_vis[tr_idx, None, :] - centers[None, :, :], axis=2), axis=1)
        for ti in te_idx:
            st_ti = strata_h[ti]
            k_te = int(np.argmin(np.linalg.norm(X_vis[ti] - centers, axis=1)))
            same_arch = [tr_idx[m] for m in range(len(tr_idx)) if strata_h[tr_idx[m]] == st_ti and tr_lbls[m] == k_te]
            same_stratum = [tr_idx[m] for m in range(len(tr_idx)) if strata_h[tr_idx[m]] == st_ti]
            if len(same_arch) < 2 or len(same_stratum) < 5:
                continue
            p_arch = S_mat[same_arch].mean(axis=0)
            p_base = S_mat[same_stratum].mean(axis=0)
            y_true = S_mat[ti]
            if np.linalg.norm(y_true) > 1e-12:
                c_arch = float(np.dot(y_true, p_arch) / (np.linalg.norm(y_true) * max(np.linalg.norm(p_arch), 1e-12)))
                c_base = float(np.dot(y_true, p_base) / (np.linalg.norm(y_true) * max(np.linalg.norm(p_base), 1e-12)))
                archetype_gains.append(c_arch - c_base)

    mean_arch_gain = float(np.mean(archetype_gains)) if archetype_gains else 0.0
    from scipy.stats import wilcoxon
    _, p_arch_wilc = wilcoxon(archetype_gains, alternative="greater") if len(archetype_gains) >= 10 else (0.0, 1.0)

    # 2) Stratified permutation scan across all frequent Herbal stems (`count >= 15`) vs. visual root-prominence
    rng_p = np.random.default_rng(8502)
    stratum_groups = defaultdict(list)
    for i, st_key in enumerate(strata_h):
        stratum_groups[st_key].append(i)

    raw_ps = []
    stem_corrs = []
    for j, st in enumerate(cand_stems):
        obs_r = float(spearmanr(root_minus_canopy, S_mat[:, j])[0])
        ge = 0
        for _ in range(1000):
            perm_y = S_mat[:, j].copy()
            for idxs in stratum_groups.values():
                if len(idxs) > 1:
                    perm_y[idxs] = perm_y[rng_p.permutation(idxs)]
            pr = float(spearmanr(root_minus_canopy, perm_y)[0])
            if abs(pr) >= abs(obs_r) - 1e-12:
                ge += 1
        p_two = (1 + ge) / 1001.0
        raw_ps.append(p_two)
        stem_corrs.append((st, obs_r, p_two))

    bh_qs = benjamini_hochberg(raw_ps)
    n_fdr_surv = sum(1 for q in bh_qs if q < 0.05)
    best_idx = int(np.argmin(raw_ps))

    print("\n[85B] Inverse Visual Botanical Archetype -> Blind LOQO Stem Prediction:")
    print(f"  Blind LOQO K=4 Visual Archetype Cosine Gain over (Dialect,Scribe): {mean_arch_gain:+.5f} (n={len(archetype_gains)} folios, Wilcoxon p={p_arch_wilc:.4f})")
    print(f"  Stratified Scan across {len(cand_stems)} Herbal Stems (>=15x): {n_fdr_surv}/{len(cand_stems)} survive BH-FDR < 0.05 (min q={min(bh_qs):.4f}, top='{stem_corrs[best_idx][0]}' r={stem_corrs[best_idx][1]:+.3f}, raw p={stem_corrs[best_idx][2]:.4f})")

    out = {
        "85A_cross_scribe_singulion_drift": blocks_85a,
        "85B_inverse_visual_archetype_loqo": {
            "n_herbal_folios": len(herbal_fols),
            "n_loqo_scored_folios": len(archetype_gains),
            "mean_visual_archetype_cosine_gain": round(mean_arch_gain, 5),
            "wilcoxon_p_greater": float(p_arch_wilc),
            "n_frequent_stems_tested": len(cand_stems),
            "n_stems_surviving_stratified_bh_fdr_005": int(n_fdr_surv),
            "min_bh_fdr_q": round(float(min(bh_qs)), 4),
            "top_uncorrected_stem": {
                "stem": stem_corrs[best_idx][0],
                "spearman_r": round(stem_corrs[best_idx][1], 4),
                "stratified_perm_p": round(stem_corrs[best_idx][2], 5),
            },
        },
    }
    out_path = ROOT / "results/exp85_scribe_drift_and_inverse_vision.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp85()
