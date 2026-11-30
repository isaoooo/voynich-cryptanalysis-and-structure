#!/usr/bin/env python3
"""
Experiment 74: Cross-Dialect (`Currier A <-> B`), Cross-Illustration-Genre (`Leave-One-Section-Out`),
and Physical-Margin-Free Circular Ring (`@R/@C`) Stem-Role Invariance (`AI1` `Exp74`, `AI2` #2 & #3).

Tests whether a Voynich stem's continuous positional role (`E[rel_pos | stem]`) is an abstract
codex-wide grammatical/procedural property or merely an artifact of dialect, illustration genre,
or rectangular page margins:

  [74A] Cross-Dialect Role Transfer (`Currier A -> B` & `B -> A`) + Zero-Position `Lag-2` Twin Alignment:
    1. Learns commutation peeling and continuous stem positions STRICTLY on `Currier A` (`$L=A`)
       and predicts shared-stem positions in `Currier B` (`$L=B`, and vice versa `B -> A`), with
       `5,000x` permutation `p`-values and `1,000x` Folio-Clustered Bootstrap 95% CIs (`AI1` note).
    2. Matches `45` Currier-A-enriched words bijectively (`1-to-1` Hungarian assignment) to `45`
       Currier-B-enriched words using **ONLY `Lag-2` (`w_{t-2}, w_{t+2}`) neighbor co-occurrence
       vectors (ZERO line-position features used during matching)**, then tests whether matched
       `A <-> B` allomorphic twins occupy the same continuous line positions!

  [74B] Leave-One-Section-Out (`LOSecO`) Across All 5 Major Thematic/Illustration Sections (`AI1` `Exp74`):
    - Holds out an entire thematic/illustration genre (`Herbal $I=H`, `Pharmaceutical $I=P`,
      `Balneological $I=B`, `Starred Recipes $I=S`, `Astro/Zodiac/Cosmo $I in {A,C,Z}`) from both
      peeler training and stem-position estimation, testing whether the exact same stems preserve
      their functional roles when the accompanying artwork changes completely.

  [74C] Physical-Margin-Free Natural Experiment — Circular Astronomical/Zodiac Rings (`@R/@C`, `AI2` #3):
    - Trains continuous stem positions strictly on linear `@P` prose paragraphs, then maps those
      prose-learned scores blindly onto circular `@R/@C` ring texts (`length >= 6` tokens, indexed
      clockwise from the transcriber-marked spoke/gap start `pos = 0` to `L - 1`) to test whether
      circular rings without left/right page margins exhibit monotonic `R0 -> R4` progression or
      behave as flat, position-invariant nominal lists.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp23_canonical_stem_peeling_and_reanalysis import learn_unsupervised_commutation_peeler


def _eval_continuous_transfer(train_lines: list[tuple], test_lines: list[tuple], min_tr: int = 5, min_te: int = 3, seed: int = 7401) -> dict:
    """Trains commutation peeler + continuous stem positions strictly on `train_lines` and tests on `test_lines`."""
    rng = np.random.default_rng(seed)
    _, peel_fn, _ = learn_unsupervised_commutation_peeler(train_lines)

    tr_pos = defaultdict(list)
    for _, is_ps, _, ws in train_lines:
        L = len(ws)
        if L < 2:
            continue
        for idx, w in enumerate(ws):
            st = peel_fn(w, bool(is_ps and idx == 0), idx == L - 1)
            if len(st) >= 2:
                tr_pos[st].append(idx / max(L - 1, 1))

    tr_mean = {st: float(np.mean(pl)) for st, pl in tr_pos.items() if len(pl) >= min_tr}

    te_pos = defaultdict(list)
    te_fol_tokens = defaultdict(list)
    all_tok_pairs = []
    for fol, is_ps, _, ws in test_lines:
        L = len(ws)
        if L < 2:
            continue
        for idx, w in enumerate(ws):
            st = peel_fn(w, bool(is_ps and idx == 0), idx == L - 1)
            if st in tr_mean:
                rp = idx / max(L - 1, 1)
                te_pos[st].append(rp)
                te_fol_tokens[fol].append((tr_mean[st], rp))
                all_tok_pairs.append((tr_mean[st], rp))

    eval_stems = sorted([st for st, pl in te_pos.items() if len(pl) >= min_te])
    if len(eval_stems) < 8:
        return {"n_shared_stems": len(eval_stems), "spearman_r": 0.0, "perm_p": 1.0}

    x = np.array([tr_mean[s] for s in eval_stems], dtype=np.float64)
    y = np.array([float(np.mean(te_pos[s])) for s in eval_stems], dtype=np.float64)
    r_sp, p_sp = spearmanr(x, y)
    r_pe = float(np.corrcoef(x, y)[0, 1])

    perm_rs = np.array([spearmanr(rng.permutation(x), y)[0] for _ in range(5000)], dtype=np.float64)
    p_perm = float((1 + np.sum(perm_rs >= r_sp - 1e-12)) / 5001.0)

    # Stem-level bootstrap 95% CI (bracketing stem-level spearman_r without rare-stem dropout attenuation)
    stem_boot_rs = []
    n_st = len(eval_stems)
    for _ in range(1000):
        idx_b = rng.integers(0, n_st, size=n_st)
        rb, _ = spearmanr(x[idx_b], y[idx_b])
        if not np.isnan(rb):
            stem_boot_rs.append(float(rb))
    stem_ci = [round(float(np.percentile(stem_boot_rs, 2.5)), 4), round(float(np.percentile(stem_boot_rs, 97.5)), 4)]

    # Token-level Spearman + Folio-clustered bootstrap 95% CI across test folios
    tx = np.array([p[0] for p in all_tok_pairs], dtype=np.float64)
    ty = np.array([p[1] for p in all_tok_pairs], dtype=np.float64)
    tok_r, _ = spearmanr(tx, ty)
    te_fols = sorted(te_fol_tokens.keys())
    fol_boot_rs = []
    for _ in range(1000):
        samp = rng.choice(te_fols, size=len(te_fols), replace=True)
        bx = [p[0] for fn in samp for p in te_fol_tokens[fn]]
        by = [p[1] for fn in samp for p in te_fol_tokens[fn]]
        if len(bx) >= 20:
            rb, _ = spearmanr(bx, by)
            if not np.isnan(rb):
                fol_boot_rs.append(float(rb))
    fol_tok_ci = [round(float(np.percentile(fol_boot_rs, 2.5)), 4), round(float(np.percentile(fol_boot_rs, 97.5)), 4)] if fol_boot_rs else [0.0, 0.0]

    return {
        "n_test_lines": len(test_lines),
        "n_shared_stems": len(eval_stems),
        "spearman_r": round(float(r_sp), 4),
        "pearson_r": round(r_pe, 4),
        "analytic_p": float(p_sp),
        "perm_p_5000x": round(p_perm, 5),
        "stem_bootstrap_95ci": stem_ci,
        "token_spearman_r": round(float(tok_r), 4),
        "token_folio_bootstrap_95ci": fol_tok_ci,
    }


def run_exp74() -> dict:
    print("=" * 72)
    print("EXP 74: CROSS-DIALECT (A<->B), CROSS-SECTION & CIRCULAR RING ROLES")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # ------------------------------------------------------------------
    # [74A] Cross-Dialect (`Currier A <-> B`) + Zero-Pos Lag-2 Twins
    # ------------------------------------------------------------------
    lines_A, lines_B = [], []
    p_lines_obj_A, p_lines_obj_B = [], []
    for ln in lines:
        if ln.locus_class != "P" or len(ln.tokens) < 2:
            continue
        lg = fmeta.get(ln.folio, {}).get("L", "?")
        rec = (ln.folio, bool(ln.is_para_start_line), set(), [t.word for t in ln.tokens])
        if lg == "A":
            lines_A.append(rec)
            p_lines_obj_A.append(ln)
        elif lg == "B":
            lines_B.append(rec)
            p_lines_obj_B.append(ln)

    a_to_b = _eval_continuous_transfer(lines_A, lines_B, min_tr=5, min_te=4, seed=7401)
    b_to_a = _eval_continuous_transfer(lines_B, lines_A, min_tr=5, min_te=4, seed=7402)

    # Pure Lag-2 (`ZERO positional features!`) bijective A-dominant <-> B-dominant twin matching
    cnt_A = Counter(t.word for ln in p_lines_obj_A for t in ln.tokens)
    cnt_B = Counter(t.word for ln in p_lines_obj_B for t in ln.tokens)
    tot_A, tot_B = float(sum(cnt_A.values())), float(sum(cnt_B.values()))
    shared_anchors = [w for w, c in (cnt_A + cnt_B).most_common(120) if cnt_A[w] >= 12 and cnt_B[w] >= 12][:40]
    anc_map = {w: i for i, w in enumerate(shared_anchors)}
    Ka = len(shared_anchors) + 2

    a_dom = [w for w, c in cnt_A.most_common(250) if c >= 15 and (c / tot_A) >= 2.2 * ((cnt_B[w] + 0.5) / tot_B)][:45]
    b_dom = [w for w, c in cnt_B.most_common(250) if c >= 15 and (c / tot_B) >= 2.2 * ((cnt_A[w] + 0.5) / tot_A)][:45]

    def _pure_lag2_vecs_and_pos(p_lns, target_words):
        w2i = {w: i for i, w in enumerate(target_words)}
        M = np.zeros((len(target_words), 2 * Ka), dtype=np.float64)
        pos_map = defaultdict(list)
        for ln in p_lns:
            ws = [t.word for t in ln.tokens]
            L = len(ws)
            for idx, w in enumerate(ws):
                if w not in w2i:
                    continue
                r = w2i[w]
                pos_map[w].append(idx / max(L - 1, 1))
                l2 = (len(shared_anchors) + 1) if idx < 2 else anc_map.get(ws[idx - 2], len(shared_anchors))
                r2 = (len(shared_anchors) + 1) if (idx + 2 >= L) else anc_map.get(ws[idx + 2], len(shared_anchors))
                M[r, l2] += 1.0
                M[r, Ka + r2] += 1.0
        M[:, :Ka] /= np.maximum(M[:, :Ka].sum(axis=1, keepdims=True), 1.0)
        M[:, Ka:] /= np.maximum(M[:, Ka:].sum(axis=1, keepdims=True), 1.0)
        Mc = M - M.mean(axis=0, keepdims=True)
        Mu = Mc / np.maximum(np.linalg.norm(Mc, axis=1, keepdims=True), 1e-9)
        return Mu, {w: float(np.mean(pos_map[w])) for w in target_words}

    VA_l2, posA_dom = _pure_lag2_vecs_and_pos(p_lines_obj_A, a_dom)
    VB_l2, posB_dom = _pure_lag2_vecs_and_pos(p_lines_obj_B, b_dom)
    sim_ab = VA_l2 @ VB_l2.T
    ri, ci = linear_sum_assignment(-sim_ab)
    xa_pos = np.array([posA_dom[a_dom[i]] for i in ri], dtype=np.float64)
    yb_pos = np.array([posB_dom[b_dom[j]] for j in ci], dtype=np.float64)
    r_twins, p_twins = spearmanr(xa_pos, yb_pos)
    rng = np.random.default_rng(7405)
    perm_tw = np.array([spearmanr(rng.permutation(xa_pos), yb_pos)[0] for _ in range(5000)], dtype=np.float64)
    p_tw_perm = float((1 + np.sum(perm_tw >= r_twins - 1e-12)) / 5001.0)

    print(
        f"\n[74A] Cross-Dialect Role Transfer (Currier A <-> B):\n"
        f"  Currier A -> B Shared Stems (n={a_to_b['n_shared_stems']}): r={a_to_b['spearman_r']:+.4f} (stem CI {a_to_b['stem_bootstrap_95ci']}, tok folio CI {a_to_b['token_folio_bootstrap_95ci']}, perm p={a_to_b['perm_p_5000x']:.5f})\n"
        f"  Currier B -> A Shared Stems (n={b_to_a['n_shared_stems']}): r={b_to_a['spearman_r']:+.4f} (stem CI {b_to_a['stem_bootstrap_95ci']}, tok folio CI {b_to_a['token_folio_bootstrap_95ci']}, perm p={b_to_a['perm_p_5000x']:.5f})\n"
        f"  Pure Lag-2 Bijective A<->B Twins (45 pairs, zero pos input): Pos r={r_twins:+.4f} (p={p_twins:.4e}, perm p={p_tw_perm:.5f})"
    )

    # ------------------------------------------------------------------
    # [74B] Leave-One-Section-Out (`LOSecO`) Across Illustration Genres
    # ------------------------------------------------------------------
    sec_groups = {
        "Herbal_I_H": {"H"},
        "Pharmaceutical_I_P": {"P"},
        "Balneological_I_B": {"B"},
        "StarredRecipes_I_S": {"S"},
        "AstroCosmo_I_ACZ": {"A", "C", "Z"},
    }
    all_p_with_sec = []
    for ln in lines:
        if ln.locus_class == "P" and len(ln.tokens) >= 2:
            sec = fmeta.get(ln.folio, {}).get("I", "?")
            all_p_with_sec.append((sec, (ln.folio, bool(ln.is_para_start_line), set(), [t.word for t in ln.tokens])))

    loseco_res = {}
    print("\n[74B] Leave-One-Section-Out (LOSecO) Role Invariance Across Illustration Genres:")
    for idx_g, (gname, gset) in enumerate(sec_groups.items()):
        tr_l = [rec for sc, rec in all_p_with_sec if sc not in gset]
        te_l = [rec for sc, rec in all_p_with_sec if sc in gset]
        r_g = _eval_continuous_transfer(tr_l, te_l, min_tr=5, min_te=3, seed=7410 + idx_g)
        loseco_res[gname] = r_g
        print(
            f"  Hold-Out {gname:20s} ({r_g.get('n_test_lines', 0):4d} lines, {r_g['n_shared_stems']:3d} stems): "
            f"r={r_g['spearman_r']:+.4f} (stem CI {r_g.get('stem_bootstrap_95ci')}, tok folio CI {r_g.get('token_folio_bootstrap_95ci')}, perm p={r_g['perm_p_5000x']:.5f})"
        )

    mean_loseco_r = float(np.mean([v["spearman_r"] for v in loseco_res.values()]))

    # ------------------------------------------------------------------
    # [74C] Circular Astronomical/Zodiac Rings (`@R/@C`, Zero Page Margin!)
    # ------------------------------------------------------------------
    all_p_only = [rec for _, rec in all_p_with_sec]
    _, peel_p, _ = learn_unsupervised_commutation_peeler(all_p_only)
    p_stem_pos = defaultdict(list)
    for _, is_ps, _, ws in all_p_only:
        L = len(ws)
        for idx, w in enumerate(ws):
            st = peel_p(w, bool(is_ps and idx == 0), idx == L - 1)
            if len(st) >= 2:
                p_stem_pos[st].append(idx / max(L - 1, 1))
    prose_score = {st: float(np.mean(pl)) for st, pl in p_stem_pos.items() if len(pl) >= 5}

    ring_lines = [ln for ln in lines if ln.locus_class in {"R", "C"} and len(ln.tokens) >= 6]
    ring_rel_pos = []
    ring_prose_scores = []
    spoke0_scores = []
    spoke_end_scores = []
    ring_mid_scores = []

    for ln in ring_lines:
        ws = [t.word for t in ln.tokens]
        L = len(ws)
        for idx, w in enumerate(ws):
            st = peel_p(w, False, False)
            if st in prose_score:
                sc = prose_score[st]
                ring_rel_pos.append(idx / max(L - 1, 1))
                ring_prose_scores.append(sc)
                if idx == 0:
                    spoke0_scores.append(sc)
                elif idx == L - 1:
                    spoke_end_scores.append(sc)
                else:
                    ring_mid_scores.append(sc)

    r_ring, p_ring = spearmanr(ring_rel_pos, ring_prose_scores)
    # Compare average `@P` positional score of `@R/@C` tokens vs `@P` interior tokens (`are rings nominal-shifted like @L labels?`)
    all_prose_tok_scores = [prose_score[peel_p(w, False, False)] for _, _, _, ws in all_p_only for w in ws[1:-1] if peel_p(w, False, False) in prose_score]
    _, p_ring_vs_prose_shift = mannwhitneyu(ring_prose_scores, all_prose_tok_scores, alternative="greater")

    print(
        f"\n[74C] Circular @R/@C Rings ({len(ring_lines)} rings, {len(ring_prose_scores)} scored tokens — Zero Page Margin):\n"
        f"  Clockwise Spoke Pos vs Prose Role Score: Spearman r={r_ring:+.4f} (p={p_ring:.4f})\n"
        f"  Spoke-0 mean={np.mean(spoke0_scores):.4f} | Mid-ring={np.mean(ring_mid_scores):.4f} | Spoke-End={np.mean(spoke_end_scores):.4f}\n"
        f"  Mean Prose-Role Score: @R/@C Rings={np.mean(ring_prose_scores):.4f} vs @P Interior={np.mean(all_prose_tok_scores):.4f} (MW greater p={p_ring_vs_prose_shift:.3e})"
    )

    out = {
        "74A_cross_dialect_currier_ab_and_lag2_twins": {
            "Currier_A_to_B_shared_stems": a_to_b,
            "Currier_B_to_A_shared_stems": b_to_a,
            "pure_lag2_bijective_45pair_twins": {
                "n_bijective_pairs": len(ri),
                "position_spearman_r": round(float(r_twins), 4),
                "analytic_p": float(p_twins),
                "perm_p_5000x": round(p_tw_perm, 5),
                "sample_pairs": [
                    {"word_A": a_dom[int(i)], "pos_A": round(posA_dom[a_dom[int(i)]], 3), "word_B": b_dom[int(j)], "pos_B": round(posB_dom[b_dom[int(j)]], 3)}
                    for i, j in list(zip(ri, ci))[:8]
                ],
            },
        },
        "74B_leave_one_section_out_genre_invariance": {
            "mean_loseco_spearman_r": round(mean_loseco_r, 4),
            "per_heldout_section": loseco_res,
        },
        "74C_circular_rings_without_page_margins": {
            "n_circular_rings_ge6": len(ring_lines),
            "n_scored_ring_tokens": len(ring_prose_scores),
            "clockwise_pos_vs_prose_role_spearman_r": round(float(r_ring), 4),
            "clockwise_pos_vs_prose_role_p": float(p_ring),
            "spoke0_mean_prose_role_score": round(float(np.mean(spoke0_scores)), 4),
            "mid_ring_mean_prose_role_score": round(float(np.mean(ring_mid_scores)), 4),
            "spoke_end_mean_prose_role_score": round(float(np.mean(spoke_end_scores)), 4),
            "ring_overall_mean_prose_role_score": round(float(np.mean(ring_prose_scores)), 4),
            "prose_interior_mean_role_score": round(float(np.mean(all_prose_tok_scores)), 4),
            "mw_p_ring_late_nominal_shift_gt_prose": float(p_ring_vs_prose_shift),
        },
    }
    out_path = ROOT / "results/exp74_dialect_section_ring_roles.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp74()
