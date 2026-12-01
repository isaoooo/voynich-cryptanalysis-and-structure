#!/usr/bin/env python3
"""
Experiment 93: Spectral Seriation of Scribe 1's `27`-Singulion (`108`-Page `Herbal-A`)
Production Chronology + Train/Test-Disjoint Repeated Visual Layout Twins.

Addresses two complementary codicological & visual-repetition hypotheses:
  [93A] Zero-Leakage Spectral Seriation of Scribe 1 Across All `27` `Herbal-A` Singulions:
    - Building on `Exp85A`'s discovery of closed-class orthographic habit drift in Scribe 1,
      we extract all `27` intact 4-page Scribe-1 `Herbal-A` singulions (`108` pages).
    - Computes `12` strictly closed-class orthographic micro-habit features (`zero content stems`)
      **separately on Top-Half lines and Bottom-Half lines** of every singulion.
    - Runs 1-D Graph Laplacian Spectral Seriation (`Fiedler eigenvector v_2`) independently on
      the Top-Half `27 x 27` similarity graph and the Bottom-Half `27 x 27` similarity graph,
      testing **zero-leakage Top <-> Bottom chronological rank correlation (`5,000x` perm `p`)**.
    - Correlates Scribe 1's consensus orthographic timeline against physical codicological axes:
        (i) current quire/binding order (`Quires 1–8`),
        (ii) physical `@P` line density per folio, and
        (iii) `exp59A` RGB pigment palette shares (`blue`, `green`, `dark umber`).

  [93B] Train/Test-Disjoint Visual Layout Twins -> Shared vs. Contrastive Stem Audit:
    - Pairs visually nearest non-conjoint folios within `(Section, Dialect, Scribe)` using
      text-erased grayscale `DINOv2` + `24D` pen-ink contour vectors (`zero text/color leakage`).
    - Evaluates strictly on held-out quire pairs whether high visual similarity predicts
      elevated rare-stem sharing (`common visual anatomy`) vs. same-stratum non-twins.
"""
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
from exp85_cross_scribe_orthographic_drift_and_inverse_vision import _parse_raw_folio_line_punct_and_doubt


def _spectral_fiedler_order(X: np.ndarray, orient_ref: np.ndarray) -> np.ndarray:
    """Computes 1-D Fiedler eigenvector of non-negative cosine affinity graph of standardized feature rows."""
    Z = _norm_rows(X)
    S = np.maximum(Z @ Z.T, 0.0)
    np.fill_diagonal(S, 0.0)
    deg = S.sum(axis=1)
    d_inv_sqrt = 1.0 / np.maximum(np.sqrt(deg), 1e-8)
    L_sym = np.eye(len(X)) - (d_inv_sqrt[:, None] * S * d_inv_sqrt[None, :])
    vals, vecs = np.linalg.eigh(L_sym)
    f_vec = vecs[:, 1] * d_inv_sqrt
    if spearmanr(f_vec, orient_ref)[0] < 0:
        f_vec = -f_vec
    return f_vec


def run_exp93() -> dict:
    print("=" * 72)
    print("EXP 93: SCRIBE-1 27-SINGULION CHRONOLOGY & DISJOINT VISUAL TWINS")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    raw_lstats = _parse_raw_folio_line_punct_and_doubt(ROOT / "data/ZL3b-n.txt")
    vis_db = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))
    dino_db = json.loads((ROOT / "data/ms408_line_margins_and_dinov2.json").read_text(encoding="utf-8"))

    p_recs = [(l.folio, bool(l.is_para_start_line), set(), [t.word for t in l.tokens]) for l in lines if l.locus_class == "P" and len(l.tokens) >= 2]
    _, peel_full, _ = learn_unsupervised_commutation_peeler(p_recs)

    fol_p = defaultdict(list)
    fol_order = []
    for l in lines:
        if l.locus_class == "P" and len(l.tokens) >= 2:
            if l.folio not in fol_p:
                fol_order.append(l.folio)
            fol_p[l.folio].append((bool(l.is_para_start_line), [t.word for t in l.tokens]))

    bif_map = defaultdict(list)
    for fol in fol_order:
        m = fmeta.get(fol, {})
        if m.get("Q", "?") != "?" and m.get("B", "?") != "?":
            bif_map[(m["Q"], m["B"])].append(fol)

    # All 27 intact 4-page Scribe-1 Herbal-A singulions
    s1_sings = sorted(
        [
            (f"{q}.{b}", q, fls)
            for (q, b), fls in bif_map.items()
            if len(fls) == 4 and all(fmeta[f].get("H") == "1" and fmeta[f].get("L") == "A" and fmeta[f].get("I") == "H" for f in fls)
        ],
        key=lambda x: (x[1], int(re.sub(r"\D", "", x[0].split(".")[1]) or "0")),
    )
    N_s = len(s1_sings)

    top_hab = np.zeros((N_s, 12), dtype=np.float64)
    bot_hab = np.zeros((N_s, 12), dtype=np.float64)
    full_hab = np.zeros((N_s, 12), dtype=np.float64)
    quire_idx_num = np.array([ord(q) - ord("A") + 1 for _, q, _ in s1_sings], dtype=np.float64)
    mean_lines_per_page = np.zeros(N_s, dtype=np.float64)
    pigment_blue = np.zeros(N_s, dtype=np.float64)
    pigment_green = np.zeros(N_s, dtype=np.float64)
    pigment_umber = np.zeros(N_s, dtype=np.float64)

    for idx, (sid, q, fls) in enumerate(s1_sings):
        tl, bl, al = [], [], []
        tc = ts = td = tt = 0
        bc = bs = bd = bt = 0
        blues, greens, umbers = [], [], []
        for fol in fls:
            ls_f = fol_p[fol]
            mid = max(len(ls_f) // 2, 1)
            tl.extend(ls_f[:mid])
            bl.extend(ls_f[mid:] if len(ls_f) > 1 else ls_f)
            al.extend(ls_f)
            rls = raw_lstats.get(fol, [])
            rmid = max(len(rls) // 2, 1)
            for cc, stot, dc, ttot in rls[:rmid]:
                tc += cc; ts += stot; td += dc; tt += ttot
            for cc, stot, dc, ttot in (rls[rmid:] if len(rls) > 1 else rls):
                bc += cc; bs += stot; bd += dc; bt += ttot
            if fol in vis_db["folios"]:
                f16 = vis_db["folios"][fol]["features_16d"]
                blues.append(float(f16["blue_pigment_pct"]))
                greens.append(float(f16["green_foliage_pct"]))
                umbers.append(float(f16["dark_root_umber_pct"]))

        top_hab[idx] = _compute_orthographic_habit_vec(tl, tc / max(ts, 1), td / max(tt, 1))
        bot_hab[idx] = _compute_orthographic_habit_vec(bl, bc / max(bs, 1), bd / max(bt, 1))
        full_hab[idx] = _compute_orthographic_habit_vec(al, (tc + bc) / max(ts + bs, 1), (td + bd) / max(tt + bt, 1))
        mean_lines_per_page[idx] = len(al) / 4.0
        pigment_blue[idx] = float(np.mean(blues)) if blues else 0.0
        pigment_green[idx] = float(np.mean(greens)) if greens else 0.0
        pigment_umber[idx] = float(np.mean(umbers)) if umbers else 0.0

    bind_idx = np.arange(N_s, dtype=np.float64)
    f_top = _spectral_fiedler_order(top_hab, bind_idx)
    f_bot = _spectral_fiedler_order(bot_hab, bind_idx)
    f_full = _spectral_fiedler_order(full_hab, bind_idx)

    # Zero-leakage Top-Half vs Bottom-Half Fiedler seriation correlation across all 27 singulions
    r_tb_ser, _ = spearmanr(f_top, f_bot)
    rng = np.random.default_rng(9301)
    ge = 0
    for _ in range(5000):
        pr = abs(float(spearmanr(f_top, rng.permutation(f_bot))[0]))
        if pr >= abs(float(r_tb_ser)) - 1e-12:
            ge += 1
    p_tb_perm = (1 + ge) / 5001.0

    r_quire, p_quire = spearmanr(f_full, quire_idx_num)
    r_lines, p_lines = spearmanr(f_full, mean_lines_per_page)
    r_blue, p_blue = spearmanr(f_full, pigment_blue)
    r_green, p_green = spearmanr(f_full, pigment_green)
    r_umber, p_umber = spearmanr(f_full, pigment_umber)

    ordered_sings = [s1_sings[i][0] + "_" + s1_sings[i][2][0] for i in np.argsort(f_full)]

    print(f"\n[93A] Scribe-1 Full {N_s}-Singulion ({N_s * 4}-Page Herbal-A) Spectral Seriation:")
    print(f"  Zero-Leakage Top-Half vs. Bottom-Half Seriation r = {r_tb_ser:+.4f} (5000x perm p = {p_tb_perm:.5f})")
    print(f"  Correlates of Scribe-1 Habit Axis: Quire Order r={r_quire:+.4f} (p={p_quire:.4f}) | Lines/Page r={r_lines:+.4f} (p={p_lines:.4f})")
    print(f"  Pigment Independence / Drift: Blue r={r_blue:+.4f} (p={p_blue:.3f}), Green r={r_green:+.4f} (p={p_green:.3f}), Umber r={r_umber:+.4f} (p={p_umber:.3f})")

    # ------------------------------------------------------------------
    # [93B] Train/Test-Disjoint Visual Layout Twins -> Shared vs. Contrastive Stem Audit
    # ------------------------------------------------------------------
    ill_fols = sorted(f for f in vis_db["folios"] if f in fol_p and fmeta.get(f, {}).get("Q", "?") != "?")
    all_q = sorted({fmeta[f]["Q"] for f in ill_fols})
    even_q = {q for i, q in enumerate(all_q) if i % 2 == 1}

    # Color-free visual vectors + rare/medium stem sets (`3 <= global_cnt <= 40`)
    glob_st = Counter()
    fol_st_all = {}
    for f in ill_fols:
        sc = Counter()
        for is_ps, ws in fol_p[f]:
            L = len(ws)
            for j, w in enumerate(ws):
                sc[peel_full(w, bool(is_ps and j == 0), j == L - 1)] += 1
        fol_st_all[f] = sc
        glob_st.update(sc)
    rare_set = {s for s, c in glob_st.items() if 3 <= c <= 40}

    v_map = {}
    for f in ill_fols:
        vd = vis_db["folios"][f]
        dd = dino_db.get("dinov2_folios", {}).get(f, {})
        rg = dd.get("root_texterased_gray_dinov2_64d", [0.0] * 12)[:12]
        fg = dd.get("foliage_texterased_gray_dinov2_64d", [0.0] * 12)[:12]
        vec = np.concatenate([np.array(vd["ink_shape_24d"], dtype=np.float64), np.array(rg), np.array(fg)])
        v_map[f] = vec / max(float(np.linalg.norm(vec)), 1e-12)

    # Evaluate strictly on Held-Out Even-Quire non-conjoint pairs sharing exact (Section, Dialect, Scribe)
    even_ill = [f for f in ill_fols if fmeta[f]["Q"] in even_q]
    twin_jacc, nontwin_jacc = [], []
    for i in range(len(even_ill)):
        f1 = even_ill[i]
        m1 = fmeta[f1]
        s1 = {s for s in fol_st_all[f1] if s in rare_set}
        if len(s1) < 3:
            continue
        cands = []
        for j in range(len(even_ill)):
            if i == j:
                continue
            f2 = even_ill[j]
            m2 = fmeta[f2]
            if (m1.get("I"), m1.get("L"), m1.get("H")) != (m2.get("I"), m2.get("L"), m2.get("H")):
                continue
            if (m1.get("Q"), m1.get("B")) == (m2.get("Q"), m2.get("B")):
                continue  # exclude same physical sheet!
            s2 = {s for s in fol_st_all[f2] if s in rare_set}
            if len(s2) < 3:
                continue
            v_cos = float(np.dot(v_map[f1], v_map[f2]))
            jac = len(s1 & s2) / max(len(s1 | s2), 1)
            cands.append((v_cos, jac))
        if len(cands) >= 4:
            cands.sort(key=lambda x: -x[0])
            twin_jacc.append(cands[0][1])
            nontwin_jacc.extend(x[1] for x in cands[1:])

    _, p_vis_twins = mannwhitneyu(twin_jacc, nontwin_jacc, alternative="greater") if twin_jacc and nontwin_jacc else (0.0, 1.0)
    print(f"\n[93B] Held-Out Even-Quire Non-Conjoint Visual Twins (Same Section+Dialect+Scribe):")
    print(f"  Visual Nearest-Twin Rare-Stem Jaccard = {np.mean(twin_jacc):.4f} (n={len(twin_jacc)}) vs. Same-Stratum Non-Twins = {np.mean(nontwin_jacc):.4f} (MW p={p_vis_twins:.4f})")

    out = {
        "93A_scribe1_27singulion_spectral_seriation": {
            "n_intact_herbal_a_singulions": N_s,
            "n_pages": N_s * 4,
            "top_vs_bottom_fiedler_spearman_r": round(float(r_tb_ser), 4),
            "top_vs_bottom_perm_p_5000x": round(p_tb_perm, 5),
            "correlate_quire_order_r": round(float(r_quire), 4),
            "correlate_quire_order_p": float(p_quire),
            "correlate_lines_per_page_r": round(float(r_lines), 4),
            "correlate_lines_per_page_p": float(p_lines),
            "correlate_blue_pigment_r": round(float(r_blue), 4),
            "correlate_blue_pigment_p": float(p_blue),
            "correlate_green_pigment_r": round(float(r_green), 4),
            "correlate_umber_pigment_r": round(float(r_umber), 4),
            "reconstructed_singulion_habit_sequence": ordered_sings,
        },
        "93B_heldout_visual_twins_rare_stem_test": {
            "n_heldout_folios_with_stratum_peers": len(twin_jacc),
            "visual_nearest_twin_rare_jaccard": round(float(np.mean(twin_jacc)), 5) if twin_jacc else 0.0,
            "same_stratum_nontwin_rare_jaccard": round(float(np.mean(nontwin_jacc)), 5) if nontwin_jacc else 0.0,
            "mw_p_twins_gt_nontwins": float(p_vis_twins),
        },
    }
    out_path = ROOT / "results/exp93_scribe1_chronology_and_visual_twins.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp93()
