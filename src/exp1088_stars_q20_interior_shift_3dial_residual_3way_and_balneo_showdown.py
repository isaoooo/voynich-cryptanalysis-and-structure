#!/usr/bin/env python3
"""
Exp1088 (Layer-4 Direct Dissection — Stars Q20 Pure-Interior 1st->2nd Half Shift:
3-Dial Decomposition, 36-Affix Linear Residualization, 3-Way Early/Mid/Late &
Line-Position Gradation vs 2-Stage Switch, and Balneo Q13 + Shanghan Lun Showdown):
Dissects the genuine pure-interior (Line-1 & Final-Line excluded) 1st-half -> 2nd-half
directional shift found in Stars Q20 in Exp1085 (Raw JSD z=+3.37, No-a/e z=+2.56):
  Part A (3-Dial Decomposition & 36-Affix Linear Residualization vs Shanghan Lun):
    Measures 1st->2nd shift independently on Raw Word, Left-18, Right-18, Stem Top-50,
    No-a/e Skeleton, AND Pure Stem Residual after linearly regressing out all 36 affixes
    (18 Left + 18 Right), plus BH-FDR ranking of individual shifting affixes/stems.
  Part B (Monotonic Line-Position Gradation vs Mid-Paragraph 2-Stage Switch):
    Splits >=5-line Q20 paragraphs into 3 interior thirds (Early / Mid / Late), compares
    linear line-position regression vs mid-paragraph step switch on OOF shift scores, and
    tests strict Line-2 & Penultimate exclusion (lines[2:-2] on >=6-line paragraphs).
  Part C (Same Currier B Balneo Q13 Comparison):
    Runs the exact same pure-interior 1st->2nd shift & 3-dial residualization on Balneo Q13.
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import ttest_rel

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    q = np.empty(m, dtype=float)
    prev = 1.0
    for rank_rev in range(m - 1, -1, -1):
        idx = order[rank_rev]
        val = min(prev, pvals[idx] * m / (rank_rev + 1))
        q[idx] = val
        prev = val
    return [float(x) for x in q]


def eval_half_shift(H1: np.ndarray, H2: np.ndarray, rng: np.random.Generator, n_swap: int = 1000) -> dict:
    """Paired 1st-half vs 2nd-half shift: JSD swap z/p + 5-fold CV paired accuracy."""
    n = len(H1)
    if n < 10:
        return {"n": n, "jsd_swap_z": 0.0, "jsd_swap_p": 1.0, "cv5_acc_pct": 50.0}
    p1 = H1.sum(axis=0) + 1e-6; p1 /= p1.sum()
    p2 = H2.sum(axis=0) + 1e-6; p2 /= p2.sum()
    obs_jsd = float(jensenshannon(p1, p2) ** 2)
    nulls = []
    for _ in range(n_swap):
        flips = rng.random(n) < 0.5
        s1 = H1[~flips].sum(axis=0) + H2[flips].sum(axis=0) + 1e-6
        s2 = H2[~flips].sum(axis=0) + H1[flips].sum(axis=0) + 1e-6
        s1 /= s1.sum(); s2 /= s2.sum()
        nulls.append(float(jensenshannon(s1, s2) ** 2))
    na = np.array(nulls)
    jz = float((obs_jsd - na.mean()) / (na.std() + 1e-12))
    jp = float((np.sum(na >= obs_jsd - 1e-15) + 1) / (n_swap + 1))

    # 5-fold CV paired accuracy
    perm = rng.permutation(n)
    folds = np.array_split(perm, 5)
    corr, tot = 0, 0
    for fi in range(5):
        te = folds[fi]
        tr = np.concatenate([folds[j] for j in range(5) if j != fi])
        diff_tr = H2[tr] - H1[tr]
        w = diff_tr.mean(axis=0) / (diff_tr.std(axis=0) + 0.05)
        sc = (H2[te] - H1[te]) @ w
        corr += int(np.sum(sc > 0))
        tot += len(te)
    return {
        "n": n,
        "obs_jsd_bits": round(obs_jsd / np.log(2), 5),
        "null_jsd_bits": round(float(na.mean()) / np.log(2), 5),
        "jsd_swap_z": round(jz, 2),
        "jsd_swap_p": float(f"{jp:.4e}"),
        "cv5_acc_pct": round(100.0 * corr / max(tot, 1), 2),
    }


def eval_residual_shift(S1: np.ndarray, S2: np.ndarray, A1: np.ndarray, A2: np.ndarray, rng: np.random.Generator, n_swap: int = 1000) -> dict:
    """
    Linearly residualize all 36 affixes A from stem matrix S using Ridge (alpha=1e-2)
    on stacked halves [S1; S2] ~ [A1; A2], then test whether residualized (R2 - R1)
    retains a genuine directional 1st->2nd shift via 1,000x within-paragraph sign-flip
    of L2 mean-difference norm and 5-fold CV paired accuracy.
    """
    n = len(S1)
    X = np.vstack([A1, A2])
    Y = np.vstack([S1, S2])
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    # Ridge regression B = (X^T X + alpha I)^-1 X^T Y
    alpha = 1e-2
    B = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(Xc.shape[1]), Xc.T @ Yc)
    Yhat = Xc @ B
    Res = Yc - Yhat
    R1, R2 = Res[:n], Res[n:]

    # Variance explained in S by A
    ss_tot = float(np.sum(Yc ** 2))
    ss_res = float(np.sum(Res ** 2))
    r2_affix_on_stem = 1.0 - ss_res / max(ss_tot, 1e-12)

    # Raw stem L2 shift vs Residual stem L2 shift
    raw_diff = S2 - S1
    res_diff = R2 - R1
    obs_raw_l2 = float(np.linalg.norm(raw_diff.mean(axis=0)))
    obs_res_l2 = float(np.linalg.norm(res_diff.mean(axis=0)))

    null_raw, null_res = [], []
    for _ in range(n_swap):
        signs = np.where(rng.random(n) < 0.5, 1.0, -1.0)[:, None]
        null_raw.append(float(np.linalg.norm((raw_diff * signs).mean(axis=0))))
        null_res.append(float(np.linalg.norm((res_diff * signs).mean(axis=0))))
    nra, nre = np.array(null_raw), np.array(null_res)
    z_raw = float((obs_raw_l2 - nra.mean()) / (nra.std() + 1e-12))
    p_raw = float((np.sum(nra >= obs_raw_l2 - 1e-15) + 1) / (n_swap + 1))
    z_res = float((obs_res_l2 - nre.mean()) / (nre.std() + 1e-12))
    p_res = float((np.sum(nre >= obs_res_l2 - 1e-15) + 1) / (n_swap + 1))

    # 5-fold CV paired accuracy on residualized stems (fit ridge inside training fold to avoid leakage!)
    perm = rng.permutation(n)
    folds = np.array_split(perm, 5)
    corr, tot = 0, 0
    for fi in range(5):
        te = folds[fi]
        tr = np.concatenate([folds[j] for j in range(5) if j != fi])
        Xtr = np.vstack([A1[tr], A2[tr]]); Ytr = np.vstack([S1[tr], S2[tr]])
        xm, ym = Xtr.mean(axis=0, keepdims=True), Ytr.mean(axis=0, keepdims=True)
        B_f = np.linalg.solve((Xtr - xm).T @ (Xtr - xm) + alpha * np.eye(Xtr.shape[1]), (Xtr - xm).T @ (Ytr - ym))
        R1_tr = (S1[tr] - ym) - (A1[tr] - xm) @ B_f
        R2_tr = (S2[tr] - ym) - (A2[tr] - xm) @ B_f
        dtr = R2_tr - R1_tr
        w = dtr.mean(axis=0) / (dtr.std(axis=0) + 0.05)
        R1_te = (S1[te] - ym) - (A1[te] - xm) @ B_f
        R2_te = (S2[te] - ym) - (A2[te] - xm) @ B_f
        sc = (R2_te - R1_te) @ w
        corr += int(np.sum(sc > 0))
        tot += len(te)

    return {
        "n": n,
        "r2_36affixes_explaining_stem": round(r2_affix_on_stem, 4),
        "raw_stem_l2": round(obs_raw_l2, 5),
        "raw_stem_z": round(z_raw, 2),
        "raw_stem_p": float(f"{p_raw:.4e}"),
        "residual_stem_l2": round(obs_res_l2, 5),
        "residual_stem_z": round(z_res, 2),
        "residual_stem_p": float(f"{p_res:.4e}"),
        "l2_retained_ratio": round(obs_res_l2 / max(obs_raw_l2, 1e-12), 4),
        "cv5_residual_acc_pct": round(100.0 * corr / max(tot, 1), 2),
    }


def make_freq_mat(half_lists: list[list[str]], vocab: list[str]) -> np.ndarray:
    idx = {t: i for i, t in enumerate(vocab)}
    M = np.zeros((len(half_lists), len(vocab)), dtype=float)
    for r, ts in enumerate(half_lists):
        for t in ts:
            if t in idx:
                M[r, idx[t]] += 1.0
        s = M[r].sum()
        if s > 0:
            M[r] /= s
    return M


def top_shifting_features(H1: np.ndarray, H2: np.ndarray, names: list[str], top_k: int = 8) -> dict:
    pvals = []
    rows = []
    for j, nm in enumerate(names):
        d = H2[:, j] - H1[:, j]
        if np.std(d) < 1e-12:
            t_stat, pv = 0.0, 1.0
        else:
            t_stat, pv = ttest_rel(H2[:, j], H1[:, j])
            pv = float(pv) if np.isfinite(pv) else 1.0
        pvals.append(pv)
        rows.append({
            "feature": nm,
            "mean_h1_pct": round(100.0 * float(H1[:, j].mean()), 3),
            "mean_h2_pct": round(100.0 * float(H2[:, j].mean()), 3),
            "delta_pp": round(100.0 * float(d.mean()), 3),
            "t_stat": round(float(t_stat), 3),
            "p_val": float(f"{pv:.4e}"),
        })
    qs = bh_fdr(pvals)
    for r, q in zip(rows, qs):
        r["q_bh"] = round(q, 4)
    n_bh = sum(1 for q in qs if q < 0.05)
    rows_sorted = sorted(rows, key=lambda x: x["p_val"])
    return {"n_bh_fdr_005": n_bh, "n_tested": len(names), "top_features": rows_sorted[:top_k]}


def extract_section_paragraphs(lines, section_code: str, quire_filter=None) -> list[list[list[str]]]:
    paras = []
    cur_lines, cur_f = [], None
    for r in lines:
        if r.locus_class != "P" or r.section != section_code:
            continue
        if quire_filter and r.quire != quire_filter:
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.is_para_start_line or r.folio != cur_f:
            if cur_lines:
                paras.append(cur_lines)
            cur_lines = [ws]
            cur_f = r.folio
        else:
            cur_lines.append(ws)
    if cur_lines:
        paras.append(cur_lines)
    return paras


def run_exp1088() -> dict:
    print("=== Exp1088: Dissecting Stars Q20 Pure-Interior 1st->2nd Half Shift (3-Dial Residual, 3-Way Gradation vs Step, Balneo Q13 & Shanghan Lun) ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, r2_set, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    left18_vocab = ["<NULL>"] + sorted([p for p in r1_set if p])
    right18_vocab = ["<NULL>"] + sorted([s for s in r3_set if s])

    def decomp(w: str) -> tuple[str, str, str, str]:
        pr, st, su = strip_with_rings(w, r1_s, r3_s)
        pr_k = pr if pr else "<NULL>"
        su_k = su if su else "<NULL>"
        st_k = st if st else w
        sk_k = re.sub(r"[ae]", "", st_k)
        sk_k = sk_k if sk_k else "<V>"
        return pr_k, st_k, su_k, sk_k

    # Global top-50 stems & top-100 raw words/skeletons
    all_stems = [decomp(w)[1] for w in all_p_ws]
    stem50_vocab = [t for t, _ in Counter(all_stems).most_common(50)]
    all_skels = [decomp(w)[3] for w in all_p_ws]
    skel100_vocab = [t for t, _ in Counter(all_skels).most_common(100)]

    rng = np.random.default_rng(1088)

    def analyze_ms408_section(para_lines: list[list[list[str]]], label: str) -> dict:
        # Pure interior: exclude Line-1 AND Final-Line strictly for >=3-line paragraphs
        h1_raw, h2_raw = [], []
        h1_l18, h2_l18 = [], []
        h1_r18, h2_r18 = [], []
        h1_st, h2_st = [], []
        h1_sk, h2_sk = [], []
        valid_paras = []
        for l_list in para_lines:
            if len(l_list) < 3:
                continue
            inter_lines = l_list[1:-1]
            inter_toks = [w for ln in inter_lines for w in ln]
            if len(inter_toks) < 10:
                continue
            valid_paras.append(inter_lines)
            m = len(inter_toks) // 2
            t1, t2 = inter_toks[:m], inter_toks[m:]
            h1_raw.append(t1); h2_raw.append(t2)
            d1 = [decomp(w) for w in t1]; d2 = [decomp(w) for w in t2]
            h1_l18.append([x[0] for x in d1]); h2_l18.append([x[0] for x in d2])
            h1_st.append([x[1] for x in d1]); h2_st.append([x[1] for x in d2])
            h1_r18.append([x[2] for x in d1]); h2_r18.append([x[2] for x in d2])
            h1_sk.append([x[3] for x in d1]); h2_sk.append([x[3] for x in d2])

        raw100 = [t for t, _ in Counter(w for a, b in zip(h1_raw, h2_raw) for w in a + b).most_common(100)]
        M_raw1, M_raw2 = make_freq_mat(h1_raw, raw100), make_freq_mat(h2_raw, raw100)
        M_l1, M_l2 = make_freq_mat(h1_l18, left18_vocab), make_freq_mat(h2_l18, left18_vocab)
        M_r1, M_r2 = make_freq_mat(h1_r18, right18_vocab), make_freq_mat(h2_r18, right18_vocab)
        M_st1, M_st2 = make_freq_mat(h1_st, stem50_vocab), make_freq_mat(h2_st, stem50_vocab)
        M_sk1, M_sk2 = make_freq_mat(h1_sk, skel100_vocab), make_freq_mat(h2_sk, skel100_vocab)
        A1 = np.hstack([M_l1, M_r1])
        A2 = np.hstack([M_l2, M_r2])

        res_raw = eval_half_shift(M_raw1, M_raw2, rng)
        res_l18 = eval_half_shift(M_l1, M_l2, rng)
        res_r18 = eval_half_shift(M_r1, M_r2, rng)
        res_st = eval_half_shift(M_st1, M_st2, rng)
        res_sk = eval_half_shift(M_sk1, M_sk2, rng)
        res_st_resid = eval_residual_shift(M_st1, M_st2, A1, A2, rng)
        res_sk_resid = eval_residual_shift(M_sk1, M_sk2, A1, A2, rng)

        top_l18 = top_shifting_features(M_l1, M_l2, left18_vocab, top_k=6)
        top_r18 = top_shifting_features(M_r1, M_r2, right18_vocab, top_k=6)
        top_st = top_shifting_features(M_st1, M_st2, stem50_vocab, top_k=6)
        top_raw = top_shifting_features(M_raw1, M_raw2, raw100, top_k=6)

        print(
            f"  [{label:14s} n={len(valid_paras):3d}] Raw z={res_raw['jsd_swap_z']:+.2f} (p={res_raw['jsd_swap_p']:.4f}) | "
            f"L18 z={res_l18['jsd_swap_z']:+.2f} (BH={top_l18['n_bh_fdr_005']}/18) | "
            f"R18 z={res_r18['jsd_swap_z']:+.2f} (BH={top_r18['n_bh_fdr_005']}/18) | "
            f"Stem50 z={res_st['jsd_swap_z']:+.2f} (BH={top_st['n_bh_fdr_005']}/50) | "
            f"StemResid z={res_st_resid['residual_stem_z']:+.2f} (p={res_st_resid['residual_stem_p']:.4f}, CV5={res_st_resid['cv5_residual_acc_pct']:.1f}%) | "
            f"SkelResid z={res_sk_resid['residual_stem_z']:+.2f} (p={res_sk_resid['residual_stem_p']:.4f})"
        )

        # Part B: 3-way split (Early / Mid / Late) + Linear Gradation vs Mid-Paragraph Step + Line-2/Penultimate Exclusion
        # Restrict to paragraphs with >= 3 interior lines (>= 5 total lines)
        t1_l, t2_l, t3_l = [], [], []
        # Also test strict lines[2:-2] on >= 6-line paragraphs (>= 4 interior lines)
        deep_h1, deep_h2 = [], []
        deep_l1, deep_l2 = [], []
        deep_r1, deep_r2 = [], []

        # Build combined 36+50=86D feature vector per line for OOF line-position regression
        all_feat_vocab = left18_vocab + right18_vocab + stem50_vocab

        def line_86d(ws: list[str]) -> np.ndarray:
            ds = [decomp(w) for w in ws]
            vl = make_freq_mat([[x[0] for x in ds]], left18_vocab)[0]
            vr = make_freq_mat([[x[2] for x in ds]], right18_vocab)[0]
            vs = make_freq_mat([[x[1] for x in ds]], stem50_vocab)[0]
            return np.concatenate([vl, vr, vs])

        para_line_vecs = []  # list of list of (u_norm, vec86)
        for inter_lines in valid_paras:
            k = len(inter_lines)
            if k >= 3:
                # 3-way split
                i1 = max(1, k // 3)
                i2 = max(i1 + 1, (2 * k) // 3)
                t1_l.append([w for ln in inter_lines[:i1] for w in ln])
                t2_l.append([w for ln in inter_lines[i1:i2] for w in ln])
                t3_l.append([w for ln in inter_lines[i2:] for w in ln])
                lvecs = []
                for li, ln in enumerate(inter_lines):
                    u = li / (k - 1.0)  # 0.0 (Line 2) -> 1.0 (Penultimate)
                    lvecs.append((u, line_86d(ln)))
                para_line_vecs.append(lvecs)
            if k >= 4:
                # Drop Line-2 and Penultimate (i.e. keep inter_lines[1:-1] = original lines[2:-2])
                deep_toks = [w for ln in inter_lines[1:-1] for w in ln]
                if len(deep_toks) >= 10:
                    dm = len(deep_toks) // 2
                    a, b = deep_toks[:dm], deep_toks[dm:]
                    deep_h1.append(a); deep_h2.append(b)
                    da, db = [decomp(w) for w in a], [decomp(w) for w in b]
                    deep_l1.append([x[0] for x in da]); deep_l2.append([x[0] for x in db])
                    deep_r1.append([x[2] for x in da]); deep_r2.append([x[2] for x in db])

        # 3-way JSD on Raw Word (top100) and Combined 36 Affixes
        M_t1 = make_freq_mat(t1_l, raw100); M_t2 = make_freq_mat(t2_l, raw100); M_t3 = make_freq_mat(t3_l, raw100)
        jsd_12 = eval_half_shift(M_t1, M_t2, rng)
        jsd_23 = eval_half_shift(M_t2, M_t3, rng)
        jsd_13 = eval_half_shift(M_t1, M_t3, rng)

        # Deep interior (lines[2:-2], excluding Line-1, Line-2, Penultimate, Final)
        res_deep_raw = eval_half_shift(make_freq_mat(deep_h1, raw100), make_freq_mat(deep_h2, raw100), rng) if len(deep_h1) >= 10 else {"n": len(deep_h1)}
        res_deep_l18 = eval_half_shift(make_freq_mat(deep_l1, left18_vocab), make_freq_mat(deep_l2, left18_vocab), rng) if len(deep_l1) >= 10 else {"n": len(deep_l1)}
        res_deep_r18 = eval_half_shift(make_freq_mat(deep_r1, right18_vocab), make_freq_mat(deep_r2, right18_vocab), rng) if len(deep_r1) >= 10 else {"n": len(deep_r1)}

        # Out-of-fold 86D shift axis projection per line -> compare Linear (u) vs 2-Stage Step (u >= 0.5)
        n_3w = len(para_line_vecs)
        oof_u, oof_y = [], []
        if n_3w >= 10:
            perm3 = rng.permutation(n_3w)
            folds3 = np.array_split(perm3, 5)
            for fi in range(5):
                te = set(folds3[fi].tolist())
                tr_h1, tr_h2 = [], []
                for pi, lvecs in enumerate(para_line_vecs):
                    if pi in te:
                        continue
                    mid = len(lvecs) // 2
                    tr_h1.append(np.mean([v for _, v in lvecs[:mid]], axis=0))
                    tr_h2.append(np.mean([v for _, v in lvecs[mid:]], axis=0))
                dtr = np.array(tr_h2) - np.array(tr_h1)
                w = dtr.mean(axis=0) / (dtr.std(axis=0) + 0.05)
                for pi in te:
                    lvecs = para_line_vecs[pi]
                    pm = np.mean([v for _, v in lvecs], axis=0)
                    for u, v in lvecs:
                        oof_u.append(u)
                        oof_y.append(float((v - pm) @ w))
        oof_u = np.array(oof_u); oof_y = np.array(oof_y)
        if len(oof_u) >= 20:
            # Linear R^2 vs Step (u >= 0.5) R^2, plus partial correlation of step controlling linear u and vice versa
            r_lin = float(np.corrcoef(oof_u, oof_y)[0, 1])
            step_x = (oof_u >= 0.5).astype(float)
            r_step = float(np.corrcoef(step_x, oof_y)[0, 1])
            # Partial r of step | linear u
            def partial_r(a, b, c):
                ra = a - np.polyval(np.polyfit(c, a, 1), c)
                rb = b - np.polyval(np.polyfit(c, b, 1), c)
                return float(np.corrcoef(ra, rb)[0, 1])
            pr_step_given_lin = partial_r(step_x, oof_y, oof_u)
            pr_lin_given_step = partial_r(oof_u, oof_y, step_x)
            # 3-bin mean score: Early (u < 1/3), Mid (1/3 <= u <= 2/3), Late (u > 2/3)
            m_early = float(oof_y[oof_u < 1/3].mean())
            m_mid = float(oof_y[(oof_u >= 1/3) & (oof_u <= 2/3)].mean())
            m_late = float(oof_y[oof_u > 2/3].mean())
        else:
            r_lin = r_step = pr_step_given_lin = pr_lin_given_step = m_early = m_mid = m_late = 0.0

        print(
            f"    3-Way (n={n_3w}): T1->T2 z={jsd_12['jsd_swap_z']:+.2f} | T2->T3 z={jsd_23['jsd_swap_z']:+.2f} | T1->T3 z={jsd_13['jsd_swap_z']:+.2f} || "
            f"OOF r_lin={r_lin:+.3f} vs r_step={r_step:+.3f} (pr_lin|step={pr_lin_given_step:+.3f}, pr_step|lin={pr_step_given_lin:+.3f}) | "
            f"Deep[2:-2] (n={res_deep_raw.get('n',0)}): Raw z={res_deep_raw.get('jsd_swap_z',0):+.2f}, L18 z={res_deep_l18.get('jsd_swap_z',0):+.2f}, R18 z={res_deep_r18.get('jsd_swap_z',0):+.2f}"
        )

        return {
            "n_interior_paras": len(valid_paras),
            "part_a_3dial_and_residual": {
                "raw_word_top100": res_raw,
                "left_18": res_l18,
                "right_18": res_r18,
                "stem_top50": res_st,
                "no_ae_skeleton_top100": res_sk,
                "stem50_residual_ctrl_36affixes": res_st_resid,
                "no_ae_skeleton_residual_ctrl_36affixes": res_sk_resid,
                "top_shifting_left18": top_l18,
                "top_shifting_right18": top_r18,
                "top_shifting_stem50": top_st,
                "top_shifting_raw": top_raw,
            },
            "part_b_gradation_vs_2stage_switch": {
                "n_3way_paras_ge5_lines": n_3w,
                "jsd_early_vs_mid": jsd_12,
                "jsd_mid_vs_late": jsd_23,
                "jsd_early_vs_late": jsd_13,
                "oof_line_position_vs_step": {
                    "n_interior_lines": int(len(oof_u)),
                    "r_linear_position": round(r_lin, 4),
                    "r_mid_step_switch": round(r_step, 4),
                    "partial_r_linear_given_step": round(pr_lin_given_step, 4),
                    "partial_r_step_given_linear": round(pr_step_given_lin, 4),
                    "mean_score_early": round(m_early, 4),
                    "mean_score_mid": round(m_mid, 4),
                    "mean_score_late": round(m_late, 4),
                },
                "deep_interior_lines_2_to_minus2": {
                    "raw_word_top100": res_deep_raw,
                    "left_18": res_deep_l18,
                    "right_18": res_deep_r18,
                },
            },
        }

    q20_paras = extract_section_paragraphs(lines, "S", quire_filter="T")
    balneo_paras = extract_section_paragraphs(lines, "B", quire_filter=None)

    res_q20 = analyze_ms408_section(q20_paras, "Stars_Q20")
    res_bal = analyze_ms408_section(balneo_paras, "Balneo_Q13")

    # Control: Shanghan Lun (local_data/corpora_full/shanghan_lun.txt) — Top-36 function/dosage bigrams residualized from Rank 37..136 content bigrams
    res_sh = {}
    sh_path = ROOT / "local_data/corpora_full/shanghan_lun.txt"
    if sh_path.exists():
        sh_raw = sh_path.read_text(encoding="utf-8", errors="ignore")
        sh_blocks = [b.strip() for b in re.split(r"\n\s*\n|(?=\n[^\n]{2,8}方[：:\n])", sh_raw) if len(re.sub(r"[^\u4e00-\u9fff]", "", b)) >= 36]
        sh_h1, sh_h2 = [], []
        sh_t1, sh_t2, sh_t3 = [], [], []
        all_bg = []
        for blk in sh_blocks:
            ch = re.sub(r"[^\u4e00-\u9fff]", "", blk)
            if len(ch) < 36 or len(ch) > 400:
                continue
            bg = [ch[i:i + 2] for i in range(len(ch) - 1)]
            k = max(3, int(0.15 * len(bg)))
            inter = bg[k:-k]
            if len(inter) < 12:
                continue
            all_bg.extend(inter)
            m = len(inter) // 2
            sh_h1.append(inter[:m]); sh_h2.append(inter[m:])
            i1, i2 = len(inter) // 3, (2 * len(inter)) // 3
            sh_t1.append(inter[:i1]); sh_t2.append(inter[i1:i2]); sh_t3.append(inter[i2:])
        bg_rank = [t for t, _ in Counter(all_bg).most_common(136)]
        top36_fn = bg_rank[:36]
        content100 = bg_rank[36:136]
        A1_sh, A2_sh = make_freq_mat(sh_h1, top36_fn), make_freq_mat(sh_h2, top36_fn)
        S1_sh, S2_sh = make_freq_mat(sh_h1, content100), make_freq_mat(sh_h2, content100)
        sh_top36_shift = eval_half_shift(A1_sh, A2_sh, rng)
        sh_cont_shift = eval_half_shift(S1_sh, S2_sh, rng)
        sh_resid = eval_residual_shift(S1_sh, S2_sh, A1_sh, A2_sh, rng)
        sh_12 = eval_half_shift(make_freq_mat(sh_t1, bg_rank[:100]), make_freq_mat(sh_t2, bg_rank[:100]), rng)
        sh_23 = eval_half_shift(make_freq_mat(sh_t2, bg_rank[:100]), make_freq_mat(sh_t3, bg_rank[:100]), rng)
        sh_13 = eval_half_shift(make_freq_mat(sh_t1, bg_rank[:100]), make_freq_mat(sh_t3, bg_rank[:100]), rng)
        res_sh = {
            "n_interior_formulas": len(sh_h1),
            "top36_highfreq_shift": sh_top36_shift,
            "content100_shift": sh_cont_shift,
            "content100_residual_ctrl_top36": sh_resid,
            "3way_early_vs_mid": sh_12,
            "3way_mid_vs_late": sh_23,
            "3way_early_vs_late": sh_13,
        }
        print(
            f"  [Shanghan_Lun   n={len(sh_h1):3d}] Top36 z={sh_top36_shift['jsd_swap_z']:+.2f} | "
            f"Content100 z={sh_cont_shift['jsd_swap_z']:+.2f} | "
            f"ContentResid z={sh_resid['residual_stem_z']:+.2f} (p={sh_resid['residual_stem_p']:.4f}, CV5={sh_resid['cv5_residual_acc_pct']:.1f}%) | "
            f"3Way: T1->T2 z={sh_12['jsd_swap_z']:+.2f}, T2->T3 z={sh_23['jsd_swap_z']:+.2f}, T1->T3 z={sh_13['jsd_swap_z']:+.2f}"
        )

    out = {
        "experiment": "Exp1088",
        "title": "Stars Q20 Pure-Interior 1st->2nd Half Shift Dissection: 3-Dial Residualization, 3-Way Gradation vs Step, Balneo Q13 & Shanghan Lun",
        "stars_q20": res_q20,
        "balneo_q13": res_bal,
        "shanghan_lun_control": res_sh,
    }
    out_path = ROOT / "results/exp1088_stars_q20_interior_shift_3dial_residual_3way_and_balneo_showdown.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")
    return out


if __name__ == "__main__":
    run_exp1088()
