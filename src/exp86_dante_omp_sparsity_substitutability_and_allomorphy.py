#!/usr/bin/env python3
"""
Experiment 86: Dante *Inferno* vs. MS 408 Sparse `OOV` Rule Compression, Same-Slot Bidirectional
Context Substitutability, and Homophony/Synonymy vs. Polysemy Audit.

Addresses three core linguistic and cryptanalytic questions:
  [86A] MS 408 vs. Dante *Inferno* Authentic Verse OMP Sparsity Curve (`k = 1..40` rules):
    - In `exp76A`, Dante's hendecasyllabic verse lines were the ONLY natural-language text showing
      positive line-position correlation (`r_oov = +0.387`) via rhyme/meter.
    - Here we compare Orthogonal Matching Pursuit (`OMP`) rule sparsity (`k = 1, 2, 3, 5, 8, 15, 40`)
      on MS 408 (`Odd -> Blind Even Quires`) vs. Dante *Inferno* (`Odd -> Blind Even Cantos`) and
      wrapped `Celsus De Medicina` prose to test whether MS 408's extreme 1-to-8-rule concentration
      differs qualitatively from natural-language verse rhyme.

  [86B] Same-Slot Bidirectional Context Substitutability (`|Δpos| <= 0.03`):
    - Tests whether stem pairs occupying the **exact same continuous line position (`|Δpos| <= 0.03`)**
      share interchangeable bilateral `(prev_stem, next_stem)` distributions across Currier A/B and
      scribes, or partition into non-substitutable syntactic/semantic sub-classes (`K-means` / JSD).

  [86C] Many-to-One Synonymy / Cipher Homophony vs. One-to-Many Polysemy:
    - Compares bilateral context-vector nearest-neighbor similarity (`homophone/synonym twin rate`
      among distinct stems) and context entropy dispersion across `Voynich_MS408_Real`,
      `Celsus_DeMedicina_Latin`, `Pliny_Naibbe_Homophonic_Cipher`, and `Cipher_Gate19_Productive_Ledger`.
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
from exp73_zeroshot_oov_morphology_slot_prediction import _featurize_spelling
from exp79_holdout_19gate_perplexity_and_productive_cipher import build_gate19_productive_lossless_slot_ledger


def _extract_substem_features(w: str) -> dict[str, float]:
    return {tag: 1.0 for tag in _featurize_spelling(w)}


def _jsd_bits(p: np.ndarray, q: np.ndarray) -> float:
    m = 0.5 * (p + q)
    mp = p > 1e-12
    mq = q > 1e-12
    kl_p = float(np.sum(p[mp] * np.log2(p[mp] / m[mp])))
    kl_q = float(np.sum(q[mq] * np.log2(q[mq] / m[mq])))
    return 0.5 * (kl_p + kl_q)


def _omp_oov_sparsity_curve(
    train_recs: list[tuple[str, bool, set, list[str]]],
    test_recs: list[tuple[str, bool, set, list[str]]],
    ks=(1, 2, 3, 5, 8, 15, 40),
) -> dict:
    _, peel_tr, _ = learn_unsupervised_commutation_peeler(train_recs)
    tr_pos, te_pos = defaultdict(list), defaultdict(list)
    for _, ps, _, ws in train_recs:
        L = len(ws)
        if L >= 4:
            for i, w in enumerate(ws):
                st = peel_tr(w, bool(ps and i == 0), i == L - 1)
                if st:
                    tr_pos[st].append(i / (L - 1))
    for _, ps, _, ws in test_recs:
        L = len(ws)
        if L >= 4:
            for i, w in enumerate(ws):
                st = peel_tr(w, bool(ps and i == 0), i == L - 1)
                if st:
                    te_pos[st].append(i / (L - 1))

    tr_types = sorted([w for w, ps in tr_pos.items() if len(ps) >= 3])
    oov_types = sorted([w for w, ps in te_pos.items() if len(ps) >= 3 and w not in tr_pos])

    feat_cnt = Counter()
    tr_feats = {}
    for w in tr_types:
        fs = _extract_substem_features(w)
        tr_feats[w] = fs
        for f in fs:
            feat_cnt[f] += 1
    vocab_f = sorted([f for f, c in feat_cnt.items() if c >= 4])
    f_idx = {f: i for i, f in enumerate(vocab_f)}

    X_tr = np.zeros((len(tr_types), len(vocab_f)), dtype=np.float64)
    y_tr = np.array([float(np.mean(tr_pos[w])) for w in tr_types], dtype=np.float64)
    for i, w in enumerate(tr_types):
        for f, v in tr_feats[w].items():
            if f in f_idx:
                X_tr[i, f_idx[f]] = v

    X_te = np.zeros((len(oov_types), len(vocab_f)), dtype=np.float64)
    y_te = np.array([float(np.mean(te_pos[w])) for w in oov_types], dtype=np.float64)
    for i, w in enumerate(oov_types):
        for f, v in _extract_substem_features(w).items():
            if f in f_idx:
                X_te[i, f_idx[f]] = v

    # Full Ridge baseline (alpha=12.0)
    mu_x = X_tr.mean(axis=0, keepdims=True)
    sd_x = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-8)
    Z_tr = (X_tr - mu_x) / sd_x
    Z_te = (X_te - mu_x) / sd_x
    yc = y_tr - y_tr.mean()
    D = Z_tr.shape[1]
    w_ridge = np.linalg.solve(Z_tr.T @ Z_tr + 12.0 * np.eye(D), Z_tr.T @ yc)
    r_full = float(spearmanr(Z_te @ w_ridge, y_te)[0]) if len(oov_types) >= 10 else 0.0

    # Greedy Orthogonal Matching Pursuit (OMP) strictly on training split
    selected = []
    resid = yc.copy()
    curve = []
    max_k = min(max(ks), D)
    for step in range(1, max_k + 1):
        corrs = np.abs(Z_tr.T @ resid)
        for s_i in selected:
            corrs[s_i] = -1.0
        best_j = int(np.argmax(corrs))
        selected.append(best_j)
        Z_sub = Z_tr[:, selected]
        beta, _, _, _ = np.linalg.lstsq(Z_sub, yc, rcond=None)
        resid = yc - Z_sub @ beta
        if step in ks:
            pred_k = Z_te[:, selected] @ beta
            rk = float(spearmanr(pred_k, y_te)[0]) if np.std(pred_k) > 1e-12 else 0.0
            curve.append({
                "k_rules": int(step),
                "oov_spearman_r": round(rk, 4),
                "pct_of_full_ridge": round(100.0 * rk / max(abs(r_full), 1e-6), 1),
            })

    return {
        "n_train_types": len(tr_types),
        "n_blind_oov_types": len(oov_types),
        "n_candidate_features": D,
        "full_ridge_oov_r": round(r_full, 4),
        "omp_curve": curve,
    }


def _homophony_vs_polysemy_profile(lines_list: list[list[str]], min_cnt: int = 15) -> dict:
    """Computes bilateral `(prev_top80, next_top80)` context vectors for frequent types."""
    cnt = Counter(w for ws in lines_list for w in ws)
    top80 = [w for w, _ in cnt.most_common(80)]
    c_idx = {w: i for i, w in enumerate(top80)}
    freq_types = sorted([w for w, c in cnt.items() if c >= min_cnt])
    t_idx = {w: i for i, w in enumerate(freq_types)}

    ctx = np.zeros((len(freq_types), 160), dtype=np.float64)
    pos_map = defaultdict(list)
    for ws in lines_list:
        L = len(ws)
        if L < 3:
            continue
        for i, w in enumerate(ws):
            if w in t_idx:
                ti = t_idx[w]
                pos_map[w].append(i / (L - 1))
                if i > 0 and ws[i - 1] in c_idx:
                    ctx[ti, c_idx[ws[i - 1]]] += 1.0
                if i < L - 1 and ws[i + 1] in c_idx:
                    ctx[ti, 80 + c_idx[ws[i + 1]]] += 1.0

    # Row-normalize & compute nearest-neighbor context cosine (`homophony/synonymy twin density`)
    row_sum = np.maximum(ctx.sum(axis=1, keepdims=True), 1e-12)
    P_ctx = ctx / row_sum
    nrm = np.maximum(np.linalg.norm(P_ctx, axis=1, keepdims=True), 1e-12)
    U = P_ctx / nrm
    S = U @ U.T
    np.fill_diagonal(S, -1.0)
    nn_cos = S.max(axis=1)

    # Normalized context Shannon entropy (`polysemy / context breadth`)
    ent = []
    for i in range(len(freq_types)):
        p = P_ctx[i]
        m = p > 1e-12
        if np.any(m):
            ent.append(float(-np.sum(p[m] * np.log2(p[m])) / np.log2(160)))
    return {
        "n_frequent_types": len(freq_types),
        "mean_nearest_neighbor_ctx_cos": round(float(np.mean(nn_cos)), 4),
        "pct_high_synonym_twins_cos_ge_075": round(100.0 * float(np.mean(nn_cos >= 0.75)), 2),
        "mean_normalized_context_entropy": round(float(np.mean(ent)), 4),
    }


def run_exp86() -> dict:
    print("=" * 72)
    print("EXP 86: DANTE VERSE SPARSITY, SAME-SLOT SUBSTITUTABILITY & HOMOPHONY")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    all_q = sorted({m.get("Q", "?") for m in fmeta.values() if m.get("Q", "?") != "?"})
    odd_q = {q for i, q in enumerate(all_q) if i % 2 == 0}
    even_q = {q for i, q in enumerate(all_q) if i % 2 == 1}

    ms_odd_recs = [(l.folio, bool(l.is_para_start_line), set(), [t.word for t in l.tokens]) for l in lines if l.locus_class == "P" and len(l.tokens) >= 4 and fmeta.get(l.folio, {}).get("Q") in odd_q]
    ms_even_recs = [(l.folio, bool(l.is_para_start_line), set(), [t.word for t in l.tokens]) for l in lines if l.locus_class == "P" and len(l.tokens) >= 4 and fmeta.get(l.folio, {}).get("Q") in even_q]

    # Parse Dante Inferno authentic verse lines matching exp76A's exact 108-verse quire split
    dante_odd, dante_even = [], []
    verse_idx = 0
    for raw_ln in (ROOT / "data/greshko_naibbe/divina_commedia_excerpt.txt").read_text(encoding="utf-8").splitlines():
        ws = re.findall(r"[a-zàèéìòóù]+", raw_ln.lower())
        if len(ws) >= 4:
            fol_idx = verse_idx // 18
            qn = (fol_idx // 6) + 1
            rec_item = (f"inf{fol_idx+1}r", verse_idx % 3 == 0, set(), ws)
            if qn % 2 == 1:
                dante_odd.append(rec_item)
            else:
                dante_even.append(rec_item)
            verse_idx += 1

    celsus_ws = (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split()[:36000]
    cel_lines = [celsus_ws[i : i + 9] for i in range(0, len(celsus_ws) - 9, 9)]
    cel_recs = [(f"cel{i//12}r", i % 4 == 0, set(), ws) for i, ws in enumerate(cel_lines)]

    sp_ms = _omp_oov_sparsity_curve(ms_odd_recs, ms_even_recs)
    sp_dante = _omp_oov_sparsity_curve(dante_odd, dante_even)
    sp_celsus = _omp_oov_sparsity_curve(cel_recs[::2], cel_recs[1::2])

    print("\n[86A] OMP Zero-Shot OOV Sparsity Curve (MS 408 vs. Dante Verse vs. Celsus Prose):")
    for lbl, sp in [("Voynich_MS408_Real", sp_ms), ("Dante_Inferno_Authentic_Verse", sp_dante), ("Celsus_Latin_Wrapped_Prose", sp_celsus)]:
        c_dict = {d["k_rules"]: d for d in sp["omp_curve"]}
        print(
            f"  {lbl:32s} | Full Ridge r={sp['full_ridge_oov_r']:+.4f} | "
            f"k=1: {c_dict[1]['oov_spearman_r']:+.3f} ({c_dict[1]['pct_of_full_ridge']:5.1f}%) | "
            f"k=8: {c_dict[8]['oov_spearman_r']:+.3f} ({c_dict[8]['pct_of_full_ridge']:5.1f}%)"
        )

    # ------------------------------------------------------------------
    # [86B] Same-Slot (`|Δpos| <= 0.03`) Bidirectional Context Substitutability
    # ------------------------------------------------------------------
    p_recs = [(l.folio, bool(l.is_para_start_line), set(), [t.word for t in l.tokens]) for l in lines if l.locus_class == "P" and len(l.tokens) >= 2]
    _, peel_full, _ = learn_unsupervised_commutation_peeler(p_recs)

    peeled_lines_meta = []
    stem_cnt = Counter()
    stem_pos = defaultdict(list)
    for l in lines:
        if l.locus_class == "P" and len(l.tokens) >= 3:
            ws = [t.word for t in l.tokens]
            L = len(ws)
            sts = [peel_full(w, bool(l.is_para_start_line and j == 0), j == L - 1) for j, w in enumerate(ws)]
            peeled_lines_meta.append((fmeta.get(l.folio, {}).get("L", "?"), fmeta.get(l.folio, {}).get("H", "?"), sts))
            for j, st in enumerate(sts):
                stem_cnt[st] += 1
                stem_pos[st].append(j / (L - 1))

    top60_ctx = [st for st, _ in stem_cnt.most_common(60)]
    c60 = {st: i for i, st in enumerate(top60_ctx)}
    cand_s = sorted([st for st, c in stem_cnt.items() if c >= 25])
    s_idx = {st: i for i, st in enumerate(cand_s)}

    bi_ctx = np.ones((len(cand_s), 120), dtype=np.float64) * 0.02
    bi_ctx_A = np.ones((len(cand_s), 120), dtype=np.float64) * 0.02
    bi_ctx_B = np.ones((len(cand_s), 120), dtype=np.float64) * 0.02
    cnt_A, cnt_B = Counter(), Counter()

    for lg, hb, sts in peeled_lines_meta:
        L = len(sts)
        for i, st in enumerate(sts):
            if st not in s_idx:
                continue
            si = s_idx[st]
            if lg == "A":
                cnt_A[st] += 1
            elif lg == "B":
                cnt_B[st] += 1
            if i > 0 and sts[i - 1] in c60:
                bi_ctx[si, c60[sts[i - 1]]] += 1.0
                if lg == "A":
                    bi_ctx_A[si, c60[sts[i - 1]]] += 1.0
                elif lg == "B":
                    bi_ctx_B[si, c60[sts[i - 1]]] += 1.0
            if i < L - 1 and sts[i + 1] in c60:
                bi_ctx[si, 60 + c60[sts[i + 1]]] += 1.0
                if lg == "A":
                    bi_ctx_A[si, 60 + c60[sts[i + 1]]] += 1.0
                elif lg == "B":
                    bi_ctx_B[si, 60 + c60[sts[i + 1]]] += 1.0

    P_bi = bi_ctx / bi_ctx.sum(axis=1, keepdims=True)
    means_s = np.array([float(np.mean(stem_pos[st])) for st in cand_s])

    same_slot_same_coda_jsd, same_slot_diff_coda_jsd, diff_slot_jsd = [], [], []
    for i in range(len(cand_s)):
        for j in range(i + 1, len(cand_s)):
            dpos = abs(means_s[i] - means_s[j])
            jsd = _jsd_bits(P_bi[i], P_bi[j])
            if dpos <= 0.03:
                if cand_s[i][-1] == cand_s[j][-1]:
                    same_slot_same_coda_jsd.append(jsd)
                else:
                    same_slot_diff_coda_jsd.append(jsd)
            elif dpos >= 0.20:
                diff_slot_jsd.append(jsd)

    _, p_coda_sub = mannwhitneyu(same_slot_same_coda_jsd, same_slot_diff_coda_jsd, alternative="less")

    # Cross-dialect stability of pairwise context substitutability on shared stems (`cnt_A >= 10 and cnt_B >= 10`)
    shared_ab_idx = [i for i, st in enumerate(cand_s) if cnt_A[st] >= 10 and cnt_B[st] >= 10]
    PA = bi_ctx_A[shared_ab_idx] / bi_ctx_A[shared_ab_idx].sum(axis=1, keepdims=True)
    PB = bi_ctx_B[shared_ab_idx] / bi_ctx_B[shared_ab_idx].sum(axis=1, keepdims=True)
    jsd_a, jsd_b = [], []
    for a in range(len(shared_ab_idx)):
        for b in range(a + 1, len(shared_ab_idx)):
            jsd_a.append(_jsd_bits(PA[a], PA[b]))
            jsd_b.append(_jsd_bits(PB[a], PB[b]))
    r_ab_subst, p_ab_subst = spearmanr(jsd_a, jsd_b)

    print(
        f"\n[86B] Same-Slot (|dPos|<=0.03) Bilateral Context JSD: Same-Coda={np.mean(same_slot_same_coda_jsd):.4f}b vs. "
        f"Diff-Coda={np.mean(same_slot_diff_coda_jsd):.4f}b (MW p={p_coda_sub:.3e}) vs. Distant-Slot={np.mean(diff_slot_jsd):.4f}b | "
        f"Currier A<->B Pairwise Substitutability r={r_ab_subst:+.4f} (p={p_ab_subst:.2e})"
    )

    # ------------------------------------------------------------------
    # [86C] Homophony / Synonymy vs. Polysemy Across MS 408, Latin, Naibbe & Gate-19 Ledger
    # ------------------------------------------------------------------
    naibbe_words = (ROOT / "data/greshko_naibbe/nathist_output_ciphertext_respaced.txt").read_text(encoding="utf-8").split()
    naibbe_lines = [naibbe_words[i : i + 9] for i in range(0, len(naibbe_words) - 9, 9)]
    cip19_cdx, _ = build_gate19_productive_lossless_slot_ledger(seed=5402)
    cip19_lines = [ws for f in cip19_cdx for p in f["paragraphs"] for ws in p]

    homophony_comp = {
        "Voynich_MS408_Peeled_Stems": _homophony_vs_polysemy_profile([sts for _, _, sts in peeled_lines_meta]),
        "Voynich_MS408_Raw_Words": _homophony_vs_polysemy_profile([[t.word for t in l.tokens] for l in lines if l.locus_class == "P" and len(l.tokens) >= 3]),
        "Celsus_Medical_Latin": _homophony_vs_polysemy_profile(cel_lines),
        "Pliny_Naibbe_Verbose_Homophonic": _homophony_vs_polysemy_profile(naibbe_lines),
        "Cipher_Gate19_Productive_Ledger": _homophony_vs_polysemy_profile(cip19_lines),
    }
    print("\n[86C] Synonymy / Homophony Twin Rate (NN Context Cos >= 0.75) vs. Context Breadth:")
    for k, d in homophony_comp.items():
        print(
            f"  {k:34s} | NN Cos={d['mean_nearest_neighbor_ctx_cos']:.4f} | "
            f"Twins>=0.75: {d['pct_high_synonym_twins_cos_ge_075']:5.1f}% | NormCtxH={d['mean_normalized_context_entropy']:.4f}"
        )

    out = {
        "86A_omp_oov_sparsity_vs_dante_verse": {
            "Voynich_MS408_Real": sp_ms,
            "Dante_Inferno_Authentic_Verse": sp_dante,
            "Celsus_Latin_Wrapped_Prose": sp_celsus,
        },
        "86B_same_slot_bilateral_substitutability": {
            "n_frequent_stems_ge25": len(cand_s),
            "mean_jsd_same_slot_same_coda_bits": round(float(np.mean(same_slot_same_coda_jsd)), 4),
            "mean_jsd_same_slot_diff_coda_bits": round(float(np.mean(same_slot_diff_coda_jsd)), 4),
            "mean_jsd_distant_slot_bits": round(float(np.mean(diff_slot_jsd)), 4),
            "mw_p_same_coda_lt_diff_coda": float(p_coda_sub),
            "n_shared_currier_ab_stems": len(shared_ab_idx),
            "currier_ab_substitutability_spearman_r": round(float(r_ab_subst), 4),
            "currier_ab_substitutability_p": float(p_ab_subst),
        },
        "86C_homophony_vs_polysemy_comparison": homophony_comp,
    }
    out_path = ROOT / "results/exp86_dante_sparsity_substitutability_and_allomorphy.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp86()
