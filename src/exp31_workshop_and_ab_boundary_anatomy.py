#!/usr/bin/env python3
"""
Experiment 31: Workshop Division of Labor (Same-Section Scribe 2 vs. Scribe 3 Domino
Transition Matrix Comparison) & Line-by-Line Anatomy of the 8 Intermediate Currier A/B Folios.

  31A. Herbal-B (`$I=H, $L=B`) Scribe 2 vs. Scribe 3 — Shared Vorlage vs. Shared Manual:
       Strictly inside the same illustration section (`Herbal-B`, holding section and Currier B
       dialect constant!), compares **Scribe 2** vs. **Scribe 3** on:
         1. Full `Ending -> Onset` conditional domino transition matrix correlation (`Pearson r`
            across the `8 x 11 = 88` conditional transition probabilities `P(Onset | Ending)`),
            benchmarked against within-scribe split-half correlations (`S2_a vs S2_b`, `S3_a vs S3_b`)
            and `Scribe 1` (Currier A Herbal) cross-dialect reference.
         2. Lexical vocabulary cosine similarity (top-200 words) vs. cross-section baselines.

  31B. Line-by-Line & Paragraph-by-Paragraph Scan of the 8 Intermediate Currier A/B Folios (`exp14C`):
       Trains a clean out-of-folio Naive Bayes Currier-B vs. Currier-A log-likelihood ratio (`LLR`)
       scorer on all unambiguous Currier A & B folios (excluding the 8 intermediate folios from
       `exp14C`), then scores EVERY individual `@P` line of each intermediate folio (`f46r, f57r,
       f66v, ...`) and tests via `2,000x` within-folio line-order permutation of Lag-1 LLR
       autocorrelation whether intermediate pages exhibit **abrupt mid-page regime switches**
       (e.g., top half A -> bottom half B) OR **line-by-line / word-level stylistic blending**!
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp3_domino_reduplication_and_strokes import word_ending_class, word_onset_class
from exp6_transition_matrix_memory_and_dialects import END_CLASSES, ONS_CLASSES


def domino_cond_matrix(lines_list) -> tuple[np.ndarray, int]:
    e_all = END_CLASSES + ["other"]
    o_all = ONS_CLASSES + ["other"]
    e2i = {c: i for i, c in enumerate(e_all)}
    o2i = {c: i for i, c in enumerate(o_all)}
    Ke, Ko = len(e_all), len(o_all)
    M = np.zeros((Ke, Ko), dtype=np.float64)
    n_pairs = 0
    for ln in lines_list:
        ws = [t.word for t in ln.tokens]
        for i in range(len(ws) - 1):
            M[e2i.get(word_ending_class(ws[i]), Ke - 1), o2i.get(word_onset_class(ws[i + 1]), Ko - 1)] += 1.0
            n_pairs += 1
    row_sums = M.sum(axis=1, keepdims=True)
    # Subtract marginal onset distribution so correlation measures TRUE domino interaction, not just unigram onset frequency!
    P_cond = (M + 0.1) / (row_sums + 0.1 * Ko)
    P_marg = (M.sum(axis=0, keepdims=True) + 0.1) / (M.sum() + 0.1 * Ko)
    return (P_cond - P_marg), n_pairs


def vocab_cosine(words_a: list[str], words_b: list[str], shared_vocab: list[str]) -> float:
    ca, cb = Counter(words_a), Counter(words_b)
    va = np.array([ca[w] for w in shared_vocab], dtype=np.float64)
    vb = np.array([cb[w] for w in shared_vocab], dtype=np.float64)
    na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
    return float((va @ vb) / max(na * nb, 1e-12))


def run_exp31():
    print("\n=== EXP 31: WORKSHOP SCRIBE MATRIX COMPARISON & LINE-BY-LINE A/B INTERMEDIATE SCAN ===")
    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    p_lines = [ln for ln in lines if ln.locus_class == "P" and len(ln.tokens) >= 1]

    # ---------- 31A: Same-Section Herbal-B Scribe 2 vs. Scribe 3 ----------
    hb_s2 = [ln for ln in p_lines if fmeta.get(ln.folio, {}).get("I") == "H" and fmeta.get(ln.folio, {}).get("L") == "B" and fmeta.get(ln.folio, {}).get("H") == "2"]
    hb_s3 = [ln for ln in p_lines if fmeta.get(ln.folio, {}).get("I") == "H" and fmeta.get(ln.folio, {}).get("L") == "B" and fmeta.get(ln.folio, {}).get("H") == "3"]
    ha_s1 = [ln for ln in p_lines if fmeta.get(ln.folio, {}).get("I") == "H" and fmeta.get(ln.folio, {}).get("L") == "A" and fmeta.get(ln.folio, {}).get("H") == "1"]
    q13_s2 = [ln for ln in p_lines if fmeta.get(ln.folio, {}).get("I") == "B" and fmeta.get(ln.folio, {}).get("H") == "2"]
    q20_s3 = [ln for ln in p_lines if fmeta.get(ln.folio, {}).get("I") == "S" and fmeta.get(ln.folio, {}).get("H") == "3"]

    def mat_corr(lns_a, lns_b):
        ma, na = domino_cond_matrix(lns_a)
        mb, nb = domino_cond_matrix(lns_b)
        r = float(np.corrcoef(ma.ravel(), mb.ravel())[0, 1])
        return round(r, 4), na, nb

    r_hb_s2_vs_s3, n_hb2, n_hb3 = mat_corr(hb_s2, hb_s3)
    # Within-scribe split-half baselines (odd vs even lines)
    r_s2_split, _, _ = mat_corr(hb_s2[::2], hb_s2[1::2])
    r_s3_split, _, _ = mat_corr(hb_s3[::2], hb_s3[1::2])
    r_s2_hb_vs_balneo, _, _ = mat_corr(hb_s2, q13_s2)
    r_s3_hb_vs_recipes, _, _ = mat_corr(hb_s3, q20_s3)
    r_hb_s2_vs_ha_s1, _, _ = mat_corr(hb_s2, ha_s1)
    r_hb_s3_vs_ha_s1, _, _ = mat_corr(hb_s3, ha_s1)

    all_w = [t.word for ln in p_lines for t in ln.tokens]
    top250 = [w for w, _ in Counter(all_w).most_common(250)]
    w_hb2 = [t.word for ln in hb_s2 for t in ln.tokens]
    w_hb3 = [t.word for ln in hb_s3 for t in ln.tokens]
    w_ha1 = [t.word for ln in ha_s1 for t in ln.tokens]
    w_q13 = [t.word for ln in q13_s2 for t in ln.tokens]
    w_q20 = [t.word for ln in q20_s3 for t in ln.tokens]

    print(
        f"  [31A] Herbal-B Scribe 2 ({len({ln.folio for ln in hb_s2})} fols, {n_hb2} pairs) vs Scribe 3 ({len({ln.folio for ln in hb_s3})} fols, {n_hb3} pairs):\n"
        f"        Domino Matrix r: S2 vs S3 = {r_hb_s2_vs_s3:.3f} (split-half S2={r_s2_split:.3f}, S3={r_s3_split:.3f}) | "
        f"Cross-Dialect vs Herbal-A S1: S2={r_hb_s2_vs_ha_s1:.3f}, S3={r_hb_s3_vs_ha_s1:.3f}\n"
        f"        Top-250 Vocab Cos: HB_S2 vs HB_S3 = {vocab_cosine(w_hb2, w_hb3, top250):.3f} | "
        f"HB_S2 vs Balneo_S2 = {vocab_cosine(w_hb2, w_q13, top250):.3f} | HB_S3 vs Recipes_S3 = {vocab_cosine(w_hb3, w_q20, top250):.3f}"
    )

    # ---------- 31B: Line-by-Line Scan of the 8 Intermediate Currier A/B Folios (`exp14C`) ----------
    r14 = json.loads((ROOT / "results/exp14_scribes_bifolios_and_bimodality.json").read_text(encoding="utf-8"))
    interm_folios = [row["folio"] for row in r14["14C_unsupervised_ab_bimodality_and_transitions"]["intermediate_transitional_folios"]]
    interm_set = set(interm_folios)

    # Train unigram + 2-char suffix Naive Bayes Currier B vs. A log-likelihood ratio strictly on non-intermediate folios!
    def word_feats(w: str) -> list[str]:
        fs = [f"w:{w}"]
        if len(w) >= 2:
            fs.append(f"s2:{w[-2:]}")
            fs.append(f"p2:{w[:2]}")
        if len(w) >= 3:
            fs.append(f"s3:{w[-3:]}")
        return fs

    cnt_A, cnt_B = Counter(), Counter()
    tot_A = tot_B = 0
    for ln in p_lines:
        if ln.folio in interm_set:
            continue
        dial = fmeta.get(ln.folio, {}).get("L", "?")
        if dial not in ("A", "B"):
            continue
        for t in ln.tokens:
            for f in word_feats(t.word):
                if dial == "A":
                    cnt_A[f] += 1
                    tot_A += 1
                else:
                    cnt_B[f] += 1
                    tot_B += 1
    V_feat = len(set(cnt_A) | set(cnt_B))

    def score_line_llr_B_vs_A(words: list[str]) -> float:
        # Positive = Currier B-like, Negative = Currier A-like (normalized per token)
        s = 0.0
        for w in words:
            for f in word_feats(w):
                pb = (cnt_B[f] + 1.0) / (tot_B + V_feat)
                pa = (cnt_A[f] + 1.0) / (tot_A + V_feat)
                s += math.log2(pb / pa)
        return s / max(len(words), 1)

    rng = np.random.default_rng(3101)
    by_fol_lines = defaultdict(list)
    for ln in p_lines:
        if ln.folio in interm_set and len(ln.tokens) >= 2:
            by_fol_lines[ln.folio].append(ln)

    interm_scans = {}
    pooled_obs_num = []
    pooled_line_seqs = []
    for fol in interm_folios:
        flns = by_fol_lines[fol]
        if len(flns) < 4:
            continue
        scores = np.array([score_line_llr_B_vs_A([t.word for t in ln.tokens]) for ln in flns], dtype=np.float64)
        pooled_line_seqs.append(scores)
        n_b_lines = int(np.sum(scores > 0))
        n_a_lines = int(np.sum(scores <= 0))
        half = len(scores) // 2
        top_mean = float(scores[:half].mean())
        bot_mean = float(scores[half:].mean())
        # Lag-1 autocorrelation of line LLR scores along the page (high r => contiguous A/B blocks; r ~ 0 => line-by-line mix!)
        obs_r = float(np.corrcoef(scores[:-1], scores[1:])[0, 1]) if (len(scores) >= 5 and np.std(scores) > 1e-9) else 0.0
        null_rs = np.empty(2000, dtype=np.float64)
        sc_p = scores.copy()
        for r in range(2000):
            rng.shuffle(sc_p)
            null_rs[r] = float(np.corrcoef(sc_p[:-1], sc_p[1:])[0, 1]) if np.std(sc_p) > 1e-9 else 0.0
        p_block = float((1 + int(np.sum(null_rs >= obs_r - 1e-12))) / 2001.0)

        # Also check sign-runs (how often consecutive lines stay on same side of 0)
        signs = (scores > 0).astype(np.int32)
        switches = int(np.sum(signs[:-1] != signs[1:]))

        interm_scans[fol] = {
            "declared_dialect": fmeta.get(fol, {}).get("L", "?"),
            "declared_scribe": fmeta.get(fol, {}).get("H", "?"),
            "declared_section": fmeta.get(fol, {}).get("I", "?"),
            "n_lines": len(flns),
            "n_B_like_lines": n_b_lines,
            "n_A_like_lines": n_a_lines,
            "mean_llr_B_vs_A": round(float(scores.mean()), 3),
            "top_half_mean_llr": round(top_mean, 3),
            "bot_half_mean_llr": round(bot_mean, 3),
            "sign_switches": switches,
            "lag1_line_autocorr_r": round(obs_r, 3),
            "perm_p_contiguous_blocks": round(p_block, 5),
        }
        print(
            f"  [31B] {fol:6s} ($L={fmeta.get(fol,{}).get('L','?')}, $H={fmeta.get(fol,{}).get('H','?')}, {len(flns):2d} lines): "
            f"B-lines={n_b_lines:2d}, A-lines={n_a_lines:2d}, switches={switches:2d} | "
            f"Top={top_mean:+.2f} -> Bot={bot_mean:+.2f} | Lag1 r={obs_r:+.3f} (block p={p_block:.4f})"
        )

    # Pooled test across all intermediate folios: mean lag-1 autocorrelation vs 2,000x within-folio line shuffles
    obs_pool_r = float(np.mean([float(np.corrcoef(s[:-1], s[1:])[0, 1]) for s in pooled_line_seqs if len(s) >= 5]))
    null_pool_r = np.empty(2000, dtype=np.float64)
    for r in range(2000):
        rs = []
        for s in pooled_line_seqs:
            if len(s) >= 5:
                sp = s.copy()
                rng.shuffle(sp)
                rs.append(float(np.corrcoef(sp[:-1], sp[1:])[0, 1]))
        null_pool_r[r] = float(np.mean(rs))
    p_pool_block = float((1 + int(np.sum(null_pool_r >= obs_pool_r - 1e-12))) / 2001.0)
    print(f"  [31B] Pooled 8-Folio Line-Order Contiguity: mean Lag1 r={obs_pool_r:+.3f} vs null {float(null_pool_r.mean()):+.3f} (perm p={p_pool_block:.4f})")

    out = {
        "31A_herbal_b_scribe2_vs_scribe3": {
            "n_folios_herbal_b_scribe2": len({ln.folio for ln in hb_s2}),
            "n_folios_herbal_b_scribe3": len({ln.folio for ln in hb_s3}),
            "domino_interaction_matrix_pearson_r": {
                "HerbalB_Scribe2_vs_HerbalB_Scribe3": r_hb_s2_vs_s3,
                "Within_HerbalB_Scribe2_SplitHalf": r_s2_split,
                "Within_HerbalB_Scribe3_SplitHalf": r_s3_split,
                "Scribe2_HerbalB_vs_Balneo": r_s2_hb_vs_balneo,
                "Scribe3_HerbalB_vs_Recipes": r_s3_hb_vs_recipes,
                "CrossDialect_HerbalB_S2_vs_HerbalA_S1": r_hb_s2_vs_ha_s1,
                "CrossDialect_HerbalB_S3_vs_HerbalA_S1": r_hb_s3_vs_ha_s1,
            },
            "top250_vocabulary_cosine": {
                "HerbalB_Scribe2_vs_HerbalB_Scribe3": round(vocab_cosine(w_hb2, w_hb3, top250), 4),
                "Scribe2_HerbalB_vs_Balneo": round(vocab_cosine(w_hb2, w_q13, top250), 4),
                "Scribe3_HerbalB_vs_Recipes": round(vocab_cosine(w_hb3, w_q20, top250), 4),
                "HerbalB_S2_vs_HerbalA_S1": round(vocab_cosine(w_hb2, w_ha1, top250), 4),
                "HerbalB_S3_vs_HerbalA_S1": round(vocab_cosine(w_hb3, w_ha1, top250), 4),
            },
        },
        "31B_intermediate_ab_folios_line_scan": {
            "per_folio_scans": interm_scans,
            "pooled_line_contiguity_test": {
                "n_folios": len(pooled_line_seqs),
                "obs_mean_lag1_llr_r": round(obs_pool_r, 4),
                "within_folio_shuf_null_r": round(float(null_pool_r.mean()), 4),
                "perm_p_contiguous_blocks": round(p_pool_block, 5),
            },
        },
    }
    (ROOT / "results/exp31_workshop_and_ab_boundary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp31()
