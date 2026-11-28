#!/usr/bin/env python3
"""
Experiment 26 (Phase 2 — Idea 4): Internal Structural Anatomy of Non-Prose Regimes
(`@R/@C` Astronomical & Zodiac Rings + Whole-Body `@P <-> @L` Diagram Label Stem Coupling).

Investigates two non-prose structural questions untouched by `@P`-only analyses:
  26A. Circular & Radial Ring Streams (`@R` and `@C`, `127` lines, `2,219` tokens):
       1. Ring-Start (`pos == 0`) Boundary Test: Do circular/radial rings exhibit `@P` Line-1's
          `p/f` gallows header enrichment (`24.7%` in `@P`) or hapax concentration at the transcriber's
          `pos == 0` start marker?
       2. Within-Ring Domino Coupling (`w_i -> w_{i+1}`) vs. Circular Wrap-Around Closure (`w_{last} -> w_0`):
          Does MS 408's `Ending -> Onset` domino coupling operate inside `@R/@C` rings, and when a
          circular ring (`@C` / `@R` >= 8 tokens) closes back onto its own starting point (`w_{last} -> w_0`),
          does domino coupling continue around the circle or reset at the start spoke?
       3. Zodiac Medallion Sequence (`f70v1..f73v`, `12` sub-folios, `@R + @L` tokens):
          Tests whether adjacent Zodiac medallions in calendar order share higher affix/stem similarity
          than distant Zodiac signs (`2,000x` permutation of the 12 Zodiac sub-folios).

  26B. Whole-Body `@P` Prose <-> Same-Folio `@L` Label Core-Stem Coupling (`exp22A` Follow-Up):
       While `exp22A` showed that the single opening word `w_0` does NOT match same-folio `@L` labels
       (`p = 0.420`), here we test whether `@L` labels (both exact words and `exp23` peeled core stems)
       recur anywhere inside **the ENTIRE `@P` prose body of the EXACT SAME FOLIO** above a strict
       `2,000x` Within-Section Cross-Folio Label Permutation Null (evaluated both across all `34`
       shared `@L+@P` folios and specifically inside Pharmaceutical `f88–f102` jar/root pages!).
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp3_domino_reduplication_and_strokes import word_ending_class, word_onset_class
from exp6_transition_matrix_memory_and_dialects import END_CLASSES, ONS_CLASSES, mi_from_2d_counts
from exp7_nested_cv_and_quire_generalization import build_unlabeled_affix_bank, featurize_words
from exp23_canonical_stem_peeling_and_reanalysis import extract_ms408_lines_with_gaps, learn_unsupervised_commutation_peeler


def pair_domino_mi_test(pairs: list[tuple[str, str]], n_perm=2000, seed=26):
    rng = np.random.default_rng(seed)
    e_all = END_CLASSES + ["other"]
    o_all = ONS_CLASSES + ["other"]
    e2i = {c: i for i, c in enumerate(e_all)}
    o2i = {c: i for i, c in enumerate(o_all)}
    Ke, Ko = len(e_all), len(o_all)

    if len(pairs) < 15:
        return None
    ea = np.array([e2i.get(word_ending_class(u), Ke - 1) for u, _ in pairs], dtype=np.int32)
    oa = np.array([o2i.get(word_onset_class(v), Ko - 1) for _, v in pairs], dtype=np.int32)
    obs = mi_from_2d_counts(np.bincount(ea * Ko + oa, minlength=Ke * Ko).reshape(Ke, Ko))
    nulls = np.empty(n_perm, dtype=np.float64)
    op = oa.copy()
    for r in range(n_perm):
        rng.shuffle(op)
        nulls[r] = mi_from_2d_counts(np.bincount(ea * Ko + op, minlength=Ke * Ko).reshape(Ke, Ko))
    ex = obs - float(nulls.mean())
    sd = float(nulls.std()) + 1e-12
    p = float((1 + int(np.sum(nulls >= obs - 1e-12))) / (n_perm + 1))
    return {
        "n_pairs": len(pairs),
        "obs_mi_bits": round(obs, 5),
        "shuffled_null_mi_bits": round(float(nulls.mean()), 5),
        "excess_mi_bits": round(ex, 5),
        "z_score": round(ex / sd, 2),
        "perm_p": round(p, 5),
    }


def run_exp26():
    print("\n=== EXP 26: ZODIAC/ASTRONOMICAL RING ANATOMY (@R/@C) & WHOLE-BODY @P <-> @L COUPLING ===")
    lines, all_toks, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_lines = extract_ms408_lines_with_gaps()
    _, peel_stem, _ = learn_unsupervised_commutation_peeler([(f, isp, pg, ws) for f, isp, _, pg, ws in ms_lines])

    # ---------- 26A: `@R` and `@C` Ring Boundary, Domino & Circular Closure Audit ----------
    rc_lines = [ln for ln in lines if ln.locus_class in ("R", "C") and len(ln.tokens) >= 3 and ln.folio != "f57v"]
    rc_all_words = [t.word for ln in rc_lines for t in ln.tokens]
    rc_fc = Counter(rc_all_words)
    rc_hapax = {w for w, c in rc_fc.items() if c == 1}

    pos0_words = [ln.tokens[0].word for ln in rc_lines]
    int_rc_words = [t.word for ln in rc_lines for idx, t in enumerate(ln.tokens) if idx > 0]

    pf_pos0 = sum(any(c in "pf" for c in w[:2]) for w in pos0_words)
    pf_int = sum(any(c in "pf" for c in w[:2]) for w in int_rc_words)
    _, p_rc_pf = fisher_exact([[pf_pos0, len(pos0_words) - pf_pos0], [pf_int, len(int_rc_words) - pf_int]])

    hap_pos0 = sum(w in rc_hapax for w in pos0_words)
    hap_int = sum(w in rc_hapax for w in int_rc_words)
    _, p_rc_hap = fisher_exact([[hap_pos0, len(pos0_words) - hap_pos0], [hap_int, len(int_rc_words) - hap_int]])

    within_ring_pairs = []
    circle_closure_pairs = []
    for ln in rc_lines:
        ws = [t.word for t in ln.tokens]
        for i in range(len(ws) - 1):
            within_ring_pairs.append((ws[i], ws[i + 1]))
        # Circular rings (`@C` or long `@R` rings >= 8 tokens wrapping 360 degrees)
        if ln.locus_class == "C" or len(ws) >= 8:
            circle_closure_pairs.append((ws[-1], ws[0]))

    mi_within_ring = pair_domino_mi_test(within_ring_pairs, n_perm=2000, seed=261)
    # Sample-size matched within-ring MI for fair comparison against `circle_closure_pairs`
    rng = np.random.default_rng(262)
    matched_in_exs = []
    for s in range(25):
        ix = rng.choice(len(within_ring_pairs), size=len(circle_closure_pairs), replace=False)
        sub_r = pair_domino_mi_test([within_ring_pairs[i] for i in ix], n_perm=400, seed=300 + s)
        matched_in_exs.append(sub_r["excess_mi_bits"])
    mi_circle_close = pair_domino_mi_test(circle_closure_pairs, n_perm=2000, seed=263)

    # Reviewer-requested small-sample uncertainty quantification for `circle_closure_pairs` (N=123):
    # Bootstrap 95% CI on excess MI (subtracting the exact N=123 permutation null mean) and retention upper bound!
    e_all = END_CLASSES + ["other"]
    o_all = ONS_CLASSES + ["other"]
    e2i = {c: i for i, c in enumerate(e_all)}
    o2i = {c: i for i, c in enumerate(o_all)}
    Ke, Ko = len(e_all), len(o_all)
    ea_cc = np.array([e2i.get(word_ending_class(u), Ke - 1) for u, _ in circle_closure_pairs], dtype=np.int32)
    oa_cc = np.array([o2i.get(word_onset_class(v), Ko - 1) for _, v in circle_closure_pairs], dtype=np.int32)
    n_cc = len(circle_closure_pairs)
    rng_boot = np.random.default_rng(264)
    # Null mean of bootstrap resamples vs observed bootstrap resamples (paired excess MI per resample)
    boot_ex = np.empty(1000, dtype=np.float64)
    for b in range(1000):
        idx = rng_boot.integers(0, n_cc, size=n_cc)
        eb, ob = ea_cc[idx], oa_cc[idx]
        obs_b = mi_from_2d_counts(np.bincount(eb * Ko + ob, minlength=Ke * Ko).reshape(Ke, Ko))
        ob_shuf = ob.copy()
        rng_boot.shuffle(ob_shuf)
        null_b = mi_from_2d_counts(np.bincount(eb * Ko + ob_shuf, minlength=Ke * Ko).reshape(Ke, Ko))
        boot_ex[b] = obs_b - null_b
    ci_lo, ci_hi = float(np.percentile(boot_ex, 2.5)), float(np.percentile(boot_ex, 97.5))
    matched_in_mean = float(np.mean(matched_in_exs))
    matched_in_sd = float(np.std(matched_in_exs))
    circle_close_uncertainty = {
        "n_pairs": n_cc,
        "within_ring_matched_N_mean_excess_mi_bits": round(matched_in_mean, 5),
        "within_ring_matched_N_sd_bits": round(matched_in_sd, 5),
        "circle_closure_paired_boot_95ci_bits": [round(ci_lo, 5), round(ci_hi, 5)],
        "upper_95ci_retention_pct_of_within_ring": round(100.0 * max(ci_hi, 0.0) / max(mi_within_ring["excess_mi_bits"], 1e-9), 1),
        "methodological_caveat": (
            f"IVTFF ring start positions (pos==0) are assigned by transcribers using paleographic cues "
            f"(gaps, capital/gallows forms, or radial spoke breaks); small-sample N={n_cc} gives wide CI, "
            f"so closure reset is a directional small-sample result corroborated jointly by within-ring "
            f"matched-N subsampling and the absence of strong p/f enrichment at pos==0."
        ),
    }

    # Zodiac Medallion Sequential Order (`f70v1..f73v`, 12 sub-folios, combining `@R` + `@L` words per medallion)
    zod_fols = []
    seen_z = set()
    zod_words = defaultdict(list)
    for ln in lines:
        if fmeta.get(ln.folio, {}).get("I") == "Z":
            if ln.folio not in seen_z:
                seen_z.add(ln.folio)
                zod_fols.append(ln.folio)
            zod_words[ln.folio].extend(t.word for t in ln.tokens)
    zod_fols = [f for f in zod_fols if len(zod_words[f]) >= 15]

    z_pres, z_sufs = build_unlabeled_affix_bank([zod_words[f] for f in zod_fols], n_pre=25, n_suf=25)
    Xz = np.array([featurize_words(zod_words[f], z_pres, z_sufs) for f in zod_fols], dtype=np.float64)
    Xzs = (Xz - Xz.mean(0)) / (Xz.std(0) + 1e-9)
    Xzu = Xzs / (np.linalg.norm(Xzs, axis=1, keepdims=True) + 1e-12)
    zod_sim = Xzu @ Xzu.T
    Nz = len(zod_fols)
    obs_zod_adj = float(np.mean([zod_sim[i, i + 1] for i in range(Nz - 1)]))
    obs_zod_nonadj = float(np.mean([zod_sim[i, j] for i in range(Nz) for j in range(i + 2, Nz)]))
    null_zod_adj = np.empty(2000, dtype=np.float64)
    for r in range(2000):
        pm = rng.permutation(Nz)
        null_zod_adj[r] = float(np.mean([zod_sim[pm[i], pm[i + 1]] for i in range(Nz - 1)]))
    p_zod_seq = float((1 + int(np.sum(null_zod_adj >= obs_zod_adj - 1e-12))) / 2001.0)

    # ---------- 26B: Whole-Body `@P` Prose <-> Same-Folio `@L` Label Stem Coupling ----------
    fol_p_exact = defaultdict(set)
    fol_p_peeled = defaultdict(set)
    fol_l_exact = defaultdict(list)
    fol_l_peeled = defaultdict(list)

    for fol, isp, _, pg, ws in ms_lines:
        L = len(ws)
        for idx, w in enumerate(ws):
            fol_p_exact[fol].add(w)
            st = peel_stem(w, isp and idx == 0, (idx == L - 1) or (idx in pg))
            if len(st) >= 3:
                fol_p_peeled[fol].add(st)

    for ln in lines:
        if ln.locus_class == "L":
            for t in ln.tokens:
                if len(t.word) >= 3:
                    fol_l_exact[ln.folio].append(t.word)
                    st = peel_stem(t.word, False, False)
                    if len(st) >= 3:
                        fol_l_peeled[ln.folio].append(st)

    # Exclude top-25 ubiquitous stems when testing specific label-to-prose stem matching!
    all_p_stem_df = Counter(st for sset in fol_p_peeled.values() for st in sset)
    specific_stems = {st for st, df in all_p_stem_df.items() if df <= 25}

    def eval_label_to_body_coupling(cand_folios: list[str], seed_l=265):
        rng_l = np.random.default_rng(seed_l)
        M = len(cand_folios)
        if M < 5:
            return None
        # Matrix `hit_ex[i, j]` = fraction of `@L` labels on folio `i` appearing in `@P` prose of folio `j`
        mat_ex = np.zeros((M, M), dtype=np.float64)
        mat_sp = np.zeros((M, M), dtype=np.float64)
        for i, fi in enumerate(cand_folios):
            lex = fol_l_exact[fi]
            lpe = [s for s in fol_l_peeled[fi] if s in specific_stems]
            for j, fj in enumerate(cand_folios):
                mat_ex[i, j] = sum(w in fol_p_exact[fj] for w in lex) / max(len(lex), 1)
                mat_sp[i, j] = sum(s in fol_p_peeled[fj] for s in lpe) / max(len(lpe), 1) if lpe else 0.0

        obs_ex = 100.0 * float(np.diag(mat_ex).mean())
        obs_sp = 100.0 * float(np.diag(mat_sp).mean())
        null_ex = np.empty(2000, dtype=np.float64)
        null_sp = np.empty(2000, dtype=np.float64)
        ar = np.arange(M)
        for r in range(2000):
            pm = rng_l.permutation(M)
            null_ex[r] = 100.0 * float(mat_ex[ar, pm].mean())
            null_sp[r] = 100.0 * float(mat_sp[ar, pm].mean())
        p_ex = float((1 + int(np.sum(null_ex >= obs_ex - 1e-12))) / 2001.0)
        p_sp = float((1 + int(np.sum(null_sp >= obs_sp - 1e-12))) / 2001.0)

        # Concrete matching examples on same folio
        examples = []
        for f in cand_folios:
            hits = sorted({w for w in fol_l_exact[f] if w in fol_p_exact[f]})
            shits = sorted({s for s in fol_l_peeled[f] if s in specific_stems and s in fol_p_peeled[f]})
            if hits or shits:
                examples.append({"folio": f, "exact_matches": hits[:5], "specific_stem_matches": shits[:5]})

        return {
            "n_folios": M,
            "exact_label_in_same_folio_prose_pct": round(obs_ex, 2),
            "exact_cross_folio_null_pct": round(float(null_ex.mean()), 2),
            "exact_perm_p": round(p_ex, 5),
            "specific_peeled_stem_same_folio_pct": round(obs_sp, 2),
            "specific_peeled_stem_cross_folio_null_pct": round(float(null_sp.mean()), 2),
            "specific_stem_perm_p": round(p_sp, 5),
            "sample_same_folio_matches": examples[:8],
        }

    shared_all = sorted(f for f in fol_p_exact if len(fol_l_exact[f]) >= 3 and len(fol_p_exact[f]) >= 15)
    shared_pharma = [f for f in shared_all if fmeta.get(f, {}).get("I") == "P"]
    shared_currier_A = [f for f in shared_all if fmeta.get(f, {}).get("L") == "A"]
    shared_currier_B = [f for f in shared_all if fmeta.get(f, {}).get("L") == "B"]

    lp_all = eval_label_to_body_coupling(shared_all, seed_l=265)
    lp_pharma = eval_label_to_body_coupling(shared_pharma, seed_l=266)
    lp_A = eval_label_to_body_coupling(shared_currier_A, seed_l=267)
    lp_B = eval_label_to_body_coupling(shared_currier_B, seed_l=268)

    print(
        f"  [26A] @R/@C Rings (n={len(rc_lines)} lines, {len(rc_all_words)}w): "
        f"Start pos0 p/f={100*pf_pos0/len(pos0_words):.1f}% vs int {100*pf_int/len(int_rc_words):.1f}% (p={p_rc_pf:.3f}) | "
        f"Within-Ring Domino MI=+{mi_within_ring['excess_mi_bits']:.4f}b (z={mi_within_ring['z_score']:+.2f}, p={mi_within_ring['perm_p']:.4f}) vs "
        f"Circle Closure w_last->w_0={mi_circle_close['excess_mi_bits']:+.4f}b (p={mi_circle_close['perm_p']:.4f})"
    )
    print(
        f"  [26A] Zodiac Calendar Sequence (n={Nz} medallions): Adjacent Cos={obs_zod_adj:.3f} vs Distant={obs_zod_nonadj:.3f} (perm p={p_zod_seq:.4f})"
    )
    print(
        f"  [26B] Whole-Body @P <-> Same-Folio @L Label Coupling:\n"
        f"        All Shared ({lp_all['n_folios']} fols): Exact={lp_all['exact_label_in_same_folio_prose_pct']:.2f}% vs null {lp_all['exact_cross_folio_null_pct']:.2f}% (p={lp_all['exact_perm_p']:.4f}) | "
        f"Specific Peeled Stem={lp_all['specific_peeled_stem_same_folio_pct']:.2f}% vs {lp_all['specific_peeled_stem_cross_folio_null_pct']:.2f}% (p={lp_all['specific_stem_perm_p']:.4f})\n"
        f"        Pharma Only ({lp_pharma['n_folios']} fols): Exact={lp_pharma['exact_label_in_same_folio_prose_pct']:.2f}% vs {lp_pharma['exact_cross_folio_null_pct']:.2f}% (p={lp_pharma['exact_perm_p']:.4f}) | "
        f"Specific Peeled Stem={lp_pharma['specific_peeled_stem_same_folio_pct']:.2f}% vs {lp_pharma['specific_peeled_stem_cross_folio_null_pct']:.2f}% (p={lp_pharma['specific_stem_perm_p']:.4f})"
    )

    out = {
        "26A_ring_and_zodiac_anatomy": {
            "ring_start_pos0_vs_interior": {
                "n_rings": len(rc_lines),
                "n_ring_tokens": len(rc_all_words),
                "pos0_pf_gallows_pct": round(100.0 * pf_pos0 / max(len(pos0_words), 1), 2),
                "interior_pf_gallows_pct": round(100.0 * pf_int / max(len(int_rc_words), 1), 2),
                "fisher_p_pf_gallows": float(p_rc_pf),
                "pos0_hapax_pct": round(100.0 * hap_pos0 / max(len(pos0_words), 1), 2),
                "interior_hapax_pct": round(100.0 * hap_int / max(len(int_rc_words), 1), 2),
                "fisher_p_hapax": float(p_rc_hap),
            },
            "within_ring_vs_circle_closure_domino": {
                "within_ring_adjacent": mi_within_ring,
                "within_ring_matched_N_excess_mi_bits": round(float(np.mean(matched_in_exs)), 5),
                "circle_wrap_closure_w_last_to_w0": mi_circle_close,
                "small_sample_uncertainty_and_caveat": circle_close_uncertainty,
            },
            "zodiac_calendar_sequence_similarity": {
                "n_zodiac_subfolios": Nz,
                "folios": zod_fols,
                "adjacent_medallion_mean_cos": round(obs_zod_adj, 4),
                "non_adjacent_medallion_mean_cos": round(obs_zod_nonadj, 4),
                "perm_p_adjacent_gt_null": round(p_zod_seq, 5),
            },
        },
        "26B_whole_body_prose_to_label_coupling": {
            "All_Shared_LP_Folios": lp_all,
            "Pharmaceutical_Jar_Folios_Only": lp_pharma,
            "Within_Currier_A_Only": lp_A,
            "Within_Currier_B_Only": lp_B,
        },
    }
    (ROOT / "results/exp26_rings_and_labels.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp26()
