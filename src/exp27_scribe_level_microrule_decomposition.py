#!/usr/bin/env python3
"""
Experiment 27: Davis (2020) Five-Scribe (`S1–S5`) Micro-Rule Decomposition.

Tests whether MS 408's five core multi-scale structural regularities are:
  (A) Manuscript-wide Vorlage / protocol invariants shared identically across all five
      paleographic scribes identified by Davis (2020) (`$H=1..5` in `ZL3b-n.txt`), OR
  (B) Scribe-specific orthographic/copying habits that vary significantly by hand.

For each scribe `H in {1, 2, 3, 4, 5}` (strictly `@P` prose lines), independently measures:
  1. Line-Break Domino Reset (`exp13A`): Within-line excess `Ending -> Onset` MI vs.
     mid-paragraph line-wrap (`w_{k,last} -> w_{k+1,0}`) excess MI (`2,000x` permutation).
  2. Cross-Line Lexical Stem Priming (`exp17`): Within-folio interior adjacent-line
     Levenshtein-1 (`d=1`) variant `z`-score (`1,000x` within-folio interior line-order permutation).
  3. Paragraph-Initial `p/f` Gallows Enrichment & Pure 1-Char Stripping Collapse (`exp19A`/`exp22A`).
  4. Domino `-r -> a` vs. `-l -> a` Asymmetry (`exp3B`, Fisher exact test per scribe).
  5. Fixed 100-Word-Block Lexical Burstiness (`exp18B`, Katz/Church–Gale Fano dispersion `F`).
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import chi2_contingency, fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp3_domino_reduplication_and_strokes import word_ending_class, word_onset_class
from exp6_transition_matrix_memory_and_dialects import END_CLASSES, ONS_CLASSES, mi_from_2d_counts
from exp17_cross_line_stem_and_lexical_priming import evaluate_corpus_cross_line_priming
from exp18_paragraph_coherence_and_burstiness import evaluate_fixed_block_burstiness


def pair_mi_perm(pairs: list[tuple[str, str]], n_perm=1500, seed=27):
    rng = np.random.default_rng(seed)
    e_all = END_CLASSES + ["other"]
    o_all = ONS_CLASSES + ["other"]
    e2i = {c: i for i, c in enumerate(e_all)}
    o2i = {c: i for i, c in enumerate(o_all)}
    Ke, Ko = len(e_all), len(o_all)
    if len(pairs) < 20:
        return {"n_pairs": len(pairs), "excess_mi_bits": None, "z_score": None, "perm_p": None}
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
        "excess_mi_bits": round(ex, 5),
        "z_score": round(ex / sd, 2),
        "perm_p": round(p, 5),
    }


def run_exp27():
    print("\n=== EXP 27: DAVIS (2020) FIVE-SCRIBE (S1-S5) MICRO-RULE DECOMPOSITION ===")
    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    p_lines = [ln for ln in lines if ln.locus_class == "P" and len(ln.tokens) >= 1]

    # Global non-initial attested stems (`>= 2x`) for consistent `p/f` stripping evaluation across scribes
    non_init_counts = Counter(
        t.word
        for ln in p_lines
        for idx, t in enumerate(ln.tokens)
        if not (ln.is_para_start_line and idx == 0)
    )
    attested_non_init_ge2 = {w for w, c in non_init_counts.items() if c >= 2}

    by_scribe = defaultdict(list)
    for ln in p_lines:
        h = fmeta.get(ln.folio, {}).get("H", "?")
        if h in ("1", "2", "3", "4", "5"):
            by_scribe[h].append(ln)

    scribe_results = {}
    pf_contingency = []
    rl_r_contingency = []

    for h in ("1", "2", "3", "4", "5"):
        slines = by_scribe[h]
        s_folios = sorted({ln.folio for ln in slines})
        s_dialects = Counter(fmeta.get(f, {}).get("L", "?") for f in s_folios)
        s_words = [t.word for ln in slines for t in ln.tokens]
        s_fc = Counter(s_words)
        s_hapax = {w for w, c in s_fc.items() if c == 1}

        # 1. Line-Break Domino Reset (within-line vs mid-paragraph line-wrap)
        in_pairs = []
        wrap_pairs = []
        for i, ln in enumerate(slines):
            ws = [t.word for t in ln.tokens]
            for j in range(len(ws) - 1):
                in_pairs.append((ws[j], ws[j + 1]))
            if i + 1 < len(slines):
                nxt = slines[i + 1]
                if nxt.folio == ln.folio and not ln.is_para_end_line and not nxt.is_para_start_line:
                    wrap_pairs.append((ws[-1], nxt.tokens[0].word))

        mi_in = pair_mi_perm(in_pairs, n_perm=1500, seed=270 + int(h))
        mi_wrap = pair_mi_perm(wrap_pairs, n_perm=1500, seed=280 + int(h))
        ret_pct = (
            round(100.0 * mi_wrap["excess_mi_bits"] / max(mi_in["excess_mi_bits"], 1e-9), 1)
            if (mi_wrap["excess_mi_bits"] is not None and mi_in["excess_mi_bits"] is not None)
            else None
        )

        # 2. Cross-Line `d=1` Stem Priming (`1,000x` within-folio interior line-order permutation)
        fol_paras = defaultdict(list)
        cur_p = []
        prev_f = None
        for ln in slines:
            ws = [t.word for t in ln.tokens]
            if ln.folio != prev_f or ln.is_para_start_line:
                if cur_p:
                    fol_paras[prev_f].append(cur_p)
                cur_p = [ws]
                prev_f = ln.folio
            else:
                cur_p.append(ws)
            if ln.is_para_end_line:
                if cur_p:
                    fol_paras[ln.folio].append(cur_p)
                cur_p = []
        if cur_p:
            fol_paras[prev_f].append(cur_p)

        prim = evaluate_corpus_cross_line_priming(fol_paras, n_perm=1000, seed=290 + int(h))
        d1_res = prim["within_folio_interior_adjacent_line_test"]["levenshtein_1_variant_d1"]
        s4_res = prim["within_folio_interior_adjacent_line_test"]["shared_4char_stem"]

        # 3. Paragraph-Initial `p/f` Gallows Enrichment & 1-Char Stripping Collapse
        p0_words = [ln.tokens[0].word for ln in slines if ln.is_para_start_line]
        int_words = [
            t.word for ln in slines for idx, t in enumerate(ln.tokens)
            if not (ln.is_para_start_line and idx == 0)
        ]
        pf_p0 = sum(w[0] in ("p", "f") for w in p0_words)
        pf_int = sum(w[0] in ("p", "f") for w in int_words)
        _, p_pf_enrich = fisher_exact([[pf_p0, len(p0_words) - pf_p0], [pf_int, len(int_words) - pf_int]])
        pf_contingency.append([pf_p0, len(p0_words) - pf_p0])

        pf_p0_haps = [w for w in p0_words if w[0] in ("p", "f") and len(w) >= 4 and w in s_hapax]
        pf_strip1_hits = sum((w[1:] in attested_non_init_ge2) for w in pf_p0_haps)

        # 4. `-r -> a` vs `-l -> a` Within-Line Domino Contrast
        r_a = sum(1 for u, v in in_pairs if u.endswith("r") and v.startswith("a"))
        r_tot = sum(1 for u, _ in in_pairs if u.endswith("r"))
        l_a = sum(1 for u, v in in_pairs if u.endswith("l") and v.startswith("a"))
        l_tot = sum(1 for u, _ in in_pairs if u.endswith("l"))
        _, p_rl = fisher_exact([[r_a, max(r_tot - r_a, 0)], [l_a, max(l_tot - l_a, 0)]])
        rl_r_contingency.append([r_a, max(r_tot - r_a, 0)])

        # 5. Fixed 100-Word-Block Burstiness (`exp18B`; fallback to 50w blocks if scribe has < 500 @P tokens)
        used_block_size = 100
        burst = evaluate_fixed_block_burstiness(s_words, block_size=100, min_freq=5, n_perm=500, seed=310 + int(h))
        if burst is None:
            used_block_size = 50
            burst = evaluate_fixed_block_burstiness(s_words, block_size=50, min_freq=3, n_perm=500, seed=310 + int(h))

        scribe_results[f"Scribe_{h}"] = {
            "n_folios": len(s_folios),
            "n_tokens": len(s_words),
            "currier_dialect_breakdown": dict(s_dialects),
            "line_break_reset": {
                "within_line_mi": mi_in,
                "mid_para_wrap_mi": mi_wrap,
                "wrap_retention_pct": ret_pct,
            },
            "cross_line_stem_priming": {
                "lev1_z_score": d1_res["z_score"],
                "lev1_perm_p": d1_res["perm_p"],
                "stem4_z_score": s4_res["z_score"],
                "stem4_perm_p": s4_res["perm_p"],
            },
            "para_initial_pf_gallows": {
                "n_para_starts": len(p0_words),
                "p0_pf_pct": round(100.0 * pf_p0 / max(len(p0_words), 1), 2),
                "interior_pf_pct": round(100.0 * pf_int / max(len(int_words), 1), 2),
                "fisher_p_enrichment": float(p_pf_enrich),
                "n_pf_p0_hapaxes_len4": len(pf_p0_haps),
                "pure_1char_strip_collapse_pct": round(100.0 * pf_strip1_hits / max(len(pf_p0_haps), 1), 2) if pf_p0_haps else None,
            },
            "domino_r_vs_l_to_a": {
                "r_to_a_pct": round(100.0 * r_a / max(r_tot, 1), 2),
                "l_to_a_pct": round(100.0 * l_a / max(l_tot, 1), 2),
                "n_r": r_tot,
                "n_l": l_tot,
                "fisher_p": float(p_rl),
            },
            "fixed_100w_burstiness": (
                {
                    "block_size_words": used_block_size,
                    "n_blocks": burst["n_100w_blocks"],
                    "obs_mean_fano": burst["obs_mean_fano_dispersion"],
                    "null_mean_fano": burst["shuffled_null_fano"],
                    "z_score": burst["fano_z_score"],
                    "perm_p": burst["fano_perm_p"],
                }
                if burst is not None
                else None
            ),
        }
        in_str = f"+{mi_in['excess_mi_bits']:.4f}b" if mi_in["excess_mi_bits"] is not None else "N/A"
        wr_str = f"{mi_wrap['excess_mi_bits']:+.4f}b ({ret_pct}%)" if mi_wrap["excess_mi_bits"] is not None else "N/A"
        f_str = f"{burst['obs_mean_fano_dispersion']:.3f} (z={burst['fano_z_score']:+.2f})" if burst is not None else "N/A (<500w)"
        print(
            f"  Scribe {h} ({len(s_folios):3d} fols, {len(s_words):5d}w, {dict(s_dialects)}): "
            f"InLine MI={in_str} -> Wrap={wr_str} | "
            f"Lev1 z={d1_res['z_score']:+.2f} (p={d1_res['perm_p']:.4f}) | "
            f"p/f={100*pf_p0/max(len(p0_words),1):.1f}% vs {100*pf_int/max(len(int_words),1):.1f}% | "
            f"-r->a={100*r_a/max(r_tot,1):.1f}% vs -l->a={100*l_a/max(l_tot,1):.1f}% | "
            f"Fano={f_str}"
        )

    # Cross-scribe heterogeneity tests
    chi2_pf, p_het_pf, _, _ = chi2_contingency(pf_contingency)
    chi2_ra, p_het_ra, _, _ = chi2_contingency(rl_r_contingency)

    universal_invariants = {
        "n_scribes_with_significant_inline_domino_p_lt_001": sum(
            1 for v in scribe_results.values()
            if v["line_break_reset"]["within_line_mi"]["perm_p"] is not None
            and v["line_break_reset"]["within_line_mi"]["perm_p"] < 0.01
        ),
        "n_scribes_with_null_line_wrap_p_gt_005": sum(
            1 for v in scribe_results.values()
            if v["line_break_reset"]["mid_para_wrap_mi"]["perm_p"] is not None
            and v["line_break_reset"]["mid_para_wrap_mi"]["perm_p"] > 0.05
        ),
        "n_scribes_with_significant_r_gt_l_to_a_p_lt_001": sum(
            1 for v in scribe_results.values() if v["domino_r_vs_l_to_a"]["fisher_p"] < 0.01
        ),
        "n_scribes_with_significant_pf_p0_enrichment_p_lt_001": sum(
            1 for v in scribe_results.values() if v["para_initial_pf_gallows"]["fisher_p_enrichment"] < 0.01
        ),
        "n_scribes_with_significant_burstiness_p_lt_005": sum(
            1 for v in scribe_results.values()
            if v["fixed_100w_burstiness"] is not None and v["fixed_100w_burstiness"]["perm_p"] < 0.05
        ),
        "between_scribe_heterogeneity_tests": {
            "p0_pf_rate_chi2": round(float(chi2_pf), 2),
            "p0_pf_rate_p": float(p_het_pf),
            "r_to_a_rate_chi2": round(float(chi2_ra), 2),
            "r_to_a_rate_p": float(p_het_ra),
        },
    }
    print(
        f"  [Heterogeneity] p/f rate across S1-S5: chi2={chi2_pf:.2f} (p={p_het_pf:.2e}) | "
        f"-r->a rate across S1-S5: chi2={chi2_ra:.2f} (p={p_het_ra:.2e})"
    )

    out = {
        "27A_five_scribe_microrule_decomposition": scribe_results,
        "27B_protocol_universality_vs_scribe_heterogeneity": universal_invariants,
    }
    (ROOT / "results/exp27_scribe_microrules.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp27()
