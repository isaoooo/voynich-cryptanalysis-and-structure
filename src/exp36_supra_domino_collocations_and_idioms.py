#!/usr/bin/env python3
"""
Experiment 36: Supra-Domino Multi-Word Collocations ("Fixed Phrases / Idioms")
and Line-Break Boundary Avoidance.

Tests whether MS 408 contains recurring multi-word collocations `(u, v)` (`u != v`) whose
association **exceeds BOTH folio-level vocabulary burstiness AND `Ending(u) -> Onset(v)`
domino coupling**:
  - **Strict Null Model (`1,000x` Within-Folio `(Onset_Class, Ending_Class)`-Preserving
    Permutation)**: Permutes word tokens strictly among occurrences in the **exact same
    folio** that share the **exact same `(Onset_class, Ending_class)`**!
    -> Every surrogate corpus preserves:
       1. Exact folio-by-folio word frequencies (100% burstiness/topic control), AND
       2. The exact `Ending(u) -> Onset(v)` domino transition at every single word boundary!
  - **Calibration Guarantee**: On `Gen_LineReset_Domino_FST` (where cross-word dependence is
    100% mediated by `Ending -> Onset`), recurring non-identical bigram excess MUST be `~0`!
  - **Line-Wrap Boundary Avoidance Test (`36B`)**: On `exp23` Peeled Core Stems (where surface
    domino prefixes are already stripped!), tests whether recurring stem collocations (`>= 4x`
    within lines) occur strictly inside lines significantly more often than across mid-paragraph
    line wraps (`w_{k,last} -> w_{k+1,0}`).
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
from exp16_structural_fingerprint_and_cipher_generators import synthesize_benchmark_streams
from exp23_canonical_stem_peeling_and_reanalysis import (
    extract_ms408_lines_with_gaps,
    learn_unsupervised_commutation_peeler,
)


def audit_supra_domino_collocations(lines_with_fol: list[tuple[str, list[str]]], name: str, n_perm=800, seed=36):
    rng = np.random.default_rng(seed)

    # Map words to integer IDs for fast vectorized bigram counting
    vocab = sorted({w for _, ws in lines_with_fol for w in ws})
    w2i = {w: i for i, w in enumerate(vocab)}
    V = len(vocab)

    tok_ids = []
    strata_keys = []
    left_ix = []
    right_ix = []
    ptr = 0
    for fol, ws in lines_with_fol:
        L = len(ws)
        if L < 2:
            continue
        for w in ws:
            tok_ids.append(w2i[w])
            strata_keys.append((fol, word_onset_class(w), word_ending_class(w)))
        for j in range(L - 1):
            left_ix.append(ptr + j)
            right_ix.append(ptr + j + 1)
        ptr += L

    tok_ids = np.array(tok_ids, dtype=np.int64)
    left_ix = np.array(left_ix, dtype=np.int32)
    right_ix = np.array(right_ix, dtype=np.int32)
    n_adj = len(left_ix)

    strata = defaultdict(list)
    for i, sk in enumerate(strata_keys):
        strata[sk].append(i)
    active_strata = [np.array(ix, dtype=np.int32) for ix in strata.values() if len(ix) >= 2]

    def count_recurring_nonident_tokens(arr: np.ndarray) -> tuple[int, int, Counter]:
        u = arr[left_ix]
        v = arr[right_ix]
        diff = u != v
        keys = u[diff] * V + v[diff]
        uniq, cnts = np.unique(keys, return_counts=True)
        ge4_mask = cnts >= 4
        tok_in_ge4 = int(cnts[ge4_mask].sum())
        n_types_ge4 = int(ge4_mask.sum())
        return tok_in_ge4, n_types_ge4, Counter(dict(zip(uniq.tolist(), cnts.tolist())))

    obs_ge4_toks, obs_ge4_types, obs_pair_cnt = count_recurring_nonident_tokens(tok_ids)

    null_ge4_toks = np.empty(n_perm, dtype=np.float64)
    null_ge4_types = np.empty(n_perm, dtype=np.float64)
    pair_null_sum = Counter()
    pair_null_sq = Counter()
    cand_keys = {k for k, c in obs_pair_cnt.items() if c >= 4}

    tp = tok_ids.copy()
    for r in range(n_perm):
        for ix in active_strata:
            sub = tok_ids[ix].copy()
            rng.shuffle(sub)
            tp[ix] = sub
        u = tp[left_ix]
        v = tp[right_ix]
        diff = u != v
        keys = u[diff] * V + v[diff]
        uniq, cnts = np.unique(keys, return_counts=True)
        ge4 = cnts >= 4
        null_ge4_toks[r] = float(cnts[ge4].sum())
        null_ge4_types[r] = float(ge4.sum())
        for k_val, c_val in zip(uniq.tolist(), cnts.tolist()):
            if k_val in cand_keys:
                pair_null_sum[k_val] += c_val
                pair_null_sq[k_val] += c_val * c_val

    mu_tok = float(null_ge4_toks.mean())
    sd_tok = float(null_ge4_toks.std()) + 1e-12
    z_tok = (obs_ge4_toks - mu_tok) / sd_tok
    p_tok = float((1 + int(np.sum(null_ge4_toks >= obs_ge4_toks - 1e-12))) / (n_perm + 1))

    # Rank individual collocations by z-score over domino+folio null
    top_idioms = []
    for k_val in cand_keys:
        obs_c = obs_pair_cnt[k_val]
        mu_k = pair_null_sum[k_val] / n_perm
        var_k = max(pair_null_sq[k_val] / n_perm - mu_k * mu_k, 0.0)
        sd_k = (var_k ** 0.5) + 0.25
        zk = (obs_c - mu_k) / sd_k
        ui, vi = divmod(k_val, V)
        top_idioms.append({
            "collocation": f"{vocab[ui]} {vocab[vi]}",
            "obs_count": int(obs_c),
            "domino_folio_null_mean": round(mu_k, 2),
            "enrichment_ratio": round(obs_c / max(mu_k, 0.25), 2),
            "z_score": round(zk, 2),
        })
    top_idioms.sort(key=lambda d: (-d["z_score"], -d["obs_count"]))

    print(
        f"  {name:34s} | NonIdent >=4x Collocations: {obs_ge4_types:3d} types ({obs_ge4_toks:4d} toks = {100*obs_ge4_toks/max(n_adj,1):.2f}%) "
        f"vs Domino+Folio Null {null_ge4_types.mean():.1f} types ({mu_tok:.1f} toks), z={z_tok:+.2f}, p={p_tok:.4f}"
    )
    return {
        "n_adjacent_pairs": int(n_adj),
        "obs_collocation_types_ge4": int(obs_ge4_types),
        "null_collocation_types_ge4": round(float(null_ge4_types.mean()), 2),
        "obs_collocation_tokens_ge4": int(obs_ge4_toks),
        "null_collocation_tokens_ge4": round(mu_tok, 2),
        "obs_collocation_pct_of_bigrams": round(100.0 * obs_ge4_toks / max(n_adj, 1), 3),
        "excess_collocation_tokens": round(obs_ge4_toks - mu_tok, 2),
        "z_score": round(z_tok, 2),
        "perm_p": round(p_tok, 5),
        "top12_supra_domino_collocations": top_idioms[:12],
    }


def run_exp36():
    print("\n=== EXP 36: SUPRA-DOMINO MULTI-WORD COLLOCATIONS ('IDIOMS') & LINE-WRAP AVOIDANCE ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    p_lines = [ln for ln in lines if ln.locus_class == "P" and len(ln.tokens) >= 1]

    ms_lines = extract_ms408_lines_with_gaps()
    _, peel_ms, _ = learn_unsupervised_commutation_peeler([(f, isp, pg, ws) for f, isp, _, pg, ws in ms_lines])
    ms_raw_fol = [(f, ws) for f, _, _, _, ws in ms_lines]
    ms_peeled_fol = [
        (f, [peel_ms(w, isp and idx == 0, (idx == len(ws) - 1) or (idx in pg)) for idx, w in enumerate(ws)])
        for f, isp, _, pg, ws in ms_lines
    ]

    streams16 = synthesize_benchmark_streams()
    lat_fol = [(f"lat{i // 25}", ln) for i, ln in enumerate(streams16["Natural_Latin_Celsus"])]
    ita_fol = [(f"ita{i // 25}", ln) for i, ln in enumerate(streams16["Natural_OldItalian_Dante"])]
    fst_fol = [(f"fst{i // 25}", ln) for i, ln in enumerate(streams16["Gen_LineReset_Domino_FST"])]

    res_raw = audit_supra_domino_collocations(ms_raw_fol, "Voynich_MS408_Raw_Surface", seed=361)
    res_peel = audit_supra_domino_collocations(ms_peeled_fol, "Voynich_MS408_Peeled_Core_Stems", seed=362)
    res_lat = audit_supra_domino_collocations(lat_fol, "Natural_Celsus_Latin", seed=363)
    res_ita = audit_supra_domino_collocations(ita_fol, "Natural_Dante_Old_Italian", seed=364)
    res_fst = audit_supra_domino_collocations(fst_fol, "Gen_LineReset_Domino_FST", seed=365)

    # ---------- 36B: Do Peeled-Stem Collocations Respect Line Breaks? ----------
    # Identify supra-domino peeled stem collocations (`z >= 2.0`, `obs >= 4`) and compare their occurrence rate
    # inside lines vs. across mid-paragraph line wraps `(stem_{k,last}, stem_{k+1,0})`!
    sig_stem_pairs = {
        tuple(d["collocation"].split(" "))
        for d in res_peel["top12_supra_domino_collocations"]
        if d["z_score"] >= 2.0
    }
    # Also test all recurring non-identical peeled bigrams (`>= 5x` globally)
    peel_in_pairs = []
    peel_wrap_pairs = []
    for i in range(len(p_lines)):
        ln = p_lines[i]
        ws = [t.word for t in ln.tokens]
        L = len(ws)
        sts = [peel_ms(w, ln.is_para_start_line and idx == 0, idx == L - 1) for idx, w in enumerate(ws)]
        for j in range(L - 1):
            if sts[j] != sts[j + 1]:
                peel_in_pairs.append((sts[j], sts[j + 1]))
        if i + 1 < len(p_lines):
            nxt = p_lines[i + 1]
            if nxt.folio == ln.folio and not ln.is_para_end_line and not nxt.is_para_start_line:
                s_last = sts[-1]
                s_next0 = peel_ms(nxt.tokens[0].word, False, len(nxt.tokens) == 1)
                if s_last != s_next0:
                    peel_wrap_pairs.append((s_last, s_next0))

    all_bg_cnt = Counter(peel_in_pairs + peel_wrap_pairs)
    rec_ge5 = {bg for bg, c in all_bg_cnt.items() if c >= 5}
    in_hits = sum(bg in rec_ge5 for bg in peel_in_pairs)
    wr_hits = sum(bg in rec_ge5 for bg in peel_wrap_pairs)
    _, p_wrap_avoid = fisher_exact([[in_hits, len(peel_in_pairs) - in_hits], [wr_hits, len(peel_wrap_pairs) - wr_hits]])

    in_sig = sum(bg in sig_stem_pairs for bg in peel_in_pairs)
    wr_sig = sum(bg in sig_stem_pairs for bg in peel_wrap_pairs)
    _, p_sig_avoid = fisher_exact([[in_sig, len(peel_in_pairs) - in_sig], [wr_sig, len(peel_wrap_pairs) - wr_sig]])

    print(
        f"  [36B] Peeled-Stem Collocation Line-Wrap Test: Recurring >=5x Within-Line={100*in_hits/len(peel_in_pairs):.2f}% "
        f"vs Mid-Para Wrap={100*wr_hits/len(peel_wrap_pairs):.2f}% (Fisher p={p_wrap_avoid:.4e}) | "
        f"Top Supra-Domino Idioms: {in_sig}/{len(peel_in_pairs)} in-line vs {wr_sig}/{len(peel_wrap_pairs)} wrap (p={p_sig_avoid:.4e})"
    )

    out = {
        "36A_supra_domino_collocation_audit": {
            "Voynich_MS408_Raw_Surface": res_raw,
            "Voynich_MS408_Peeled_Core_Stems": res_peel,
            "Natural_Celsus_Latin": res_lat,
            "Natural_Dante_Old_Italian": res_ita,
            "Gen_LineReset_Domino_FST": res_fst,
        },
        "36B_peeled_collocation_line_wrap_avoidance": {
            "n_within_line_nonident_pairs": len(peel_in_pairs),
            "n_mid_para_wrap_nonident_pairs": len(peel_wrap_pairs),
            "recurring_ge5_within_line_pct": round(100.0 * in_hits / max(len(peel_in_pairs), 1), 3),
            "recurring_ge5_line_wrap_pct": round(100.0 * wr_hits / max(len(peel_wrap_pairs), 1), 3),
            "fisher_p_recurring_ge5": float(p_wrap_avoid),
            "top_supra_domino_within_line_hits": int(in_sig),
            "top_supra_domino_line_wrap_hits": int(wr_sig),
            "fisher_p_top_supra_domino": float(p_sig_avoid),
        },
    }
    (ROOT / "results/exp36_supra_domino_idioms.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp36()
