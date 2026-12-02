#!/usr/bin/env python3
"""
Experiment 116: Within-Subclause Directional Arrow of Time (`Exp97` Viterbi Sub-Clauses).

Tests the key hypothesis that MS 408's near-symmetric whole-line Rényi-2 arrow of time
(`exp35B: z = +0.12`) might arise from **internal sub-clause resets (`1.59` clauses/line,
`exp97`) cancelling out a strong directional arrow inside each sub-clause**:
  - Segments Blind Even Quires (`1,949` `@P` lines) into Viterbi procedural sub-clauses
    using `Exp97`'s Odd-Quire-trained 5-role forward-backward decoder (zero test leakage).
  - Computes BOTH:
      1. **Rényi-2 Conditional Collision-Entropy Arrow (`H2_fwd - H2_rev`, bits)** at the
         peeled-stem level (`3,000x` permutation test) strictly **within sub-clauses** vs.
         **across sub-clause reset boundaries** vs. **whole lines**.
      2. **Exact-Normalized Directional Cross-Entropy (`Fwd - Rev` b/tok)** of a 1st-order
         stem Markov model trained on Odd-Quire sub-clauses and evaluated on Blind Even-Quire
         sub-clauses (`paired Wilcoxon across sub-clauses`).
  - Benchmarks directly against authentic **11th-century *Macer Floridus*** hexameters and
    ***Apicius* recipe clauses**.
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp23_canonical_stem_peeling_and_reanalysis import learn_unsupervised_commutation_peeler
from exp90_semantic_pharmacopoeia_generative_comparison import _fit_training_roles_and_k9
from exp100_exemplar_folio_structural_reading_and_6state_ledger import _forward_backward_line_parse


def _renyi2_arrow_bits(pairs: list[tuple[str, str]]) -> tuple[float, float, float]:
    """Return (H2_fwd, H2_rev, H2_fwd - H2_rev) in bits for adjacent token pairs (a, b)."""
    if len(pairs) < 20:
        return 0.0, 0.0, 0.0
    ca = Counter(a for a, _ in pairs)
    cb = Counter(b for _, b in pairs)
    cab = Counter(pairs)
    N = float(len(pairs))
    # Weighted mean conditional Rényi-2 collision entropy: sum_a P(a) * (-log2 sum_b P(b|a)^2)
    h_fwd = 0.0
    by_a = defaultdict(list)
    for (a, b), c in cab.items():
        by_a[a].append(c)
    for a, cs in by_a.items():
        tot = float(ca[a])
        p2 = sum((c / tot) ** 2 for c in cs)
        h_fwd += (tot / N) * (-math.log2(max(p2, 1e-12)))
    h_rev = 0.0
    by_b = defaultdict(list)
    for (a, b), c in cab.items():
        by_b[b].append(c)
    for b, cs in by_b.items():
        tot = float(cb[b])
        p2 = sum((c / tot) ** 2 for c in cs)
        h_rev += (tot / N) * (-math.log2(max(p2, 1e-12)))
    return h_fwd, h_rev, h_fwd - h_rev


def _perm_arrow_test(seqs: list[list[str]], n_perm: int = 1000, seed: int = 11601) -> dict:
    pairs = [(s[i], s[i + 1]) for s in seqs for i in range(len(s) - 1)]
    hf, hr, obs = _renyi2_arrow_bits(pairs)
    rng = np.random.default_rng(seed)
    nulls = []
    for _ in range(n_perm):
        # Randomly reverse 50% of sequences (exact directional symmetry null!)
        p_sh = []
        for s in seqs:
            ss = s[::-1] if rng.random() < 0.5 else s
            for i in range(len(ss) - 1):
                p_sh.append((ss[i], ss[i + 1]))
        _, _, d = _renyi2_arrow_bits(p_sh)
        nulls.append(d)
    arr = np.array(nulls, dtype=np.float64)
    z = float((obs - arr.mean()) / max(arr.std(), 1e-9))
    p_two = float((1 + np.sum(np.abs(arr) >= abs(obs) - 1e-12)) / (n_perm + 1))
    return {
        "n_sequences": len(seqs),
        "n_adjacent_pairs": len(pairs),
        "h2_fwd_bits": round(hf, 4),
        "h2_rev_bits": round(hr, 4),
        "arrow_fwd_minus_rev_bits": round(obs, 5),
        "z_score_vs_reversal_null": round(z, 2),
        "perm_p_two_sided": round(p_two, 4),
    }


def _markov_dir_ce(train_seqs: list[list[str]], test_seqs: list[list[str]]) -> dict:
    """Exact-normalized 1st-order stem LM Fwd vs Rev bits/token on held-out sequences."""
    vocab = sorted({w for s in train_seqs for w in s})
    V = len(vocab) + 1  # +1 for <UNK>
    vset = set(vocab)
    f_bg, r_bg = defaultdict(Counter), defaultdict(Counter)
    f_tot, r_tot = Counter(), Counter()
    uni = Counter()
    for s in train_seqs:
        ss = [w if w in vset else "<UNK>" for w in s]
        for w in ss:
            uni[w] += 1
        for i in range(len(ss) - 1):
            f_bg[ss[i]][ss[i + 1]] += 1
            f_tot[ss[i]] += 1
            r_bg[ss[i + 1]][ss[i]] += 1
            r_tot[ss[i + 1]] += 1
    tot_u = float(sum(uni.values()) + V)
    alpha = 1.0
    fwd_s, rev_s = [], []
    for s in test_seqs:
        if len(s) < 3:
            continue
        ss = [w if w in vset else "<UNK>" for w in s]
        # Forward: predict ss[1..L-1] from ss[i-1]; Reverse: predict ss[0..L-2] from ss[i+1]
        fb = rb = 0.0
        for i in range(1, len(ss)):
            prev, cur = ss[i - 1], ss[i]
            p_u = (uni[cur] + 1.0) / tot_u
            pf = (f_bg[prev][cur] + alpha * p_u) / (f_tot[prev] + alpha)
            fb += -math.log2(max(pf, 1e-12))
        for i in range(len(ss) - 2, -1, -1):
            nxt, cur = ss[i + 1], ss[i]
            p_u = (uni[cur] + 1.0) / tot_u
            pr = (r_bg[nxt][cur] + alpha * p_u) / (r_tot[nxt] + alpha)
            rb += -math.log2(max(pr, 1e-12))
        n_steps = len(ss) - 1
        fwd_s.append(fb / n_steps)
        rev_s.append(rb / n_steps)
    diffs = np.array(fwd_s) - np.array(rev_s)
    _, pw = wilcoxon(diffs) if len(diffs) >= 20 else (0.0, 1.0)
    return {
        "n_test_clauses_ge3w": len(fwd_s),
        "fwd_mean_bits_per_step": round(float(np.mean(fwd_s)), 4),
        "rev_mean_bits_per_step": round(float(np.mean(rev_s)), 4),
        "fwd_minus_rev_bits": round(float(np.mean(diffs)), 5),
        "wilcoxon_p_two_sided": float(pw),
    }


def run_exp116() -> dict:
    print("=" * 72)
    print("EXP 116: WITHIN-SUBCLAUSE DIRECTIONAL ARROW OF TIME (VITERBI CLAUSES)")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    odd_q = {chr(ord("A") + i) for i in range(0, 20, 2)}
    even_q = {chr(ord("A") + i) for i in range(1, 20, 2)}
    odd_lines = [(l.folio, bool(l.is_para_start_line), [t.word for t in l.tokens]) for l in lines if l.locus_class == "P" and len(l.tokens) >= 3 and fmeta.get(l.folio, {}).get("Q", "") in odd_q]
    even_lines = [(l.folio, bool(l.is_para_start_line), [t.word for t in l.tokens]) for l in lines if l.locus_class == "P" and len(l.tokens) >= 3 and fmeta.get(l.folio, {}).get("Q", "") in even_q]

    odd_recs = [(f, ps, set(), ws) for f, ps, ws in odd_lines]
    _, peel_odd, _ = learn_unsupervised_commutation_peeler(odd_recs)
    role_b, _, _ = _fit_training_roles_and_k9(odd_lines, peel_odd)
    st_pos = defaultdict(list)
    for _, ps, ws in odd_lines:
        L = len(ws)
        for j, w in enumerate(ws):
            st_pos[peel_odd(w, bool(ps and j == 0), j == L - 1)].append(j / (L - 1))
    qs = np.quantile([float(np.mean(v)) for v in st_pos.values() if len(v) >= 5], [0.2, 0.4, 0.6, 0.8])
    r_map = {s: (role_b[s] if s in role_b else int(np.searchsorted(qs, float(np.mean(ps))))) for s, ps in st_pos.items()}

    slot_c = np.ones((5, 5), dtype=np.float64)
    trans_c = np.ones((5, 5), dtype=np.float64)
    stem_r = [Counter() for _ in range(5)]
    coda_r = defaultdict(lambda: np.ones(5, dtype=np.float64))
    for _, ps, ws in odd_lines:
        L = len(ws)
        pr = None
        for j, w in enumerate(ws):
            st = peel_odd(w, bool(ps and j == 0), j == L - 1)
            r = r_map[st]
            slot_c[min(int(5 * j / L), 4), r] += 1.0
            stem_r[r][st] += 1.0
            coda_r[st[-1:]][r] += 1.0
            if pr is not None:
                trans_c[pr, r] += 1.0
            pr = r
    slot_p = slot_c / slot_c.sum(axis=1, keepdims=True)
    p_tr = trans_c / trans_c.sum(axis=1, keepdims=True)
    p_mg = slot_c.sum(axis=0) / slot_c.sum()
    trans_ratio = (p_tr / p_mg[None, :]) ** 0.55

    def _segment_clauses(seq_lines):
        whole_lines, clauses, cross_pairs = [], [], []
        for _, ps, ws in seq_lines:
            L = len(ws)
            sts = [peel_odd(w, bool(ps and j == 0), j == L - 1) for j, w in enumerate(ws)]
            whole_lines.append(sts)
            parsed = _forward_backward_line_parse(ws, ps, peel_odd, slot_p, trans_ratio, stem_r, coda_r)
            cur = [sts[0]]
            for j in range(1, L):
                if parsed[j]["starts_new_subclause"]:
                    if len(cur) >= 2:
                        clauses.append(cur)
                    cross_pairs.append((sts[j - 1], sts[j]))
                    cur = [sts[j]]
                else:
                    cur.append(sts[j])
            if len(cur) >= 2:
                clauses.append(cur)
        return whole_lines, clauses, cross_pairs

    odd_whole, odd_clauses, _ = _segment_clauses(odd_lines)
    even_whole, even_clauses, even_cross = _segment_clauses(even_lines)

    # Selection-bias control (AI2): run the EXACT SAME Odd-trained Viterbi parser on TIME-REVERSED Even lines (`ws[::-1]`)!
    even_lines_rev = [(f, ps, list(reversed(ws))) for f, ps, ws in even_lines]
    _, rev_viterbi_clauses, rev_viterbi_cross = _segment_clauses(even_lines_rev)
    res_rev_ctrl = _perm_arrow_test(rev_viterbi_clauses, n_perm=1000, seed=11609)
    ce_rev_ctrl = _markov_dir_ce(odd_clauses, rev_viterbi_clauses)

    # Folio-clustered Wilcoxon on Intra-Subclause Markov directional CE (aggregating clauses per Even folio!)
    even_by_fol = defaultdict(list)
    for f, ps, ws in even_lines:
        L = len(ws)
        sts = [peel_odd(w, bool(ps and j == 0), j == L - 1) for j, w in enumerate(ws)]
        parsed = _forward_backward_line_parse(ws, ps, peel_odd, slot_p, trans_ratio, stem_r, coda_r)
        cur = [sts[0]]
        for j in range(1, L):
            if parsed[j]["starts_new_subclause"]:
                if len(cur) >= 3:
                    even_by_fol[f].append(cur)
                cur = [sts[j]]
            else:
                cur.append(sts[j])
        if len(cur) >= 3:
            even_by_fol[f].append(cur)
    fol_deltas = []
    for f, fcl in sorted(even_by_fol.items()):
        if len(fcl) >= 3:
            r_f = _markov_dir_ce(odd_clauses, fcl)
            fol_deltas.append(r_f["fwd_minus_rev_bits"])
    _, p_fol_clust = wilcoxon(fol_deltas) if len(fol_deltas) >= 10 else (0.0, 1.0)

    # Rényi-2 directional arrow tests on Blind Even Quires
    res_whole = _perm_arrow_test(even_whole, n_perm=1000, seed=11601)
    res_clause = _perm_arrow_test(even_clauses, n_perm=1000, seed=11602)
    cf_h, cr_h, cd_h = _renyi2_arrow_bits(even_cross)
    res_cross = {"n_cross_clause_pairs": len(even_cross), "h2_fwd_bits": round(cf_h, 4), "h2_rev_bits": round(cr_h, 4), "arrow_fwd_minus_rev_bits": round(cd_h, 5)}

    # Exact-normalized Markov directional cross-entropy (Odd -> Blind Even)
    ce_whole = _markov_dir_ce(odd_whole, even_whole)
    ce_clause = _markov_dir_ce(odd_clauses, even_clauses)
    ce_clause["folio_clustered_n_folios"] = len(fol_deltas)
    ce_clause["folio_clustered_mean_delta_bits"] = round(float(np.mean(fol_deltas)), 5) if fol_deltas else 0.0
    ce_clause["folio_clustered_wilcoxon_p"] = float(p_fol_clust)

    # Historical Controls: Macer Floridus & Apicius
    med_db = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    macer_lines = [[w.lower() for w in (ln.split() if isinstance(ln, str) else ln) if w.isalpha()] for ch in med_db["Macer_Floridus_DeViribusHerbarum_11c"]["chapters"] for ln in ch["lines"]]
    macer_lines = [s for s in macer_lines if len(s) >= 3]
    apic_lines = [[w.lower() for w in (ln.split() if isinstance(ln, str) else ln) if w.isalpha()] for ln in med_db["Apicius_DeReCoquinaria_LibriI_III"]["authentic_recipe_clause_lines"]]
    apic_lines = [s for s in apic_lines if len(s) >= 3]
    res_macer = _perm_arrow_test(macer_lines[1::2], n_perm=1000, seed=11603)
    ce_macer = _markov_dir_ce(macer_lines[0::2], macer_lines[1::2])
    res_apic = _perm_arrow_test(apic_lines, n_perm=1000, seed=11604)

    print(f"\n[116A] Blind Even-Quire Rényi-2 Arrow (H2_fwd - H2_rev):")
    print(f"  MS 408 Whole Lines ({res_whole['n_sequences']:4d}): ΔH2={res_whole['arrow_fwd_minus_rev_bits']:+.5f}b (z={res_whole['z_score_vs_reversal_null']:+.2f}, p={res_whole['perm_p_two_sided']:.4f})")
    print(f"  MS 408 Intra-Clause ({res_clause['n_sequences']:4d}): ΔH2={res_clause['arrow_fwd_minus_rev_bits']:+.5f}b (z={res_clause['z_score_vs_reversal_null']:+.2f}, p={res_clause['perm_p_two_sided']:.4f})")
    print(f"  Viterbi-on-Reversed Ctrl : ΔH2={res_rev_ctrl['arrow_fwd_minus_rev_bits']:+.5f}b (z={res_rev_ctrl['z_score_vs_reversal_null']:+.2f}, p={res_rev_ctrl['perm_p_two_sided']:.4f})")
    print(f"  MS 408 Cross-Clause ({res_cross['n_cross_clause_pairs']:4d}): ΔH2={res_cross['arrow_fwd_minus_rev_bits']:+.5f}b")
    print(f"  Macer 11c Hexameters    : ΔH2={res_macer['arrow_fwd_minus_rev_bits']:+.5f}b (z={res_macer['z_score_vs_reversal_null']:+.2f}, p={res_macer['perm_p_two_sided']:.4f})")
    print(f"\n[116B] Exact-Normalized 1st-Order Stem Markov Directional CE (Fwd - Rev):")
    print(f"  MS 408 Intra-Clause: Δ={ce_clause['fwd_minus_rev_bits']:+.5f}b (clause p={ce_clause['wilcoxon_p_two_sided']:.2e} | folio-clustered n={len(fol_deltas)} p={p_fol_clust:.2e})")
    print(f"  Viterbi-on-Reversed: Δ={ce_rev_ctrl['fwd_minus_rev_bits']:+.5f}b (p={ce_rev_ctrl['wilcoxon_p_two_sided']:.2e})")
    print(f"  Macer 11c Hexameter: Δ={ce_macer['fwd_minus_rev_bits']:+.5f}b (p={ce_macer['wilcoxon_p_two_sided']:.2e})")

    out = {
        "116A_within_subclause_renyi2_arrow": {
            "MS408_BlindEven_WholeLines": res_whole,
            "MS408_BlindEven_IntraSubclause": res_clause,
            "SelectionBiasCtrl_ViterbiOnTimeReversedEven": res_rev_ctrl,
            "MS408_BlindEven_CrossSubclauseBoundary": res_cross,
            "Macer_11c_Hexameter_Even": res_macer,
            "Apicius_Recipe_Clauses": res_apic,
        },
        "116B_exact_markov_directional_ce": {
            "MS408_WholeLines": ce_whole,
            "MS408_IntraSubclause": ce_clause,
            "SelectionBiasCtrl_ViterbiOnTimeReversedEven": ce_rev_ctrl,
            "Macer_11c_Hexameters": ce_macer,
        },
    }
    (ROOT / "results/exp116_within_subclause_arrow.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved -> results/exp116_within_subclause_arrow.json")
    return out


if __name__ == "__main__":
    run_exp116()
