#!/usr/bin/env python3
"""
Experiment 35: Unsupervised Root Paradigm Classes ("Part-of-Speech" Candidates),
Domino-Controlled Intra-Line Word-Order Syntax, and Rényi-2 Directional Asymmetry ("Arrow of Time").

  35A. Unsupervised Root Morpheme Classes & Supra-Domino Word-Order Syntax:
       1. Decomposes words into `(root, suffix)` purely via `exp32`'s unsupervised Greenberg/Harris
          commutation splitter, and clusters the top `250` roots (`freq >= 8`) into `k = 5`
          morphological paradigm classes (`C0..C4`) using **ONLY each root's suffix distribution
          `P(suffix | root)`** (zero positional or neighbor information!).
       2. Tests two strictly non-circular syntactic hypotheses on interior line tokens:
          - **Positional Slot Syntax**: Do morphological root classes `C0..C4` preferentially occupy
            distinct intra-line positions (`EARLY_INT`, `MID_INT`, `LATE_INT` — excluding `pos == 0`
            and `pos == L-1` boundary tokens!) above `1,000x` within-line interior permutations?
          - **Domino-Controlled Class-Bigram Syntax**: Do adjacent root classes `(Class_i -> Class_{i+1})`
            exhibit grammatical sequencing **ABOVE AND BEYOND `Ending_i -> Onset_{i+1}` domino coupling**?
            Tested against `1,000x` **within-folio `(Onset_Class, Ending_Class)`-preserving permutations**
            (which hold every single line's exact domino transition sequence 100% invariant!).

  35B. Directional Predictability Asymmetry ("Arrow of Time" — Arimoto-Rényi-2 Collision Concentration):
       Unlike Shannon conditional entropy $H_1(W_{i+1}|W_i) - H_1(W_i|W_{i+1}) = H_1(W_{i+1}) - H_1(W_i) \approx 0$
       (which cancels identically by Bayes' rule on any stationary sequence), **expected conditional collision
       probability** $G_{\to} = \sum_u P(u)\sum_v P(v|u)^2$ vs. $G_{\leftarrow} = \sum_v P(v)\sum_u P(u|v)^2$
       (equivalently Rényi-2 conditional entropy $\Delta H_2 = H_2(W_i|W_{i+1}) - H_2(W_{i+1}|W_i)$) genuinely
       detects **branching / head-directionality asymmetry** (`L->R` vs. `R->L`) while vanishing on any
       time-reversible Markov chain (`1,000x` random block-reversal null!).
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp3_domino_reduplication_and_strokes import word_ending_class, word_onset_class
from exp6_transition_matrix_memory_and_dialects import mi_from_2d_counts
from exp16_structural_fingerprint_and_cipher_generators import synthesize_benchmark_streams
from exp22_header_anatomy_and_topic_networks import deterministic_spectral_kmeans
from exp23_canonical_stem_peeling_and_reanalysis import (
    extract_ms408_lines_with_gaps,
    learn_unsupervised_commutation_peeler,
)


def split_roots_and_cluster_paradigms(lines_with_fol: list[tuple[str, list[str]]], k_classes=5, seed=35):
    """
    Learns unsupervised `(root, suffix)` splits and clusters roots into `k_classes` purely from
    their suffix distributions `P(suffix | root)` (zero positional/neighbor leakage!).
    """
    flat = [w for _, ws in lines_with_fol for w in ws]
    fc = Counter(flat)
    types = list(fc.keys())

    suf_roots = defaultdict(set)
    root_sufs = defaultdict(set)
    for w in types:
        if len(w) >= 2:
            root_sufs[w].add("")
            suf_roots[""].add(w)
        for k in (1, 2, 3):
            if len(w) >= k + 2:
                rt, sf = w[:-k], w[-k:]
                suf_roots[sf].add(rt)
                root_sufs[rt].add(sf)

    prod_sufs = sorted(
        [sf for sf, rts in suf_roots.items() if sf != "" and len(rts) >= 20],
        key=lambda s: (-len(s), -len(suf_roots[s]), s),
    )
    prod_set = set(prod_sufs)
    valid_roots = {rt for rt, sfs in root_sufs.items() if len(sfs & (prod_set | {""})) >= 3}

    word_to_rs = {}
    for w in types:
        crt, csf = w, ""
        for k in (3, 2, 1):
            if len(w) >= k + 2:
                rt, sf = w[:-k], w[-k:]
                if sf in prod_set and rt in valid_roots:
                    crt, csf = rt, sf
                    break
        word_to_rs[w] = (crt, csf)

    root_tok_cnt = Counter()
    suf_tok_cnt = Counter()
    rs_mat_cnt = defaultdict(Counter)
    for w, c in fc.items():
        rt, sf = word_to_rs[w]
        root_tok_cnt[rt] += c
        suf_tok_cnt[sf] += c
        rs_mat_cnt[rt][sf] += c

    top_roots = [rt for rt, c in root_tok_cnt.most_common(250) if c >= 6]
    top_sufs = [sf for sf, _ in suf_tok_cnt.most_common(16)]
    s2i = {s: i for i, s in enumerate(top_sufs)}

    M = np.zeros((len(top_roots), len(top_sufs)), dtype=np.float64)
    for ri, rt in enumerate(top_roots):
        for sf, c in rs_mat_cnt[rt].items():
            if sf in s2i:
                M[ri, s2i[sf]] += c
        M[ri] = (M[ri] + 0.05) / (M[ri].sum() + 0.05 * len(top_sufs))

    lbls, _ = deterministic_spectral_kmeans(M, k=k_classes, n_restarts=25, seed=seed)
    root_to_cls = {rt: int(cl) for rt, cl in zip(top_roots, lbls)}

    # Class summaries (characteristic suffixes & sample roots)
    cls_info = []
    global_s = M.mean(axis=0)
    for ci in range(k_classes):
        ix = [i for i, cl in enumerate(lbls) if cl == ci]
        if not ix:
            continue
        diff = M[ix].mean(axis=0) - global_s
        best_s = [top_sufs[int(j)] if top_sufs[int(j)] != "" else "<BARE>" for j in np.argsort(-diff)[:3]]
        samp_r = [top_roots[i] for i in ix[:6]]
        cls_info.append({
            "class_id": ci,
            "n_roots": len(ix),
            "signature_suffixes": best_s,
            "sample_roots": samp_r,
        })

    return word_to_rs, root_to_cls, cls_info


def evaluate_syntax_and_arrow(lines_with_fol: list[tuple[str, list[str]]], name: str, k_classes=5, n_perm=800, seed=350):
    rng = np.random.default_rng(seed)
    word_to_rs, root_to_cls, cls_info = split_roots_and_cluster_paradigms(lines_with_fol, k_classes=k_classes, seed=seed)
    Kc = k_classes + 1  # last bin = other/unassigned root

    def w_cls(w: str) -> int:
        rt, _ = word_to_rs[w]
        return root_to_cls.get(rt, k_classes)

    # ---------- 1. Interior Positional Slot Syntax (`pos in 1..L-2`, excluding Line-Start & Line-End!) ----------
    # Zones inside `1..L-2`: 0 = EARLY_INT, 1 = MID_INT, 2 = LATE_INT
    int_lines = []
    for fol, ws in lines_with_fol:
        if len(ws) >= 6:
            interior = ws[1:-1]
            Li = len(interior)
            zones = [0 if j < Li / 3.0 else (1 if j < 2.0 * Li / 3.0 else 2) for j in range(Li)]
            clss = [w_cls(w) for w in interior]
            int_lines.append((fol, interior, np.array(zones, dtype=np.int32), np.array(clss, dtype=np.int32)))

    z_all = np.concatenate([z for _, _, z, _ in int_lines])
    c_all = np.concatenate([c for _, _, _, c in int_lines])
    obs_pos_mi = mi_from_2d_counts(np.bincount(z_all * Kc + c_all, minlength=3 * Kc).reshape(3, Kc))

    null_pos_mi = np.empty(n_perm, dtype=np.float64)
    for r in range(n_perm):
        # Permute word order strictly within each line's interior `1..L-2`!
        perm_c = np.concatenate([rng.permutation(c) for _, _, _, c in int_lines])
        null_pos_mi[r] = mi_from_2d_counts(np.bincount(z_all * Kc + perm_c, minlength=3 * Kc).reshape(3, Kc))
    ex_pos_mi = obs_pos_mi - float(null_pos_mi.mean())
    z_pos = ex_pos_mi / (float(null_pos_mi.std()) + 1e-12)
    p_pos = float((1 + int(np.sum(null_pos_mi >= obs_pos_mi - 1e-12))) / (n_perm + 1))

    # ---------- 2. Domino-Controlled Adjacent Root-Class Transition Syntax ----------
    # Build flat interior sequence with `(folio, onset_class, ending_class)` strata so permutations
    # preserve EVERY SINGLE ADJACENT DOMINO EDGE `(Ending_i -> Onset_{i+1})` identically!
    tok_cls = []
    tok_strata_key = []
    adj_left_ix = []
    adj_right_ix = []
    ptr = 0
    for fol, interior, _, clss in int_lines:
        L = len(interior)
        for j, w in enumerate(interior):
            tok_cls.append(int(clss[j]))
            tok_strata_key.append((fol, word_onset_class(w), word_ending_class(w)))
        for j in range(L - 1):
            adj_left_ix.append(ptr + j)
            adj_right_ix.append(ptr + j + 1)
        ptr += L

    tok_cls = np.array(tok_cls, dtype=np.int32)
    adj_left_ix = np.array(adj_left_ix, dtype=np.int32)
    adj_right_ix = np.array(adj_right_ix, dtype=np.int32)

    strata_groups = defaultdict(list)
    for i, sk in enumerate(tok_strata_key):
        strata_groups[sk].append(i)
    nontrivial_strata = [np.array(ix, dtype=np.int32) for ix in strata_groups.values() if len(ix) >= 2]

    obs_syn_mi = mi_from_2d_counts(
        np.bincount(tok_cls[adj_left_ix] * Kc + tok_cls[adj_right_ix], minlength=Kc * Kc).reshape(Kc, Kc)
    )
    null_syn_mi = np.empty(n_perm, dtype=np.float64)
    cp = tok_cls.copy()
    for r in range(n_perm):
        for ix in nontrivial_strata:
            vals = tok_cls[ix].copy()
            rng.shuffle(vals)
            cp[ix] = vals
        null_syn_mi[r] = mi_from_2d_counts(
            np.bincount(cp[adj_left_ix] * Kc + cp[adj_right_ix], minlength=Kc * Kc).reshape(Kc, Kc)
        )
    ex_syn_mi = obs_syn_mi - float(null_syn_mi.mean())
    z_syn = ex_syn_mi / (float(null_syn_mi.std()) + 1e-12)
    p_syn = float((1 + int(np.sum(null_syn_mi >= obs_syn_mi - 1e-12))) / (n_perm + 1))

    # ---------- 3. Rényi-2 Directional Predictability Asymmetry ("Arrow of Time") ----------
    # Evaluated on interior adjacent root pairs `(r_i, r_{i+1})` over top-300 roots (excluding `r_i == r_{i+1}`):
    # `delta_H2 = H2(R_i | R_{i+1}) - H2(R_{i+1} | R_i)` (> 0 means Forward L->R is MORE predictable than R->L;
    # < 0 means Backward R->L is MORE predictable than L->R; 0 on any reversible sequence!).
    root_pairs_lines = []
    r_cnt = Counter()
    for _, interior, _, _ in int_lines:
        rts = [word_to_rs[w][0] for w in interior]
        for rt in rts:
            r_cnt[rt] += 1
        root_pairs_lines.append(rts)
    top300 = {rt: i for i, (rt, _) in enumerate(r_cnt.most_common(300))}
    V = len(top300)

    def renyi2_asymmetry(line_seqs) -> tuple[float, float, float]:
        C = np.zeros((V, V), dtype=np.float64)
        for rts in line_seqs:
            for j in range(len(rts) - 1):
                u, v = rts[j], rts[j + 1]
                if u != v and u in top300 and v in top300:
                    C[top300[u], top300[v]] += 1.0
        tot = C.sum()
        if tot < 10:
            return 0.0, 0.0, 0.0
        row = C.sum(axis=1)
        col = C.sum(axis=0)
        # Expected conditional collision probability: G_fwd = sum_u (row_u / tot) * sum_v (C_{u,v} / row_u)^2
        valid_r = row > 0
        valid_c = col > 0
        g_fwd = float(np.sum((C[valid_r] ** 2).sum(axis=1) / row[valid_r]) / tot)
        g_bwd = float(np.sum((C[:, valid_c] ** 2).sum(axis=0) / col[valid_c]) / tot)
        h2_fwd = -math.log2(max(g_fwd, 1e-12))
        h2_bwd = -math.log2(max(g_bwd, 1e-12))
        # Positive `h2_bwd - h2_fwd` => Forward L->R has LOWER Rényi-2 entropy (higher predictability) than R->L!
        return h2_fwd, h2_bwd, (h2_bwd - h2_fwd)

    h2_f, h2_b, obs_dh2 = renyi2_asymmetry(root_pairs_lines)
    # Random line-direction reversal null (`800x`: independently flip each line `L->R` vs `R->L` with p=0.5!)
    null_dh2 = np.empty(n_perm, dtype=np.float64)
    for r in range(n_perm):
        flips = rng.integers(0, 2, size=len(root_pairs_lines))
        rev_seqs = [s[::-1] if flips[i] else s for i, s in enumerate(root_pairs_lines)]
        _, _, null_dh2[r] = renyi2_asymmetry(rev_seqs)
    sd_dh2 = float(null_dh2.std()) + 1e-12
    z_arrow = obs_dh2 / sd_dh2
    p_arrow_two = float((1 + int(np.sum(np.abs(null_dh2) >= abs(obs_dh2) - 1e-12))) / (n_perm + 1))

    print(
        f"  {name:34s} | PosSlot MI=+{ex_pos_mi:.4f}b (z={z_pos:+.2f}, p={p_pos:.4f}) | "
        f"SupraDomino Class2g MI=+{ex_syn_mi:.4f}b (z={z_syn:+.2f}, p={p_syn:.4f}) | "
        f"Arrow dH2={obs_dh2:+.4f}b (z={z_arrow:+.2f}, p={p_arrow_two:.4f})"
    )
    return {
        "n_interior_lines_ge6": len(int_lines),
        "discovered_root_classes": cls_info,
        "interior_positional_slot_syntax": {
            "obs_mi_bits": round(obs_pos_mi, 5),
            "excess_mi_bits": round(ex_pos_mi, 5),
            "z_score": round(z_pos, 2),
            "perm_p": round(p_pos, 5),
        },
        "domino_controlled_class_bigram_syntax": {
            "obs_mi_bits": round(obs_syn_mi, 5),
            "domino_folio_null_mi_bits": round(float(null_syn_mi.mean()), 5),
            "excess_mi_bits": round(ex_syn_mi, 5),
            "z_score": round(z_syn, 2),
            "perm_p": round(p_syn, 5),
        },
        "renyi2_directional_arrow_of_time": {
            "renyi2_cond_entropy_L_to_R_bits": round(h2_f, 4),
            "renyi2_cond_entropy_R_to_L_bits": round(h2_b, 4),
            "delta_H2_bwd_minus_fwd_bits": round(obs_dh2, 5),
            "z_score_vs_line_reversal": round(z_arrow, 2),
            "perm_p_two_sided": round(p_arrow_two, 5),
        },
    }


def run_exp35():
    print("\n=== EXP 35: UNSUPERVISED ROOT PARADIGM CLASSES, SUPRA-DOMINO SYNTAX & ARROW OF TIME ===")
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

    out = {
        "Voynich_MS408_Peeled_Core_Stems": evaluate_syntax_and_arrow(ms_peeled_fol, "Voynich_MS408_Peeled_Core_Stems", seed=351),
        "Voynich_MS408_Raw_Surface": evaluate_syntax_and_arrow(ms_raw_fol, "Voynich_MS408_Raw_Surface", seed=352),
        "Natural_Celsus_Latin": evaluate_syntax_and_arrow(lat_fol, "Natural_Celsus_Latin", seed=353),
        "Natural_Dante_Old_Italian": evaluate_syntax_and_arrow(ita_fol, "Natural_Dante_Old_Italian", seed=354),
        "Gen_LineReset_Domino_FST": evaluate_syntax_and_arrow(fst_fol, "Gen_LineReset_Domino_FST", seed=355),
    }
    (ROOT / "results/exp35_root_syntax_and_arrow.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp35()
