#!/usr/bin/env python3
"""
Exp507: Dissecting Exp506's r = +0.9327 [Block A -> Block B] Word-Formation Grammar —
Is It Just a Junction-Character Rule (last_char(A) -> first_char(B)), or True Whole-Block
Morphological/Lexical Selection?

Tests strictly on Blind Even-folio 2-block compounds (n=2,216):
  1. Unconditional MI(A ; B) vs Boundary-Char-Only MI(last(A) ; first(B)).
  2. Strict Conditional Permutation Test (1,000x): shuffle B ONLY within the EXACT
     same (last_char(A), first_char(B)) junction stratum! If excess MI survives,
     whole-block identity beyond the junction letters drives A->B selection!
  3. Blind Odd -> Even prediction of the 20x25 (500-cell) A->B PMI matrix:
     Full Block-Level Odd PMI (r_full) vs Boundary-Char-Only Odd PMI (r_boundary)
     vs Residual Block-Level PMI after subtracting Boundary-Char expectation!
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp494_core_stem_strict_char_dag_topological_order_audit import _learn_dag_order
from exp506_atomic_97blocks_A_to_B_word_formation_grammar_audit import _mi_selectivity, _pmi_mat

OUT_JSON = ROOT / "results" / "exp507_AB_grammar_boundary_char_vs_whole_block_class_dissection.json"


def run_exp507() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    odd_core = []
    for ln in lines_obj:
        if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and _fnum(ln.folio) % 2 == 1:
            for t in ln.tokens:
                odd_core.append(_peel(t.word, ROT_PREFS, CLOSE_SUFS))
    order = _learn_dag_order([list(w) for w in odd_core], max_chars=16)
    pos = {c: i for i, c in enumerate(order)}
    cset = set(order)

    all_pairs, odd_pairs, even_pairs = [], [], []
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3:
            continue
        fn = _fnum(ln.folio)
        for t in ln.tokens:
            pl = _peel(t.word, ROT_PREFS, CLOSE_SUFS)
            if len(pl) < 4:
                continue
            seam_idx = None
            for i in range(len(pl) - 1):
                a, b = pl[i], pl[i + 1]
                if a != b and a in cset and b in cset and pos[a] > pos[b]:
                    seam_idx = i + 1
                    break
            if seam_idx is None:
                continue
            pair = (pl[:seam_idx], pl[seam_idx:])
            all_pairs.append(pair)
            if fn % 2 == 1:
                odd_pairs.append(pair)
            else:
                even_pairs.append(pair)

    # 1. Unconditional MI(A; B) vs Junction-Only MI(last(A); first(B)) on Blind Even
    obs_mi, obs_u = _mi_selectivity(even_pairs)
    junc_pairs = [(a[-1], b[0]) for a, b in even_pairs]
    junc_mi, junc_u = _mi_selectivity(junc_pairs)

    # 2. Strict Within-Junction Stratified Permutation Test (1,000x):
    #    Preserve the exact (last_char(A), first_char(B)) junction of EVERY token!
    strata = defaultdict(list)
    for idx, (a, b) in enumerate(even_pairs):
        strata[(a[-1], b[0])].append(idx)

    rng = np.random.default_rng(507)
    null_strat_mis = np.empty(1000, dtype=float)
    base_A = [a for a, _ in even_pairs]
    base_B = [b for _, b in even_pairs]
    for k in range(1000):
        shuf_B = list(base_B)
        for idxs in strata.values():
            if len(idxs) > 1:
                vals = [base_B[i] for i in idxs]
                rng.shuffle(vals)
                for i, v in zip(idxs, vals):
                    shuf_B[i] = v
        null_strat_mis[k], _ = _mi_selectivity(list(zip(base_A, shuf_B)))

    strat_null_mean = float(null_strat_mis.mean())
    excess_beyond_junction = obs_mi - strat_null_mean
    strat_perm_p = float((np.sum(null_strat_mis >= obs_mi) + 1) / 1001)

    # 3. 20x25 PMI Prediction on Blind Even: Full Block Odd PMI vs Boundary-Char-Only Odd PMI
    topA = [w for w, _ in Counter(a for a, _ in all_pairs).most_common(20)]
    topB = [w for w, _ in Counter(b for _, b in all_pairs).most_common(25)]
    pmi_o, _ = _pmi_mat(odd_pairs, topA, topB)
    pmi_e, _ = _pmi_mat(even_pairs, topA, topB)

    # Build Odd Boundary-Char-Only PMI lookup
    j_odd = Counter((a[-1], b[0]) for a, b in odd_pairs)
    ja_odd = Counter(a[-1] for a, _ in odd_pairs)
    jb_odd = Counter(b[0] for _, b in odd_pairs)
    tot_o = max(len(odd_pairs), 1)
    pmi_bnd = np.zeros_like(pmi_o)
    for i, a in enumerate(topA):
        for j, b in enumerate(topB):
            p_ab = (j_odd[(a[-1], b[0])] + 0.5) / (tot_o + 0.5 * 256)
            p_a = (ja_odd[a[-1]] + 0.5) / (tot_o + 8.0)
            p_b = (jb_odd[b[0]] + 0.5) / (tot_o + 8.0)
            pmi_bnd[i, j] = math.log2(p_ab / max(p_a * p_b, 1e-12))

    r_full, p_full = spearmanr(pmi_o.ravel(), pmi_e.ravel())
    r_bnd, p_bnd = spearmanr(pmi_bnd.ravel(), pmi_e.ravel())

    # Residual correlation: regress pmi_e and pmi_o on pmi_bnd linearly
    x = pmi_bnd.ravel()
    x_c = x - x.mean()
    denom = float(np.dot(x_c, x_c)) + 1e-12
    res_o = pmi_o.ravel() - (pmi_o.ravel().mean() + (np.dot(x_c, pmi_o.ravel()) / denom) * x_c)
    res_e = pmi_e.ravel() - (pmi_e.ravel().mean() + (np.dot(x_c, pmi_e.ravel()) / denom) * x_c)
    r_resid, p_resid = spearmanr(res_o, res_e)

    pct_var_by_boundary = round((r_bnd ** 2) / max(r_full ** 2, 1e-9) * 100.0, 2)

    out = {
        "experiment": "Exp507",
        "n_even_compounds": len(even_pairs),
        "mi_decomposition_blind_even": {
            "total_MI_A_B_bits": round(obs_mi, 4),
            "junction_only_MI_bits": round(junc_mi, 4),
            "within_junction_shuffled_null_MI_bits": round(strat_null_mean, 4),
            "excess_MI_beyond_junction_bits": round(excess_beyond_junction, 4),
            "within_junction_perm_p_1000x": round(strat_perm_p, 5),
        },
        "pmi_20x25_blind_odd_even": {
            "full_block_r": round(float(r_full), 4),
            "full_block_p": float(f"{p_full:.3e}"),
            "boundary_char_only_r": round(float(r_bnd), 4),
            "boundary_char_only_p": float(f"{p_bnd:.3e}") if p_bnd < 1e-4 else round(float(p_bnd), 5),
            "residual_whole_block_r": round(float(r_resid), 4),
            "residual_whole_block_p": float(f"{p_resid:.3e}") if p_resid < 1e-4 else round(float(p_resid), 5),
            "pct_r2_explained_by_boundary_char_alone": pct_var_by_boundary,
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp507 (Boundary-Char vs Whole-Block A->B Dissection) saved to {OUT_JSON}")
    print(f"  Blind Even MI: Total={obs_mi:.3f}b | Junction-Only={junc_mi:.3f}b | Within-Junc Null={strat_null_mean:.3f}b -> Excess BEYOND Junction = {excess_beyond_junction:+.3f}b (p={strat_perm_p})")
    print(f"  20x25 PMI: Full r={r_full:+.4f} | Boundary-Only r={r_bnd:+.4f} ({pct_var_by_boundary:.1f}% of R^2) | Residual Whole-Block r={r_resid:+.4f} (p={p_resid:.2e})")
    return out


if __name__ == "__main__":
    run_exp507()
