#!/usr/bin/env python3
"""
Exp503: Functional Asymmetry of 2-Block Compounds — Block A (Left) vs. Block B (Right)!

Across all Blind Even-folio 2-block compound core stems (len >= 4 split at the
Odd-learned DAG seam into [Block A | Block B]):
  1. Lexical Openness: V(Block A) vs V(Block B) and unigram entropy H1(A) vs H1(B).
  2. Folio Specificity (Content vs Function): Mean IDF across folios for Block A
     vs Block B (paired Wilcoxon on IDF(A) - IDF(B)) — which half carries the
     page-specific content/topic and which half is more shared/functional?
  3. Line-Position Dominance: Using standalone Odd-folio mean line positions
     pos_odd(A) and pos_odd(B), which half more strongly predicts the compound's
     actual Blind Even-folio line position pos_even(A+B)? (Spearman r, p!)
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp494_core_stem_strict_char_dag_topological_order_audit import _learn_dag_order

OUT_JSON = ROOT / "results" / "exp503_compound_blockA_vs_blockB_functional_asymmetry_audit.json"


def _ent(cnt: Counter) -> float:
    tot = sum(cnt.values())
    if tot == 0:
        return 0.0
    return float(-sum((c / tot) * math.log2(c / tot) for c in cnt.values() if c > 0))


def run_exp503() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    odd_core = []
    odd_pos = defaultdict(list)
    even_folio_blocks = defaultdict(set)
    all_even_folios = set()
    even_compounds = []  # (folio, rel_pos, w, bA, bB)

    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3:
            continue
        fn = _fnum(ln.folio)
        n = len(ln.tokens)
        for j, t in enumerate(ln.tokens):
            pl = _peel(t.word, ROT_PREFS, CLOSE_SUFS)
            if fn % 2 == 1:
                odd_core.append(pl)
                odd_pos[pl].append(j / (n - 1))

    order = _learn_dag_order([list(w) for w in odd_core], max_chars=16)
    pos = {c: i for i, c in enumerate(order)}
    cset = set(order)

    # Pass 2: collect Even compounds & standalone folio DF for IDF
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3:
            continue
        fn = _fnum(ln.folio)
        if fn % 2 == 1:
            continue
        all_even_folios.add(ln.folio)
        n = len(ln.tokens)
        for j, t in enumerate(ln.tokens):
            pl = _peel(t.word, ROT_PREFS, CLOSE_SUFS)
            even_folio_blocks[pl].add(ln.folio)
            if len(pl) >= 4:
                seam_idx = None
                for i in range(len(pl) - 1):
                    a, b = pl[i], pl[i + 1]
                    if a != b and a in cset and b in cset and pos[a] > pos[b]:
                        seam_idx = i + 1
                        break
                if seam_idx is not None:
                    bA, bB = pl[:seam_idx], pl[seam_idx:]
                    even_folio_blocks[bA].add(ln.folio)
                    even_folio_blocks[bB].add(ln.folio)
                    even_compounds.append((ln.folio, j / (n - 1), pl, bA, bB))

    cntA = Counter(x[3] for x in even_compounds)
    cntB = Counter(x[4] for x in even_compounds)
    n_fols = max(len(all_even_folios), 1)

    def _idf(blk: str) -> float:
        df = len(even_folio_blocks[blk])
        return float(math.log2(n_fols / max(df, 1)))

    # Paired IDF comparison across all Even compound tokens
    idfA_arr = np.array([_idf(x[3]) for x in even_compounds], dtype=float)
    idfB_arr = np.array([_idf(x[4]) for x in even_compounds], dtype=float)
    w_idf = wilcoxon(idfA_arr - idfB_arr)

    # Line-position prediction: standalone Odd pos(A) vs pos(B) predicting Blind Even compound pos
    comp_pos = defaultdict(list)
    comp_parts = {}
    for _, rp, w, bA, bB in even_compounds:
        comp_pos[w].append(rp)
        comp_parts[w] = (bA, bB)

    obs_p, pred_A, pred_B = [], [], []
    for w, rps in comp_pos.items():
        if len(rps) < 3:
            continue
        bA, bB = comp_parts[w]
        if len(odd_pos[bA]) >= 5 and len(odd_pos[bB]) >= 5:
            obs_p.append(float(np.mean(rps)))
            pred_A.append(float(np.mean(odd_pos[bA])))
            pred_B.append(float(np.mean(odd_pos[bB])))

    r_A, p_A = spearmanr(pred_A, obs_p) if len(obs_p) >= 10 else (0.0, 1.0)
    r_B, p_B = spearmanr(pred_B, obs_p) if len(obs_p) >= 10 else (0.0, 1.0)

    out = {
        "experiment": "Exp503",
        "n_even_compounds": len(even_compounds),
        "lexical_openness": {
            "V_BlockA": len(cntA),
            "V_BlockB": len(cntB),
            "H1_BlockA_bits": round(_ent(cntA), 3),
            "H1_BlockB_bits": round(_ent(cntB), 3),
            "top8_BlockA": [[k, int(v)] for k, v in cntA.most_common(8)],
            "top8_BlockB": [[k, int(v)] for k, v in cntB.most_common(8)],
        },
        "folio_specificity_idf": {
            "mean_IDF_BlockA_bits": round(float(idfA_arr.mean()), 4),
            "mean_IDF_BlockB_bits": round(float(idfB_arr.mean()), 4),
            "diff_A_minus_B_bits": round(float((idfA_arr - idfB_arr).mean()), 4),
            "wilcoxon_p": float(f"{w_idf.pvalue:.3e}") if w_idf.pvalue < 1e-4 else round(float(w_idf.pvalue), 5),
        },
        "blind_line_position_dominance": {
            "n_compound_types_tested": len(obs_p),
            "BlockA_standalone_r": round(float(r_A), 4),
            "BlockA_p": float(f"{p_A:.3e}") if p_A < 1e-4 else round(float(p_A), 5),
            "BlockB_standalone_r": round(float(r_B), 4),
            "BlockB_p": float(f"{p_B:.3e}") if p_B < 1e-4 else round(float(p_B), 5),
            "dominant_half_for_syntax": "Block_B_Right" if abs(r_B) > abs(r_A) else "Block_A_Left",
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    lo = out["lexical_openness"]
    fi = out["folio_specificity_idf"]
    lp = out["blind_line_position_dominance"]
    print(f"Exp503 (Compound Block A vs Block B Asymmetry, n={len(even_compounds)}) saved to {OUT_JSON}")
    print(f"  Openness: V(A)={lo['V_BlockA']} (H1={lo['H1_BlockA_bits']}b) vs V(B)={lo['V_BlockB']} (H1={lo['H1_BlockB_bits']}b)")
    print(f"  Folio IDF: A={fi['mean_IDF_BlockA_bits']:.3f}b vs B={fi['mean_IDF_BlockB_bits']:.3f}b (diff={fi['diff_A_minus_B_bits']:+.3f}b, p={fi['wilcoxon_p']})")
    print(f"  Line-Pos Dominance (n={lp['n_compound_types_tested']}): Block A r={lp['BlockA_standalone_r']:+.4f} (p={lp['BlockA_p']}) vs Block B r={lp['BlockB_standalone_r']:+.4f} (p={lp['BlockB_p']}) -> {lp['dominant_half_for_syntax']}")
    return out


if __name__ == "__main__":
    run_exp503()
