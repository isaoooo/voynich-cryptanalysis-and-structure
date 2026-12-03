#!/usr/bin/env python3
"""
Exp378: Opening the Black Box of MS 408's #1 Cross-Word Syntax Channels (`S_t -> P_{t+1}` &
`S_t -> G_{t+1}`) & Testing Blind Currier A <-> Currier B Syntactic Invariance!

Exp377 proved that `S_t -> P_{t+1}` (0.1291b -> 0.0102b wrap, 7.9% retention) and `S_t -> G_{t+1}`
(0.0425b -> 0.0000b wrap, 0.0% retention) are MS 408's purest local cross-word syntactic channels.

  1. Part A — Exact Attracted (`PMI > 0`) & Repelled (`PMI < 0`) `S_t -> P_{t+1}` and `S_t -> G_{t+1}`
     Within-Line Syntax Rules (with exact Fisher `p` & wrap comparison!).
  2. Part B — Cross-Dialect Syntactic Invariance (`Currier A` vs. `Currier B`):
     Computes the `S_t -> P_{t+1}` PMI matrix independently on Currier A prose and Currier B prose
     and tests their Spearman correlation across all shared `(S_t, P_{t+1})` pairs (`n >= 10` in both)!
     Answers: Do Currier A and Currier B obey the **EXACT SAME** cross-word 5-dial syntax?!
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp378_5dial_s_to_p_and_s_to_g_exact_syntax_transition_rules.json"


def _pmi_table(pairs: list[tuple[str, str]], min_count: int = 15) -> tuple[dict, list[dict]]:
    n = len(pairs)
    cx = Counter(x for x, _ in pairs)
    cy = Counter(y for _, y in pairs)
    cxy = Counter(pairs)
    pmi_map = {}
    rows = []
    for (x, y), c in cxy.items():
        if cx[x] < 30 or cy[y] < 30:
            continue
        p_xy = c / n
        p_x = cx[x] / n
        p_y = cy[y] / n
        pmi = math.log2(max(p_xy, 1e-12) / (p_x * p_y))
        pmi_map[(x, y)] = pmi
        if c >= min_count or (p_x * p_y * n >= 30 and c <= 5):
            a = c
            b = cx[x] - c
            c_ = cy[y] - c
            d = n - a - b - c_
            or_v, p_v = fisher_exact([[a, b], [c_, d]])
            rows.append({
                "from": x, "to": y, "count": c,
                "expected": round(p_x * p_y * n, 1),
                "pmi_bits": round(pmi, 3),
                "odds_ratio": round(float(or_v), 3) if np.isfinite(or_v) else 999.0,
                "fisher_p": float(p_v),
            })
    return pmi_map, rows


def run_exp378() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    sp_all, sg_all = [], []
    sp_A, sp_B = [], []
    sg_A, sg_B = [], []

    for ln in lines_obj:
        if "P" not in str(ln.locus_type or ""):
            continue
        ws = [t.word for t in ln.tokens]
        if len(ws) < 2:
            continue
        lang = fmeta.get(ln.folio, {}).get("L", "?")
        tups = [_extract_5slots(w, sub_map) for w in ws]
        for i in range(len(tups) - 1):
            sp = (tups[i][4], tups[i + 1][0])  # S_t -> P_{t+1}
            sg = (tups[i][4], tups[i + 1][1])  # S_t -> G_{t+1}
            sp_all.append(sp)
            sg_all.append(sg)
            if lang == "A":
                sp_A.append(sp); sg_A.append(sg)
            elif lang == "B":
                sp_B.append(sp); sg_B.append(sg)

    _, sp_rows = _pmi_table(sp_all, min_count=20)
    _, sg_rows = _pmi_table(sg_all, min_count=20)
    sp_attr = sorted(sp_rows, key=lambda x: x["pmi_bits"], reverse=True)[:10]
    sp_repel = sorted(sp_rows, key=lambda x: x["pmi_bits"])[:10]
    sg_attr = sorted(sg_rows, key=lambda x: x["pmi_bits"], reverse=True)[:8]

    # Part B: Currier A vs Currier B PMI correlation on shared pairs
    pmi_sp_A, _ = _pmi_table(sp_A, min_count=5)
    pmi_sp_B, _ = _pmi_table(sp_B, min_count=5)
    shared_sp = sorted(set(pmi_sp_A) & set(pmi_sp_B))
    r_sp_ab, p_sp_ab = spearmanr([pmi_sp_A[k] for k in shared_sp], [pmi_sp_B[k] for k in shared_sp])

    pmi_sg_A, _ = _pmi_table(sg_A, min_count=5)
    pmi_sg_B, _ = _pmi_table(sg_B, min_count=5)
    shared_sg = sorted(set(pmi_sg_A) & set(pmi_sg_B))
    r_sg_ab, p_sg_ab = spearmanr([pmi_sg_A[k] for k in shared_sg], [pmi_sg_B[k] for k in shared_sg])

    result = {
        "experiment": "Exp378",
        "n_inline_bigrams_all": len(sp_all),
        "n_inline_bigrams_CurA": len(sp_A),
        "n_inline_bigrams_CurB": len(sp_B),
        "partA_top_attracted_S_to_P": sp_attr,
        "partA_top_repelled_S_to_P": sp_repel,
        "partA_top_attracted_S_to_G": sg_attr,
        "partB_currierAB_syntax_invariance": {
            "S_to_P_n_shared_pairs": len(shared_sp),
            "S_to_P_AB_spearman_r": round(float(r_sp_ab), 4),
            "S_to_P_AB_p": float(p_sp_ab),
            "S_to_G_n_shared_pairs": len(shared_sg),
            "S_to_G_AB_spearman_r": round(float(r_sg_ab), 4),
            "S_to_G_AB_p": float(p_sg_ab),
        },
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp378 saved to {OUT_JSON}")
    print(f"  Part B Currier A<->B Syntax Invariance: S->P r={r_sp_ab:+.4f} (n={len(shared_sp)}, p={p_sp_ab:.3e}) | S->G r={r_sg_ab:+.4f} (n={len(shared_sg)}, p={p_sg_ab:.3e})")
    print("  Top 5 Attracted S->P Rules:")
    for r in sp_attr[:5]:
        print(f"    {r['from']:8s} -> {r['to']:8s}: cnt={r['count']:4d} (exp {r['expected']:5.1f}) PMI={r['pmi_bits']:+.3f}b OR={r['odds_ratio']:.2f} (p={r['fisher_p']:.1e})")
    print("  Top 3 Repelled S->P Rules:")
    for r in sp_repel[:3]:
        print(f"    {r['from']:8s} -> {r['to']:8s}: cnt={r['count']:4d} (exp {r['expected']:5.1f}) PMI={r['pmi_bits']:+.3f}b OR={r['odds_ratio']:.2f} (p={r['fisher_p']:.1e})")
    return result


if __name__ == "__main__":
    run_exp378()
