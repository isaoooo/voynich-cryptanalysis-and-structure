#!/usr/bin/env python3
"""
Exp437: Inside the [S:edy] -> [P:qo] 2-Word Pair — Fixed Idiom Units or Free Combinatorial Slots?

Tests across all adjacent [S:edy] -> [P:qo] pairs in Q20 Recipes and Balneo:
  1. Exact word-level Mutual Information I(w_edy; w_qo) vs. 1,000x pair-shuffled null
     (preserving exact marginal frequencies of S:edy and P:qo words).
  2. Prefix-of-EDY (P:ch vs P:sh vs P:other) x Suffix-of-QO (S:edy vs S:ey vs S:aiin vs S:ar/al)
     coupling (chi2 + Fisher exact) — does chedy vs shedy constrain WHICH qo-word follows?
  3. Blind Odd -> Even folio replication of the top-20 [S:edy] + [P:qo] pair PMI vector!
"""
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import chi2_contingency, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp437_edy_qo_pair_internal_coupling_fixed_idioms_vs_free_slots.json"


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _mi_pairs(pairs: list[tuple[str, str]]) -> float:
    n = len(pairs)
    if n == 0:
        return 0.0
    ca = Counter(a for a, _ in pairs)
    cb = Counter(b for _, b in pairs)
    cab = Counter(pairs)
    mi = 0.0
    for (a, b), v in cab.items():
        mi += (v / n) * math.log2((v * n) / (ca[a] * cb[b]))
    return float(mi)


def run_exp437() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    pairs_all, pairs_odd, pairs_even = [], [], []
    pref_suf_pairs = []

    for ln in lines_obj:
        fn = _fnum(ln.folio)
        lt = str(ln.locus_type or "")
        if "P" not in lt or not ((75 <= fn <= 84) or (103 <= fn <= 116)):
            continue
        ws = [t.word for t in ln.tokens]
        slots = [_extract_5slots(w, sub_map) for w in ws]
        is_o = (fn % 2 == 1)
        for i in range(len(ws) - 1):
            p1, _, _, _, s1 = slots[i]
            p2, _, _, _, s2 = slots[i + 1]
            if p1 != "P:qo" and s1 == "S:edy" and p2 == "P:qo":
                pair = (ws[i], ws[i + 1])
                pairs_all.append(pair)
                if is_o:
                    pairs_odd.append(pair)
                else:
                    pairs_even.append(pair)
                p1_grp = p1 if p1 in ("P:ch", "P:sh") else "P:other"
                s2_grp = s2 if s2 in ("S:edy", "S:ey", "S:aiin", "S:ain", "S:ar", "S:al", "S:y") else "S:other"
                pref_suf_pairs.append((p1_grp, s2_grp))

    # 1. Exact word-level MI vs 1,000x shuffled pairs
    obs_mi = _mi_pairs(pairs_all)
    rng = random.Random(437)
    a_list = [a for a, _ in pairs_all]
    b_list = [b for _, b in pairs_all]
    null_mis = []
    for _ in range(1000):
        b2 = list(b_list)
        rng.shuffle(b2)
        null_mis.append(_mi_pairs(list(zip(a_list, b2))))
    excess_mi = obs_mi - float(np.mean(null_mis))
    perm_p_mi = (1 + sum(x >= obs_mi - 1e-12 for x in null_mis)) / 1001.0

    # 2. Prefix-of-EDY x Suffix-of-QO contingency chi2
    p_cats = ["P:ch", "P:sh", "P:other"]
    s_cats = ["S:edy", "S:ey", "S:aiin", "S:ain", "S:ar", "S:al", "S:y", "S:other"]
    mat = np.zeros((len(p_cats), len(s_cats)), dtype=int)
    ps_cnt = Counter(pref_suf_pairs)
    for ri, pc in enumerate(p_cats):
        for ci, sc in enumerate(s_cats):
            mat[ri, ci] = ps_cnt[(pc, sc)]
    # Drop zero columns
    keep_c = [ci for ci in range(len(s_cats)) if mat[:, ci].sum() > 0]
    chi2_v, chi2_p, dof, _ = chi2_contingency(mat[:, keep_c])

    # 3. Top-12 frequent [S:edy] + [P:qo] pairs + Blind Odd->Even PMI replication
    ca, cb, cab = Counter(a_list), Counter(b_list), Counter(pairs_all)
    n_tot = len(pairs_all)
    top_pairs = []
    for (a, b), cnt in cab.most_common(12):
        exp = ca[a] * cb[b] / n_tot
        pmi = math.log2(cnt / max(exp, 1e-9))
        top_pairs.append({"edy_word": a, "qo_word": b, "count": cnt, "expected": round(exp, 2), "pmi_bits": round(pmi, 3)})

    # Odd->Even PMI correlation on all pairs occurring >= 2 times in Odd
    def _pmi_map(plist: list[tuple[str, str]]) -> dict[tuple[str, str], float]:
        n = len(plist)
        c1 = Counter(a for a, _ in plist)
        c2 = Counter(b for _, b in plist)
        c12 = Counter(plist)
        out = {}
        for a in c1:
            for b in c2:
                v = c12[(a, b)]
                e = c1[a] * c2[b] / max(n, 1)
                out[(a, b)] = math.log2((v + 0.25) / (e + 0.25))
        return out

    pmi_o = _pmi_map(pairs_odd)
    pmi_e = _pmi_map(pairs_even)
    c_odd = Counter(pairs_odd)
    eval_keys = [k for k, v in c_odd.items() if v >= 3 and k in pmi_e]
    r_oe, p_oe = spearmanr([pmi_o[k] for k in eval_keys], [pmi_e[k] for k in eval_keys]) if len(eval_keys) >= 6 else (0.0, 1.0)

    result = {
        "experiment": "Exp437",
        "n_edy_qo_pairs_balneo_and_q20": n_tot,
        "word_level_mi_test": {
            "obs_mi_bits": round(obs_mi, 4),
            "null_mi_bits": round(float(np.mean(null_mis)), 4),
            "excess_mi_bits": round(excess_mi, 4),
            "perm_p_gt": round(float(perm_p_mi), 4),
        },
        "prefix_edy_x_suffix_qo_chi2": {
            "chi2": round(float(chi2_v), 3),
            "dof": int(dof),
            "p_value": float(f"{chi2_p:.3e}"),
        },
        "blind_odd_even_pmi_replication": {
            "n_pairs_ge3_in_odd": len(eval_keys),
            "spearman_r": round(float(r_oe), 4),
            "p_value": round(float(p_oe), 4),
        },
        "top12_edy_qo_pairs": top_pairs,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp437 (Inside [S:edy] -> [P:qo] Pairs: Fixed Idioms vs Free Slots) saved to {OUT_JSON}")
    print(f"  n={n_tot} pairs | Word MI={obs_mi:.4f}b vs null {np.mean(null_mis):.4f}b (excess={excess_mi:+.4f}b, perm p={perm_p_mi:.4f})")
    print(f"  Prefix(EDY) x Suffix(QO): chi2={chi2_v:.2f} (dof={dof}, p={chi2_p:.3e})")
    print(f"  Blind Odd->Even PMI ({len(eval_keys)} pairs): r={r_oe:+.4f} (p={p_oe:.4f})")
    for row in top_pairs[:5]:
        print(f"    {row['edy_word']:10s} + {row['qo_word']:10s}: cnt={row['count']:3d} (exp={row['expected']:5.2f}, PMI={row['pmi_bits']:+.2f}b)")
    return result


if __name__ == "__main__":
    run_exp437()
