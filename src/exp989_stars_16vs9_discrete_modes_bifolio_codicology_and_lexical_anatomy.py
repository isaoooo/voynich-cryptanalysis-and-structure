#!/usr/bin/env python3
"""
Exp989 ([Hole L4-1 / L4-2]): Physical, Codicological (Quire 20 Conjoint Bifolia)
& Lexical Anatomy of Stars' 16-vs-9 Discrete Modes (100% Same-Leaf R/V Lock)
================================================================================
Exp988 discovered that MS 408 Stars' 25 folios split sharply into two discrete
modes (Cluster 1: 9 pages; Cluster 2: 16 pages; Sil z=+15.30, Ashman D=4.479)
with 12/12 (100.0%) Same-Leaf R/V concordance (Fisher p=0.00043).

Here we dissect WHAT physically and lexically separates Mode 1 vs Mode 2:
  1. Quire 20 Conjoint Bifolium Concordance:
     Q20 (f103-f116, missing f109/f110) has 6 physical conjoint bifolia:
       T.1 (f103/f116), T.2 (f104/f115), T.3 (f105/f114),
       T.4 (f106/f113), T.5 (f107/f112), T.6 (f108/f111).
     We compute exact bifolium concordance vs all C(12,5)=792 leaf assignments!
  2. Physical Layout & Recipe Structure:
     Paragraphs/folio (starred recipes), lines/folio, words/folio, words/para,
     line length, P0_w0 gallows rate (Mann-Whitney U).
  3. Lexical, Wrapper & Scribe-3 Micro-Habit Signature:
     BH-FDR scan across all 80 (Top-50 stems + Top-30 wrappers) features +
     Scribe-3 closed-class habit markers (-eedy/-edy, qo-, -aiin/-ain, V:a/V:e).

Zero historical plaintext words are claimed.
"""
import itertools
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)


def bh_fdr(pvals: list[float]) -> list[float]:
    n = len(pvals)
    order = np.argsort(pvals)
    q = np.ones(n, dtype=float)
    prev = 1.0
    for rank_rev, idx in enumerate(order[::-1]):
        rank = n - rank_rev
        val = min(prev, pvals[idx] * n / rank)
        q[idx] = val
        prev = val
    return [float(x) for x in q]


def run_exp989() -> dict:
    print("=== Exp989 ([Hole L4-1/L4-2]): Stars 16-vs-9 Mode Bifolium & Lexical Anatomy ===")
    r988 = json.loads(
        (ROOT / "results/exp988_stars_25leaves_unified_mode_discrete_clusters_vs_continuous_gradient.json").read_text(encoding="utf-8")
    )
    c1_fols = set(r988["k2_clusters"]["cluster_1_folios"])
    c2_fols = set(r988["k2_clusters"]["cluster_2_folios"])
    all_fols = sorted(c1_fols | c2_fols)

    # 1. Exact Quire 20 Conjoint Bifolium Concordance
    q20_bifolia = [
        ("T.1", "f103", "f116"),
        ("T.2", "f104", "f115"),
        ("T.3", "f105", "f114"),
        ("T.4", "f106", "f113"),
        ("T.5", "f107", "f112"),
        ("T.6", "f108", "f111"),
    ]
    leaf_mode = {}
    for f in all_fols:
        leaf = f[:-1]
        leaf_mode[leaf] = 1 if f in c1_fols else 2

    bif_detail = []
    n_concordant = 0
    for bid, l1, l2 in q20_bifolia:
        m1, m2 = leaf_mode[l1], leaf_mode[l2]
        same = (m1 == m2)
        if same:
            n_concordant += 1
        bif_detail.append({"bifolium": bid, "left_leaf": l1, "right_leaf": l2, "left_mode": m1, "right_mode": m2, "concordant": same})

    # Exact permutation p-value over all C(12, 5) = 792 assignments of 5 Mode-1 leaves to 6 pairs
    # Pairs are (0,1), (2,3), (4,5), (6,7), (8,9), (10,11)
    q20_leaves = [l for _, l1, l2 in q20_bifolia for l in (l1, l2)]
    k_m1 = sum(1 for l in q20_leaves if leaf_mode[l] == 1)
    n_ge = 0
    tot_comb = 0
    null_means = []
    for comb in itertools.combinations(range(12), k_m1):
        s = set(comb)
        conc = sum(1 for p in range(6) if ((2 * p in s) == (2 * p + 1 in s)))
        null_means.append(conc)
        if conc >= n_concordant:
            n_ge += 1
        tot_comb += 1
    exact_bif_p = n_ge / tot_comb

    # 2. Parse IVTFF for layout & lexical features
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def ms_split(w: str) -> tuple[str, str]:
        p, rem, s = strip_with_rings(w, r1_s, r3_s)
        return (rem if rem else w), f"{p}|{s}"

    fol_lines = defaultdict(list)
    fol_paras = defaultdict(int)
    fol_p0w0_gal = defaultdict(list)
    fol_words = defaultdict(list)
    fol_st = defaultdict(list)
    fol_wr = defaultdict(list)

    for r in lines:
        if r.locus_class == "P" and r.folio in (c1_fols | c2_fols):
            ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
            if not ws:
                continue
            fol_lines[r.folio].append(ws)
            fol_words[r.folio].extend(ws)
            if r.is_para_start_line:
                fol_paras[r.folio] += 1
                fol_p0w0_gal[r.folio].append(1 if ws[0][0] in "pftk" else 0)
            for w in ws:
                st, wr = ms_split(w)
                fol_st[r.folio].append(st)
                fol_wr[r.folio].append(wr)

    # Layout & Scribe-3 Micro-Habit comparison (Mode 1 vs Mode 2)
    def folio_metrics(f: str) -> dict:
        ws = fol_words[f]
        nw = max(1, len(ws))
        nl = max(1, len(fol_lines[f]))
        np_ = max(1, fol_paras[f])
        eedy = sum(1 for w in ws if w.endswith("eedy"))
        edy = sum(1 for w in ws if w.endswith("edy"))
        qo = sum(1 for w in ws if w.startswith("qo"))
        aiin = sum(1 for w in ws if w.endswith("aiin"))
        ain = sum(1 for w in ws if w.endswith("ain"))
        m_end = sum(1 for w in ws if w.endswith("m"))
        va = sum(1 for w in ws if w.endswith(("al", "ar", "am", "an", "aiin", "ain")))
        ve = sum(1 for w in ws if w.endswith(("edy", "ey", "ee", "eey")))
        return {
            "n_paras": float(fol_paras[f]),
            "n_lines": float(len(fol_lines[f])),
            "n_words": float(len(ws)),
            "words_per_para": len(ws) / np_,
            "words_per_line": len(ws) / nl,
            "p0w0_gallows_pct": 100.0 * float(np.mean(fol_p0w0_gal[f])) if fol_p0w0_gal[f] else 0.0,
            "eedy_over_edy_pct": 100.0 * eedy / max(1, edy),
            "edy_pct": 100.0 * edy / nw,
            "qo_pct": 100.0 * qo / nw,
            "aiin_over_ain_pct": 100.0 * aiin / max(1, aiin + ain),
            "m_end_pct": 100.0 * m_end / nw,
            "va_over_vave_pct": 100.0 * va / max(1, va + ve),
        }

    fm = {f: folio_metrics(f) for f in all_fols}
    metric_names = list(fm[all_fols[0]].keys())
    layout_and_habit = {}
    for mn in metric_names:
        v1 = [fm[f][mn] for f in sorted(c1_fols)]
        v2 = [fm[f][mn] for f in sorted(c2_fols)]
        stat, p = mannwhitneyu(v1, v2, alternative="two-sided")
        layout_and_habit[mn] = {
            "mode1_mean": round(float(np.mean(v1)), 2),
            "mode2_mean": round(float(np.mean(v2)), 2),
            "diff_m1_minus_m2": round(float(np.mean(v1) - np.mean(v2)), 2),
            "mw_p": float(f"{p:.4g}"),
        }

    # 3. 80-Feature (Top-50 stems + Top-30 wrappers) BH-FDR scan
    tot_s = Counter(w for f in all_fols for w in fol_st[f])
    tot_w = Counter(w for f in all_fols for w in fol_wr[f])
    top50_s = [w for w, _ in tot_s.most_common(50)]
    top30_w = [w for w, _ in tot_w.most_common(30)]

    feats = []
    for k in top50_s:
        v1 = [100.0 * fol_st[f].count(k) / max(1, len(fol_st[f])) for f in sorted(c1_fols)]
        v2 = [100.0 * fol_st[f].count(k) / max(1, len(fol_st[f])) for f in sorted(c2_fols)]
        _, p = mannwhitneyu(v1, v2, alternative="two-sided")
        feats.append({"feature": f"S:{k}", "m1_pct": round(float(np.mean(v1)), 3), "m2_pct": round(float(np.mean(v2)), 3), "ratio_m1_m2": round((float(np.mean(v1)) + 0.01) / (float(np.mean(v2)) + 0.01), 2), "mw_p": float(p)})
    for k in top30_w:
        v1 = [100.0 * fol_wr[f].count(k) / max(1, len(fol_wr[f])) for f in sorted(c1_fols)]
        v2 = [100.0 * fol_wr[f].count(k) / max(1, len(fol_wr[f])) for f in sorted(c2_fols)]
        _, p = mannwhitneyu(v1, v2, alternative="two-sided")
        feats.append({"feature": f"W:{k}", "m1_pct": round(float(np.mean(v1)), 3), "m2_pct": round(float(np.mean(v2)), 3), "ratio_m1_m2": round((float(np.mean(v1)) + 0.01) / (float(np.mean(v2)) + 0.01), 2), "mw_p": float(p)})

    qs = bh_fdr([x["mw_p"] for x in feats])
    for x, q in zip(feats, qs):
        x["bh_q"] = float(f"{q:.4g}")
        x["mw_p"] = float(f"{x['mw_p']:.4g}")

    n_fdr = sum(1 for x in feats if x["bh_q"] < 0.05)
    m1_top = sorted([x for x in feats if x["m1_pct"] > x["m2_pct"]], key=lambda x: x["mw_p"])[:8]
    m2_top = sorted([x for x in feats if x["m2_pct"] > x["m1_pct"]], key=lambda x: x["mw_p"])[:8]

    out = {
        "experiment": "Exp989_Stars_16vs9_Discrete_Modes_Bifolium_Codicology_and_Lexical_Anatomy",
        "mode1_n_folios": len(c1_fols),
        "mode2_n_folios": len(c2_fols),
        "quire20_bifolium_concordance": {
            "n_concordant": n_concordant,
            "n_bifolia": 6,
            "concordance_pct": round(100.0 * n_concordant / 6.0, 1),
            "null_mean_concordant": round(float(np.mean(null_means)), 3),
            "exact_perm_p": round(exact_bif_p, 5),
            "bifolia": bif_detail,
        },
        "layout_and_scribe3_habits": layout_and_habit,
        "feature_80_scan": {
            "n_features": len(feats),
            "n_bh_fdr_lt_05": n_fdr,
            "top8_mode1_enriched": m1_top,
            "top8_mode2_enriched": m2_top,
        },
        "plaintext_words_claimed": 0,
    }

    print(f"  Q20 Bifolium Concordance: {n_concordant}/6 ({100.0*n_concordant/6:.1f}%) vs null {np.mean(null_means):.2f}/6, exact p={exact_bif_p:.5f}")
    for mn in ["n_paras", "words_per_para", "eedy_over_edy_pct", "edy_pct", "qo_pct", "va_over_vave_pct"]:
        d = layout_and_habit[mn]
        print(f"  {mn:20s}: M1={d['mode1_mean']:6.2f} vs M2={d['mode2_mean']:6.2f} (MW p={d['mw_p']})")
    print(f"  80-Feature Scan: {n_fdr}/80 survive BH-FDR < 0.05")
    print(f"    Top Mode-1: {[(x['feature'], x['m1_pct'], x['m2_pct'], x['bh_q']) for x in m1_top[:4]]}")
    print(f"    Top Mode-2: {[(x['feature'], x['m1_pct'], x['m2_pct'], x['bh_q']) for x in m2_top[:4]]}")

    res_path = ROOT / "results/exp989_stars_16vs9_discrete_modes_bifolio_codicology_and_lexical_anatomy.json"
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {res_path}")
    return out


if __name__ == "__main__":
    run_exp989()
