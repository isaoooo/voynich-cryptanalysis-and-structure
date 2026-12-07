#!/usr/bin/env python3
"""
Exp971 ([Hole L2-1 / L4-2]): Pharma 12 Bridges & 5 Dual-Channel Anchors
vs Physical Shelf Tier (@Lf/@Lc) and Herbal-A 16D Botanical Visual Features
===========================================================================
Tests whether non-textual physical/visual cues predict the identity of our
12 Pharma Bridge Stems (and 5 Dual-Channel overlap stems: ees, eod, eol,
eos, kee) from Exp961:
  Part A: Vertical shelf position (`rel_y in [0,1]`, top->bottom) on Pharma
          folios (`f88r`-`f102v`): do Pharma-12 bridges or Dual-5 stems
          concentrate on specific shelves (MWU & Kruskal-Wallis)?
  Part B: Herbal-A 16D botanical visual descriptors (`data/ms408_folio_visual_descriptors.json`):
          across all Herbal-A folios with 16D descriptors, test all 12x16 = 192
          (Pharma12 anchor presence/freq x 16D visual trait) Spearman correlations
          with strict global BH-FDR correction.

Honest reporting whether enriched or NULL. Zero historical plaintext words claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import kruskal, mannwhitneyu, spearmanr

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
    m = len(pvals)
    order = np.argsort(pvals)
    qs = np.empty(m, dtype=float)
    prev = 1.0
    for rank_idx in range(m - 1, -1, -1):
        i = order[rank_idx]
        q = min(prev, pvals[i] * m / (rank_idx + 1))
        qs[i] = q
        prev = q
    return qs.tolist()


def run_exp971() -> dict:
    print("=== Exp971 ([Hole L2-1/L4-2]): Pharma-12 & Dual-5 Shelf-Tier + Herbal-A 16D Visual Audit ===")
    r961 = json.loads((ROOT / "results/exp961_960exp_milestone_open_layer4_physical_anchor_crib_benchmark.json").read_text(encoding="utf-8"))
    pharma12 = sorted(a["stem"] for a in r961["anchors"] if a["channel"] in ("Pharma_12", "Both_Pharma_Zodiac"))
    dual5 = set(r961["counts"]["overlap_stems"])
    pharma12_set = set(pharma12)

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def strip_core(w: str) -> str:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        return rem if rem else w

    # Part A: Pharma vertical shelf position (rel_y in [0, 1]) for @Lf / @Lc labels
    pharma_by_fol = defaultdict(list)
    for r in lines:
        if r.section == "P" and r.locus_class == "L" and ("Lf" in r.locus_type or "Lc" in r.locus_type):
            ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
            for w in ws:
                pharma_by_fol[r.folio].append((r.locus_type, w, strip_core(w)))

    p12_ys, other_ys, dual5_ys = [], [], []
    per_stem_ys = defaultdict(list)
    for f, items in sorted(pharma_by_fol.items()):
        n = len(items)
        if n < 3:
            continue
        for idx, (lt, w, st) in enumerate(items):
            ry = idx / max(1, n - 1)
            if st in pharma12_set:
                p12_ys.append(ry)
                per_stem_ys[st].append(ry)
                if st in dual5:
                    dual5_ys.append(ry)
            else:
                other_ys.append(ry)

    _, p_mw_p12 = mannwhitneyu(p12_ys, other_ys, alternative="two-sided")
    _, p_mw_dual = mannwhitneyu(dual5_ys, other_ys, alternative="two-sided") if dual5_ys else (0.0, 1.0)
    kw_groups = [ys for st, ys in sorted(per_stem_ys.items()) if len(ys) >= 2]
    kw_stat, kw_p = kruskal(*kw_groups) if len(kw_groups) >= 2 else (0.0, 1.0)

    print(
        f"  Part A (Pharma Shelf rel_y): Pharma12 (n={len(p12_ys)}) mean={np.mean(p12_ys):.3f} vs Other (n={len(other_ys)}) mean={np.mean(other_ys):.3f} (MW p={p_mw_p12:.4f}) | "
        f"Dual5 (n={len(dual5_ys)}) mean={np.mean(dual5_ys):.3f} (p={p_mw_dual:.4f}) | Per-stem KW H={kw_stat:.2f}, p={kw_p:.4f}"
    )

    # Part B: Herbal-A 16D Botanical Visual Features vs Pharma-12 Stems
    vd = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))
    feat_names = vd["feature_names_16d"]
    ha_fols = sorted(
        f for f, rec in vd["folios"].items()
        if rec.get("section") == "H" and rec.get("currier_lang") == "A" and "features_16d" in rec
    )

    ha_stem_cnt = defaultdict(Counter)
    ha_tot = Counter()
    for r in lines:
        if r.locus_class == "P" and r.folio in set(ha_fols):
            ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
            for w in ws:
                ha_stem_cnt[r.folio][strip_core(w)] += 1
                ha_tot[r.folio] += 1

    V_mat = np.array([[vd["folios"][f]["features_16d"][fn] for fn in feat_names] for f in ha_fols], dtype=float)
    tests = []
    for st in pharma12:
        rates = np.array([ha_stem_cnt[f][st] / max(1, ha_tot[f]) for f in ha_fols], dtype=float)
        n_pos = int(np.sum(rates > 0))
        for fi, fn in enumerate(feat_names):
            if n_pos < 3 or np.std(V_mat[:, fi]) < 1e-12:
                rho, pv = 0.0, 1.0
            else:
                rho, pv = spearmanr(rates, V_mat[:, fi])
                if np.isnan(rho):
                    rho, pv = 0.0, 1.0
            tests.append({
                "stem": st,
                "is_dual5": st in dual5,
                "n_ha_folios": n_pos,
                "visual_feature": fn,
                "spearman_r": round(float(rho), 4),
                "raw_p": float(pv),
            })

    qs = bh_fdr([t["raw_p"] for t in tests])
    for t, q in zip(tests, qs):
        t["bh_fdr_q"] = round(float(q), 5)
        t["raw_p"] = round(t["raw_p"], 6)

    tests_sorted = sorted(tests, key=lambda x: x["raw_p"])
    n_fdr = sum(1 for t in tests if t["bh_fdr_q"] < 0.05)
    n_raw05 = sum(1 for t in tests if t["raw_p"] < 0.05)
    min_q = min(t["bh_fdr_q"] for t in tests)

    print(
        f"  Part B (Herbal-A 16D Visual x Pharma-12, n_fols={len(ha_fols)}, {len(tests)} tests): "
        f"raw p<0.05 = {n_raw05}/{len(tests)} | BH-FDR<0.05 = {n_fdr}/{len(tests)} (min q={min_q:.4f})"
    )
    for top in tests_sorted[:3]:
        print(f"    Top pair: {top['stem']} x {top['visual_feature']} (r={top['spearman_r']:+.3f}, p={top['raw_p']:.4f}, q={top['bh_fdr_q']:.4f})")

    verdict = (
        "NULL_VISUAL_AND_SHELF_COUPLING (0/192 BH-FDR visual; shelf MW/KW NULL)"
        if (n_fdr == 0 and p_mw_p12 >= 0.05 and kw_p >= 0.05)
        else "PARTIAL_PHYSICAL_VISUAL_SIGNAL"
    )
    print(f"  Verdict: {verdict}")

    out = {
        "experiment": "Exp971_Pharma12_and_Dual5_Anchors_Shelf_Tier_and_Herbal16D_Visual_Audit",
        "part_a_pharma_shelf_tier": {
            "n_pharma12_tokens": len(p12_ys),
            "n_other_tokens": len(other_ys),
            "n_dual5_tokens": len(dual5_ys),
            "pharma12_mean_rel_y": round(float(np.mean(p12_ys)), 4),
            "other_mean_rel_y": round(float(np.mean(other_ys)), 4),
            "dual5_mean_rel_y": round(float(np.mean(dual5_ys)), 4) if dual5_ys else None,
            "mw_p_pharma12_vs_other": round(float(p_mw_p12), 4),
            "mw_p_dual5_vs_other": round(float(p_mw_dual), 4),
            "per_stem_kruskal_h": round(float(kw_stat), 3),
            "per_stem_kruskal_p": round(float(kw_p), 4),
            "per_stem_mean_rel_y": {st: round(float(np.mean(ys)), 3) for st, ys in sorted(per_stem_ys.items())},
        },
        "part_b_herbalA_16d_visual_scan": {
            "n_herbalA_folios": len(ha_fols),
            "n_total_tests": len(tests),
            "n_raw_p_lt_05": n_raw05,
            "n_bh_fdr_lt_05": n_fdr,
            "min_bh_fdr_q": round(float(min_q), 4),
            "top5_pairs": tests_sorted[:5],
        },
        "verdict": verdict,
        "plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp971_pharma12_and_dual5_anchors_shelf_tier_and_herbal16d_visual_audit.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_path}")
    return out


if __name__ == "__main__":
    run_exp971()
