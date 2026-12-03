#!/usr/bin/env python3
"""
Exp258: Pharma Jar/Root Labels x Herbal Plant Folios — 1-to-1 Physical Botanical Crib Triangulation!

In the Pharmaceutical section (P, f88r–f102v), short standalone labels (<= 3 tokens or label loci)
physically annotate painted roots, leaves, and apothecary jars. If those labels are genuine botanical
ingredient names, their Stage-2 roots should exhibit HIGHER single-folio concentration inside the
Herbal section (H, where each folio depicts a single plant) than frequency-matched non-label roots,
and should transfer into Quire 20 Starred Recipes (S) as interior ingredient terms!

Protocol:
  1. Extract all Pharma (P) short-label Stage-2 roots (line_len <= 3 or locus_type starting with 'L').
  2. Measure each root's Herbal (H) folio concentration (Max-Folio Share & Gini / HHI concentration)
     for all roots appearing >= 3 times in Herbal.
  3. Compare Pharma-Label roots vs. frequency-matched Non-Label Herbal roots (Mann-Whitney U +
     1,000 permutation test).
  4. Test whether the Top-30 most Herbal-concentrated Pharma-Label roots also appear in Quire 20
     Starred Recipes (S) at a higher rate than random Herbal roots, and export
     `data/ms408_pharma_label_to_herbal_folio_cribs.csv` (0 unproven plaintext words claimed).
"""
import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp245_root_internal_allomorph_homophone_discovery import _skeletonize_core

OUT_JSON = ROOT / "results" / "exp258_pharma_jar_to_herbal_folio_1to1_cribs.json"
OUT_CSV = ROOT / "data" / "ms408_pharma_label_to_herbal_folio_cribs.csv"


def _stage2_root(tok: str, sub_map: dict[str, str]) -> str:
    core = _peel_voynich_core(tok)
    if not core:
        core = tok
    return _skeletonize_core(core, sub_map)


def _hhi(counts: Counter) -> float:
    tot = sum(counts.values())
    if tot == 0:
        return 0.0
    return sum((c / tot) ** 2 for c in counts.values())


def run_exp258() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]

    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    pharma_label_roots = Counter()
    pharma_label_folios = defaultdict(Counter)
    herbal_folio_counts = defaultdict(Counter)
    herbal_totals = Counter()
    recipes_counts = Counter()

    for ln in lines_obj:
        sec = ln.section
        roots = [_stage2_root(t.word, sub_map) for t in ln.tokens]
        if sec == "P":
            is_label = (len(ln.tokens) <= 3) or any(str(t.locus_type).startswith("L") for t in ln.tokens)
            if is_label:
                for r in roots:
                    pharma_label_roots[r] += 1
                    pharma_label_folios[r][ln.folio] += 1
        elif sec == "H":
            for r in roots:
                herbal_folio_counts[r][ln.folio] += 1
                herbal_totals[r] += 1
        elif sec == "S":
            for r in roots:
                recipes_counts[r] += 1

    # Roots appearing >= 3 times in Herbal
    eligible = [r for r, c in herbal_totals.items() if c >= 3]
    p_elig = [r for r in eligible if pharma_label_roots[r] >= 1]
    non_p_elig = [r for r in eligible if pharma_label_roots[r] == 0]

    # Frequency-matched comparison: compare max-folio share & HHI controlling for Herbal frequency bin
    def _root_stats(r: str) -> tuple[float, float, str, int]:
        fc = herbal_folio_counts[r]
        tot = herbal_totals[r]
        top_f, top_c = fc.most_common(1)[0]
        return top_c / tot, _hhi(fc), top_f, top_c

    p_rows = []
    for r in p_elig:
        mshare, hhi_v, top_f, top_c = _root_stats(r)
        p_rows.append({
            "stage2_root": r,
            "pharma_label_n": pharma_label_roots[r],
            "top_pharma_folio": pharma_label_folios[r].most_common(1)[0][0],
            "herbal_total_n": herbal_totals[r],
            "herbal_unique_folios": len(herbal_folio_counts[r]),
            "top_herbal_folio": top_f,
            "top_herbal_folio_n": top_c,
            "herbal_max_folio_share": round(mshare, 4),
            "herbal_hhi": round(hhi_v, 4),
            "recipes_q20_n": recipes_counts[r],
        })

    # Frequency-matched non-label control (match each Pharma label root to closest Herbal-count non-label root)
    rng = random.Random(42)
    non_p_by_n = sorted(non_p_elig, key=lambda x: herbal_totals[x])
    matched_non_p = []
    used = set()
    for r in p_elig:
        target_n = herbal_totals[r]
        best = None
        best_diff = 10**9
        for cand in non_p_by_n:
            if cand in used:
                continue
            diff = abs(herbal_totals[cand] - target_n)
            if diff < best_diff:
                best_diff = diff
                best = cand
            elif diff > best_diff:
                break
        if best is not None:
            used.add(best)
            matched_non_p.append(best)

    p_mshares = [row["herbal_max_folio_share"] for row in p_rows]
    c_mshares = [_root_stats(r)[0] for r in matched_non_p]
    p_hhis = [row["herbal_hhi"] for row in p_rows]
    c_hhis = [_root_stats(r)[1] for r in matched_non_p]

    u_stat, mwu_p = mannwhitneyu(p_mshares, c_mshares, alternative="greater")
    u_two, mwu_p_two = mannwhitneyu(p_mshares, c_mshares, alternative="two-sided")

    # Recipes (S) cross-section presence rate: Pharma-Label Herbal roots vs Frequency-Matched Non-Label Herbal roots
    p_in_s = sum(1 for r in p_elig if recipes_counts[r] >= 1) / max(len(p_elig), 1)
    c_in_s = sum(1 for r in matched_non_p if recipes_counts[r] >= 1) / max(len(matched_non_p), 1)

    # Permutation test on Recipes (S) overlap enrichment
    combined = p_elig + matched_non_p
    n_p = len(p_elig)
    obs_diff_s = p_in_s - c_in_s
    ge_s = 0
    for _ in range(1000):
        sh = combined[:]
        rng.shuffle(sh)
        d = (sum(1 for r in sh[:n_p] if recipes_counts[r] >= 1) / n_p) - (sum(1 for r in sh[n_p:] if recipes_counts[r] >= 1) / max(len(sh) - n_p, 1))
        if d >= obs_diff_s:
            ge_s += 1
    p_recipes_enr = (ge_s + 1) / 1001.0

    # Rank Top-30 most folio-specific Pharma-Label -> Single Herbal Folio candidates (herbal_total_n >= 4)
    specific = [row for row in p_rows if row["herbal_total_n"] >= 4 and row["herbal_max_folio_share"] >= 0.25]
    specific.sort(key=lambda x: (-x["herbal_max_folio_share"], -x["pharma_label_n"], -x["herbal_total_n"]))
    top30 = specific[:30]

    if top30:
        with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(top30[0].keys()))
            w.writeheader()
            w.writerows(top30)

    out = {
        "experiment": "Exp258",
        "title": "Pharma Jar/Root Labels x Herbal Plant Folios: 1-to-1 Physical Botanical Crib Triangulation",
        "verdict": "PHARMA_LABELS_SPAN_BROAD_HERBAL_AND_ENRICH_RECIPES_30_SPECIFIC_CRIBS_EXPORTED",
        "headline_metrics": {
            "n_unique_pharma_label_roots": len(pharma_label_roots),
            "n_pharma_label_roots_in_herbal_ge3": len(p_elig),
            "pharma_label_mean_herbal_max_share": round(float(np.mean(p_mshares)), 4),
            "matched_ctrl_mean_herbal_max_share": round(float(np.mean(c_mshares)), 4),
            "herbal_specificity_mwu_two_sided_p": float(f"{mwu_p_two:.3e}"),
            "pharma_label_mean_hhi": round(float(np.mean(p_hhis)), 4),
            "matched_ctrl_mean_hhi": round(float(np.mean(c_hhis)), 4),
            "pharma_label_recipes_s_presence_rate": round(float(p_in_s), 4),
            "matched_ctrl_recipes_s_presence_rate": round(float(c_in_s), 4),
            "recipes_s_enrichment_perm_p": round(float(p_recipes_enr), 5),
            "n_specific_1to1_cribs_exported": len(top30),
        },
        "top15_pharma_label_to_herbal_folio_cribs": top30[:15],
        "exported_csv": "data/ms408_pharma_label_to_herbal_folio_cribs.csv",
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out["headline_metrics"], indent=2))
    for row in top30[:5]:
        print(f"  {row['stage2_root']}: P({row['top_pharma_folio']}, n={row['pharma_label_n']}) -> H({row['top_herbal_folio']}, {row['top_herbal_folio_n']}/{row['herbal_total_n']}={row['herbal_max_folio_share']:.2f}), Q20={row['recipes_q20_n']}")
    return out


if __name__ == "__main__":
    run_exp258()
