#!/usr/bin/env python3
"""
Exp1010 (1,010-Experiment Milestone — Layer-4 Pivot Phase 2):
Complete Stem x Wrapper Combinatorial Matrix & Forbidden-Cell Anatomy of Core Classes C4 vs C5.

Research Question:
  Exp1007 showed that MS 408's Top-50 core splits into 6 distributional guilds, dominated by two
  massive interior cores: C4 (Moist/CurB, n=13 stems, 26.9% of all prose) and C5 (Dry/CurA, n=17
  stems, 39.5% of all prose) — together carrying 66.4% of all prose tokens.
  Exp1009 showed MS 408's 5D structure sits closest to Llullian combinatorial chambers (d5D=0.499).

  Here we dissect the exact Stem x Wrapper (Prefix|Suffix) combinatorial table of C4 and C5:
  1. Matrix Fill, Effective Combinatorial States (2^H), Conditional Entropy H(Wrap|Stem),
     Mutual Information I(Stem; Wrap), and Forbidden/Structural-Zero Cells (obs==0 where exp>=5)
     in C4 (13x25), C5 (17x25), and Joint C4+C5 (30x25) vs Celsus Latin Top-30 Stems x Top-25 Affixes.
  2. Decomposition of Stars Mode 1 (V:e) vs Mode 2 (V:a) shift across the 30x25 C4+C5 table:
     how much of the Mode 1 <-> Mode 2 divergence (JSD) comes from Stem marginals, Wrapper
     marginals, vs specific Stem x Wrapper cell interactions?
  Zero historical plaintext words are claimed.
"""
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import chi2_contingency, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings


def shannon_entropy(counts: np.ndarray) -> float:
    tot = float(counts.sum())
    if tot <= 0:
        return 0.0
    p = counts[counts > 0] / tot
    return float(-np.sum(p * np.log2(p)))


def jsd_bits(p: np.ndarray, q: np.ndarray) -> float:
    p = p / max(float(p.sum()), 1e-12)
    q = q / max(float(q.sum()), 1e-12)
    m = 0.5 * (p + q)
    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / np.maximum(b[mask], 1e-15))))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def analyze_matrix(mat: np.ndarray, row_names: list[str], col_names: list[str], label: str) -> dict:
    n_tok = int(mat.sum())
    n_rows, n_cols = mat.shape
    total_cells = n_rows * n_cols
    filled_cells = int(np.sum(mat > 0))
    fill_pct = 100.0 * filled_cells / max(1, total_cells)

    row_sums = mat.sum(axis=1)
    col_sums = mat.sum(axis=0)
    h_row = shannon_entropy(row_sums)
    h_col = shannon_entropy(col_sums)
    h_joint = shannon_entropy(mat.ravel())
    mi_bits = max(0.0, h_row + h_col - h_joint)
    nmi = mi_bits / max(min(h_row, h_col), 1e-9)
    eff_states = float(2.0 ** h_joint)
    eff_wraps_per_stem = float(2.0 ** (h_joint - h_row))

    # Expected counts under independence -> Forbidden / Structural-Zero cells (obs==0, exp>=5)
    exp_mat = np.outer(row_sums, col_sums) / max(n_tok, 1)
    forb_mask = (mat == 0) & (exp_mat >= 5.0)
    n_forb = int(np.sum(forb_mask))
    forb_list = []
    for i in range(n_rows):
        for j in range(n_cols):
            if forb_mask[i, j]:
                forb_list.append({
                    "stem": row_names[i],
                    "wrapper": col_names[j],
                    "expected": round(float(exp_mat[i, j]), 1),
                })
    forb_list.sort(key=lambda x: -x["expected"])

    # Chi-square & Cramér's V on non-empty rows/cols
    nz_r = row_sums > 0
    nz_c = col_sums > 0
    sub = mat[np.ix_(nz_r, nz_c)]
    chi2, p_val, _, _ = chi2_contingency(sub) if sub.shape[0] >= 2 and sub.shape[1] >= 2 else (0.0, 1.0, 0, None)
    v_cramer = math.sqrt(chi2 / (n_tok * max(1, min(sub.shape) - 1))) if n_tok > 0 else 0.0

    # Top strongly enriched cells (obs >= 10, lift >= 2.0)
    hot_cells = []
    for i in range(n_rows):
        for j in range(n_cols):
            if mat[i, j] >= 10 and exp_mat[i, j] >= 1.0:
                lift = float(mat[i, j] / exp_mat[i, j])
                if lift >= 2.0:
                    hot_cells.append({
                        "stem": row_names[i],
                        "wrapper": col_names[j],
                        "obs": int(mat[i, j]),
                        "exp": round(float(exp_mat[i, j]), 1),
                        "lift": round(lift, 2),
                    })
    hot_cells.sort(key=lambda x: -x["obs"])

    return {
        "label": label,
        "shape": [n_rows, n_cols],
        "n_tokens": n_tok,
        "filled_cells": filled_cells,
        "total_cells": total_cells,
        "fill_pct": round(fill_pct, 1),
        "h_stem_bits": round(h_row, 3),
        "h_wrap_bits": round(h_col, 3),
        "h_joint_bits": round(h_joint, 3),
        "eff_states_2h": round(eff_states, 1),
        "eff_wraps_per_stem": round(eff_wraps_per_stem, 2),
        "mi_stem_wrap_bits": round(mi_bits, 4),
        "nmi": round(nmi, 4),
        "chi2": round(float(chi2), 1),
        "cramers_v": round(v_cramer, 4),
        "chi2_p": float(f"{p_val:.3e}"),
        "n_forbidden_exp_ge5": n_forb,
        "top_forbidden_cells": forb_list[:10],
        "top_enriched_cells": hot_cells[:10],
    }


def run_exp1010() -> dict:
    print("=== Exp1010 (1,010-Exp Milestone — Layer-4 Pivot): C4 vs C5 Stem x Wrapper Combinatorial Matrix ===")
    r1007 = json.loads((ROOT / "results/exp1007_top50_core_and_affix_distributional_paradigm_substitution_classes.json").read_text(encoding="utf-8"))
    r988 = json.loads((ROOT / "results/exp988_stars_25leaves_unified_mode_discrete_clusters_vs_continuous_gradient.json").read_text(encoding="utf-8"))

    cls_map = {c["class_id"]: c["members"] for c in r1007["stem_paradigm_classes"]}
    c4_stems = cls_map["C4"]  # 13 Moist/CurB stems
    c5_stems = cls_map["C5"]  # 17 Dry/CurA stems
    c45_stems = c4_stems + c5_stems
    m1_fols = set(r988["k2_clusters"]["cluster_1_folios"])
    m2_fols = set(r988["k2_clusters"]["cluster_2_folios"])

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    # Extract all (stem, wrapper) pairs in prose + Stars Mode 1 / Mode 2
    wrap_counts = Counter()
    pairs_all = []
    pairs_m1, pairs_m2 = [], []
    for r in lines:
        if r.locus_class != "P":
            continue
        for t in r.tokens:
            if not re.match(r"^[a-z]+$", t.word):
                continue
            p, rem, s = strip_with_rings(t.word, r1_s, r3_s)
            st = rem if rem else t.word
            wr = f"{p}|{s}"
            wrap_counts[wr] += 1
            if st in c45_stems:
                pairs_all.append((st, wr))
                if r.folio in m1_fols:
                    pairs_m1.append((st, wr))
                elif r.folio in m2_fols:
                    pairs_m2.append((st, wr))

    top25_w = [w for w, _ in wrap_counts.most_common(25)]
    w_idx = {w: i for i, w in enumerate(top25_w)}

    def build_mat(stems_list, pairs):
        s_idx = {s: i for i, s in enumerate(stems_list)}
        mat = np.zeros((len(stems_list), len(top25_w)), dtype=int)
        for st, wr in pairs:
            if st in s_idx and wr in w_idx:
                mat[s_idx[st], w_idx[wr]] += 1
        return mat

    mat_c4 = build_mat(c4_stems, pairs_all)
    mat_c5 = build_mat(c5_stems, pairs_all)
    mat_c45 = build_mat(c45_stems, pairs_all)
    mat_m1 = build_mat(c45_stems, pairs_m1)
    mat_m2 = build_mat(c45_stems, pairs_m2)

    res_c4 = analyze_matrix(mat_c4, c4_stems, top25_w, "MS408_C4_Moist_13x25")
    res_c5 = analyze_matrix(mat_c5, c5_stems, top25_w, "MS408_C5_Dry_17x25")
    res_c45 = analyze_matrix(mat_c45, c45_stems, top25_w, "MS408_C4C5_Joint_30x25")

    # Celsus Latin Baseline: Top-30 stems (stripped 1-char prefix + 2-char suffix) x Top-25 wrappers
    celsus = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").lower())[:35000]
    cel_pairs = []
    cel_sc, cel_wc = Counter(), Counter()
    for w in celsus:
        if len(w) >= 4:
            st, wr = w[1:-2], f"{w[:1]}|{w[-2:]}"
        else:
            st, wr = w, "|"
        cel_sc[st] += 1
        cel_wc[wr] += 1
        cel_pairs.append((st, wr))
    cel_top30 = [s for s, _ in cel_sc.most_common(30)]
    cel_top25 = [w for w, _ in cel_wc.most_common(25)]
    cs_idx = {s: i for i, s in enumerate(cel_top30)}
    cw_idx = {w: i for i, w in enumerate(cel_top25)}
    mat_cel = np.zeros((30, 25), dtype=int)
    for st, wr in cel_pairs:
        if st in cs_idx and wr in cw_idx:
            mat_cel[cs_idx[st], cw_idx[wr]] += 1
    res_cel = analyze_matrix(mat_cel, cel_top30, cel_top25, "Celsus_Latin_30x25")

    # Per-stem wrapper entropy: C4 vs C5 Mann-Whitney test
    c4_ent = [shannon_entropy(mat_c4[i]) for i in range(len(c4_stems))]
    c5_ent = [shannon_entropy(mat_c5[i]) for i in range(len(c5_stems))]
    mw_u, mw_p = mannwhitneyu(c4_ent, c5_ent, alternative="two-sided")

    # Mode 1 vs Mode 2 decomposition on the 30x25 C4+C5 grid
    jsd_joint = jsd_bits(mat_m1.ravel().astype(float), mat_m2.ravel().astype(float))
    jsd_stem = jsd_bits(mat_m1.sum(axis=1).astype(float), mat_m2.sum(axis=1).astype(float))
    jsd_wrap = jsd_bits(mat_m1.sum(axis=0).astype(float), mat_m2.sum(axis=0).astype(float))
    # Independent product JSD (if Mode 1->2 only shifted stem & wrapper marginals independently)
    p1_ind = np.outer(mat_m1.sum(axis=1), mat_m1.sum(axis=0)).astype(float).ravel()
    p2_ind = np.outer(mat_m2.sum(axis=1), mat_m2.sum(axis=0)).astype(float).ravel()
    jsd_indep = jsd_bits(p1_ind, p2_ind)
    # Interaction share
    inter_ratio = jsd_joint / max(jsd_indep, 1e-9)

    # Top Mode-1 and Mode-2 enriched (Stem, Wrapper) cells in Stars
    tot1, tot2 = max(int(mat_m1.sum()), 1), max(int(mat_m2.sum()), 1)
    cell_shifts = []
    for i, st in enumerate(c45_stems):
        cls_tag = "C4" if i < len(c4_stems) else "C5"
        for j, wr in enumerate(top25_w):
            c1, c2 = int(mat_m1[i, j]), int(mat_m2[i, j])
            if c1 + c2 >= 15:
                p1, p2 = 100.0 * c1 / tot1, 100.0 * c2 / tot2
                lor = math.log2((p1 + 0.05) / (p2 + 0.05))
                cell_shifts.append({
                    "class": cls_tag, "stem": st, "wrapper": wr,
                    "m1_n": c1, "m2_n": c2, "m1_pct": round(p1, 2), "m2_pct": round(p2, 2),
                    "log2_ratio_m1_m2": round(lor, 2),
                })
    cell_shifts.sort(key=lambda x: -x["log2_ratio_m1_m2"])

    for r in (res_c4, res_c5, res_c45, res_cel):
        print(
            f"  {r['label']:24s}: N={r['n_tokens']:5d} | Fill={r['fill_pct']:5.1f}% | "
            f"EffStates={r['eff_states_2h']:5.1f} | EffW/S={r['eff_wraps_per_stem']:4.2f} | "
            f"MI={r['mi_stem_wrap_bits']:.3f}b (NMI={r['nmi']:.3f}) | Forb(exp>=5)={r['n_forbidden_exp_ge5']}"
        )
    print(f"  Per-stem wrapper H(Wrap|Stem): C4 mean={np.mean(c4_ent):.2f}b vs C5 mean={np.mean(c5_ent):.2f}b (MW p={mw_p:.4f})")
    print(
        f"  Stars Mode1 vs Mode2 (30x25): JSD_Joint={jsd_joint:.4f}b | JSD_Stem={jsd_stem:.4f}b | "
        f"JSD_Wrap={jsd_wrap:.4f}b | JSD_Indep={jsd_indep:.4f}b (Joint/Indep={inter_ratio:.2f}x)"
    )

    out = {
        "experiment": "Exp1010_1010Exp_Milestone_C4_C5_Stem_x_Wrapper_Combinatorial_Matrix",
        "matrices": {
            "C4_Moist_13x25": res_c4,
            "C5_Dry_17x25": res_c5,
            "C4C5_Joint_30x25": res_c45,
            "Celsus_Latin_30x25": res_cel,
        },
        "c4_vs_c5_wrapper_flexibility": {
            "c4_mean_h_bits": round(float(np.mean(c4_ent)), 3),
            "c5_mean_h_bits": round(float(np.mean(c5_ent)), 3),
            "mw_p": float(f"{mw_p:.4g}"),
        },
        "stars_mode1_vs_mode2_grid_decomposition": {
            "n_m1_tokens": tot1,
            "n_m2_tokens": tot2,
            "jsd_joint_bits": round(jsd_joint, 4),
            "jsd_stem_marginal_bits": round(jsd_stem, 4),
            "jsd_wrap_marginal_bits": round(jsd_wrap, 4),
            "jsd_indep_product_bits": round(jsd_indep, 4),
            "joint_over_indep_ratio": round(inter_ratio, 3),
            "top5_mode1_cells": cell_shifts[:5],
            "top5_mode2_cells": cell_shifts[-5:][::-1],
        },
        "plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp1010_1010exp_milestone_c4_c5_stem_x_wrapper_combinatorial_matrix_and_forbidden_cells.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    return out


if __name__ == "__main__":
    run_exp1010()
