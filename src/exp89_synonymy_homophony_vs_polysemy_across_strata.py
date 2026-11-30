#!/usr/bin/env python3
"""
Experiment 89: Many-to-One Allomorphy / Homophony vs. One-to-Many Polysemy Across
Illustrations (`@L`), Currier `A/B` Dialects, and Scribal Hands `S1–S5`.

Decomposes lexical multiplicity in MS 408 into three testable mechanisms:
  [89A] Cross-Dialect (`Currier A <-> B`) Allomorphic Twin Alignment:
    - Projects `A`-biased stems (`p_A >= 0.75, cnt >= 15`) and `B`-biased stems (`p_B >= 0.75, cnt >= 15`)
      into a **shared dialect-balanced bridge-stem bilateral context + continuous slot space**.
    - Tests whether `A`-stems and `B`-stems form statistically significant **orthographic-minimal-pair
      allomorph twins** (`Levenshtein <= 2` AND high shared-bridge context cosine vs. slot-matched null).

  [89B] Diagram-Label (`@Lf` Botanical vs. `@Lc` Jar vs. `@Lz/@La` Astro) Multiplicity Matrix:
    - Measures Many-to-One label diversity within each diagram domain vs. One-to-Many cross-domain
      stem sharing, and tests whether cross-domain `@L` stems exhibit expanded prose context breadth
      (`polysemy`) or narrow invariant prose roles (`domain-general structural tags`).

  [89C] Intra-Scribe Synonymy/Homophony vs. Pooled Cross-Scribe Multiplicity:
    - Compares same-slot bilateral context twin rates (`NN cos >= 0.75`) **strictly inside a single
      scribe & section (`Scribe 1 Herbal-A` alone; `Scribe 3 Quire 20` alone)** against the pooled
      5-scribe codex to determine how much of MS 408's context-twin density persists without hand shifts.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp23_canonical_stem_peeling_and_reanalysis import learn_unsupervised_commutation_peeler
from exp86_dante_omp_sparsity_substitutability_and_allomorphy import _homophony_vs_polysemy_profile


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = curr
    return prev[-1]


def run_exp89() -> dict:
    print("=" * 72)
    print("EXP 89: ALLOMORPHY / HOMOPHONY VS. POLYSEMY ACROSS STRATA & DIAGRAMS")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    p_recs = [(l.folio, bool(l.is_para_start_line), set(), [t.word for t in l.tokens]) for l in lines if l.locus_class == "P" and len(l.tokens) >= 2]
    _, peel_full, _ = learn_unsupervised_commutation_peeler(p_recs)

    # ------------------------------------------------------------------
    # [89A] Currier A <-> B Shared-Bridge Allomorphic Twin Alignment
    # ------------------------------------------------------------------
    cnt_tot, cnt_A, cnt_B = Counter(), Counter(), Counter()
    pos_lists = defaultdict(list)
    peeled_p = []

    for l in lines:
        if l.locus_class != "P" or len(l.tokens) < 3:
            continue
        m = fmeta.get(l.folio, {})
        lg, hb, sec = m.get("L", "?"), m.get("H", "?"), m.get("I", "?")
        ws = [t.word for t in l.tokens]
        L = len(ws)
        sts = [peel_full(w, bool(l.is_para_start_line and j == 0), j == L - 1) for j, w in enumerate(ws)]
        peeled_p.append((lg, hb, sec, m.get("Q", "?"), sts))
        for j, st in enumerate(sts):
            cnt_tot[st] += 1
            pos_lists[st].append(j / (L - 1))
            if lg == "A":
                cnt_A[st] += 1
            elif lg == "B":
                cnt_B[st] += 1

    # Select dialect-balanced bridge context stems (at least 15 in A AND 15 in B)
    bridge_stems = sorted([st for st in cnt_tot if cnt_A[st] >= 15 and cnt_B[st] >= 15], key=lambda s: -cnt_tot[s])[:50]
    br_idx = {st: i for i, st in enumerate(bridge_stems)}

    a_biased = sorted([st for st, c in cnt_tot.items() if c >= 15 and cnt_A[st] / max(cnt_A[st] + cnt_B[st], 1) >= 0.75 and len(st) >= 2])
    b_biased = sorted([st for st, c in cnt_tot.items() if c >= 15 and cnt_B[st] / max(cnt_A[st] + cnt_B[st], 1) >= 0.75 and len(st) >= 2])
    ab_union = sorted(set(a_biased) | set(b_biased))
    u_idx = {st: i for i, st in enumerate(ab_union)}

    # Build 105-D shared-bridge representation: 50 prev-bridge + 50 next-bridge + 5 positional quintiles
    B_feat = np.ones((len(ab_union), 105), dtype=np.float64) * 0.05
    for lg, _, _, _, sts in peeled_p:
        L = len(sts)
        for j, st in enumerate(sts):
            if st not in u_idx:
                continue
            ui = u_idx[st]
            qbin = min(int(5 * j / L), 4)
            B_feat[ui, 100 + qbin] += 1.0
            if j > 0 and sts[j - 1] in br_idx:
                B_feat[ui, br_idx[sts[j - 1]]] += 1.0
            if j < L - 1 and sts[j + 1] in br_idx:
                B_feat[ui, 50 + br_idx[sts[j + 1]]] += 1.0

    # Normalize bridge context & slot separately then weight equally
    ctx_part = B_feat[:, :100] / B_feat[:, :100].sum(axis=1, keepdims=True)
    pos_part = B_feat[:, 100:] / B_feat[:, 100:].sum(axis=1, keepdims=True)
    X_ab = np.hstack([ctx_part, pos_part])
    X_ab = X_ab / np.maximum(np.linalg.norm(X_ab, axis=1, keepdims=True), 1e-12)

    near_ortho_cos = []
    far_ortho_cos = []
    top_allomorph_pairs = []
    for sa in a_biased:
        ia = u_idx[sa]
        pa = float(np.mean(pos_lists[sa]))
        for sb in b_biased:
            ib = u_idx[sb]
            pb = float(np.mean(pos_lists[sb]))
            if abs(pa - pb) > 0.08:
                continue
            sim = float(np.dot(X_ab[ia], X_ab[ib]))
            ed = _levenshtein(sa, sb)
            if 1 <= ed <= 2:
                near_ortho_cos.append(sim)
                top_allomorph_pairs.append((sim, ed, sa, sb, round(pa, 3), round(pb, 3)))
            elif ed >= 4:
                far_ortho_cos.append(sim)

    _, p_allomorph = mannwhitneyu(near_ortho_cos, far_ortho_cos, alternative="greater")
    top_allomorph_pairs.sort(key=lambda x: -x[0])

    print("\n[89A] Cross-Dialect (Currier A <-> B) Slot-Matched Allomorphic Twin Test:")
    print(f"  A-biased stems={len(a_biased)}, B-biased stems={len(b_biased)} | Bridge anchors={len(bridge_stems)}")
    print(f"  Same-Slot Bridge-Context Cosine: Near-Orthographic (ED 1..2) = {np.mean(near_ortho_cos):.4f} (n={len(near_ortho_cos)}) vs. Far (ED>=4) = {np.mean(far_ortho_cos):.4f} (n={len(far_ortho_cos)}, MW p={p_allomorph:.3e})")

    # ------------------------------------------------------------------
    # [89B] Diagram-Label (@Lf Botanical vs @Lc Jar vs @Lz/@La Astro) Multiplicity
    # ------------------------------------------------------------------
    dom_stems = {"Botanical_Lf": Counter(), "ApothecaryJar_Lc": Counter(), "AstroZodiac_LzLa": Counter()}
    for l in lines:
        if l.locus_class != "L" or not l.tokens:
            continue
        lt = l.locus_type
        dom = None
        if lt.startswith("@Lf"):
            dom = "Botanical_Lf"
        elif lt.startswith("@Lc"):
            dom = "ApothecaryJar_Lc"
        elif lt.startswith("@Lz") or lt.startswith("@La"):
            dom = "AstroZodiac_LzLa"
        if dom is None:
            continue
        ws = [t.word for t in l.tokens]
        L = len(ws)
        for j, w in enumerate(ws):
            st = peel_full(w, j == 0, j == L - 1)
            if len(st) >= 2:
                dom_stems[dom][st] += 1

    all_l_stems = sorted(set().union(*(d.keys() for d in dom_stems.values())))
    single_dom_stems = [st for st in all_l_stems if sum(1 for d in dom_stems.values() if d[st] > 0) == 1]
    multi_dom_stems = [st for st in all_l_stems if sum(1 for d in dom_stems.values() if d[st] > 0) >= 2]

    # Compare prose positional std (`slot dispersion`) between 1-domain @L stems and multi-domain @L stems (`cnt_tot >= 10`)
    sd_single = [float(np.std(pos_lists[st])) for st in single_dom_stems if cnt_tot[st] >= 10]
    sd_multi = [float(np.std(pos_lists[st])) for st in multi_dom_stems if cnt_tot[st] >= 10]
    _, p_poly_sd = mannwhitneyu(sd_multi, sd_single, alternative="two-sided") if sd_single and sd_multi else (0.0, 1.0)

    print("\n[89B] Diagram-Label (@Lf / @Lc / @Lz) Many-to-One vs. Cross-Domain Sharing:")
    print(f"  Distinct @L Stems: Botanical={len(dom_stems['Botanical_Lf'])}, Jar={len(dom_stems['ApothecaryJar_Lc'])}, Astro={len(dom_stems['AstroZodiac_LzLa'])}")
    print(f"  Domain-Specific (1-domain): {len(single_dom_stems)}/{len(all_l_stems)} ({100*len(single_dom_stems)/len(all_l_stems):.1f}%) | Multi-Domain (>=2): {len(multi_dom_stems)}/{len(all_l_stems)} ({100*len(multi_dom_stems)/len(all_l_stems):.1f}%)")
    print(f"  Prose Slot Std: Single-Domain @L={np.mean(sd_single):.4f} vs. Multi-Domain @L={np.mean(sd_multi):.4f} (MW two-sided p={p_poly_sd:.4f})")

    # ------------------------------------------------------------------
    # [89C] Intra-Scribe Homophony/Synonymy vs. Pooled Multi-Scribe Codex
    # ------------------------------------------------------------------
    s1_herbal_lines = [sts for lg, hb, sec, _, sts in peeled_p if hb == "1" and lg == "A" and sec == "H"]
    s3_q20_lines = [sts for lg, hb, _, q, sts in peeled_p if hb == "3" and q == "T"]
    s2_balneo_lines = [sts for lg, hb, sec, _, sts in peeled_p if hb == "2" and sec == "B"]
    pooled_lines = [sts for _, _, _, _, sts in peeled_p]

    strata_profiles = {
        "Pooled_All5Scribes_FullCodex": _homophony_vs_polysemy_profile(pooled_lines, min_cnt=15),
        "SingleHand_Scribe1_HerbalA": _homophony_vs_polysemy_profile(s1_herbal_lines, min_cnt=10),
        "SingleHand_Scribe2_BalneologicalB": _homophony_vs_polysemy_profile(s2_balneo_lines, min_cnt=10),
        "SingleHand_Scribe3_Quire20_Recipes": _homophony_vs_polysemy_profile(s3_q20_lines, min_cnt=10),
    }

    print("\n[89C] Within-Scribe Synonymy/Homophony vs. Pooled Codex:")
    for k, pr in strata_profiles.items():
        print(f"  {k:36s} | Types={pr['n_frequent_types']:3d} | NN Cos={pr['mean_nearest_neighbor_ctx_cos']:.4f} | Twins>=0.75: {pr['pct_high_synonym_twins_cos_ge_075']:5.1f}% | CtxH={pr['mean_normalized_context_entropy']:.4f}")

    out = {
        "89A_cross_dialect_allomorph_twins": {
            "n_currier_a_biased_stems": len(a_biased),
            "n_currier_b_biased_stems": len(b_biased),
            "n_bridge_context_stems": len(bridge_stems),
            "mean_bridge_cos_near_orthographic_ed1_2": round(float(np.mean(near_ortho_cos)), 4),
            "mean_bridge_cos_far_orthographic_ed_ge4": round(float(np.mean(far_ortho_cos)), 4),
            "n_near_pairs": len(near_ortho_cos),
            "n_far_pairs": len(far_ortho_cos),
            "mw_p_near_gt_far": float(p_allomorph),
            "top_10_allomorph_candidates": [
                {"stem_A": sa, "stem_B": sb, "edit_dist": ed, "bridge_cos": round(sim, 4), "pos_A": pa, "pos_B": pb}
                for sim, ed, sa, sb, pa, pb in top_allomorph_pairs[:10]
            ],
        },
        "89B_diagram_label_multiplicity": {
            "domain_distinct_stem_counts": {k: len(v) for k, v in dom_stems.items()},
            "n_total_distinct_label_stems": len(all_l_stems),
            "n_single_domain_stems": len(single_dom_stems),
            "n_multi_domain_stems": len(multi_dom_stems),
            "pct_single_domain": round(100.0 * len(single_dom_stems) / max(len(all_l_stems), 1), 2),
            "mean_prose_pos_std_single_domain": round(float(np.mean(sd_single)), 4),
            "mean_prose_pos_std_multi_domain": round(float(np.mean(sd_multi)), 4),
            "mw_p_two_sided_pos_std": float(p_poly_sd),
        },
        "89C_within_scribe_vs_pooled_twins": strata_profiles,
    }
    out_path = ROOT / "results/exp89_synonymy_vs_polysemy_strata.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp89()
