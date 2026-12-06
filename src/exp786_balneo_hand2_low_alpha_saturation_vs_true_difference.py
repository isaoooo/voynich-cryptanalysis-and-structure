#!/usr/bin/env python3
"""
Exp786 (Solid 2): Why Does Balneo (Hand-2) Show Low Implied alpha (0.049)?
— Parent-Pool Saturation (Ceiling Effect) vs True Generative Difference
=========================================================================
Exp782 found that Balneo (Hand-2) had implied alpha = 0.049 vs Stars (0.315)
and Herbal_A (0.220).

Is Balneo genuinely less mutated, OR is Balneo's low same-folio delta_pp
simply a CEILING EFFECT (its active Ranks 31..100 parent pool is so dense
and saturated across every Balneo folio that shuffle null is already 25.9%)?

We decompose all 5 prose sections on 4 independent diagnostics:
  1. Parent-Pool Saturation: mean active R31..100 parents per folio & mean
     pairwise parent Jaccard across folios within the section.
  2. Ceiling-Adjusted Co-Occurrence: (Obs - Null) / (100 - Null) & Odds Ratio.
  3. Section-Stratified Zero-Leakage Reverse-Collapse (r=0 -> r=2) Cosine Gain
     (immune to cross-folio saturation!).
  4. Section-Stratified Parent-First Temporal Order (Exp774 metric, strictly
     within-folio!).
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split
from exp761_herbalA_exclusive_rv_stems_ortho_echo_vs_distinct_vocab import lev
from exp777_reverse_collapse_radius_lev1_vs_lev2_saturation_test import run_radius_sweep


def run_exp786() -> dict:
    print("=== Exp786 (Solid 2): Balneo (Hand-2) Low alpha — Saturation Ceiling vs True Difference ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_lines = defaultdict(list)
    fol_sec = {}
    for r in lines:
        if r.locus_class == "P" and r.tokens:
            sec = map_section(r.section, r.language)
            if sec in ("Herbal_A", "Herbal_B", "Balneo", "Pharma", "Stars"):
                fol_sec[r.folio] = sec
                fol_lines[r.folio].append([ms_split(t.word)[0] for t in r.tokens])

    valid_fols = [f for f in sorted(fol_lines.keys()) if len(fol_lines[f]) >= 6 and sum(len(l) for l in fol_lines[f]) >= 40]
    all_cnt = Counter(w for f in valid_fols for ln in fol_lines[f] for w in ln if len(w) >= 3)
    top30 = {w for w, _ in all_cnt.most_common(30)}
    top100 = {w for w, _ in all_cnt.most_common(100)}
    r31_100 = top100 - top30

    p1_r31 = {}
    for s in all_cnt:
        if s in top100 or len(s) < 3:
            continue
        ps = [t for t in r31_100 if lev(s, t) == 1]
        if ps:
            p1_r31[s] = ps

    r773 = json.loads((ROOT / "results/exp773_s2_parent_cooccurrence_by_5sections_and_5scribes.json").read_text(encoding="utf-8"))

    by_sec = {}
    for sec in ("Herbal_A", "Herbal_B", "Balneo", "Pharma", "Stars"):
        s_fols = [f for f in valid_fols if fol_sec[f] == sec]
        s_docs = [(sec, fol_lines[f]) for f in s_fols]

        # 1. Parent-pool saturation (mean active parents/folio & mean pairwise parent Jaccard)
        p_sets = [{w for ln in fol_lines[f] for w in ln if w in r31_100} for f in s_fols]
        mean_act_p = float(np.mean([len(s) for s in p_sets]))
        jaccs = []
        for i in range(len(p_sets)):
            for j in range(i + 1, len(p_sets)):
                u = len(p_sets[i] | p_sets[j])
                if u > 0:
                    jaccs.append(len(p_sets[i] & p_sets[j]) / u)
        mean_p_jacc = float(np.mean(jaccs)) if jaccs else 0.0

        # 2. Ceiling-adjusted excess from Exp773
        v773 = r773["by_section"][sec]
        obs, nul = v773["same_folio_obs_pct"], v773["same_folio_null_pct"]
        ceil_adj = 100.0 * (obs - nul) / max(100.0 - nul, 1.0)

        # 3. Within-section r=0 -> r=2 reverse-collapse cosine gain
        rad = run_radius_sweep(s_docs)
        cos_r0, cos_r2 = rad["r0"]["odd_even_cos"], rad["r2"]["odd_even_cos"]
        cos_gain_pct = 100.0 * (cos_r2 - cos_r0) / max(cos_r0, 1e-6)

        # 4. Within-section Parent-First temporal order (Exp774)
        pf_obs = pf_tot = 0
        pf_exp = 0.0
        for f in s_fols:
            ws = [w for ln in fol_lines[f] for w in ln]
            first_pos = {}
            cnt_f = Counter(ws)
            for idx, w in enumerate(ws):
                if w not in first_pos:
                    first_pos[w] = idx
            active_p = {w for w in ws if w in r31_100}
            seen_s = set()
            for w in ws:
                if w in p1_r31 and w not in seen_s:
                    ps = [p for p in p1_r31[w] if p in active_p]
                    if ps:
                        seen_s.add(w)
                        best_p = max(ps, key=lambda x: all_cnt[x])
                        pf_tot += 1
                        if first_pos[best_p] < first_pos[w]:
                            pf_obs += 1
                        cp, cs = cnt_f[best_p], cnt_f[w]
                        pf_exp += cp / (cp + cs)
        pf_delta = 100.0 * (pf_obs - pf_exp) / max(pf_tot, 1)

        by_sec[sec] = {
            "n_folios": len(s_fols),
            "mean_active_r31_parents": round(mean_act_p, 1),
            "pairwise_parent_jacc": round(mean_p_jacc, 3),
            "exp773_folio_obs_pct": obs,
            "exp773_folio_null_pct": nul,
            "ceiling_adj_excess_pct": round(ceil_adj, 2),
            "exp773_same_line_z": v773["same_line_z"],
            "r0_cos": cos_r0,
            "r2_cos": cos_r2,
            "r2_cos_gain_pct": round(cos_gain_pct, 1),
            "r2_vs_r1_p": rad["r2_vs_r1_cos_wilc_p"],
            "parent_first_n": pf_tot,
            "parent_first_delta_pp": round(pf_delta, 2),
        }
        print(
            f"  [{sec:8s}] n={len(s_fols):2d} | ActP={mean_act_p:4.1f} | PJacc={mean_p_jacc:.3f} | "
            f"Null={nul:4.1f}% | LineZ={v773['same_line_z']:+5.2f} | r0->r2 Cos={cos_r0:.4f}->{cos_r2:.4f} ({cos_gain_pct:+5.1f}%) | "
            f"PF={pf_delta:+5.2f}pp (n={pf_tot})"
        )

    res = {
        "experiment": "Exp786_Balneo_Hand2_Low_Alpha_Saturation_vs_True_Difference",
        "by_section": by_sec,
    }
    out_p = ROOT / "results/exp786_balneo_hand2_low_alpha_saturation_vs_true_difference.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp786()
