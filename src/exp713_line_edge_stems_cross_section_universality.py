#!/usr/bin/env python3
"""
Exp713 (Solid 1): Are Line-Edge Stems (w_0 and w_{L-1}) Universal Across All 5 Sections,
or Section-Specific Headers?
========================================================================================
Exp711 showed that w_0 stems (cheo, tsh, she, che, ched; O->E r=+0.742) and w_{L-1} stems
(lo, an, ld, l, ls; O->E r=+0.490) drive MS 408's edge stem order.
This experiment tests whether w_0 and w_{L-1} stem enrichment profiles correlate across
disjoint sections (Herbal_A, Balneo, Stars, Pharma, Herbal_B).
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
from exp695_comma_fusion_and_it2a_adj_len_r_survival_test import parse_zl_with_seps
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section
from exp702_selective_attested_comma_fusion_sensitivity import selective_fuse
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split


def section_edge_profile(lines: list[list[str]]) -> tuple[dict, dict, Counter]:
    c0, cl, ci = Counter(), Counter(), Counter()
    for ln in lines:
        c0[ln[0]] += 1
        cl[ln[-1]] += 1
        ci.update(ln[1:-1])
    t0, tl, ti = sum(c0.values()), sum(cl.values()), sum(ci.values())
    tot = c0 + cl + ci
    lor0, lorl = {}, {}
    for st, c in tot.items():
        if c >= 10:
            lor0[st] = math.log2(((c0[st] + 0.5) / (t0 + 1.0)) / ((ci[st] + 0.5) / (ti + 1.0)))
            lorl[st] = math.log2(((cl[st] + 0.5) / (tl + 1.0)) / ((ci[st] + 0.5) / (ti + 1.0)))
    return lor0, lorl, tot


def run_exp713() -> dict:
    print("=== Exp713: Cross-Section Universality of Line-Edge Stems (w_0 & w_{L-1}) ===")
    meta_lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_sec = {r.folio: map_section(r.section, r.language) for r in meta_lines if r.locus_class == "P"}
    zl_raw = parse_zl_with_seps(ROOT / "data/ZL3b-n.txt")
    clear_zl = {w for _, toks, seps in zl_raw for i, w in enumerate(toks) if not (i > 0 and seps[i - 1] == ",") and not (i < len(seps) and seps[i] == ",")}

    by_sec = defaultdict(list)
    for fol, toks, seps in zl_raw:
        ws, _ = selective_fuse(toks, seps, clear_zl, fuse_all=False)
        if len(ws) >= 5:
            s = fol_sec.get(fol, "Other")
            by_sec[s].append([ms_split(w)[0] for w in ws])

    secs = ["Herbal_A", "Balneo", "Stars", "Herbal_B", "Pharma"]
    profs = {s: section_edge_profile(by_sec[s]) for s in secs}

    pairs_w0 = {}
    pairs_wl = {}
    r0_list, rl_list = [], []
    for i in range(len(secs)):
        for j in range(i + 1, len(secs)):
            s1, s2 = secs[i], secs[j]
            sh0 = sorted(set(profs[s1][0].keys()) & set(profs[s2][0].keys()))
            if len(sh0) >= 12:
                r0, p0 = spearmanr([profs[s1][0][k] for k in sh0], [profs[s2][0][k] for k in sh0])
                rl, pl = spearmanr([profs[s1][1][k] for k in sh0], [profs[s2][1][k] for k in sh0])
                pairs_w0[f"{s1}_vs_{s2}"] = {"n": len(sh0), "r": round(float(r0), 4), "p": float(p0)}
                pairs_wl[f"{s1}_vs_{s2}"] = {"n": len(sh0), "r": round(float(rl), 4), "p": float(pl)}
                r0_list.append(float(r0))
                rl_list.append(float(rl))

    mean_r0 = round(float(np.mean(r0_list)), 4) if r0_list else 0.0
    mean_rl = round(float(np.mean(rl_list)), 4) if rl_list else 0.0
    hb_st_0 = pairs_w0.get("Balneo_vs_Stars", {"r": 0.0, "p": 1.0})
    ha_st_0 = pairs_w0.get("Herbal_A_vs_Stars", {"r": 0.0, "p": 1.0})

    print(f"  Mean cross-section r ({len(r0_list)} pairs): w_0={mean_r0:+.4f} | w_Last={mean_rl:+.4f}")
    print(f"  Balneo vs Stars w_0: r={hb_st_0['r']:+.4f} (p={hb_st_0['p']:.2e}) | Herbal_A vs Stars w_0: r={ha_st_0['r']:+.4f} (p={ha_st_0['p']:.2e})")

    out = {
        "experiment": "Exp713_Line_Edge_Stems_Cross_Section_Universality",
        "pairwise_w0": pairs_w0,
        "pairwise_wLast": pairs_wl,
        "summary": {
            "n_section_pairs": len(r0_list),
            "mean_cross_sec_w0_r": mean_r0,
            "mean_cross_sec_wLast_r": mean_rl,
            "balneo_vs_stars_w0_r": hb_st_0["r"],
            "balneo_vs_stars_w0_p": hb_st_0["p"],
            "herbalA_vs_stars_w0_r": ha_st_0["r"],
            "herbalA_vs_stars_w0_p": ha_st_0["p"],
        },
        "historical_plaintext_words_claimed": 0,
    }
    (ROOT / "results/exp713_line_edge_stems_cross_section_universality.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp713()
