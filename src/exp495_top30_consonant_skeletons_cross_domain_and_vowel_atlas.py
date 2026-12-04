#!/usr/bin/env python3
"""
Exp495: Top-30 Consonant Skeletons Cross-Domain & Vowel-Preference Atlas!

Exp492 showed that 849 consonant skeletons cover all 34,685 MS 408 prose tokens
(with Top-50 covering 92.2%) while preserving 3/3 within-folio cohesion (p=0.001).
This experiment maps the Top-30 consonant skeletons across:
  1. All 6 codex domains: Herbal-A, Balneo, Q20, Pharma Lf (plants), Pharma Lc (jars),
     and Zodiac Lz (nymphs).
  2. Internal vowel composition (a-share, e-share, o-share) inside each skeleton.
  3. Mean relative line position (0..1) and Blind Odd -> Even replication of both
     Herbal-A share AND mean line position across the Top-30 skeletons!
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp492_vowel_neutralized_consonant_skeleton_cohesion_and_compression import _cons_skel

OUT_JSON = ROOT / "results" / "exp495_top30_consonant_skeletons_cross_domain_and_vowel_atlas.json"


def run_exp495() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    skel_tot = Counter()
    dom_cnt = defaultdict(Counter)
    dom_tot = Counter()
    skel_vowels = defaultdict(Counter)
    skel_pos_odd = defaultdict(list)
    skel_pos_even = defaultdict(list)
    skel_ha_odd = Counter()
    skel_cb_odd = Counter()
    skel_ha_even = Counter()
    skel_cb_even = Counter()

    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        fn = _fnum(ln.folio)

        if ln.section == "P" and "Lf" in lt:
            dom = "Pharma_Lf"
        elif ln.section == "P" and "Lc" in lt:
            dom = "Pharma_Lc"
        elif ln.section == "Z" and "Lz" in lt:
            dom = "Zodiac_Lz"
        elif "P" in lt and len(ws) >= 3:
            if ln.section == "H" and str(ln.language) == "A":
                dom = "Herbal_A"
            elif 75 <= fn <= 84:
                dom = "Balneo"
            elif 103 <= fn <= 116:
                dom = "Q20"
            else:
                dom = "Other_Prose"
        else:
            continue

        n = len(ws)
        is_prose = dom in ("Herbal_A", "Balneo", "Q20", "Other_Prose")
        for j, w in enumerate(ws):
            pl = _peel(w, ROT_PREFS, CLOSE_SUFS)
            sk = _cons_skel(pl)
            dom_cnt[dom][sk] += 1
            dom_tot[dom] += 1
            if is_prose:
                skel_tot[sk] += 1
                for v in ("a", "e", "o"):
                    if v in pl:
                        skel_vowels[sk][v] += 1
                rel = j / max(n - 1, 1)
                if fn % 2 == 1:
                    skel_pos_odd[sk].append(rel)
                    if dom == "Herbal_A":
                        skel_ha_odd[sk] += 1
                    elif dom in ("Balneo", "Q20"):
                        skel_cb_odd[sk] += 1
                else:
                    skel_pos_even[sk].append(rel)
                    if dom == "Herbal_A":
                        skel_ha_even[sk] += 1
                    elif dom in ("Balneo", "Q20"):
                        skel_cb_even[sk] += 1

    top30 = [sk for sk, _ in skel_tot.most_common(30)]
    tot_prose = max(sum(skel_tot.values()), 1)
    top30_cov_pct = sum(skel_tot[sk] for sk in top30) / tot_prose * 100.0

    atlas = []
    pos_o, pos_e = [], []
    ha_o, ha_e = [], []

    for sk in top30:
        n_sk = skel_tot[sk]
        dom_pcts = {d: round(dom_cnt[d][sk] / max(dom_tot[d], 1) * 100.0, 2) for d in ("Herbal_A", "Balneo", "Q20", "Pharma_Lf", "Pharma_Lc", "Zodiac_Lz")}
        best_dom = max(dom_pcts, key=dom_pcts.get)
        v_tot = max(sum(skel_vowels[sk].values()), 1)
        v_prof = {v: round(skel_vowels[sk][v] / v_tot * 100.0, 1) for v in ("a", "e", "o")}

        po = float(np.mean(skel_pos_odd[sk])) if skel_pos_odd[sk] else 0.5
        pe = float(np.mean(skel_pos_even[sk])) if skel_pos_even[sk] else 0.5
        pos_o.append(po)
        pos_e.append(pe)

        ho = skel_ha_odd[sk] / max(skel_ha_odd[sk] + skel_cb_odd[sk], 1)
        he = skel_ha_even[sk] / max(skel_ha_even[sk] + skel_cb_even[sk], 1)
        ha_o.append(ho)
        ha_e.append(he)

        atlas.append({
            "skeleton": sk,
            "prose_count": int(n_sk),
            "prose_share_pct": round(n_sk / tot_prose * 100.0, 2),
            "mean_pos": round((po + pe) / 2.0, 3),
            "peak_domain": best_dom,
            "domain_pcts": dom_pcts,
            "vowel_share_pct": v_prof,
        })

    r_pos, p_pos = spearmanr(pos_o, pos_e)
    r_ha, p_ha = spearmanr(ha_o, ha_e)

    out = {
        "experiment": "Exp495",
        "top30_prose_coverage_pct": round(top30_cov_pct, 2),
        "blind_odd_even_top30_replication": {
            "line_position_spearman_r": round(float(r_pos), 4),
            "line_position_p": float(f"{p_pos:.3e}") if p_pos < 1e-4 else round(float(p_pos), 5),
            "herbalA_share_spearman_r": round(float(r_ha), 4),
            "herbalA_share_p": float(f"{p_ha:.3e}") if p_ha < 1e-4 else round(float(p_ha), 5),
        },
        "top30_atlas": atlas,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp495 (Top-30 Consonant Skeletons Atlas, cov={top30_cov_pct:.2f}%) saved to {OUT_JSON}")
    print(f"  Blind Odd->Even (Top-30): Line Pos r={r_pos:+.4f} (p={p_pos:.2e}) | Herbal-A Share r={r_ha:+.4f} (p={p_ha:.2e})")
    for row in atlas[:10]:
        print(f"    {row['skeleton']:5s} (n={row['prose_count']:4d}, {row['prose_share_pct']:4.1f}%): pos={row['mean_pos']:.3f} | peak={row['peak_domain']:9s} | a/e/o={row['vowel_share_pct']['a']:.0f}/{row['vowel_share_pct']['e']:.0f}/{row['vowel_share_pct']['o']:.0f}%")
    return out


if __name__ == "__main__":
    run_exp495()
