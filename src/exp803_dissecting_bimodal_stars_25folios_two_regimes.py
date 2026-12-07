#!/usr/bin/env python3
"""
Exp803 (Solid 1 — Track A): Dissecting the Bimodal Stars 25-Folio Split
(Ashman D = 6.87, dBIC = +7.48) — Recto/Verso, Bifolia, or Dry-vs-Wet Vocab?
=============================================================================
Exp801 found that Quire 20 Stars' 25 folios split BIMODALLY on the calibrated
Zodiac Solstice Axis S_sol (Ashman D = 6.867, dBIC = +7.48).

Here we inspect the exact 2 clusters of Stars folios and test 4 competing
explanations for the split:
  1. Cluster membership & outlier check (exact folios in High-S_sol vs Low-S_sol).
  2. Codicology: Recto vs Verso (Fisher exact) & Conjoint Bifolia clustering.
  3. Ingredient / Domain Vocabulary: Does High-S_sol (Summer/Dry-like) enrich
     Pharma @Lf dry-plant stems while Low-S_sol (Winter/Wet-like) enriches
     Balneo liquid stems?
  4. Top discriminating peeled stems & W4 signature parents (ched, ksh, etc.).
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split


def run_exp803() -> dict:
    print("=== Exp803 (Solid 1 — Track A): Dissecting the Bimodal Stars 25-Folio Split (Exp801) ===")
    r801 = json.loads((ROOT / "results/exp801_projecting_stars_25folios_and_6label_classes_onto_solstice_plane.json").read_text(encoding="utf-8"))
    st_fols = r801["stars_25_folios"]["folios"]
    means = r801["stars_25_folios"]["bimodality"]["means"]
    thresh = 0.5 * (means[0] + means[1])

    hi_fols = [x for x in st_fols if x["S_sol"] >= thresh]
    lo_fols = [x for x in st_fols if x["S_sol"] < thresh]
    print(f"  GMM Midpoint Threshold = {thresh:+.2f} (means {means[0]:+.2f} vs {means[1]:+.2f})")
    print(f"  High-S_sol Cluster (n={len(hi_fols)}): {[(x['folio'], x['S_sol']) for x in sorted(hi_fols, key=lambda y: -y['S_sol'])]}")
    print(f"  Low-S_sol  Cluster (n={len(lo_fols)}): {[(x['folio'], x['S_sol']) for x in sorted(lo_fols, key=lambda y: y['S_sol'])[:10]]} ...")

    # Also test continuous S_sol across all 25 folios (robust against small cluster size!)
    lines, _, meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    lf_stems = set()
    bal_cnt, ha_cnt = Counter(), Counter()
    fol_stems = defaultdict(list)

    for r in lines:
        if not r.tokens:
            continue
        sec = map_section(r.section, r.language)
        if r.locus_class == "L" and re.sub(r'^[@+*=~&]+', '', r.locus_type) == "Lf":
            for t in r.tokens:
                st = ms_split(t.word)[0]
                if len(st) >= 3:
                    lf_stems.add(st)
        elif r.locus_class == "P":
            for t in r.tokens:
                st = ms_split(t.word)[0]
                if len(st) >= 3:
                    if sec == "Balneo":
                        bal_cnt[st] += 1
                    elif sec == "Herbal_A":
                        ha_cnt[st] += 1
                    elif sec == "Stars":
                        fol_stems[r.folio].append(st)

    # Pure Balneo-enriched stems (Balneo rate > 2x Herbal_A rate, count >= 5) vs Pharma @Lf stems
    tot_b, tot_h = max(sum(bal_cnt.values()), 1), max(sum(ha_cnt.values()), 1)
    bal_specific = {w for w, c in bal_cnt.items() if c >= 5 and (c / tot_b) > 2.0 * (ha_cnt[w] / tot_h)}
    ha_specific = {w for w, c in ha_cnt.items() if c >= 5 and (c / tot_h) > 2.0 * (bal_cnt[w] / tot_b)}

    # 1. Recto vs Verso test (both on discrete cluster AND continuous S_sol)
    hi_r = sum(1 for x in hi_fols if x["folio"].endswith("r"))
    hi_v = len(hi_fols) - hi_r
    lo_r = sum(1 for x in lo_fols if x["folio"].endswith("r"))
    lo_v = len(lo_fols) - lo_r
    or_rv, p_rv_fish = fisher_exact([[hi_r, hi_v], [lo_r, lo_v]])

    r_vals = [x["S_sol"] for x in st_fols if x["folio"].endswith("r")]
    v_vals = [x["S_sol"] for x in st_fols if x["folio"].endswith("v")]
    p_rv_mw = float(mannwhitneyu(r_vals, v_vals, alternative="two-sided").pvalue)
    print(f"  1. Recto vs Verso: High-S_sol={hi_r}R/{hi_v}V vs Low-S_sol={lo_r}R/{lo_v}V (Fisher OR={or_rv:.2f}, p={p_rv_fish:.4f})")
    print(f"     Continuous S_sol: Recto mean={np.mean(r_vals):+.2f} vs Verso mean={np.mean(v_vals):+.2f} (MW p={p_rv_mw:.4f})")

    # 2. Check Scribe attribution across all 25 Stars folios
    hands = Counter(meta.get(x["folio"], {}).get("H", "?") for x in st_fols)
    print(f"  2. Hands in Stars 25 folios: {dict(hands)}")

    # 3. Ingredient/Domain Vocabulary vs Continuous S_sol across all 25 folios
    s_arr, lf_rates, ha_rates, bal_rates = [], [], [], []
    for x in st_fols:
        ws = fol_stems[x["folio"]]
        n = max(len(ws), 1)
        s_arr.append(x["S_sol"])
        lf_rates.append(100.0 * sum(1 for w in ws if w in lf_stems) / n)
        ha_rates.append(100.0 * sum(1 for w in ws if w in ha_specific) / n)
        bal_rates.append(100.0 * sum(1 for w in ws if w in bal_specific) / n)

    r_lf, p_lf = spearmanr(s_arr, lf_rates)
    r_ha, p_ha = spearmanr(s_arr, ha_rates)
    r_bal, p_bal = spearmanr(s_arr, bal_rates)
    print(f"  3. Continuous S_sol vs Domain Vocab (n=25 Stars folios):")
    print(f"     vs Pharma @Lf stems   : r={r_lf:+.4f} (p={p_lf:.4f})")
    print(f"     vs Herbal_A-spec stems: r={r_ha:+.4f} (p={p_ha:.4f})")
    print(f"     vs Balneo-spec stems  : r={r_bal:+.4f} (p={p_bal:.4f})")

    # 4. Top-5 stems correlating positively vs negatively with S_sol in Stars
    st_tot = Counter(w for x in st_fols for w in fol_stems[x["folio"]])
    stem_corrs = []
    for w, cnt in st_tot.items():
        if cnt >= 15:
            rates = [100.0 * fol_stems[x["folio"]].count(w) / max(len(fol_stems[x["folio"]]), 1) for x in st_fols]
            rr, pp = spearmanr(s_arr, rates)
            stem_corrs.append({"stem": w, "count": cnt, "r": round(float(rr), 4), "p": round(float(pp), 4)})
    stem_corrs.sort(key=lambda x: x["r"], reverse=True)
    print("  4. Top Summer/Dry (+S_sol) stems in Stars:", [(x["stem"], x["r"], x["p"]) for x in stem_corrs[:5]])
    print("     Top Winter/Wet (-S_sol) stems in Stars:", [(x["stem"], x["r"], x["p"]) for x in stem_corrs[-5:]])

    res = {
        "experiment": "Exp803_Dissecting_Bimodal_Stars_25Folios_Two_Regimes",
        "cluster_split": {
            "threshold": round(thresh, 2),
            "n_high_s_sol": len(hi_fols),
            "n_low_s_sol": len(lo_fols),
            "high_folios": [x["folio"] for x in hi_fols],
            "hands": dict(hands),
        },
        "recto_vs_verso": {
            "high_R": hi_r, "high_V": hi_v, "low_R": lo_r, "low_V": lo_v,
            "fisher_or": round(float(or_rv), 2) if np.isfinite(or_rv) else None,
            "fisher_p": round(float(p_rv_fish), 4),
            "recto_mean_s_sol": round(float(np.mean(r_vals)), 2),
            "verso_mean_s_sol": round(float(np.mean(v_vals)), 2),
            "mw_p": round(p_rv_mw, 4),
        },
        "domain_vocab_correlations": {
            "pharma_lf_r": round(float(r_lf), 4), "pharma_lf_p": round(float(p_lf), 4),
            "herbalA_spec_r": round(float(r_ha), 4), "herbalA_spec_p": round(float(p_ha), 4),
            "balneo_spec_r": round(float(r_bal), 4), "balneo_spec_p": round(float(p_bal), 4),
        },
        "top_pos_stems": stem_corrs[:5],
        "top_neg_stems": stem_corrs[-5:],
    }
    out_p = ROOT / "results/exp803_dissecting_bimodal_stars_25folios_two_regimes.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp803()
