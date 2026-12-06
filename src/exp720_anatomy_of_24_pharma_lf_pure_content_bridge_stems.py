#!/usr/bin/env python3
"""
Exp720 (Solid 2): Anatomy of the 24 Pharma @Lf Pure-Content Bridge Stems (OR = 4.51)
====================================================================================
Exp718 showed 24/36 (66.7%) of Pharma @Lf pure content stems bridge BOTH Herbal-A and Q20
(OR = 4.51, p = 2.6e-5), yet 1:1 Pharma->Herbal folio matching was null (p = 0.55).
This experiment tests WHY: do those 24 bridge stems appear broadly across MANY Herbal-A
folios (like general botanical/preparation categories: root, leaf, boil, water) rather than
concentrating on 1-2 specific plant folios (like rare species names)?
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
from exp695_comma_fusion_and_it2a_adj_len_r_survival_test import parse_zl_with_seps
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section
from exp702_selective_attested_comma_fusion_sensitivity import selective_fuse
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split


def run_exp720() -> dict:
    print("=== Exp720: Anatomy of the 24 Pharma @Lf Pure-Content Bridge Stems ===")
    meta_lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_sec = {r.folio: map_section(r.section, r.language) for r in meta_lines if r.locus_class == "P"}
    zl_raw = parse_zl_with_seps(ROOT / "data/ZL3b-n.txt")
    clear_zl = {w for _, toks, seps in zl_raw for i, w in enumerate(toks) if not (i > 0 and seps[i - 1] == ",") and not (i < len(seps) and seps[i] == ",")}

    prose_cnt = Counter()
    ha_fols_of = defaultdict(set)
    q20_fols_of = defaultdict(set)
    all_fols_of = defaultdict(set)
    for fol, toks, seps in zl_raw:
        ws, _ = selective_fuse(toks, seps, clear_zl, fuse_all=False)
        sts = [ms_split(w)[0] for w in ws]
        prose_cnt.update(sts)
        s = fol_sec.get(fol, "Other")
        for st in set(sts):
            all_fols_of[st].add(fol)
            if s == "Herbal_A":
                ha_fols_of[st].add(fol)
            elif s == "Stars":
                q20_fols_of[st].add(fol)

    top30 = {w for w, _ in prose_cnt.most_common(30)}
    lf_stems = set()
    for rec in meta_lines:
        if rec.section == "P" and rec.locus_type.endswith("Lf"):
            for tok in rec.tokens:
                st = ms_split(tok.word)[0]
                if st not in top30 and len(st) >= 2:
                    lf_stems.add(st)

    univ = {w for w, c in prose_cnt.items() if w not in top30 and 2 <= c <= 50}
    lf_bridge = sorted(w for w in (lf_stems & univ) if ha_fols_of[w] and q20_fols_of[w])
    non_lf_univ = sorted(univ - lf_stems)

    # Compare Herbal-A folio breadth & total folio breadth of the 24 bridge stems vs non-Lf content stems
    b_ha_df = [len(ha_fols_of[w]) for w in lf_bridge]
    n_ha_df = [len(ha_fols_of[w]) for w in non_lf_univ]
    b_tot_df = [len(all_fols_of[w]) for w in lf_bridge]
    n_tot_df = [len(all_fols_of[w]) for w in non_lf_univ]
    b_freq = [prose_cnt[w] for w in lf_bridge]
    n_freq = [prose_cnt[w] for w in non_lf_univ]

    _, p_ha = mannwhitneyu(b_ha_df, n_ha_df, alternative="greater")
    _, p_tot = mannwhitneyu(b_tot_df, n_tot_df, alternative="greater")

    # Even among frequency-matched non-Lf stems (freq 10..50), check Herbal-A folio breadth
    non_lf_med = [w for w in non_lf_univ if prose_cnt[w] >= 10]
    b_med = [w for w in lf_bridge if prose_cnt[w] >= 10]
    _, p_ha_fm = mannwhitneyu([len(ha_fols_of[w]) for w in b_med], [len(ha_fols_of[w]) for w in non_lf_med], alternative="greater")

    details = sorted(
        [{"stem": w, "prose_n": prose_cnt[w], "herbalA_folios": len(ha_fols_of[w]), "q20_folios": len(q20_fols_of[w]), "total_folios": len(all_fols_of[w])} for w in lf_bridge],
        key=lambda x: -x["total_folios"],
    )

    print(f"  24 Pharma @Lf bridge stems: mean Herbal-A folios={np.mean(b_ha_df):.2f} vs non-Lf {np.mean(n_ha_df):.2f} (MW p={p_ha:.2e})")
    print(f"  Total folios: {np.mean(b_tot_df):.2f} vs {np.mean(n_tot_df):.2f} (MW p={p_tot:.2e}) | Freq-matched (>=10) HA folios p={p_ha_fm:.4f}")
    print(f"  Top-6 broadest bridge stems: {[(x['stem'], x['herbalA_folios'], x['q20_folios']) for x in details[:6]]}")

    out = {
        "experiment": "Exp720_Anatomy_of_24_Pharma_Lf_Pure_Content_Bridge_Stems",
        "n_bridge_stems": len(lf_bridge),
        "bridge_mean_herbalA_folios": round(float(np.mean(b_ha_df)), 2),
        "non_lf_mean_herbalA_folios": round(float(np.mean(n_ha_df)), 2),
        "mw_p_herbalA_folios": float(p_ha),
        "bridge_mean_total_folios": round(float(np.mean(b_tot_df)), 2),
        "non_lf_mean_total_folios": round(float(np.mean(n_tot_df)), 2),
        "mw_p_total_folios": float(p_tot),
        "freq_matched_ge10_ha_folios_p": float(p_ha_fm),
        "bridge_mean_freq": round(float(np.mean(b_freq)), 2),
        "non_lf_mean_freq": round(float(np.mean(n_freq)), 2),
        "all_24_bridge_stems": details,
        "summary": {
            "n_bridge_stems": len(lf_bridge),
            "bridge_mean_ha_folios": round(float(np.mean(b_ha_df)), 2),
            "non_lf_mean_ha_folios": round(float(np.mean(n_ha_df)), 2),
            "mw_p_ha_folios": float(p_ha),
            "freq_matched_ha_p": float(p_ha_fm),
        },
        "historical_plaintext_words_claimed": 0,
    }
    (ROOT / "results/exp720_anatomy_of_24_pharma_lf_pure_content_bridge_stems.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp720()
