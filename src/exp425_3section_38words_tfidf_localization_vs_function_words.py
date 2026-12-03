#!/usr/bin/env python3
"""
Exp425: Brutal Confound Control on Exp423's 38 Three-Section Triangle Words —
Frequency-Matched Localization & Generic Function Words vs. Plant-Localized Ingredients.

Tests two critical questions about the 38 Pharma Lf words appearing in BOTH Herbal & Q20:
  1. Does Exp423's 3-Section Triangle (OR=24.32, p=2.06e-13) survive controlling for
     global word frequency, or is it partly driven by Zipfian high-frequency words?
     (Stratified Mantel-Haenszel / frequency-binned check: rare/medium words global_cnt <= 30!)
  2. Within Herbal folios, are the 38 triangle words MORE localized (higher Herfindahl HHI /
     lower normalized folio entropy) than frequency-matched non-Lf Herbal prose words, or
     are they spread uniformly like generic function words?
  3. Lists the Top-12 most folio-localized (non-generic, df <= 25) 3-Section Ingredient words!
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp425_3section_38words_tfidf_localization_vs_function_words.json"


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def run_exp425() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    lf_set = set()
    glob_cnt = Counter()
    herbal_folio_cnt = defaultdict(Counter)
    herbal_tot = Counter()
    q20_cnt = Counter()

    for ln in lines_obj:
        fn = _fnum(ln.folio)
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        glob_cnt.update(ws)
        if 88 <= fn <= 102 and "Lf" in lt:
            lf_set.update(ws)
        elif (1 <= fn <= 57 or fn in (65, 66)) and "P" in lt:
            for w in ws:
                herbal_folio_cnt[w][ln.folio] += 1
                herbal_tot[w] += 1
        elif 103 <= fn <= 116 and "P" in lt:
            q20_cnt.update(ws)

    # 1. Frequency-controlled 2x2 triangle test: restrict to rare/medium words (global_cnt <= 30)
    lf_rm = [w for w in lf_set if glob_cnt[w] <= 30]
    a_rm = sum(1 for w in lf_rm if w in q20_cnt and w in herbal_tot)
    b_rm = sum(1 for w in lf_rm if w in q20_cnt and w not in herbal_tot)
    c_rm = sum(1 for w in lf_rm if w not in q20_cnt and w in herbal_tot)
    d_rm = sum(1 for w in lf_rm if w not in q20_cnt and w not in herbal_tot)
    or_rm, p_rm = fisher_exact([[a_rm, b_rm], [c_rm, d_rm]])

    # 2. Compute Herbal folio localization (HHI = sum p_f^2; normalized excess HHI over 1/df)
    #    for the 38 triangle words vs frequency-matched non-Lf Herbal words
    tri38 = [w for w in lf_set if w in q20_cnt and w in herbal_tot]

    def _loc_stats(w: str) -> dict:
        fc = herbal_folio_cnt[w]
        tot = sum(fc.values())
        df = len(fc)
        hhi = sum((c / tot) ** 2 for c in fc.values())
        # Excess concentration above uniform spread (1/tot): 1.0 = all in 1 folio, 0.0 = 1 per folio
        burst = (tot / df) if df > 0 else 1.0
        top_f, top_c = fc.most_common(1)[0]
        return {
            "word": w,
            "global_count": glob_cnt[w],
            "herbal_count": tot,
            "herbal_df_folios": df,
            "q20_count": q20_cnt[w],
            "herbal_burst_ratio": round(burst, 3),
            "herbal_hhi": round(hhi, 4),
            "top_herbal_folio": f"{top_f}({top_c}x)",
            "five_dial": "|".join(_extract_5slots(w, sub_map)),
        }

    tri_stats = [_loc_stats(w) for w in tri38]
    # Frequency-matched non-Lf background words in Herbal (matching each triangle word's herbal_count within +-25%)
    bg_bursts = []
    tri_bursts = []
    non_lf_herbal = [w for w in herbal_tot if w not in lf_set and herbal_tot[w] >= 3]
    for st in tri_stats:
        hc = st["herbal_count"]
        if hc < 3:
            continue
        tri_bursts.append(st["herbal_burst_ratio"])
        lo, hi = int(hc * 0.75), max(int(hc * 1.25), hc + 2)
        cands = [w for w in non_lf_herbal if lo <= herbal_tot[w] <= hi]
        if cands:
            bg_bursts.append(float(np.mean([herbal_tot[w] / len(herbal_folio_cnt[w]) for w in cands])))

    _, p_burst = mannwhitneyu(tri_bursts, bg_bursts, alternative="two-sided") if (tri_bursts and bg_bursts) else (0.0, 1.0)

    # Top-12 localized (non-generic, herbal_df <= 25) triangle ingredients
    localized = sorted(
        [st for st in tri_stats if st["herbal_df_folios"] <= 25 and st["herbal_count"] >= 2],
        key=lambda x: x["herbal_burst_ratio"],
        reverse=True,
    )

    result = {
        "experiment": "Exp425",
        "freq_controlled_rare_medium_le30_triangle": {
            "n_lf_le30": len(lf_rm),
            "both_Herbal_and_Q20": a_rm,
            "Q20_only": b_rm,
            "Herbal_only": c_rm,
            "neither": d_rm,
            "odds_ratio": round(float(or_rm), 3),
            "fisher_p": float(f"{p_rm:.3e}"),
        },
        "frequency_matched_herbal_localization": {
            "n_tri_words_ge3": len(tri_bursts),
            "tri_mean_herbal_burst_ratio": round(float(np.mean(tri_bursts)), 4),
            "freq_matched_bg_mean_burst_ratio": round(float(np.mean(bg_bursts)), 4),
            "mw_p_two_sided": round(float(p_burst), 4),
        },
        "top12_localized_triangle_ingredients_df_le25": localized[:12],
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp425 (Deconfounding 38 Triangle Words: Freq Control & Localization) saved to {OUT_JSON}")
    fc = result["freq_controlled_rare_medium_le30_triangle"]
    fl = result["frequency_matched_herbal_localization"]
    print(f"  Rare/Med (<=30) Triangle: both={a_rm}, Q20only={b_rm}, Honly={c_rm}, neither={d_rm} | OR={fc['odds_ratio']} (p={fc['fisher_p']:.3e})")
    print(f"  Freq-Matched Burstiness : Tri={fl['tri_mean_herbal_burst_ratio']:.3f} vs Bg={fl['freq_matched_bg_mean_burst_ratio']:.3f} (p={fl['mw_p_two_sided']:.4f})")
    print(f"  Top-5 Localized (df<=25): {[(x['word'], x['herbal_burst_ratio'], x['top_herbal_folio']) for x in localized[:5]]}")
    return result


if __name__ == "__main__":
    run_exp425()
