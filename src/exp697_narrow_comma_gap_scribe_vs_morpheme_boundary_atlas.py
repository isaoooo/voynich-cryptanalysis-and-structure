#!/usr/bin/env python3
"""
Exp697: Scribe vs. Morpheme-Boundary Anatomy of Narrow Comma `,` Gaps Across All 5 Scribes
and Independent Takahashi (IT2a-n) Transcription
==========================================================================================
Exp693 revealed that 31.99% of BARE->BARE pairs are narrow comma `,` gaps (OR=28.35).
Are these narrow `,` gaps a handwriting quirk of specific scribes, or a cross-scribe
orthographic/morpheme-seam phenomenon?

We test 3 concrete questions:
  1. Scribe & Dialect Stratification: Comma rate across Hands 1-5 and Currier A vs B.
  2. Exact Character-Seam Propensity `(last_char(W1), first_char(W2))`: Which exact letter
     boundaries trigger `,` vs `.`, and does that character-seam comma profile replicate
     BLIND across disjoint scribes (Hand 1 vs Hand 2 vs Hand 3, Spearman r)?
  3. Independent Cross-Transcriber Verification (`ZL3b-n` `,` vs `IT2a-n` fused-as-1-word):
     For `BARE,BARE` vs `Aff,Aff` comma pairs in ZL3b-n, how often does Takahashi's
     independent `IT2a-n.txt` transcribe the exact fused string `w1+w2` as ONE single word?
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import chi2_contingency, fisher_exact, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp689_4channel_affix_length_coupling_and_top_drivers import split_morph
from exp695_comma_fusion_and_it2a_adj_len_r_survival_test import parse_zl_with_seps


def run_exp697() -> dict:
    zl_parsed = parse_zl_with_seps(ROOT / "data/ZL3b-n.txt")
    _, _, folio_meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Load IT2a-n vocabulary per folio for independent single-word fusion verification!
    it_lines, _, _ = parse_ivtff(str(ROOT / "data/transcriptions/IT2a-n.txt"), exclude_uncertain=True)
    it_folio_words = defaultdict(set)
    for ln in it_lines:
        if ln.locus_class == "P":
            for t in ln.tokens:
                it_folio_words[ln.folio].add(t.word)

    by_scribe = defaultdict(lambda: [0, 0])  # [comma, dot]
    by_dial = defaultdict(lambda: [0, 0])
    seam_all = defaultdict(lambda: [0, 0])   # (c1, c2) -> [comma, dot]
    seam_by_scr = defaultdict(lambda: defaultdict(lambda: [0, 0]))

    # Cross-transcriber fusion check on BARE,BARE vs Aff,Aff vs ClearDot
    it_check = {
        "BARE_comma_BARE": [0, 0],  # [fused_in_IT_same_folio, total]
        "Aff_comma_Aff": [0, 0],
        "All_comma": [0, 0],
        "All_clear_dot": [0, 0],
    }

    for fol, toks, seps in zl_parsed:
        scr = folio_meta.get(fol, {}).get("H", "?")
        dial = folio_meta.get(fol, {}).get("L", "?")
        it_ws = it_folio_words.get(fol, set())
        for j, sep in enumerate(seps):
            w1, w2 = toks[j], toks[j + 1]
            is_c = 1 if sep == "," else 0
            if scr in ("1", "2", "3", "4", "5"):
                by_scribe[f"Hand_{scr}"][0 if is_c else 1] += 1
            if dial in ("A", "B"):
                by_dial[dial][0 if is_c else 1] += 1
            key = (w1[-1], w2[0])
            seam_all[key][0 if is_c else 1] += 1
            if scr in ("1", "2", "3"):
                seam_by_scr[f"Hand_{scr}"][key][0 if is_c else 1] += 1

            if it_ws:
                fused_in_it = (w1 + w2) in it_ws
                if is_c:
                    it_check["All_comma"][1] += 1
                    if fused_in_it:
                        it_check["All_comma"][0] += 1
                    _, _, sf1 = split_morph(w1)
                    pr2, _, _ = split_morph(w2)
                    if sf1 == "" and pr2 == "":
                        it_check["BARE_comma_BARE"][1] += 1
                        if fused_in_it:
                            it_check["BARE_comma_BARE"][0] += 1
                    elif sf1 != "" and pr2 != "":
                        it_check["Aff_comma_Aff"][1] += 1
                        if fused_in_it:
                            it_check["Aff_comma_Aff"][0] += 1
                else:
                    it_check["All_clear_dot"][1] += 1
                    if fused_in_it:
                        it_check["All_clear_dot"][0] += 1

    # 1. Scribe & Dialect chi2
    scr_keys = sorted(by_scribe.keys())
    scr_table = [[by_scribe[k][0], by_scribe[k][1]] for k in scr_keys]
    chi2_scr, p_scr, _, _ = chi2_contingency(scr_table)
    scr_rates = {k: {"comma": by_scribe[k][0], "total": sum(by_scribe[k]), "comma_pct": round(100.0 * by_scribe[k][0] / sum(by_scribe[k]), 2)} for k in scr_keys}

    dial_or, dial_p = fisher_exact([by_dial["A"], by_dial["B"]])
    dial_rates = {k: {"comma": by_dial[k][0], "total": sum(by_dial[k]), "comma_pct": round(100.0 * by_dial[k][0] / sum(by_dial[k]), 2)} for k in ("A", "B")}

    # 2. Top enriched char seams & cross-scribe replication (H1 vs H2, H1 vs H3, H2 vs H3)
    tot_c = sum(v[0] for v in seam_all.values())
    tot_d = sum(v[1] for v in seam_all.values())
    seam_ranked = []
    for (c1, c2), (cc, dd) in seam_all.items():
        if cc + dd >= 50:
            or_v, pv = fisher_exact([[cc, dd], [tot_c - cc, tot_d - dd]])
            seam_ranked.append({
                "seam": f"{c1},{c2}",
                "comma": cc,
                "total": cc + dd,
                "comma_pct": round(100.0 * cc / (cc + dd), 1),
                "or": round(float(or_v), 2),
                "p": float(f"{pv:.3e}"),
            })
    seam_ranked.sort(key=lambda x: x["comma_pct"], reverse=True)

    # Cross-scribe correlation of char-seam comma_pct on shared seams with >= 15 occ in both scribes
    xscribe = {}
    for s1, s2 in [("Hand_1", "Hand_2"), ("Hand_1", "Hand_3"), ("Hand_2", "Hand_3")]:
        v1, v2 = [], []
        for k in seam_all:
            a = seam_by_scr[s1][k]
            b = seam_by_scr[s2][k]
            if sum(a) >= 15 and sum(b) >= 15:
                v1.append(a[0] / sum(a))
                v2.append(b[0] / sum(b))
        r, p = spearmanr(v1, v2) if len(v1) >= 10 else (0.0, 1.0)
        xscribe[f"{s1}_vs_{s2}"] = {"n_shared_seams": len(v1), "spearman_r": round(float(r), 4), "p": float(f"{p:.3e}")}

    # 3. IT2a-n independent fusion rate
    it_summary = {}
    for k, (f_cnt, tot) in it_check.items():
        it_summary[k] = {"fused_in_IT": f_cnt, "total": tot, "fused_pct": round(100.0 * f_cnt / max(1, tot), 2)}
    or_it_bb_vs_aa, p_it_bb_vs_aa = fisher_exact([
        [it_check["BARE_comma_BARE"][0], it_check["BARE_comma_BARE"][1] - it_check["BARE_comma_BARE"][0]],
        [it_check["Aff_comma_Aff"][0], it_check["Aff_comma_Aff"][1] - it_check["Aff_comma_Aff"][0]],
    ])
    or_it_c_vs_d, p_it_c_vs_d = fisher_exact([
        [it_check["All_comma"][0], it_check["All_comma"][1] - it_check["All_comma"][0]],
        [it_check["All_clear_dot"][0], it_check["All_clear_dot"][1] - it_check["All_clear_dot"][0]],
    ])

    out = {
        "experiment": "Exp697: Scribe vs. Morpheme-Boundary Anatomy of Narrow Comma `,` Gaps Across 5 Scribes & Independent IT2a-n",
        "scribe_stratification": {"chi2": round(float(chi2_scr), 2), "p": float(f"{p_scr:.3e}"), "by_scribe": scr_rates},
        "dialect_stratification": {"fisher_or": round(float(dial_or), 3), "p": float(f"{dial_p:.3e}"), "by_dialect": dial_rates},
        "cross_scribe_char_seam_replication": xscribe,
        "top12_comma_prone_char_seams": seam_ranked[:12],
        "it2a_independent_fusion_verification": {
            "rates": it_summary,
            "BARE_comma_vs_Aff_comma_or": round(float(or_it_bb_vs_aa), 2),
            "BARE_comma_vs_Aff_comma_p": float(f"{p_it_bb_vs_aa:.3e}"),
            "All_comma_vs_ClearDot_or": round(float(or_it_c_vs_d), 2),
            "All_comma_vs_ClearDot_p": float(f"{p_it_c_vs_d:.3e}"),
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp697_narrow_comma_gap_scribe_vs_morpheme_boundary_atlas.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=" * 96)
    print("EXP697 — SCRIBE vs. MORPHEME-BOUNDARY ANATOMY OF NARROW COMMA `,` GAPS")
    print("=" * 96)
    print("By Scribe:", {k: f"{v['comma_pct']}%" for k, v in scr_rates.items()}, f"(chi2={chi2_scr:.1f}, p={p_scr:.2e})")
    print("By Dialect:", {k: f"{v['comma_pct']}%" for k, v in dial_rates.items()}, f"(OR={dial_or:.2f}, p={dial_p:.2e})")
    print("Cross-Scribe Char-Seam Replication:", xscribe)
    print("Top-8 Comma-Prone Char Seams:", [(x["seam"], f"{x['comma_pct']}%", f"OR={x['or']}") for x in seam_ranked[:8]])
    print("IT2a-n Independent Single-Word Fusion:", {k: f"{v['fused_pct']}% ({v['fused_in_IT']}/{v['total']})" for k, v in it_summary.items()})
    print(f"  All_comma vs ClearDot OR={or_it_c_vs_d:.2f} (p={p_it_c_vs_d:.2e}) | BARE_comma vs Aff_comma OR={or_it_bb_vs_aa:.2f} (p={p_it_bb_vs_aa:.2e})")
    return out


if __name__ == "__main__":
    run_exp697()
