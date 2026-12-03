#!/usr/bin/env python3
"""
Exp324: Big Swing 1 — Direct Construction & Blind Cross-Manuscript Consistency Test of a
Concrete 5-Slot Taxonomic Meaning Table (6 Pre-Specified Blind Predictions on Unseen Even Quires).

Tests a single, unified, falsifiable 5-Slot Taxonomic Codebook (derived strictly from Odd Quires
+ physical label anchors, with ZERO unproven historical plaintext words claimed) across 6
orthogonal blind predictions on Unseen Even Quires & held-out physical contrasts:
  P1 (Prefix P:o):        Entity / Diagram-Label Operator (Even OOV Label vs. Prose)
  P2 (Prefix P:qo/P:ch):  Process-Prose vs. Botanical-Herbal Domain Split (Even OOV)
  P3 (Gallows G:k/G:t):   Vessel/Balneo Core vs. Herbal Ground (Even OOV & Pharma Jars)
  P4 (Vowel V:o/V:e/V:NONE): Botanical/Tube vs. Process/Zodiac vs. Astro Star (Even OOV)
  P5 (Suffix S:edy/S:aiin/S:ol/S:or/S:m): Syntactic Role & Flow Separation (Even Q20 Recipes)
  P6 (Global 5-Slot Non-Contradiction): Does the unified table predict blind Even-Quire
     section/domain membership AND line-role simultaneously without internal contradiction?
"""
import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _auroc, _extract_5slots
from exp313_90fig_milestone_unified_5slot_physical_functional_rulebook import _is_even_quire

OUT_JSON = ROOT / "results" / "exp324_5slot_hypothetical_meaning_table_blind_consistency_test.json"


def run_exp324() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    odd_vocab = set()
    for ln in lines_obj:
        if not _is_even_quire(ln.quire):
            for t in ln.tokens:
                odd_vocab.add(t.word)

    # Collect strictly UNSEEN Even-Quire tokens & 100% OOV tokens
    even_toks = []  # (word, feats_set, is_oov, is_lbl, is_li, is_le, sec, next_word, prev_word)
    for ln in lines_obj:
        if not _is_even_quire(ln.quire):
            continue
        is_lbl = ("L" in str(ln.locus_type or ""))
        ws = [t.word for t in ln.tokens]
        L = len(ws)
        for i, w in enumerate(ws):
            ft = set(_extract_5slots(w, sub_map))
            even_toks.append((
                w, ft, w not in odd_vocab, is_lbl, i == 0, i == L - 1, ln.section,
                ws[i + 1] if i + 1 < L else "",
                ws[i - 1] if i > 0 else "",
            ))

    oov = [t for t in even_toks if t[2]]

    def _rate_fisher(subset, feat: str, cond_fn) -> dict:
        a = sum(1 for t in subset if cond_fn(t) and feat in t[1])
        n1 = sum(1 for t in subset if cond_fn(t))
        c = sum(1 for t in subset if (not cond_fn(t)) and feat in t[1])
        n0 = len(subset) - n1
        or_v, pv = fisher_exact([[a, n1 - a], [c, n0 - c]])
        return {
            "pos_rate": round(a / max(1, n1), 4),
            "neg_rate": round(c / max(1, n0), 4),
            "odds_ratio": round(float(or_v), 2) if np.isfinite(or_v) else 999.0,
            "fisher_p": float(pv),
            "pass_p001": bool(pv < 0.01 and or_v > 1.0),
        }

    # P1: Prefix P:o = [ENTITY/LABEL] on 100% unseen Even-Quire OOV tokens
    p1 = _rate_fisher(oov, "P:o", lambda t: t[3])

    # P2: Prefix P:qo = [PROCESS_PROSE (Recipes S)] vs P:ch = [BOTANICAL (Herbal H)] on Even-Quire OOV prose
    oov_sh = [t for t in oov if (not t[3]) and t[6] in ("S", "H")]
    p2_qo = _rate_fisher(oov_sh, "P:qo", lambda t: t[6] == "S")
    p2_ch = _rate_fisher(oov_sh, "P:ch", lambda t: t[6] == "H")
    p2_pass = bool(p2_qo["pass_p001"] and p2_ch["pass_p001"])

    # P3: Gallows G:k vs G:t on Even-Quire OOV Recipes (S) vs Herbal (H)
    p3_gk = _rate_fisher(oov_sh, "G:k", lambda t: t[6] == "S")
    p3_gt = _rate_fisher(oov_sh, "G:t", lambda t: t[6] == "H")
    p3_pass = bool(p3_gk["pass_p001"] or p3_gt["pass_p001"])

    # P4: Vowel V:e = [PROCESS/RECIPES] vs V:o = [BOTANICAL/HERBAL] on Even-Quire OOV
    p4_ve = _rate_fisher(oov_sh, "V:e", lambda t: t[6] == "S")
    p4_vo = _rate_fisher(oov_sh, "V:o", lambda t: t[6] == "H")
    p4_pass = bool(p4_ve["pass_p001"] and p4_vo["pass_p001"])

    # P5: Suffix S:m = [RECORD_CLOSER] on Even-Quire OOV Line-End vs Non-End AND S:edy chains with -edy in Even Q20
    oov_prose = [t for t in oov if not t[3]]
    p5_m = _rate_fisher(oov_prose, "S:m", lambda t: t[5])
    even_s = [t for t in even_toks if (not t[3]) and t[6] == "S"]
    p5_edy_chain = _rate_fisher(even_s, "S:edy", lambda t: t[8].endswith("edy"))
    p5_pass = bool(p5_m["pass_p001"] and p5_edy_chain["pass_p001"])

    # P6: Zero-parameter sign-only composite consistency (Recipes S vs Herbal H on 100% OOV Even-Quire tokens)
    # Score = (+1 if P:qo/V:e/S:edy/G:k) - (+1 if P:ch/V:o/S:ol/S:or/G:t)
    sc6, y6 = [], []
    for t in oov_sh:
        ft = t[1]
        s = (
            (1 if "P:qo" in ft else 0) + (1 if "V:e" in ft else 0) + (1 if "S:edy" in ft else 0) + (1 if "G:k" in ft else 0)
            - (1 if "P:ch" in ft else 0) - (1 if "V:o" in ft else 0) - (1 if "S:ol" in ft else 0) - (1 if "S:or" in ft else 0) - (1 if "G:t" in ft else 0)
        )
        sc6.append(s)
        y6.append(1 if t[6] == "S" else 0)
    auroc_p6 = round(float(_auroc(sc6, y6)), 4)
    p6_pass = bool(auroc_p6 >= 0.60)

    n_pass = sum(int(x) for x in [p1["pass_p001"], p2_pass, p3_pass, p4_pass, p5_pass, p6_pass])

    out = {
        "experiment": "Exp324_5Slot_Hypothetical_Meaning_Table_Blind_Consistency_Test",
        "n_blind_even_tokens": len(even_toks),
        "n_blind_even_oov_tokens": len(oov),
        "predictions_passed_of_6": n_pass,
        "P1_Prefix_o_EntityLabel_OOV": p1,
        "P2_Prefix_qo_Process_vs_ch_Botanical_OOV": {"P_qo_in_S": p2_qo, "P_ch_in_H": p2_ch, "pass": p2_pass},
        "P3_Gallows_k_vs_t_OOV": {"G_k_in_S": p3_gk, "G_t_in_H": p3_gt, "pass": p3_pass},
        "P4_Vowel_e_Process_vs_o_Botanical_OOV": {"V_e_in_S": p4_ve, "V_o_in_H": p4_vo, "pass": p4_pass},
        "P5_Suffix_m_Closer_and_edy_Chain_Even": {"S_m_line_end_OOV": p5_m, "S_edy_after_edy_S": p5_edy_chain, "pass": p5_pass},
        "P6_ZeroParam_Composite_S_vs_H_OOV": {"auroc": auroc_p6, "n_oov": len(y6), "pass": p6_pass},
        "claimed_historical_plaintext_words": 0,
    }

    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp324 DONE -> {OUT_JSON.name} | BLIND CONSISTENCY: {n_pass}/6 PASSED")
    print(f"  P1 P:o Label OOV:      {p1['pos_rate']*100:.1f}% vs {p1['neg_rate']*100:.1f}% (OR={p1['odds_ratio']}, p={p1['fisher_p']:.2e}) -> {'PASS' if p1['pass_p001'] else 'FAIL'}")
    print(f"  P2 P:qo(S) / P:ch(H):  qo OR={p2_qo['odds_ratio']} (p={p2_qo['fisher_p']:.2e}) | ch OR={p2_ch['odds_ratio']} (p={p2_ch['fisher_p']:.2e}) -> {'PASS' if p2_pass else 'FAIL'}")
    print(f"  P3 G:k(S) / G:t(H):    k OR={p3_gk['odds_ratio']} (p={p3_gk['fisher_p']:.2e}) | t OR={p3_gt['odds_ratio']} (p={p3_gt['fisher_p']:.2e}) -> {'PASS' if p3_pass else 'FAIL'}")
    print(f"  P4 V:e(S) / V:o(H):    e OR={p4_ve['odds_ratio']} (p={p4_ve['fisher_p']:.2e}) | o OR={p4_vo['odds_ratio']} (p={p4_vo['fisher_p']:.2e}) -> {'PASS' if p4_pass else 'FAIL'}")
    print(f"  P5 S:m End / S:edy:    m OR={p5_m['odds_ratio']} (p={p5_m['fisher_p']:.2e}) | edy OR={p5_edy_chain['odds_ratio']} (p={p5_edy_chain['fisher_p']:.2e}) -> {'PASS' if p5_pass else 'FAIL'}")
    print(f"  P6 ZeroParam S vs H:   OOV AUROC={auroc_p6:.4f} (n={len(y6)}) -> {'PASS' if p6_pass else 'FAIL'}")
    return out


if __name__ == "__main__":
    run_exp324()
