#!/usr/bin/env python3
"""
Exp1014 (Layer-4 Pivot Phase 3):
Anatomy of the 151 Forbidden Cells in MS 408's C4/C5 Stem x Wrapper Matrix:
Phonotactic Seam Collision vs Functional Register Exclusion.

Research Question:
  Exp1010 found 151 structural-zero forbidden cells (expected >= 5 under independence, yet observed == 0)
  inside MS 408's 30 x 25 C4/C5 Stem x Wrapper combinatorial matrix.
  Are these 151 forbidden cells purely mechanical/orthographic (e.g., identical-character collision
  at the prefix-stem or stem-suffix seam, or bare-wrapper stripping artifacts), OR do they reflect
  functional/register exclusion (e.g., C4 Moist stems forbidding Dry V:a wrappers, or C5 Dry stems
  forbidding Moist -edy/-ey wrappers)?

  We classify every cell in the 30 x 25 matrix with expected >= 5 (n_high_exp) into:
    - Forbidden (obs == 0) vs Attested (obs > 0)
  and test 4 explicit predictors via Fisher's exact test + multivariate logistic breakdown:
    P1. Identical-char seam collision (pref[-1] == stem[0] or stem[-1] == suf[0])
    P2. Stripping-ambiguity / prefix-absorption (stem starts with an R1 prefix or ends with R3 suffix)
    P3. Functional C4/C5 x Moist/Dry Wrapper Polarity Mismatch (C4 + Dry-wrapper or C5 + Moist-wrapper)
    P4. Residual unexplained forbidden cells (neither phonotactic nor polarity mismatch!)
  Zero historical plaintext words are claimed.
"""
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings


def run_exp1014() -> dict:
    print("=== Exp1014 (Layer-4 Pivot Phase 3): Anatomy of the 151 Forbidden Cells (Phonotactic vs Functional) ===")
    r1007 = json.loads((ROOT / "results/exp1007_top50_core_and_affix_distributional_paradigm_substitution_classes.json").read_text(encoding="utf-8"))
    cls_map = {c["class_id"]: c["members"] for c in r1007["stem_paradigm_classes"]}
    c4_stems = set(cls_map["C4"])
    c5_stems = set(cls_map["C5"])
    c45_list = cls_map["C4"] + cls_map["C5"]

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    # Count all (stem, wrapper) pairs in prose
    wrap_counts = Counter()
    pairs = []
    # Also compute each wrapper's global C4 vs C5 affinity (to classify Moist vs Dry wrappers)
    wrap_c4 = Counter()
    wrap_c5 = Counter()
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
            if st in c4_stems or st in c5_stems:
                pairs.append((st, wr))
                if st in c4_stems:
                    wrap_c4[wr] += 1
                else:
                    wrap_c5[wr] += 1

    top25_w = [w for w, _ in wrap_counts.most_common(25)]
    s_idx = {s: i for i, s in enumerate(c45_list)}
    w_idx = {w: j for j, w in enumerate(top25_w)}

    mat = np.zeros((len(c45_list), 25), dtype=int)
    for st, wr in pairs:
        if st in s_idx and wr in w_idx:
            mat[s_idx[st], w_idx[wr]] += 1

    n_tok = int(mat.sum())
    exp_mat = np.outer(mat.sum(axis=1), mat.sum(axis=0)) / max(n_tok, 1)

    # Classify each wrapper as Moist (C4-leaning: C4 share > global C4 share 25.8%) or Dry (C5-leaning)
    global_c4_rate = mat[: len(c4_stems)].sum() / max(1, n_tok)
    wrap_pol = {}
    for w in top25_w:
        c4n, c5n = wrap_c4[w], wrap_c5[w]
        rate = c4n / max(1, c4n + c5n)
        wrap_pol[w] = "Moist" if rate >= global_c4_rate + 0.05 else ("Dry" if rate <= global_c4_rate - 0.05 else "Neutral")

    # Also build global prose character-bigram matrix to detect rare/forbidden surface char bigrams at seams
    char_bg = Counter()
    char_u = Counter()
    for w in all_p_ws:
        for ch in w:
            char_u[ch] += 1
        for i in range(len(w) - 1):
            char_bg[(w[i], w[i + 1])] += 1
    tot_bg = sum(char_bg.values())
    tot_u = sum(char_u.values())

    def seam_char_forbidden(pref: str, st: str, suf: str) -> tuple[bool, bool, bool]:
        # 1. Identical char collision at boundary
        same_ch = (bool(pref) and pref[-1] == st[0]) or (bool(suf) and st[-1] == suf[0])
        # 2. Rare/forbidden char bigram on seam (obs < 5 in entire 37k-word corpus, excluding identical char)
        rare_bg = False
        if pref and char_bg[(pref[-1], st[0])] < 5:
            rare_bg = True
        if suf and char_bg[(st[-1], suf[0])] < 5:
            rare_bg = True
        # 3. Stripping ambiguity: if we re-strip (pref + st + suf), does it recover (pref, st, suf)?
        cand_word = pref + st + suf
        rp, rrem, rs = strip_with_rings(cand_word, r1_s, r3_s)
        rst = rrem if rrem else cand_word
        strip_ambig = (rp != pref) or (rst != st) or (rs != suf)
        return same_ch, rare_bg, strip_ambig

    cells = []
    for i, st in enumerate(c45_list):
        st_cls = "C4" if st in c4_stems else "C5"
        st_pol = "Moist" if st_cls == "C4" else "Dry"
        for j, wr in enumerate(top25_w):
            if exp_mat[i, j] < 5.0:
                continue
            pref, suf = wr.split("|")
            same_ch, rare_bg, strip_ambig = seam_char_forbidden(pref, st, suf)
            pol_mismatch = (wrap_pol[wr] != "Neutral") and (wrap_pol[wr] != st_pol)
            is_forb = int(mat[i, j] == 0)
            cells.append({
                "stem": st, "class": st_cls, "wrapper": wr,
                "obs": int(mat[i, j]), "exp": round(float(exp_mat[i, j]), 1),
                "forbidden": is_forb,
                "same_char_collision": int(same_ch),
                "rare_char_bigram": int(rare_bg),
                "strip_ambiguity": int(strip_ambig),
                "polarity_mismatch": int(pol_mismatch),
            })

    forb_cells = [c for c in cells if c["forbidden"] == 1]
    att_cells = [c for c in cells if c["forbidden"] == 0]
    n_forb = len(forb_cells)
    n_att = len(att_cells)

    def test_pred(key: str) -> dict:
        f_yes = sum(c[key] for c in forb_cells)
        a_yes = sum(c[key] for c in att_cells)
        orr, pv = fisher_exact([[f_yes, n_forb - f_yes], [a_yes, n_att - a_yes]])
        return {
            "forb_pct": round(100.0 * f_yes / max(1, n_forb), 1),
            "att_pct": round(100.0 * a_yes / max(1, n_att), 1),
            "forb_n": f_yes,
            "att_n": a_yes,
            "or": round(float(orr), 2) if not math.isinf(orr) else 999.0,
            "fisher_p": float(f"{pv:.3e}"),
        }

    preds = {
        "P1_strip_ambiguity": test_pred("strip_ambiguity"),
        "P2_rare_char_bigram": test_pred("rare_char_bigram"),
        "P3_same_char_collision": test_pred("same_char_collision"),
        "P4_polarity_mismatch": test_pred("polarity_mismatch"),
    }

    # Waterfall breakdown of the 151 forbidden cells
    cat_strip = sum(1 for c in forb_cells if c["strip_ambiguity"])
    cat_phon = sum(1 for c in forb_cells if not c["strip_ambiguity"] and (c["rare_char_bigram"] or c["same_char_collision"]))
    cat_pol = sum(1 for c in forb_cells if not c["strip_ambiguity"] and not c["rare_char_bigram"] and not c["same_char_collision"] and c["polarity_mismatch"])
    cat_resid = n_forb - cat_strip - cat_phon - cat_pol

    # Strictly clean non-ambiguous cells: test polarity mismatch AFTER removing all strip_ambiguity & phonotactic cells!
    clean_forb = [c for c in forb_cells if not c["strip_ambiguity"] and not c["rare_char_bigram"] and not c["same_char_collision"]]
    clean_att = [c for c in att_cells if not c["strip_ambiguity"] and not c["rare_char_bigram"] and not c["same_char_collision"]]
    cf_pol = sum(c["polarity_mismatch"] for c in clean_forb)
    ca_pol = sum(c["polarity_mismatch"] for c in clean_att)
    or_clean_pol, p_clean_pol = fisher_exact([[cf_pol, len(clean_forb) - cf_pol], [ca_pol, len(clean_att) - ca_pol]])

    print(f"  High-Expected Cells (exp>=5): total={len(cells)} | Forbidden={n_forb} | Attested={n_att}")
    for k, d in preds.items():
        print(f"    {k:24s}: Forb={d['forb_pct']:5.1f}% ({d['forb_n']:3d}) vs Att={d['att_pct']:5.1f}% ({d['att_n']:3d}) | OR={d['or']:6.2f} | p={d['fisher_p']:.2e}")
    print(f"  Waterfall of {n_forb} Forbidden Cells:")
    print(f"    1. Stripping Ambiguity (greedy ring re-parse): {cat_strip:3d} ({100*cat_strip/n_forb:4.1f}%)")
    print(f"    2. Pure Phonotactic (rare/same char seam)    : {cat_phon:3d} ({100*cat_phon/n_forb:4.1f}%)")
    print(f"    3. Pure Functional Polarity Mismatch (Moist/Dry): {cat_pol:3d} ({100*cat_pol/n_forb:4.1f}%)")
    print(f"    4. Residual Lexicalized Gaps                 : {cat_resid:3d} ({100*cat_resid/n_forb:4.1f}%)")
    print(
        f"  Clean Non-Phonotactic Polarity Test (Forb n={len(clean_forb)} vs Att n={len(clean_att)}): "
        f"Forb={100*cf_pol/max(1,len(clean_forb)):.1f}% vs Att={100*ca_pol/max(1,len(clean_att)):.1f}% "
        f"(OR={or_clean_pol:.2f}, p={p_clean_pol:.3e})"
    )

    out = {
        "experiment": "Exp1014_C4_C5_151_Forbidden_Cells_Phonotactic_vs_Functional_Audit",
        "n_high_exp_cells": len(cells),
        "n_forbidden": n_forb,
        "n_attested": n_att,
        "predictors": preds,
        "waterfall_breakdown": {
            "strip_ambiguity_n": cat_strip,
            "strip_ambiguity_pct": round(100.0 * cat_strip / max(1, n_forb), 1),
            "phonotactic_only_n": cat_phon,
            "phonotactic_only_pct": round(100.0 * cat_phon / max(1, n_forb), 1),
            "functional_polarity_only_n": cat_pol,
            "functional_polarity_only_pct": round(100.0 * cat_pol / max(1, n_forb), 1),
            "residual_lexicalized_n": cat_resid,
            "residual_lexicalized_pct": round(100.0 * cat_resid / max(1, n_forb), 1),
        },
        "clean_non_phonotactic_polarity_test": {
            "clean_forb_n": len(clean_forb),
            "clean_att_n": len(clean_att),
            "forb_mismatch_pct": round(100.0 * cf_pol / max(1, len(clean_forb)), 1),
            "att_mismatch_pct": round(100.0 * ca_pol / max(1, len(clean_att)), 1),
            "or": round(float(or_clean_pol), 3),
            "fisher_p": float(f"{p_clean_pol:.3e}"),
        },
        "top_clean_forbidden_examples": [c for c in clean_forb if c["polarity_mismatch"]][:8],
        "plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp1014_c4_c5_151_forbidden_cells_phonotactic_vs_functional_constraint_audit.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    return out


if __name__ == "__main__":
    run_exp1014()
