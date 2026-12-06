#!/usr/bin/env python3
"""
Exp665 (堅実1・W4): Same-Base-Word Showdown — Continuing `-m` vs Enclitic `-y` at Line-Final `W_last`
=====================================================================================================
Exp661 & Exp662 established TWO universal line-closing mechanisms in MS 408:
  - `-m/-g`: Continuing-line-specific (2.01x vs Para-Final), suppresses next-line `W_0 P:qo` (8.05%).
  - Pure `-y_bare`: Equal on Continuing vs Para-Final (p=0.20 NULL), neutral on next-line `W_0 P:qo`
    (15.67%), and collapses 67.9% into interior words via a 6.03x surge on complete `-l/-r/-n` words
    (`ar->ary 88.9%`, `ol->oly 69.6%`, `al->aly`, `dal->daly`).

Here we directly pit `W_last -m` against `W_last pure -y_bare` to uncover their exact division of labor:
  1. Pre-Suffix Character (`w[-2]`) Complementary Distribution (`W_last -m` vs `W_last pure -y_bare`):
     Does `-m` REPLACE a final `-l/-r/-n` (leaving a VOWEL `a/i/o` immediately before `-m`: `am, iim, om`)
     while enclitic `-y` APPENDS AFTER `-l/-r/-n` (leaving a CONSONANT `l/r/n` before `-y`: `ly, ry, ny`)?
     Tested on full corpus + blind Odd / Even folio splits!
  2. Dialect (Currier A vs B) & Section Split: Do Currier A and Currier B favor different closers?
  3. Direct Same-Root Triple Comparison (`X` vs `X[:-1]+'m'` vs `X+'y'` for `-l/-r/-n` words `X`, e.g.,
     `ar/am/ary`, `al/am/aly`, `ol/om/oly`, `daiin/daiim/daiiny`, `okal/okam/okaly`, `otar/otam/otary`):
     Comparing Continuing-line vs Para-Final preference and next-line `W_0 P:qo` directly on matched roots!
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import chi2_contingency, fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff


def is_ybare(w: str) -> bool:
    if not w.endswith("y"):
        return False
    if w.endswith(("edy", "eedy", "ey", "eey", "dy")):
        return False
    return True


def pre_char_class(ch: str) -> str:
    if ch in ("a", "o", "i", "e"):
        return "VOWEL_aoie"
    if ch in ("l", "r", "n"):
        return "LIQ_NAS_lrn"
    if ch in ("k", "t"):
        return "GALLOWS_kt"
    return "OTHER"


def folio_num(fol: str) -> int:
    m = re.match(r"f(\d+)", fol)
    return int(m.group(1)) if m else 0


def run_exp665() -> dict:
    print("=" * 72)
    print("EXP 665: CONTINUING -m VS ENCLITIC -y_bare COMPLEMENTARY DISTRIBUTION")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Group prose lines by folio to detect continuing vs para-final & next-line W_0 P:qo
    prose_by_fol = defaultdict(list)
    for ln in lines:
        if ln.locus_class == "P" and len(ln.tokens) >= 2:
            prose_by_fol[ln.folio].append(ln)

    pre_m = Counter()
    pre_y = Counter()
    pre_m_odd, pre_y_odd = Counter(), Counter()
    pre_m_ev, pre_y_ev = Counter(), Counter()
    pre_ch_m, pre_ch_y = Counter(), Counter()

    dial_cnt = defaultdict(Counter)  # dial -> {m, y_bare_lrn, y_bare_other}
    sec_cnt = defaultdict(Counter)

    # Matched -l/-r/-n enclitic vs vowel-m continuing / next-qo comparison
    # Track: (closer_type) -> [cont_hits, pfin_hits, next_qo_hits, next_qo_tot]
    beh = defaultdict(lambda: [0, 0, 0, 0])

    # Specific famous triples: base X ending in l/r/n -> X[:-1]+'m' vs X+'y'
    wl_counts = Counter()
    int_counts = Counter()

    for fol, flines in sorted(prose_by_fol.items()):
        fm = fmeta.get(fol, {})
        dial = fm.get("L", "?")
        sec = fm.get("I", "?")
        sec_key = f"H_{dial}" if (sec == "H" and dial in ("A", "B")) else sec
        is_odd = (folio_num(fol) % 2 == 1)

        for i, ln in enumerate(flines):
            ws = [t.word for t in ln.tokens]
            for w in ws[:-1]:
                int_counts[w] += 1
            wlast = ws[-1]
            wl_counts[wlast] += 1

            # Determine if continuing line (next line exists and is NOT a new paragraph @P0)
            has_next = (i + 1 < len(flines))
            next_is_cont = has_next and not flines[i + 1].is_para_start_line
            next_w0_qo = (next_is_cont and flines[i + 1].tokens[0].word.startswith("qo"))

            if len(wlast) < 3:
                continue
            ch2 = wlast[-2]
            cls2 = pre_char_class(ch2)

            if wlast.endswith("m"):
                pre_m[cls2] += 1
                pre_ch_m[ch2] += 1
                (pre_m_odd if is_odd else pre_m_ev)[cls2] += 1
                dial_cnt[dial]["m"] += 1
                sec_cnt[sec_key]["m"] += 1
                b = beh["m_all"]
                b[0 if next_is_cont else 1] += 1
                if next_is_cont and dial == "B":
                    b[2] += int(next_w0_qo)
                    b[3] += 1
            elif is_ybare(wlast):
                pre_y[cls2] += 1
                pre_ch_y[ch2] += 1
                (pre_y_odd if is_odd else pre_y_ev)[cls2] += 1
                sub_k = "y_lrn" if cls2 == "LIQ_NAS_lrn" else "y_other"
                dial_cnt[dial][sub_k] += 1
                sec_cnt[sec_key][sub_k] += 1
                for bk in ("y_all", sub_k):
                    b = beh[bk]
                    b[0 if next_is_cont else 1] += 1
                    if next_is_cont and dial == "B":
                        b[2] += int(next_w0_qo)
                        b[3] += 1

    # 1. Pre-Suffix Phonological Complementary Distribution
    classes = ["VOWEL_aoie", "LIQ_NAS_lrn", "GALLOWS_kt", "OTHER"]
    mat = [[pre_m[c] for c in classes], [pre_y[c] for c in classes]]
    chi2_c, p_c, _, _ = chi2_contingency(mat)
    n_tot = sum(sum(r) for r in mat)
    v_c = float(np.sqrt(chi2_c / max(1, n_tot)))

    nm, ny = sum(pre_m.values()), sum(pre_y.values())
    or_vow, p_vow = fisher_exact([[pre_m["VOWEL_aoie"], nm - pre_m["VOWEL_aoie"]], [pre_y["VOWEL_aoie"], ny - pre_y["VOWEL_aoie"]]])
    or_lrn, p_lrn = fisher_exact([[pre_y["LIQ_NAS_lrn"], ny - pre_y["LIQ_NAS_lrn"]], [pre_m["LIQ_NAS_lrn"], nm - pre_m["LIQ_NAS_lrn"]]])

    # Odd / Even replication of vowel-before-m vs lrn-before-y
    nm_o, ny_o = sum(pre_m_odd.values()), sum(pre_y_odd.values())
    nm_e, ny_e = sum(pre_m_ev.values()), sum(pre_y_ev.values())
    or_vow_o, p_vow_o = fisher_exact([[pre_m_odd["VOWEL_aoie"], nm_o - pre_m_odd["VOWEL_aoie"]], [pre_y_odd["VOWEL_aoie"], ny_o - pre_y_odd["VOWEL_aoie"]]])
    or_vow_e, p_vow_e = fisher_exact([[pre_m_ev["VOWEL_aoie"], nm_e - pre_m_ev["VOWEL_aoie"]], [pre_y_ev["VOWEL_aoie"], ny_e - pre_y_ev["VOWEL_aoie"]]])

    print(f"  [1] Pre-Suffix Phonological Split (W_last -m n={nm} vs W_last pure -y_bare n={ny}):")
    print(f"      4x2 chi2={chi2_c:.2f}, p={p_c:.3e}, Cramer's V={v_c:.4f}")
    for c in classes:
        print(f"        {c:14s}: before -m = {100.0*pre_m[c]/nm:5.2f}% ({pre_m[c]:3d}) | before -y_bare = {100.0*pre_y[c]/ny:5.2f}% ({pre_y[c]:3d})")
    print(f"      Vowel before -m vs -y : OR={or_vow:.2f}, p={p_vow:.3e} | Odd OR={or_vow_o:.2f} (p={p_vow_o:.2e}) | Even OR={or_vow_e:.2f} (p={p_vow_e:.2e})")
    print(f"      -l/-r/-n before -y vs -m: OR={or_lrn:.2f}, p={p_lrn:.3e}")
    print(f"      Top chars before -m     : {pre_ch_m.most_common(6)}")
    print(f"      Top chars before -y_bare: {pre_ch_y.most_common(6)}")

    # 2. Currier A vs Currier B Split
    da, db = dial_cnt["A"], dial_cnt["B"]
    or_ab, p_ab = fisher_exact([[da["y_lrn"], da["m"]], [db["y_lrn"], db["m"]]])
    print(f"\n  [2] Dialect Split (Currier A vs Currier B):")
    print(f"      Currier A: -m={da['m']} ({100.0*da['m']/max(1,da['m']+da['y_lrn']):.1f}%) vs enclitic -l/-r/-n+y={da['y_lrn']} ({100.0*da['y_lrn']/max(1,da['m']+da['y_lrn']):.1f}%)")
    print(f"      Currier B: -m={db['m']} ({100.0*db['m']/max(1,db['m']+db['y_lrn']):.1f}%) vs enclitic -l/-r/-n+y={db['y_lrn']} ({100.0*db['y_lrn']/max(1,db['m']+db['y_lrn']):.1f}%) | OR={or_ab:.3f}, p={p_ab:.3e}")

    # 3. Direct Behavioral Comparison: `-m` vs `enclitic -l/-r/-n+y` vs `other -y_bare`
    beh_out = {}
    print("\n  [3] Continuing-Line % & Next-Line W_0 P:qo % (Currier B):")
    for k in ("m_all", "y_lrn", "y_other"):
        c_h, pf_h, qo_h, qo_n = beh[k]
        cont_pct = 100.0 * c_h / max(1, c_h + pf_h)
        qo_pct = 100.0 * qo_h / max(1, qo_n)
        beh_out[k] = {
            "cont_n": c_h, "pfin_n": pf_h, "cont_pct": round(cont_pct, 2),
            "next_qo_hits": qo_h, "next_qo_tot": qo_n, "next_qo_pct": round(qo_pct, 2),
        }
        print(f"      {k:10s}: Continuing={cont_pct:5.2f}% ({c_h}/{c_h+pf_h}) | Next W_0 P:qo={qo_pct:5.2f}% ({qo_h}/{qo_n})")

    or_cont_my, p_cont_my = fisher_exact([
        [beh["m_all"][0], beh["m_all"][1]],
        [beh["y_lrn"][0], beh["y_lrn"][1]],
    ])
    or_qo_my, p_qo_my = fisher_exact([
        [beh["y_lrn"][2], beh["y_lrn"][3] - beh["y_lrn"][2]],
        [beh["m_all"][2], beh["m_all"][3] - beh["m_all"][2]],
    ])
    print(f"      -m vs enclitic -l/-r/-n+y: Continuing OR={or_cont_my:.3f} (p={p_cont_my:.3e}) | Next qo- OR={or_qo_my:.3f} (p={p_qo_my:.3e})")

    # 4. Famous Same-Base Triples (X vs X[:-1]+'m' vs X+'y')
    triples = []
    for base in ["ar", "al", "ol", "or", "dar", "dal", "okal", "otal", "okar", "otar", "daiin", "qokal", "qokar", "chol", "chor", "shol", "shor", "sor", "sol", "aiin"]:
        wm = base[:-1] + "m"
        wy = base + "y"
        triples.append({
            "base": base, "base_wl": wl_counts[base], "base_int": int_counts[base],
            "m_form": wm, "m_wl": wl_counts[wm], "m_int": int_counts[wm],
            "y_form": wy, "y_wl": wl_counts[wy], "y_int": int_counts[wy],
        })

    out = {
        "experiment": "Exp665: Same-Base-Word Showdown — Continuing -m vs Enclitic -y_bare Complementary Distribution",
        "phonological_complementary_distribution": {
            "n_m": nm, "n_ybare": ny,
            "chi2": round(float(chi2_c), 2), "p": float(f"{p_c:.4g}"), "cramers_v": round(v_c, 4),
            "by_class": {
                c: {
                    "m_n": pre_m[c], "m_pct": round(100.0 * pre_m[c] / max(1, nm), 2),
                    "y_n": pre_y[c], "y_pct": round(100.0 * pre_y[c] / max(1, ny), 2),
                } for c in classes
            },
            "vowel_before_m_or": round(float(or_vow), 2), "vowel_before_m_p": float(f"{p_vow:.4g}"),
            "vowel_before_m_odd_or": round(float(or_vow_o), 2), "vowel_before_m_odd_p": float(f"{p_vow_o:.4g}"),
            "vowel_before_m_even_or": round(float(or_vow_e), 2), "vowel_before_m_even_p": float(f"{p_vow_e:.4g}"),
            "lrn_before_y_or": round(float(or_lrn), 2), "lrn_before_y_p": float(f"{p_lrn:.4g}"),
            "top_pre_m_chars": pre_ch_m.most_common(8),
            "top_pre_y_chars": pre_ch_y.most_common(8),
        },
        "dialect_split": {
            "currier_A": dict(da), "currier_B": dict(db),
            "A_vs_B_enclitic_y_over_m_or": round(float(or_ab), 3), "p": float(f"{p_ab:.4g}"),
        },
        "behavioral_comparison": {
            "by_closer": beh_out,
            "m_vs_ylrn_continuing": {"or": round(float(or_cont_my), 3), "p": float(f"{p_cont_my:.4g}")},
            "ylrn_vs_m_next_qo": {"or": round(float(or_qo_my), 3), "p": float(f"{p_qo_my:.4g}")},
        },
        "same_base_triples": triples,
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp665_continuing_m_vs_enclitic_ybare_complementary_distribution.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp665()
