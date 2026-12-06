#!/usr/bin/env python3
"""
Exp581: Syntactic & Contextual Dissection of the Closed-Class `-in` Top-5 Function Words
(`aiin`, `daiin`, `saiin`, `kaiin`, `oiin` — 91.7% of all `-in` tokens).

Prior-check context (src/check_prior_experiments.py):
  - Attacks W4 (decoding the exact grammatical/slot roles of the closed `-in` function-word class).
  - Exp579 proved `-in` is 99.8% stem-disjoint (cos=0.002 vs 0.662, p=0.0013) from the 5 open
    suffixes, with 91.7% of tokens in 5 stems (ai-, da-, sa-, ka-, oi-) and next-qo- = 2.3%.

Tests across Currier-B/Other prose (and Herbal-A comparison):
  1. Line position (Kruskal-Wallis + pairwise), line-initial (w0), and line-final (wLast) rates
     across the 5 words (`aiin`, `daiin`, `saiin`, `kaiin`, `oiin`) + blind Odd->Even replication.
  2. Immediate Left & Right Neighbor Profiles: exact top preceding words/suffixes and following
     prefixes/suffixes for each of the 5 words (e.g., fixed bigram `or aiin` / `ol aiin` vs
     clause-starting `daiin`!).
  3. Section Distribution (`Q20`, `Balneo`, `Herbal-B`, `Herbal-A`, `Other`) chi-square test.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import chi2_contingency, kruskal, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import CLOSE_SUFS, _fnum

OUT_JSON = ROOT / "results" / "exp581_closed_class_in_top5_function_words_syntactic_dissection.json"
TOP5_WORDS = ["aiin", "daiin", "saiin", "kaiin", "oiin"]


def _suf(w: str) -> str:
    for s in CLOSE_SUFS:
        if w.endswith(s) and len(w) > len(s) + 1:
            return s
    return "other"


def _sec_grp(sec: str, lang: str) -> str:
    if sec == "S":
        return "Q20"
    if sec == "B":
        return "Balneo"
    if sec == "H" and str(lang) == "A":
        return "HerbalA"
    if sec == "H" and str(lang) == "B":
        return "HerbalB"
    return "Other"


def run_exp581() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Collect Currier-B/Other + all-section counts
    pos_by_w = defaultdict(list)
    pos_odd = defaultdict(list)
    pos_evn = defaultdict(list)
    init_by_w = defaultdict(list)
    fin_by_w = defaultdict(list)
    prev_w = defaultdict(Counter)
    next_w = defaultdict(Counter)
    prev_suf = defaultdict(Counter)
    next_suf = defaultdict(Counter)
    sec_cnt = defaultdict(Counter)

    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3:
            continue
        sec = _sec_grp(ln.section, str(ln.language))
        odd = _fnum(ln.folio) % 2 == 1
        words = [t.word for t in ln.tokens]
        L = len(words)
        for i, w in enumerate(words):
            if w not in TOP5_WORDS:
                continue
            sec_cnt[w][sec] += 1
            if sec == "HerbalA":
                continue
            p = i / max(L - 1, 1)
            pos_by_w[w].append(p)
            (pos_odd if odd else pos_evn)[w].append(p)
            init_by_w[w].append(1 if i == 0 else 0)
            fin_by_w[w].append(1 if i == L - 1 else 0)
            if i > 0:
                prev_w[w][words[i - 1]] += 1
                prev_suf[w][_suf(words[i - 1])] += 1
            if i + 1 < L:
                next_w[w][words[i + 1]] += 1
                next_suf[w][_suf(words[i + 1])] += 1

    kw_stat, kw_p = kruskal(*[pos_by_w[w] for w in TOP5_WORDS])
    r_pos_oe, p_pos_oe = spearmanr(
        [float(np.mean(pos_odd[w])) for w in TOP5_WORDS],
        [float(np.mean(pos_evn[w])) for w in TOP5_WORDS],
    )

    # Section chi-square across the 5 words x 5 sections
    secs = ["Q20", "Balneo", "HerbalB", "HerbalA", "Other"]
    mat_sec = np.array([[sec_cnt[w][s] for s in secs] for w in TOP5_WORDS], dtype=float)
    chi2_sec, p_sec, _, _ = chi2_contingency(mat_sec + 0.5)

    # Specific bigram check: `or aiin` / `ol aiin` / `ar aiin` vs `daiin`
    profiles = {}
    for w in TOP5_WORDS:
        n = len(pos_by_w[w])
        n_prev = sum(prev_w[w].values())
        or_ol_prev = prev_w[w]["or"] + prev_w[w]["ol"] + prev_w[w]["ar"] + prev_w[w]["al"]
        profiles[w] = {
            "n_currierB": n,
            "mean_pos": round(float(np.mean(pos_by_w[w])), 4),
            "odd_pos": round(float(np.mean(pos_odd[w])), 4),
            "even_pos": round(float(np.mean(pos_evn[w])), 4),
            "line_init_pct": round(100.0 * float(np.mean(init_by_w[w])), 2),
            "line_final_pct": round(100.0 * float(np.mean(fin_by_w[w])), 2),
            "prev_or_ol_ar_al_pct": round(100.0 * or_ol_prev / max(n_prev, 1), 2),
            "top4_prev_words": prev_w[w].most_common(4),
            "top4_next_words": next_w[w].most_common(4),
            "sec_counts": {s: sec_cnt[w][s] for s in secs},
        }

    # Exact Fisher test: `aiin` preceded by `or/ol/ar/al` vs `daiin` preceded by `or/ol/ar/al`
    from scipy.stats import fisher_exact
    a_prev = prev_w["aiin"]["or"] + prev_w["aiin"]["ol"] + prev_w["aiin"]["ar"] + prev_w["aiin"]["al"]
    a_tot = sum(prev_w["aiin"].values())
    d_prev = prev_w["daiin"]["or"] + prev_w["daiin"]["ol"] + prev_w["daiin"]["ar"] + prev_w["daiin"]["al"]
    d_tot = sum(prev_w["daiin"].values())
    or_ad, p_ad = fisher_exact([[a_prev, a_tot - a_prev], [d_prev, d_tot - d_prev]])

    out = {
        "experiment": "Exp581: Syntactic & Contextual Dissection of the Closed-Class -in Top-5 Function Words",
        "kruskal_line_pos_stat": round(float(kw_stat), 2),
        "kruskal_line_pos_p": float(f"{kw_p:.3e}"),
        "blind_odd_even_pos_r": round(float(r_pos_oe), 4),
        "blind_odd_even_pos_p": float(f"{p_pos_oe:.3e}"),
        "section_5x5_chi2": round(float(chi2_sec), 2),
        "section_5x5_p": float(f"{p_sec:.3e}"),
        "aiin_vs_daiin_preceded_by_or_ol_ar_al": {
            "aiin_pct": round(100.0 * a_prev / max(a_tot, 1), 2),
            "daiin_pct": round(100.0 * d_prev / max(d_tot, 1), 2),
            "fisher_or": round(float(or_ad), 3),
            "fisher_p": float(f"{p_ad:.3e}"),
        },
        "word_profiles": profiles,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp581 Top-5 -in Function Words: KW pos p={kw_p:.2e} (O->E r={r_pos_oe:+.3f}) | Sec chi2={chi2_sec:.1f} (p={p_sec:.2e})")
    print(f"  Preceded by or/ol/ar/al: aiin={out['aiin_vs_daiin_preceded_by_or_ol_ar_al']['aiin_pct']}% vs daiin={out['aiin_vs_daiin_preceded_by_or_ol_ar_al']['daiin_pct']}% (OR={or_ad:.2f}, p={p_ad:.2e})")
    for w in TOP5_WORDS:
        p = profiles[w]
        print(f"  {w:6s} (n={p['n_currierB']:3d}): pos={p['mean_pos']:.3f} (init={p['line_init_pct']:4.1f}%, fin={p['line_final_pct']:4.1f}%) | prev4={p['top4_prev_words'][:3]} | next4={p['top4_next_words'][:3]}")
    return out


if __name__ == "__main__":
    run_exp581()
