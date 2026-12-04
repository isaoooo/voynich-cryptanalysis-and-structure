#!/usr/bin/env python3
"""
Exp491: Exhaustive Scan of ALL Single-Character Minimal-Pair Contrasts Inside MS 408's
Dual-Peeled Core Stems — Separating Grammar Switches from Pure Lexical Letters!

Generalizes Exp488 (which found 8/8 a<->e pairs shift later p=0.0078 vs 48 k<->t pairs
NULL p=0.891) across EVERY character pair (c1, c2) with >= 6 attested minimal pairs
(both stems occurring >= 10 times in MS 408 prose).

For each contrast (c1, c2):
  1. Line-position shift: mean(pos(s1) - pos(s2)), Wilcoxon p, BH-FDR q.
  2. Herbal-A vs Balneo ratio shift: mean(frac1_HerbalA - frac1_Balneo), Wilcoxon p, BH-FDR q.
  3. Blind Odd -> Even ratio replication (Spearman r, p).
  4. Role classification: GRAMMAR_POS_SWITCH | DOMAIN_SWITCH | BOTH | PURE_LEXICAL_CONTRAST.
"""
import json
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp488_peeled_core_a_vs_e_minimal_pairs_cross_section_anatomy import _find_minimal_pairs

OUT_JSON = ROOT / "results" / "exp491_core_stem_all_char_contrasts_grammar_vs_lexical_scan.json"


def _bh_fdr(ps: list[float]) -> list[float]:
    m = len(ps)
    if m == 0:
        return []
    order = np.argsort(ps)
    qs = np.zeros(m, dtype=float)
    prev = 1.0
    for rank_rev, idx in enumerate(reversed(order)):
        rank = m - rank_rev
        q = min(prev, ps[idx] * m / rank)
        qs[idx] = q
        prev = q
    return [float(x) for x in qs]


def run_exp491() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    all_counts = Counter()
    odd_counts = Counter()
    even_counts = Counter()
    sec_counts = defaultdict(Counter)
    stem_pos = defaultdict(list)

    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if "P" not in lt or len(ws) < 3:
            continue
        fn = _fnum(ln.folio)
        sec = (
            "Herbal_A" if (ln.section == "H" and str(ln.language) == "A")
            else ("Balneo" if 75 <= fn <= 84 else ("Q20" if 103 <= fn <= 116 else "Other"))
        )
        n = len(ws)
        for j, w in enumerate(ws):
            pl = _peel(w, ROT_PREFS, CLOSE_SUFS)
            all_counts[pl] += 1
            if fn % 2 == 1:
                odd_counts[pl] += 1
            else:
                even_counts[pl] += 1
            sec_counts[sec][pl] += 1
            stem_pos[pl].append(j / (n - 1))

    # Top characters in core stems
    char_freq = Counter(ch for s, c in all_counts.items() if c >= 10 for ch in s)
    top_chars = [c for c, _ in char_freq.most_common(14)]

    rows = []
    for c1, c2 in combinations(top_chars, 2):
        pairs = _find_minimal_pairs(all_counts, c1, c2, min_cnt=10)
        if len(pairs) < 6:
            continue
        pos_diffs = np.array([float(np.mean(stem_pos[s1]) - np.mean(stem_pos[s2])) for s1, s2 in pairs])
        w_pos = wilcoxon(pos_diffs)

        odd_f, even_f = [], []
        h_f, b_f = [], []
        for s1, s2 in pairs:
            if (odd_counts[s1] + odd_counts[s2]) >= 5 and (even_counts[s1] + even_counts[s2]) >= 5:
                odd_f.append(odd_counts[s1] / (odd_counts[s1] + odd_counts[s2]))
                even_f.append(even_counts[s1] / (even_counts[s1] + even_counts[s2]))
            h1, h2 = sec_counts["Herbal_A"][s1], sec_counts["Herbal_A"][s2]
            b1, b2 = sec_counts["Balneo"][s1], sec_counts["Balneo"][s2]
            if (h1 + h2) >= 3 and (b1 + b2) >= 3:
                h_f.append(h1 / (h1 + h2))
                b_f.append(b1 / (b1 + b2))

        r_oe, p_oe = spearmanr(odd_f, even_f) if len(odd_f) >= 6 else (0.0, 1.0)
        if len(h_f) >= 6:
            hb_diff = np.array(h_f) - np.array(b_f)
            w_hb_p = float(wilcoxon(hb_diff).pvalue) if np.any(hb_diff != 0) else 1.0
            mean_hb = float(hb_diff.mean())
        else:
            w_hb_p = 1.0
            mean_hb = 0.0

        rows.append({
            "contrast": f"{c1}<->{c2}",
            "n_pairs": len(pairs),
            "mean_pos_diff": round(float(pos_diffs.mean()), 4),
            "frac_pos_gt0": round(float((pos_diffs > 0).mean()), 3),
            "pos_wilcoxon_p": float(w_pos.pvalue),
            "n_hb_pairs": len(h_f),
            "mean_herbalA_minus_balneo": round(mean_hb, 4),
            "hb_wilcoxon_p": w_hb_p,
            "odd_even_r": round(float(r_oe), 4),
            "odd_even_p": float(p_oe),
        })

    pos_qs = _bh_fdr([r["pos_wilcoxon_p"] for r in rows])
    hb_qs = _bh_fdr([r["hb_wilcoxon_p"] for r in rows])
    for r, pq, hq in zip(rows, pos_qs, hb_qs):
        r["pos_bh_fdr_q"] = round(pq, 5) if pq >= 1e-5 else float(f"{pq:.3e}")
        r["hb_bh_fdr_q"] = round(hq, 5) if hq >= 1e-5 else float(f"{hq:.3e}")
        r["pos_wilcoxon_p"] = round(r["pos_wilcoxon_p"], 6) if r["pos_wilcoxon_p"] >= 1e-6 else float(f"{r['pos_wilcoxon_p']:.3e}")
        r["hb_wilcoxon_p"] = round(r["hb_wilcoxon_p"], 6) if r["hb_wilcoxon_p"] >= 1e-6 else float(f"{r['hb_wilcoxon_p']:.3e}")
        r["odd_even_p"] = round(r["odd_even_p"], 6) if r["odd_even_p"] >= 1e-6 else float(f"{r['odd_even_p']:.3e}")
        is_pos = pq < 0.05
        is_hb = hq < 0.05
        if is_pos and is_hb:
            r["role"] = "BOTH_POS_AND_DOMAIN"
        elif is_pos:
            r["role"] = "GRAMMAR_POS_SWITCH"
        elif is_hb:
            r["role"] = "DOMAIN_SWITCH"
        else:
            r["role"] = "PURE_LEXICAL_CONTRAST"

    rows.sort(key=lambda d: d["pos_wilcoxon_p"])
    n_pos_sig = sum(1 for r in rows if r["role"] in ("GRAMMAR_POS_SWITCH", "BOTH_POS_AND_DOMAIN"))
    n_hb_sig = sum(1 for r in rows if r["role"] in ("DOMAIN_SWITCH", "BOTH_POS_AND_DOMAIN"))
    n_pure_lex = sum(1 for r in rows if r["role"] == "PURE_LEXICAL_CONTRAST")

    out = {
        "experiment": "Exp491",
        "n_contrasts_tested": len(rows),
        "summary_counts": {
            "n_grammar_pos_switches_fdr005": n_pos_sig,
            "n_domain_switches_fdr005": n_hb_sig,
            "n_pure_lexical_contrasts": n_pure_lex,
        },
        "top10_strongest_pos_switches": rows[:10],
        "pure_lexical_contrasts_sample": [r for r in rows if r["role"] == "PURE_LEXICAL_CONTRAST" and r["n_pairs"] >= 15][:10],
        "all_contrasts": rows,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp491 (Exhaustive Core Minimal-Pair Scan, {len(rows)} contrasts) saved to {OUT_JSON}")
    print(f"  Pos switches (FDR<0.05): {n_pos_sig} | Domain switches (FDR<0.05): {n_hb_sig} | Pure lexical: {n_pure_lex}")
    for r in rows[:8]:
        print(f"    {r['contrast']:6s} (n={r['n_pairs']:2d}): pos={r['mean_pos_diff']:+.4f} (p={r['pos_wilcoxon_p']}, q={r['pos_bh_fdr_q']}) | HB={r['mean_herbalA_minus_balneo']:+.3f} (q={r['hb_bh_fdr_q']}) | {r['role']}")
    return out


if __name__ == "__main__":
    run_exp491()
