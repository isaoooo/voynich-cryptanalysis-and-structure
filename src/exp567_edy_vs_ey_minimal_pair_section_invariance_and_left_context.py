#!/usr/bin/env python3
"""
Exp567: Section-by-Section Invariance & Left-Context (Preceding Word) Anatomy of Same-Stem -edy vs -ey Minimal Pairs.

Prior-check context (src/check_prior_experiments.py):
  - Attacks W4 (distinguishing grammatical/functional roles of -edy vs -ey).
  - Exp563 established across 24 Currier-B/Other same-stem minimal pairs (chedy/chey, shedy/shey, etc.)
    that -edy sits +0.060 later in the line (20/24 pairs, p=0.00011) and triggers +8.48pp more
    following qo- words (18/24, p=0.00109).

New Tests:
  1. Section-by-Section Invariance: Does the -edy vs -ey minimal-pair split (line position & next-qo-)
     hold independently inside Q20, Balneo, and Herbal-B?
  2. Left-Context (Preceding Word) Anatomy across all 24 same-stem minimal pairs:
     Compare what PRECEDES -edy vs -ey on the exact same stem:
       - Line-initial rate (is -ey more line-initial than -edy?)
       - Preceding-word qo- rate
       - Preceding-word suffix distribution (-edy, -ey, -in, -or, -ol, -y) & paired Wilcoxon + Odd->Even.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import CLOSE_SUFS, _fnum

OUT_JSON = ROOT / "results" / "exp567_edy_vs_ey_minimal_pair_section_invariance_and_left_context.json"
SUFS6 = ["edy", "ey", "in", "or", "ol", "y"]


def _suf6(w: str) -> str:
    for s in CLOSE_SUFS:
        if w.endswith(s) and len(w) > len(s) + 1:
            return s if s in SUFS6 else "other"
    return "other"


def _sec_grp(sec: str, lang: str) -> str:
    if sec == "S":
        return "Q20"
    if sec == "B":
        return "Balneo"
    if sec == "H" and str(lang) == "B":
        return "HerbalB"
    return "Other"


def _paired_summary(records: list[dict], stems: list[str]) -> dict:
    # records: list of {"stem", "suf", "pos", "next_qo", "prev_qo", "is_init", "prev_suf"}
    by_se = defaultdict(list)
    for r in records:
        by_se[(r["stem"], r["suf"])].append(r)
    valid = [st for st in stems if len(by_se[(st, "edy")]) >= 5 and len(by_se[(st, "ey")]) >= 5]
    if len(valid) < 5:
        return {"n_pairs": len(valid)}

    d_pos, d_nqo, d_pqo, d_init = [], [], [], []
    d_prev_suf = {s: [] for s in SUFS6}
    for st in valid:
        e_list = by_se[(st, "edy")]
        y_list = by_se[(st, "ey")]
        d_pos.append(float(np.mean([x["pos"] for x in e_list]) - np.mean([x["pos"] for x in y_list])))
        e_nq = [x["next_qo"] for x in e_list if x["next_qo"] is not None]
        y_nq = [x["next_qo"] for x in y_list if x["next_qo"] is not None]
        d_nqo.append(100.0 * (float(np.mean(e_nq)) - float(np.mean(y_nq))) if e_nq and y_nq else 0.0)
        e_pq = [x["prev_qo"] for x in e_list if x["prev_qo"] is not None]
        y_pq = [x["prev_qo"] for x in y_list if x["prev_qo"] is not None]
        d_pqo.append(100.0 * (float(np.mean(e_pq)) - float(np.mean(y_pq))) if e_pq and y_pq else 0.0)
        d_init.append(100.0 * (float(np.mean([x["is_init"] for x in e_list])) - float(np.mean([x["is_init"] for x in y_list]))))
        e_ps = [x["prev_suf"] for x in e_list if x["prev_suf"] is not None]
        y_ps = [x["prev_suf"] for x in y_list if x["prev_suf"] is not None]
        for s in SUFS6:
            re_ = 100.0 * sum(1 for z in e_ps if z == s) / max(len(e_ps), 1)
            ry_ = 100.0 * sum(1 for z in y_ps if z == s) / max(len(y_ps), 1)
            d_prev_suf[s].append(re_ - ry_)

    def _w(arr):
        nz = [x for x in arr if abs(x) > 1e-9]
        if len(nz) < 4:
            return 1.0
        return float(wilcoxon(nz).pvalue)

    prev_suf_out = {}
    for s in SUFS6:
        prev_suf_out[s] = {
            "mean_diff_pp": round(float(np.mean(d_prev_suf[s])), 2),
            "n_pos": sum(1 for x in d_prev_suf[s] if x > 0),
            "wilcoxon_p": round(_w(d_prev_suf[s]), 5),
        }

    return {
        "n_pairs": len(valid),
        "pos_mean_diff": round(float(np.mean(d_pos)), 4),
        "pos_n_edy_later": sum(1 for x in d_pos if x > 0),
        "pos_wilcoxon_p": round(_w(d_pos), 5),
        "next_qo_mean_diff_pp": round(float(np.mean(d_nqo)), 2),
        "next_qo_n_pos": sum(1 for x in d_nqo if x > 0),
        "next_qo_wilcoxon_p": round(_w(d_nqo), 5),
        "line_init_mean_diff_pp": round(float(np.mean(d_init)), 2),
        "line_init_n_ey_higher": sum(1 for x in d_init if x < 0),
        "line_init_wilcoxon_p": round(_w(d_init), 5),
        "prev_qo_mean_diff_pp": round(float(np.mean(d_pqo)), 2),
        "prev_qo_n_pos": sum(1 for x in d_pqo if x > 0),
        "prev_qo_wilcoxon_p": round(_w(d_pqo), 5),
        "prev_suffix_diff_pp": prev_suf_out,
    }


def run_exp567() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    counts = defaultdict(Counter)
    recs = []
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3:
            continue
        if ln.section == "H" and str(ln.language) == "A":
            continue
        sec = _sec_grp(ln.section, str(ln.language))
        odd = _fnum(ln.folio) % 2 == 1
        words = [t.word for t in ln.tokens]
        L = len(words)
        for i, w in enumerate(words):
            if w.endswith("edy") and len(w) > 4:
                st, sf = w[:-3], "edy"
            elif w.endswith("ey") and not w.endswith("edy") and len(w) > 3:
                st, sf = w[:-2], "ey"
            else:
                continue
            counts[st][sf] += 1
            recs.append({
                "stem": st, "suf": sf, "sec": sec, "odd": odd,
                "pos": i / max(L - 1, 1),
                "is_init": 1 if i == 0 else 0,
                "next_qo": (1 if words[i + 1].startswith("qo") else 0) if i + 1 < L else None,
                "prev_qo": (1 if words[i - 1].startswith("qo") else 0) if i > 0 else None,
                "prev_suf": _suf6(words[i - 1]) if i > 0 else None,
            })

    stems24 = sorted(st for st, c in counts.items() if c["edy"] >= 15 and c["ey"] >= 15)

    all_sum = _paired_summary(recs, stems24)
    odd_sum = _paired_summary([r for r in recs if r["odd"]], stems24)
    evn_sum = _paired_summary([r for r in recs if not r["odd"]], stems24)
    by_sec = {}
    for sec in ["Q20", "Balneo", "HerbalB"]:
        by_sec[sec] = _paired_summary([r for r in recs if r["sec"] == sec], stems24)

    out = {
        "experiment": "Exp567: Section-by-Section Invariance & Left-Context Anatomy of Same-Stem -edy vs -ey Minimal Pairs",
        "n_stems_ge15": len(stems24),
        "all_currier_b": all_sum,
        "odd_folios": odd_sum,
        "even_folios": evn_sum,
        "by_section": by_sec,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp567 ({len(stems24)} stems): Line-Init diff={all_sum['line_init_mean_diff_pp']:+.2f}pp "
          f"(p={all_sum['line_init_wilcoxon_p']:.5f}) | Prev qo- diff={all_sum['prev_qo_mean_diff_pp']:+.2f}pp "
          f"(p={all_sum['prev_qo_wilcoxon_p']:.5f})")
    for s in SUFS6:
        d = all_sum["prev_suffix_diff_pp"][s]
        print(f"  Prev -{s:3s}: {d['mean_diff_pp']:+6.2f}pp ({d['n_pos']}/{all_sum['n_pairs']} pos, p={d['wilcoxon_p']:.5f})")
    for sec in ["Q20", "Balneo", "HerbalB"]:
        bs = by_sec[sec]
        print(f"  {sec:7s} (n={bs['n_pairs']}): pos={bs.get('pos_mean_diff', 0):+.4f} (p={bs.get('pos_wilcoxon_p', 1):.4f}) | "
              f"next_qo={bs.get('next_qo_mean_diff_pp', 0):+.2f}pp (p={bs.get('next_qo_wilcoxon_p', 1):.4f})")
    return out


if __name__ == "__main__":
    run_exp567()
