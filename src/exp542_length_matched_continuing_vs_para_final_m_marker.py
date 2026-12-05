#!/usr/bin/env python3
"""
Exp542: Length-Matched Continuing-Line-End vs Paragraph-Final -m Marker Test.

Prior-check (src/check_prior_experiments.py) context:
  - Exp30B: -m jumps from ~1% (L-4..L-2) to 16.98% on the final word L-1.
  - Exp48A: short paragraph-final lines (3..5w) still show 8.84% final -m (vs 0.68% penultimate).
  - Exp65A: -m is NOT explained by physical right-margin slack (p = 0.898).
  - Exp541: body (continuing) line-final -m 20.43% vs paragraph-final 8.66% (0.424x),
            BUT closing lines are shorter (6.46w vs 10.06w) -> length is a confound!

Here we remove the length confound directly:
  1. Stratify every prose line (paragraphs >= 2 lines) by EXACT word count (3..14) and compare
     the final-word -m rate of CONTINUING lines (another line of the same paragraph follows)
     vs PARAGRAPH-FINAL lines inside each stratum (Mantel-Haenszel pooled OR + CMH chi2).
  2. Within each group, test whether -m rate rises with line length (Spearman over strata).
  3. Blind Odd vs Even folio replication of the stratified MH OR.
  4. Run separately for Currier-B/Other prose and for Currier-A Herbal-A.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import chi2 as chi2_dist
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import _fnum

OUT_JSON = ROOT / "results" / "exp542_length_matched_continuing_vs_para_final_m_marker.json"
LEN_STRATA = list(range(3, 15))


def _group(ln) -> str:
    if ln.section == "H" and str(ln.language) == "A":
        return "Herbal_A"
    return "CurrierB_Other"


def _mh(strata: list[tuple[int, int, int, int]]) -> dict:
    """strata of (a=cont_m, b=cont_nom, c=final_m, d=final_nom). OR = odds(cont)/odds(final)."""
    num = den = 0.0
    sum_a = sum_e = sum_v = 0.0
    for a, b, c, d in strata:
        n = a + b + c + d
        if n < 2 or (a + c) == 0 or (b + d) == 0 or (a + b) == 0 or (c + d) == 0:
            continue
        num += a * d / n
        den += b * c / n
        r1, r2, c1, c2 = a + b, c + d, a + c, b + d
        sum_a += a
        sum_e += r1 * c1 / n
        sum_v += r1 * r2 * c1 * c2 / (n * n * (n - 1))
    or_mh = num / den if den > 0 else float("inf")
    if sum_v > 0:
        stat = (abs(sum_a - sum_e) - 0.5) ** 2 / sum_v
        p = float(chi2_dist.sf(stat, 1))
    else:
        stat, p = 0.0, 1.0
    return {"mh_or_cont_over_final": round(or_mh, 3), "cmh_chi2": round(stat, 3), "cmh_p": float(f"{p:.3e}") if p < 1e-4 else round(p, 5)}


def run_exp542() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    paras = []
    cur, cur_fol, cur_grp = [], None, None
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 1:
            continue
        is_start = bool(getattr(ln, "is_para_start_line", False))
        if is_start or ln.folio != cur_fol:
            if len(cur) >= 2:
                paras.append((cur_fol, cur_grp, cur))
            cur, cur_fol, cur_grp = [], ln.folio, _group(ln)
        cur.append([t.word for t in ln.tokens])
    if len(cur) >= 2:
        paras.append((cur_fol, cur_grp, cur))

    out_groups = {}
    for grp in ("CurrierB_Other", "Herbal_A"):
        cells = {par: defaultdict(lambda: [0, 0, 0, 0]) for par in ("All", "Odd", "Even")}
        for fol, g, plines in paras:
            if g != grp:
                continue
            par = "Odd" if _fnum(fol) % 2 == 1 else "Even"
            for li, ws in enumerate(plines):
                n = len(ws)
                if n not in LEN_STRATA:
                    continue
                is_m = ws[-1].endswith("m")
                is_final = li == len(plines) - 1
                idx = (2 if is_final else 0) + (0 if is_m else 1)
                for key in ("All", par):
                    cells[key][n][idx] += 1

        def _summ(cdict):
            rows = []
            for n in LEN_STRATA:
                a, b, c, d = cdict[n]
                rows.append({
                    "n_words": n,
                    "n_continuing": a + b,
                    "cont_m_pct": round(100.0 * a / max(a + b, 1), 2),
                    "n_para_final": c + d,
                    "final_m_pct": round(100.0 * c / max(c + d, 1), 2),
                })
            return rows

        all_rows = _summ(cells["All"])
        mh_all = _mh([tuple(cells["All"][n]) for n in LEN_STRATA])
        mh_odd = _mh([tuple(cells["Odd"][n]) for n in LEN_STRATA])
        mh_even = _mh([tuple(cells["Even"][n]) for n in LEN_STRATA])

        valid_c = [r for r in all_rows if r["n_continuing"] >= 20]
        valid_f = [r for r in all_rows if r["n_para_final"] >= 20]
        rc, pc = spearmanr([r["n_words"] for r in valid_c], [r["cont_m_pct"] for r in valid_c]) if len(valid_c) >= 4 else (0.0, 1.0)
        rf, pf = spearmanr([r["n_words"] for r in valid_f], [r["final_m_pct"] for r in valid_f]) if len(valid_f) >= 4 else (0.0, 1.0)
        n_strata_cont_gt_final = sum(1 for r in all_rows if r["n_continuing"] >= 20 and r["n_para_final"] >= 20 and r["cont_m_pct"] > r["final_m_pct"])
        n_strata_eval = sum(1 for r in all_rows if r["n_continuing"] >= 20 and r["n_para_final"] >= 20)

        tot = np.array([cells["All"][n] for n in LEN_STRATA]).sum(axis=0)
        out_groups[grp] = {
            "raw_cont_m_pct": round(100.0 * tot[0] / max(tot[0] + tot[1], 1), 2),
            "raw_final_m_pct": round(100.0 * tot[2] / max(tot[2] + tot[3], 1), 2),
            "length_matched_mh_all": mh_all,
            "length_matched_mh_odd_folios": mh_odd,
            "length_matched_mh_even_folios": mh_even,
            "strata_cont_gt_final": f"{n_strata_cont_gt_final}/{n_strata_eval}",
            "length_vs_m_spearman_continuing": {"r": round(float(rc), 4), "p": round(float(pc), 5)},
            "length_vs_m_spearman_para_final": {"r": round(float(rf), 4), "p": round(float(pf), 5)},
            "strata": all_rows,
        }

    cb = out_groups["CurrierB_Other"]["length_matched_mh_all"]
    verdict = "CONTINUATION_MARKER_SURVIVES_LENGTH_MATCHING" if (cb["mh_or_cont_over_final"] > 1.3 and cb["cmh_p"] < 0.01) else "LENGTH_EXPLAINS_M_DROP"
    res = {
        "experiment": "Exp542",
        "title": "Length-Matched Continuing-Line-End vs Paragraph-Final -m Marker Test",
        "prior_check": ["Exp30", "Exp48", "Exp65", "Exp121", "Exp470", "Exp541"],
        "n_paragraphs_ge2_lines": len(paras),
        "groups": out_groups,
        "verdict_currierB": verdict,
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "groups"}, indent=2))
    for g, d in out_groups.items():
        print(g, {k: v for k, v in d.items() if k != "strata"})
    return res


if __name__ == "__main__":
    run_exp542()
