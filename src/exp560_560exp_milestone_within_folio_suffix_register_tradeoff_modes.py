#!/usr/bin/env python3
"""
Exp560 (560-Experiment Milestone): Within-Folio Suffix-Register Trade-Off Matrix (-edy vs -ey vs -or/-ol).

Prior-check context (src/check_prior_experiments.py):
  - Attacks W1/W2.
  - Exp557: Suffixes ALONE win #1 (32.69%, p=7.75e-13) and yield the first blind Odd->Even
            replicating within-folio paragraph-switching rank (r=+0.651, p=0.00103).

Tests on 468 multi-paragraph Currier-B/Other paragraphs (BODY lines 1..N, strictly folio-centered!):
  1. Compute folio-centered paragraph rates of the 6 major body suffixes (-edy, -ey, -or, -ol, -in, -y)
     and their 15 pairwise Spearman correlations across paragraphs of the SAME folio.
  2. Test blind Odd -> Even replication of the 15-cell pairwise trade-off matrix, AND cross-section
     Q20 <-> Balneo replication!
  3. Test specifically whether -edy and -ey trade off negatively (exclusive operational registers).
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import CLOSE_SUFS, _fnum

OUT_JSON = ROOT / "results" / "exp560_560exp_milestone_within_folio_suffix_register_tradeoff_modes.json"
SUFS6 = ["edy", "ey", "or", "ol", "in", "y"]


def _sec(ln) -> str:
    fn = _fnum(ln.folio)
    if 75 <= fn <= 84:
        return "Balneo"
    if 103 <= fn <= 116:
        return "Q20"
    if ln.section == "H" and str(ln.language) == "B":
        return "Herbal_B"
    if ln.section == "H" and str(ln.language) == "A":
        return "Herbal_A"
    return "Other_Prose"


def _get_suf(w: str) -> str:
    for s in CLOSE_SUFS:
        if w.endswith(s) and len(w) > len(s) + 1:
            return s
    return ""


def run_exp560() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    paras = []
    cur, cur_fol, cur_sec = [], None, None
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 2:
            continue
        sec = _sec(ln)
        is_start = bool(getattr(ln, "is_para_start_line", False))
        if is_start or ln.folio != cur_fol:
            if len(cur) >= 3 and cur_sec != "Herbal_A":
                paras.append((cur_fol, cur_sec, cur))
            cur, cur_fol, cur_sec = [], ln.folio, sec
        cur.append([t.word for t in ln.tokens])
    if len(cur) >= 3 and cur_sec != "Herbal_A":
        paras.append((cur_fol, cur_sec, cur))

    # Build raw body-only suffix rate vectors per paragraph
    by_fol = defaultdict(list)
    recs = []
    for fol, sec, pl in paras:
        ws = [w for ln_ in pl[1:] for w in ln_]
        if len(ws) < 10:
            continue
        cnt = Counter(_get_suf(w) for w in ws)
        vec = np.array([cnt[s] / len(ws) for s in SUFS6], dtype=float)
        recs.append({"fol": fol, "sec": sec, "odd": _fnum(fol) % 2 == 1, "vec": vec})
        by_fol[fol].append(len(recs) - 1)

    # Strictly folio-center every paragraph vector (only folios with >= 2 paragraphs)
    centered = []
    for fol, ids in by_fol.items():
        if len(ids) < 2:
            continue
        mean_v = np.mean([recs[i]["vec"] for i in ids], axis=0)
        for i in ids:
            centered.append({
                "fol": fol, "sec": recs[i]["sec"], "odd": recs[i]["odd"],
                "cvec": recs[i]["vec"] - mean_v,
            })

    def _pair_mat(sub):
        X = np.array([r["cvec"] for r in sub])
        pairs = {}
        vec15 = []
        for i in range(len(SUFS6)):
            for j in range(i + 1, len(SUFS6)):
                r, p = spearmanr(X[:, i], X[:, j])
                k = f"-{SUFS6[i]}_vs_-{SUFS6[j]}"
                pairs[k] = {
                    "r": round(float(r), 4),
                    "p": float(f"{p:.3e}") if p < 1e-4 else round(float(p), 5),
                }
                vec15.append(float(r))
        return pairs, vec15

    all_pairs, all_v15 = _pair_mat(centered)
    odd_pairs, odd_v15 = _pair_mat([r for r in centered if r["odd"]])
    even_pairs, even_v15 = _pair_mat([r for r in centered if not r["odd"]])
    q20_pairs, q20_v15 = _pair_mat([r for r in centered if r["sec"] == "Q20"])
    bal_pairs, bal_v15 = _pair_mat([r for r in centered if r["sec"] == "Balneo"])

    r_oe, p_oe = spearmanr(odd_v15, even_v15)
    r_qb, p_qb = spearmanr(q20_v15, bal_v15)

    ranked_pairs = sorted(all_pairs.items(), key=lambda kv: kv[1]["r"])

    res = {
        "experiment": "Exp560",
        "title": "560-Experiment Milestone: Within-Folio Folio-Centered Suffix-Register Trade-Off Matrix",
        "prior_check": ["Exp556", "Exp557"],
        "n_centered_paragraphs": len(centered),
        "matrix_15pair_replications": {
            "blind_odd_even_r": round(float(r_oe), 4),
            "blind_odd_even_p": float(f"{p_oe:.3e}") if p_oe < 1e-4 else round(float(p_oe), 5),
            "cross_section_q20_vs_balneo_r": round(float(r_qb), 4),
            "cross_section_q20_vs_balneo_p": float(f"{p_qb:.3e}") if p_qb < 1e-4 else round(float(p_qb), 5),
        },
        "edy_vs_ey_headline": {
            "all": all_pairs["-edy_vs_-ey"],
            "odd": odd_pairs["-edy_vs_-ey"],
            "even": even_pairs["-edy_vs_-ey"],
            "q20": q20_pairs["-edy_vs_-ey"],
            "balneo": bal_pairs["-edy_vs_-ey"],
        },
        "most_negative_tradeoffs": ranked_pairs[:5],
        "most_positive_cooccurrences": ranked_pairs[-4:],
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    run_exp560()
