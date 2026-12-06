#!/usr/bin/env python3
"""
Exp555: Herbal-B 2.2x Line-0 f-Header Anomaly — Davis Scribe Effect vs Section Genre Confound Control.

Prior-check context (src/check_prior_experiments.py):
  - Exp27/Exp31: Davis Scribe 2 writes Balneo + part of Herbal-B; Scribe 3 writes Q20 + part of Herbal-B.
  - Exp549/Exp552: Line-0 f-share is 35.1% in Herbal_B vs 16.2% in Q20 & 16.2% in Balneo (p=3.1e-7).

2x2 Factorial Confound Control on Line-0 p vs f tokens:
  1. Hold SCRIBE 2 constant: Balneo (S2) vs Herbal-B (S2) — does Herbal-B STILL double f-share?
  2. Hold SCRIBE 3 constant: Q20 (S3) vs Herbal-B (S3) — does Herbal-B STILL double f-share?
  3. Hold GENRE (Herbal-B) constant: Scribe 2 vs Scribe 3 — do the two scribes agree on Herbal-B?
  4. Compare all 5 Davis Scribes on Line-0 f-share across the entire manuscript (incl. Scribe 1 Herbal-A).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import _fnum

OUT_JSON = ROOT / "results" / "exp555_herbalB_f_header_scribe_vs_genre_confound_control.json"


def _sec(ln, fm) -> str:
    fn = _fnum(ln.folio)
    if 75 <= fn <= 84:
        return "Balneo"
    if 103 <= fn <= 116:
        return "Q20"
    if fm.get("I") == "H" and fm.get("L") == "B":
        return "Herbal_B"
    if fm.get("I") == "H" and fm.get("L") == "A":
        return "Herbal_A"
    return "Other_Prose"


def run_exp555() -> dict:
    lines_obj, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Collect Line-0 p and f token counts by (section, scribe)
    counts = defaultdict(lambda: [0, 0])  # [p_only, f_only]
    scribe_tot = defaultdict(lambda: [0, 0])

    paras = []
    cur, cur_fol = [], None
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 2:
            continue
        is_start = bool(getattr(ln, "is_para_start_line", False))
        if is_start or ln.folio != cur_fol:
            if len(cur) >= 3:
                paras.append((cur_fol, cur[0]))
            cur, cur_fol = [], ln.folio
        cur.append(ln)
    if len(cur) >= 3:
        paras.append((cur_fol, cur[0]))

    for fol, l0 in paras:
        fm = fmeta.get(fol, {})
        sec = _sec(l0, fm)
        scr = str(fm.get("H", "?"))
        for t in l0.tokens:
            w = t.word
            if "p" in w and "f" not in w:
                counts[(sec, scr)][0] += 1
                scribe_tot[scr][0] += 1
            elif "f" in w and "p" not in w:
                counts[(sec, scr)][1] += 1
                scribe_tot[scr][1] += 1

    def _cell(sec, scr):
        p, f = counts[(sec, scr)]
        return {"p": p, "f": f, "f_share_pct": round(100.0 * f / max(p + f, 1), 2)}

    def _cmp(k1, k2):
        p1, f1 = counts[k1]
        p2, f2 = counts[k2]
        orr, pv = fisher_exact([[f1, p1], [f2, p2]])
        return {
            "group1": f"{k1[0]}_S{k1[1]}", "group1_f_pct": round(100.0 * f1 / max(p1 + f1, 1), 2), "group1_n": p1 + f1,
            "group2": f"{k2[0]}_S{k2[1]}", "group2_f_pct": round(100.0 * f2 / max(p2 + f2, 1), 2), "group2_n": p2 + f2,
            "fisher_or": round(float(orr), 3),
            "fisher_p": float(f"{pv:.3e}") if pv < 1e-4 else round(float(pv), 5),
        }

    res = {
        "experiment": "Exp555",
        "title": "Herbal-B 2.2x Line-0 f-Header Anomaly — 2x2 Davis Scribe vs Section Genre Confound Control",
        "prior_check": ["Exp27", "Exp31", "Exp549", "Exp552"],
        "factorial_2x2_cells": {
            "Herbal_B_Scribe2": _cell("Herbal_B", "2"),
            "Balneo_Scribe2": _cell("Balneo", "2"),
            "Herbal_B_Scribe3": _cell("Herbal_B", "3"),
            "Q20_Scribe3": _cell("Q20", "3"),
            "Herbal_A_Scribe1": _cell("Herbal_A", "1"),
        },
        "controlled_contrasts": {
            "same_scribe2_HerbalB_vs_Balneo": _cmp(("Herbal_B", "2"), ("Balneo", "2")),
            "same_scribe3_HerbalB_vs_Q20": _cmp(("Herbal_B", "3"), ("Q20", "3")),
            "same_genre_HerbalB_S2_vs_S3": _cmp(("Herbal_B", "2"), ("Herbal_B", "3")),
            "HerbalB_S2_vs_HerbalA_S1": _cmp(("Herbal_B", "2"), ("Herbal_A", "1")),
        },
        "all_scribes_line0_f_share": {
            f"Scribe_{k}": {"p": v[0], "f": v[1], "f_share_pct": round(100.0 * v[1] / max(sum(v), 1), 2)}
            for k, v in sorted(scribe_tot.items()) if sum(v) >= 10
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    run_exp555()
