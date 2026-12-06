#!/usr/bin/env python3
"""
Exp635: Section/Scribe (Balneo Scribe-2 vs Q20 Scribe-3) & Line-Slot (`W_0` vs Interior vs
`W_last`) Dissection of the 26 Shared Stems' Recto `ol/al` vs Verso `ey` Switch!

Prior-check context (src/check_prior_experiments.py):
  - Directly extends Exp632, which proved that 26 shared stems (`ch, sh, che, she, oke, ok, ot...`)
    carry 71.1% of Verso's bottom `S:ey` surge (+4.82 pp, p=2.0e-10) and 74.1% of its `S:edy` drop
    (p=2.8e-5), shifting the within-shared-stem `ey/(ey+ol/al)` ratio +12.51 pp on Verso (p=0.019)
    vs -5.31 pp on Recto (26-stem Wilcoxon p=0.010).
  - Tests:
      1. Independent replication inside Scribe-2 Balneo (`section == 'B'`) AND Scribe-3 Q20
         Recipes (`section == 'S'`) + Herbal-B (`section == 'H'`).
      2. Cross-scribe Spearman correlation of the 26 shared stems' Verso `Q5 - Q1` `S:ey` shifts
         between Balneo (Scribe 2) and Q20 (Scribe 3).
      3. Line-slot localization (`W_0` line-initial vs `Interior` vs `W_last` line-final) of the
         Recto `ol/al` vs Verso `ey` switch!
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp632_recto_olal_vs_verso_ey_same_stem_tradeoff_audit import _strip_suffix

OUT_JSON = ROOT / "results" / "exp635_shared_stems_recto_verso_switch_by_scribe_and_lineslot.json"


def _eval_subset(t1: list, t5: list, shared_set: set[str]) -> dict:
    n1, n5 = len(t1), len(t5)
    res = {}
    for name, pred in (
        ("shared_olal", lambda st, c: c == "S:ol/al" and st in shared_set),
        ("shared_ey", lambda st, c: c == "S:ey" and st in shared_set),
        ("shared_edy", lambda st, c: c == "S:edy" and st in shared_set),
    ):
        c1 = sum(1 for st, c in t1 if pred(st, c))
        c5 = sum(1 for st, c in t5 if pred(st, c))
        p1 = 100.0 * c1 / max(n1, 1)
        p5 = 100.0 * c5 / max(n5, 1)
        orv, pv = fisher_exact([[c5, max(n5 - c5, 0)], [c1, max(n1 - c1, 0)]])
        res[name] = {
            "Q1_n": c1, "Q1_pct": round(p1, 2),
            "Q5_n": c5, "Q5_pct": round(p5, 2),
            "Q5_minus_Q1_pp": round(p5 - p1, 2),
            "fisher_or": round(float(orv), 3),
            "fisher_p": float(f"{pv:.3e}"),
        }
    ey1, ol1 = res["shared_ey"]["Q1_n"], res["shared_olal"]["Q1_n"]
    ey5, ol5 = res["shared_ey"]["Q5_n"], res["shared_olal"]["Q5_n"]
    r_or, r_p = fisher_exact([[ey5, ol5], [ey1, ol1]])
    sh1 = 100.0 * ey1 / max(ey1 + ol1, 1)
    sh5 = 100.0 * ey5 / max(ey5 + ol5, 1)
    return {
        "n_Q1": n1, "n_Q5": n5,
        "counts": res,
        "within_shared_ey_share": {
            "Q1_pct": round(sh1, 2),
            "Q5_pct": round(sh5, 2),
            "delta_pp": round(sh5 - sh1, 2),
            "fisher_or": round(float(r_or), 3),
            "fisher_p": float(f"{r_p:.3e}"),
        },
    }


def run_exp635() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    fol_lines = defaultdict(list)
    fol_sec = {}
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 2 or str(ln.language) != "B":
            continue
        fol_lines[ln.folio].append([t.word for t in ln.tokens])
        fol_sec[ln.folio] = ln.section

    # Reproduce exact 26 shared stems from Exp632
    all_toks = []
    sec_q = defaultdict(lambda: {"r_q1": [], "r_q5": [], "v_q1": [], "v_q5": []})
    slot_q = defaultdict(lambda: {"r_q1": [], "r_q5": [], "v_q1": [], "v_q5": []})

    for fol, lns in sorted(fol_lines.items()):
        if fol[-1:] not in ("r", "v") or len(lns) < 6:
            continue
        sd = fol[-1]
        sec = fol_sec[fol]
        body = lns[1:]
        nb = len(body)
        for idx, ws in enumerate(body):
            rel = idx / max(nb - 1, 1)
            parsed = [_strip_suffix(w) for w in ws]
            all_toks.extend(parsed)
            if rel < 0.2:
                z = f"{sd}_q1"
            elif rel >= 0.8:
                z = f"{sd}_q5"
            else:
                continue
            sec_q[sec][z].extend(parsed)
            L = len(parsed)
            for j, tok in enumerate(parsed):
                if j == 0:
                    slot_q["W0_initial"][z].append(tok)
                elif j == L - 1:
                    slot_q["Wlast_final"][z].append(tok)
                else:
                    slot_q["Interior"][z].append(tok)

    stems_olal = Counter(st for st, c in all_toks if c == "S:ol/al")
    stems_ey = Counter(st for st, c in all_toks if c == "S:ey")
    shared_stems = sorted(st for st in stems_olal if stems_olal[st] >= 5 and stems_ey.get(st, 0) >= 5)
    shared_set = set(shared_stems)

    # 1. Per-section / scribe breakdown
    by_section = {}
    for sec, label in (("B", "Balneo_Scribe2"), ("S", "Q20_Recipes_Scribe3"), ("H", "HerbalB")):
        d = sec_q[sec]
        by_section[label] = {
            "recto": _eval_subset(d["r_q1"], d["r_q5"], shared_set),
            "verso": _eval_subset(d["v_q1"], d["v_q5"], shared_set),
        }

    # 2. Cross-scribe Spearman correlation of 26 shared stems' Verso Q5-Q1 S:ey shift (Balneo S2 vs Q20 S3)
    def _stem_ey_delta(t1, t5):
        n1, n5 = max(len(t1), 1), max(len(t5), 1)
        c1 = Counter(st for st, c in t1 if c == "S:ey")
        c5 = Counter(st for st, c in t5 if c == "S:ey")
        return [100.0 * c5[st] / n5 - 100.0 * c1[st] / n1 for st in shared_stems]

    v_bal = _stem_ey_delta(sec_q["B"]["v_q1"], sec_q["B"]["v_q5"])
    v_q20 = _stem_ey_delta(sec_q["S"]["v_q1"], sec_q["S"]["v_q5"])
    r_xsec, p_xsec = spearmanr(v_bal, v_q20)

    # 3. Line-slot localization
    by_slot = {}
    for sl in ("W0_initial", "Interior", "Wlast_final"):
        d = slot_q[sl]
        by_slot[sl] = {
            "recto": _eval_subset(d["r_q1"], d["r_q5"], shared_set),
            "verso": _eval_subset(d["v_q1"], d["v_q5"], shared_set),
        }

    out = {
        "experiment": "Exp635: Section/Scribe (Balneo S2 vs Q20 S3) & Line-Slot Dissection of the 26 Shared Stems' Recto ol/al vs Verso ey Switch",
        "n_shared_stems": len(shared_stems),
        "by_section_and_scribe": by_section,
        "cross_scribe_26stem_verso_ey_replication": {
            "balneo_S2_vs_q20_S3_spearman_r": round(float(r_xsec), 4),
            "balneo_S2_vs_q20_S3_spearman_p": float(f"{p_xsec:.3e}"),
            "n_stems_positive_in_both": sum(1 for a, b in zip(v_bal, v_q20) if a > 0 and b > 0),
        },
        "by_line_slot": by_slot,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp635()
