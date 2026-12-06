#!/usr/bin/env python3
"""
Exp561: Does Line 0 Preview/Specify Its Paragraph Body's Suffix Register (-edy vs -ey vs -or/-ol)?

Prior-check context (src/check_prior_experiments.py):
  - Exp539/545: Line-0 non-p/f pure roots preview own body pure roots (p=3.85e-7) while p/f-only is null.
  - Exp557: Body outer suffixes are the #1 paragraph-distinguishing channel (32.69%, blind O->E r=+0.651).

Tests on 468 multi-paragraph Currier-B/Other paragraphs (>= 3 lines, >= 1 same-folio peer):
  1. Line-0 outer suffixes -> own body outer suffixes cosine vs same-folio peer bodies (paired Wilcoxon,
     split into all Line-0 words, non-p/f Line-0 words, and p/f-only Line-0 words; blind Odd & Even).
  2. Within-folio correlation between Line-0 (-edy / (-edy + -ey)) ratio and Body (-edy / (-edy + -ey)) ratio!
  3. Does the specific Line-0 top p/f stem (pch vs fch vs pa vs cph vs NONE) predict body -edy/-ey balance?
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import kruskal, spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)

OUT_JSON = ROOT / "results" / "exp561_line0_header_predicts_body_suffix_register.json"
PF_KEYS = {"pch", "fch", "pa", "cph", "po"}


def _cos(c1: Counter, c2: Counter) -> float:
    if not c1 or not c2:
        return 0.0
    keys = set(c1) & set(c2)
    dot = sum(c1[k] * c2[k] for k in keys)
    n1 = sum(v * v for v in c1.values()) ** 0.5
    n2 = sum(v * v for v in c2.values()) ** 0.5
    return float(dot / (n1 * n2)) if n1 > 0 and n2 > 0 else 0.0


def _get_suf(w: str) -> str:
    for s in CLOSE_SUFS:
        if w.endswith(s) and len(w) > len(s) + 1:
            return s
    return ""


def run_exp561() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    paras = []
    cur, cur_fol, cur_ok = [], None, False
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 2:
            continue
        is_start = bool(getattr(ln, "is_para_start_line", False))
        if is_start or ln.folio != cur_fol:
            if len(cur) >= 3 and cur_ok:
                paras.append((cur_fol, cur))
            cur, cur_fol = [], ln.folio
            cur_ok = not (ln.section == "H" and str(ln.language) == "A")
        cur.append([t.word for t in ln.tokens])
    if len(cur) >= 3 and cur_ok:
        paras.append((cur_fol, cur))

    by_folio = defaultdict(list)
    recs = []
    for fol, pl in paras:
        l0 = pl[0]
        bd = [w for ln_ in pl[1:] for w in ln_]
        l0_all = Counter(s for w in l0 if (s := _get_suf(w)))
        l0_nonpf = Counter(s for w in l0 if "p" not in w and "f" not in w and (s := _get_suf(w)))
        l0_pf = Counter(s for w in l0 if ("p" in w or "f" in w) and (s := _get_suf(w)))
        bd_suf = Counter(s for w in bd if (s := _get_suf(w)))

        pf_stems = Counter(_peel(w, ROT_PREFS, CLOSE_SUFS) for w in l0 if "p" in w or "f" in w)
        pf_lab = next((st for st, _ in pf_stems.most_common() if st in PF_KEYS), "OTHER_OR_NONE")

        l0_edy_bal = (l0_all["edy"] - l0_all["ey"]) / max(l0_all["edy"] + l0_all["ey"], 1) if (l0_all["edy"] + l0_all["ey"]) > 0 else None
        bd_edy_bal = (bd_suf["edy"] - bd_suf["ey"]) / max(bd_suf["edy"] + bd_suf["ey"], 1) if (bd_suf["edy"] + bd_suf["ey"]) > 0 else None

        recs.append({
            "fol": fol, "odd": _fnum(fol) % 2 == 1,
            "l0_all": l0_all, "l0_nonpf": l0_nonpf, "l0_pf": l0_pf, "bd_suf": bd_suf,
            "pf_lab": pf_lab, "l0_bal": l0_edy_bal, "bd_bal": bd_edy_bal,
        })
        by_folio[fol].append(len(recs) - 1)

    # 1. Line-0 suffix -> Body suffix preview
    preview = {}
    for mode in ("l0_all", "l0_nonpf", "l0_pf"):
        own_v, peer_v = [], []
        oe = {"Odd": [], "Even": []}
        for i, rec in enumerate(recs):
            peers = [j for j in by_folio[rec["fol"]] if j != i]
            if not peers or not rec[mode]:
                continue
            oc = _cos(rec[mode], rec["bd_suf"])
            pc = float(np.mean([_cos(rec[mode], recs[j]["bd_suf"]) for j in peers]))
            own_v.append(oc)
            peer_v.append(pc)
            oe["Odd" if rec["odd"] else "Even"].append(oc - pc)
        diffs = np.array(own_v) - np.array(peer_v)
        pw = float(wilcoxon(diffs, alternative="greater")[1]) if len(diffs) >= 10 else 1.0
        preview[mode] = {
            "n_paragraphs": len(diffs),
            "own_body_cos": round(float(np.mean(own_v)), 4),
            "same_folio_peer_cos": round(float(np.mean(peer_v)), 4),
            "delta": round(float(np.mean(diffs)), 4),
            "wilcoxon_p": float(f"{pw:.3e}") if pw < 1e-4 else round(pw, 5),
            "odd_delta": round(float(np.mean(oe["Odd"])), 4),
            "even_delta": round(float(np.mean(oe["Even"])), 4),
        }

    # 2. Folio-centered Line-0 (-edy vs -ey) balance vs Body (-edy vs -ey) balance
    lx, bx = [], []
    lx_o, bx_o, lx_e, bx_e = [], [], [], []
    for fol, ids in by_folio.items():
        valid = [i for i in ids if recs[i]["l0_bal"] is not None and recs[i]["bd_bal"] is not None]
        if len(valid) < 2:
            continue
        ml = float(np.mean([recs[i]["l0_bal"] for i in valid]))
        mb = float(np.mean([recs[i]["bd_bal"] for i in valid]))
        for i in valid:
            dl, db = recs[i]["l0_bal"] - ml, recs[i]["bd_bal"] - mb
            lx.append(dl); bx.append(db)
            if recs[i]["odd"]:
                lx_o.append(dl); bx_o.append(db)
            else:
                lx_e.append(dl); bx_e.append(db)
    r_bal, p_bal = spearmanr(lx, bx)
    r_bo, p_bo = spearmanr(lx_o, bx_o)
    r_be, p_be = spearmanr(lx_e, bx_e)

    # 3. Does top Line-0 p/f stem predict body -edy/-ey balance?
    grp_bal = defaultdict(list)
    for r in recs:
        if r["bd_bal"] is not None:
            grp_bal[r["pf_lab"]].append(r["bd_bal"])
    ok_k = [k for k in grp_bal if len(grp_bal[k]) >= 10]
    p_kw = float(kruskal(*[grp_bal[k] for k in ok_k])[1]) if len(ok_k) >= 2 else 1.0

    res = {
        "experiment": "Exp561",
        "title": "Does Line 0 Preview/Specify Its Paragraph Body's Suffix Register (-edy vs -ey vs -or/-ol)?",
        "prior_check": ["Exp539", "Exp545", "Exp557"],
        "line0_suffix_to_body_suffix_preview": preview,
        "folio_centered_edy_ey_balance_link": {
            "n_paragraphs": len(lx),
            "spearman_r": round(float(r_bal), 4),
            "p_value": float(f"{p_bal:.3e}") if p_bal < 1e-4 else round(float(p_bal), 5),
            "odd_r": round(float(r_bo), 4),
            "odd_p": float(f"{p_bo:.3e}") if p_bo < 1e-4 else round(float(p_bo), 5),
            "even_r": round(float(r_be), 4),
            "even_p": float(f"{p_be:.3e}") if p_be < 1e-4 else round(float(p_be), 5),
        },
        "pf_stem_vs_body_edy_ey_balance": {
            "kruskal_p": round(p_kw, 5),
            "mean_bal_by_pf_stem": {k: round(float(np.mean(grp_bal[k])), 3) for k in ok_k},
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    run_exp561()
