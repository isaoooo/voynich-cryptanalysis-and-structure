#!/usr/bin/env python3
"""
Exp557: Dissecting Outer Affixes (Exp556 #1 Channel) — Prefixes vs Suffixes & Per-Affix Drivers.

Prior-check context (src/check_prior_experiments.py):
  - Attacks W1/W2/W4.
  - Exp556: Outer Affixes ALONE (32.69%, p=8.59e-17) beat 68 pure roots (29.49%) and 29 modifiers (27.99%)
            for within-folio paragraph retrieval.

Tests on 468 multi-paragraph Currier-B/Other paragraphs (even vs odd body lines 1..N):
  1. Split Outer Affixes into Prefixes ONLY vs Suffixes ONLY on Top-1 retrieval & own-vs-peer cosine lift.
  2. Compute each individual prefix's & suffix's within-folio paragraph dispersion (Pearson chi2 / df across
     paragraphs of the same folio) and test blind Odd->Even Spearman replication of the affix dispersion rank!
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _fnum,
)

OUT_JSON = ROOT / "results" / "exp557_outer_affix_prefix_vs_suffix_paragraph_register_drivers.json"


def _cos(c1: Counter, c2: Counter) -> float:
    if not c1 or not c2:
        return 0.0
    keys = set(c1) & set(c2)
    dot = sum(c1[k] * c2[k] for k in keys)
    n1 = sum(v * v for v in c1.values()) ** 0.5
    n2 = sum(v * v for v in c2.values()) ** 0.5
    return float(dot / (n1 * n2)) if n1 > 0 and n2 > 0 else 0.0


def _get_pref(w: str) -> str:
    for p in ROT_PREFS:
        if w.startswith(p) and len(w) > len(p) + 1:
            return f"P:{p}"
    return "P:NONE"


def _get_suf(w: str) -> str:
    for s in CLOSE_SUFS:
        if w.endswith(s) and len(w) > len(s) + 1:
            return f"S:{s}"
    return "S:NONE"


def run_exp557() -> dict:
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

    def _cnts(lns):
        cp, cs, cb = Counter(), Counter(), Counter()
        for ws in lns:
            for w in ws:
                p, s = _get_pref(w), _get_suf(w)
                if p != "P:NONE":
                    cp[p] += 1; cb[p] += 1
                if s != "S:NONE":
                    cs[s] += 1; cb[s] += 1
        return cp, cs, cb

    by_folio = defaultdict(list)
    recs = []
    for fol, pl in paras:
        body = pl[1:]
        if len(body) < 2:
            continue
        p1, s1, b1 = _cnts(body[0::2])
        p2, s2, b2 = _cnts(body[1::2])
        recs.append({
            "fol": fol, "odd": _fnum(fol) % 2 == 1,
            "p1": p1, "p2": p2, "s1": s1, "s2": s2, "b1": b1, "b2": b2,
            "full_b": b1 + b2,
        })
        by_folio[fol].append(len(recs) - 1)

    hits = {k: {"All": [0, 0], "Odd": [0, 0], "Even": [0, 0]} for k in ("prefixes_only", "suffixes_only", "both_affixes")}
    lifts = {k: [] for k in hits}
    chance_sum = 0.0
    n_tot = 0

    for i, rec in enumerate(recs):
        f_ids = by_folio[rec["fol"]]
        if len(f_ids) < 2:
            continue
        par = "Odd" if rec["odd"] else "Even"
        chance_sum += 1.0 / len(f_ids)
        n_tot += 1
        for k, f1, f2 in (("prefixes_only", "p1", "p2"), ("suffixes_only", "s1", "s2"), ("both_affixes", "b1", "b2")):
            sc = {j: _cos(rec[f1], recs[j][f2]) for j in f_ids}
            best = max(f_ids, key=lambda j: sc[j])
            hit = 1 if best == i else 0
            for grp in ("All", par):
                hits[k][grp][0] += hit
                hits[k][grp][1] += 1
            lifts[k].append(sc[i] - float(np.mean([sc[j] for j in f_ids if j != i])))

    def _pct(pair):
        return round(100.0 * pair[0] / max(pair[1], 1), 2)

    retrieval = {}
    for k in hits:
        arr = np.array(lifts[k])
        pw = float(wilcoxon(arr, alternative="greater")[1])
        retrieval[k] = {
            "top1_all_pct": _pct(hits[k]["All"]),
            "top1_odd_pct": _pct(hits[k]["Odd"]),
            "top1_even_pct": _pct(hits[k]["Even"]),
            "mean_cos_lift": round(float(np.mean(arr)), 4),
            "wilcoxon_p": float(f"{pw:.3e}") if pw < 1e-4 else round(pw, 5),
        }

    # 2. Per-affix within-folio paragraph dispersion + blind Odd->Even replication
    all_affs = sorted({a for r in recs for a in r["full_b"]})
    multi_fols = {f: [recs[i]["full_b"] for i in ids] for f, ids in by_folio.items() if len(ids) >= 3}

    def _disp(fsub):
        cs, ds, oc = defaultdict(float), defaultdict(int), defaultdict(int)
        for fol, plist in fsub.items():
            lens = np.array([sum(c.values()) for c in plist], dtype=float)
            if lens.sum() == 0:
                continue
            probs = lens / lens.sum()
            K = len(plist)
            for a in all_affs:
                obs = np.array([c[a] for c in plist], dtype=float)
                if obs.sum() < 3:
                    continue
                exp = obs.sum() * probs
                cs[a] += float(np.sum((obs - exp) ** 2 / np.maximum(exp, 1e-9)))
                ds[a] += (K - 1)
                oc[a] += int(obs.sum())
        return {a: {"disp": cs[a] / ds[a], "df": ds[a], "occ": oc[a]} for a in all_affs if ds[a] >= 10}

    d_all = _disp(multi_fols)
    d_odd = _disp({f: p for f, p in multi_fols.items() if _fnum(f) % 2 == 1})
    d_even = _disp({f: p for f, p in multi_fols.items() if _fnum(f) % 2 == 0})
    sh = sorted(set(d_odd) & set(d_even))
    r_oe, p_oe = spearmanr([d_odd[a]["disp"] for a in sh], [d_even[a]["disp"] for a in sh]) if len(sh) >= 5 else (0.0, 1.0)

    ranked_aff = sorted(
        [{"affix": a, "dispersion": round(v["disp"], 3), "occ": v["occ"], "df": v["df"]} for a, v in d_all.items()],
        key=lambda x: -x["dispersion"],
    )

    res = {
        "experiment": "Exp557",
        "title": "Dissecting Outer Affixes (Exp556 #1 Channel) — Prefixes vs Suffixes & Per-Affix Dispersion Drivers",
        "prior_check": ["Exp550", "Exp553", "Exp556"],
        "n_paragraphs": n_tot,
        "chance_baseline_pct": round(100.0 * chance_sum / max(n_tot, 1), 2),
        "prefix_vs_suffix_retrieval": retrieval,
        "per_affix_dispersion_odd_even": {
            "n_shared_affixes": len(sh),
            "spearman_r": round(float(r_oe), 4),
            "p_value": float(f"{p_oe:.3e}") if p_oe < 1e-4 else round(float(p_oe), 5),
        },
        "top10_switching_affixes": ranked_aff[:10],
        "bottom6_constant_affixes": ranked_aff[-6:],
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    run_exp557()
