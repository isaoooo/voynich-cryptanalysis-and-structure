#!/usr/bin/env python3
"""
Exp564: Dissecting the #1 Strongest Within-Folio Paragraph Trade-Off — -edy-Dominant vs -in-Dominant Paragraphs.

Prior-check context (src/check_prior_experiments.py):
  - Attacks W1/W2.
  - Exp560: Across 15 suffix pairs inside the same folio, -edy vs -in is the #1 strongest negative
            trade-off (r=-0.1835, p=8.12e-5).

Tests on 456 folio-centered Currier-B/Other paragraphs (BODY lines 1..N):
  Split paragraphs within each folio by folio-centered (-edy - -in) score into EDY_HIGH (> 0) vs IN_HIGH (< 0):
  1. Compare body pure-68 root profiles (JSD + 500x within-folio permutation + blind Odd->Even root log-OR).
  2. Compare paragraph length (lines, tokens), qo- prefix rate, and Line-0 p/f header density.
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp494_core_stem_strict_char_dag_topological_order_audit import _learn_dag_order
from exp502_atomic_dag_block_vocabulary_compression_and_typology import _split_atomic

OUT_JSON = ROOT / "results" / "exp564_edy_vs_in_strongest_paragraph_tradeoff_dissection.json"


def _jsd(c1: Counter, c2: Counter, vocab: list) -> float:
    p = np.array([c1[k] for k in vocab], dtype=float) + 0.5
    q = np.array([c2[k] for k in vocab], dtype=float) + 0.5
    p /= p.sum()
    q /= q.sum()
    m = 0.5 * (p + q)
    return float(0.5 * np.sum(p * np.log2(p / m)) + 0.5 * np.sum(q * np.log2(q / m)))


def run_exp564() -> dict:
    rng = random.Random(564)
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    odd_core = []
    for ln in lines_obj:
        if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and _fnum(ln.folio) % 2 == 1:
            for t in ln.tokens:
                odd_core.append(_peel(t.word, ROT_PREFS, CLOSE_SUFS))
    order = _learn_dag_order([list(w) for w in odd_core], max_chars=16)
    pos = {c: i for i, c in enumerate(order)}
    cset = set(order)

    tot_blk = Counter()
    role_cnt = defaultdict(Counter)
    all_prose = []
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 2:
            continue
        tb = [_split_atomic(_peel(t.word, ROT_PREFS, CLOSE_SUFS), pos, cset) for t in ln.tokens]
        for blks in tb:
            for bi, b in enumerate(blks):
                tot_blk[b] += 1
                role_cnt[b]["STANDALONE" if len(blks) == 1 else ("LEFT_A" if bi == 0 else "RIGHT_B")] += 1
        all_prose.append((ln, tb))

    top97 = [b for b, _ in tot_blk.most_common(97)]
    roots68 = set(b for b in top97 if (role_cnt[b]["STANDALONE"] / max(sum(role_cnt[b].values()), 1) >= 0.50))

    paras = []
    cur, cur_fol, cur_ok = [], None, False
    for ln, tb in all_prose:
        is_start = bool(getattr(ln, "is_para_start_line", False))
        if is_start or ln.folio != cur_fol:
            if len(cur) >= 3 and cur_ok:
                paras.append((cur_fol, cur))
            cur, cur_fol = [], ln.folio
            cur_ok = not (ln.section == "H" and str(ln.language) == "A")
        toks = []
        for t, blks in zip(ln.tokens, tb):
            cands = [b for b in blks if b in roots68]
            toks.append((t.word, cands[-1] if cands else ""))
        cur.append(toks)
    if len(cur) >= 3 and cur_ok:
        paras.append((cur_fol, cur))

    by_fol = defaultdict(list)
    raw_recs = []
    for fol, pl in paras:
        bd = [x for ln_ in pl[1:] for x in ln_]
        if len(bd) < 10:
            continue
        edy_r = sum(1 for w, _ in bd if w.endswith("edy")) / len(bd)
        in_r = sum(1 for w, _ in bd if w.endswith("in")) / len(bd)
        qo_r = sum(1 for w, _ in bd if w.startswith("qo")) / len(bd)
        pf_l0 = sum(1 for w, _ in pl[0] if "p" in w or "f" in w) / max(len(pl[0]), 1)
        rts = [rt for _, rt in bd if rt]
        raw_recs.append({
            "fol": fol, "odd": _fnum(fol) % 2 == 1,
            "score": edy_r - in_r, "n_lines": len(pl), "n_toks": len(bd),
            "qo_pct": 100.0 * qo_r, "pf_l0_pct": 100.0 * pf_l0, "rts": rts,
        })
        by_fol[fol].append(len(raw_recs) - 1)

    recs = []
    for fol, ids in by_fol.items():
        if len(ids) < 2:
            continue
        ms = float(np.mean([raw_recs[i]["score"] for i in ids]))
        for i in ids:
            r = dict(raw_recs[i])
            r["grp"] = "EDY_HIGH" if r["score"] >= ms else "IN_HIGH"
            recs.append(r)

    vocab = [r for r, _ in Counter(rt for rec in recs for rt in rec["rts"]).most_common(40)]

    def _jsd_g(labs):
        ce, ci = Counter(), Counter()
        for rec, lab in zip(recs, labs):
            (ce if lab == "EDY_HIGH" else ci).update(rec["rts"])
        return _jsd(ce, ci, vocab)

    obs_labs = [r["grp"] for r in recs]
    obs_jsd = _jsd_g(obs_labs)

    idx_by_fol = defaultdict(list)
    for i, r in enumerate(recs):
        idx_by_fol[r["fol"]].append(i)

    ge = 0
    n_perm = 500
    for _ in range(n_perm):
        perm = list(obs_labs)
        for f, ids in idx_by_fol.items():
            vals = [obs_labs[i] for i in ids]
            rng.shuffle(vals)
            for i, v in zip(ids, vals):
                perm[i] = v
        if _jsd_g(perm) >= obs_jsd - 1e-12:
            ge += 1

    def _lor(sub):
        ce, ci = Counter(), Counter()
        te = ti = 0
        for r in sub:
            if r["grp"] == "EDY_HIGH":
                ce.update(r["rts"]); te += len(r["rts"])
            else:
                ci.update(r["rts"]); ti += len(r["rts"])
        return [float(np.log(((ce[rt] + 1) / (te + 40)) / ((ci[rt] + 1) / (ti + 40)))) for rt in vocab]

    r_oe, p_oe = spearmanr(_lor([r for r in recs if r["odd"]]), _lor([r for r in recs if not r["odd"]]))

    eh = [r for r in recs if r["grp"] == "EDY_HIGH"]
    ih = [r for r in recs if r["grp"] == "IN_HIGH"]

    def _mw(field):
        v1 = [r[field] for r in eh]
        v2 = [r[field] for r in ih]
        p = float(mannwhitneyu(v1, v2, alternative="two-sided")[1])
        return {
            "edy_high_mean": round(float(np.mean(v1)), 2),
            "in_high_mean": round(float(np.mean(v2)), 2),
            "mw_p": float(f"{p:.3e}") if p < 1e-4 else round(p, 5),
        }

    res = {
        "experiment": "Exp564",
        "title": "Dissecting -edy-Dominant vs -in-Dominant Paragraphs Inside the Same Folio",
        "prior_check": ["Exp541", "Exp560"],
        "n_paragraphs": len(recs),
        "body_pure68_root_contrast": {
            "jsd_bits": round(obs_jsd, 5),
            "within_folio_perm_p_500x": round((ge + 1) / (n_perm + 1), 4),
            "blind_odd_even_root_lor_r": round(float(r_oe), 4),
            "blind_odd_even_root_lor_p": float(f"{p_oe:.3e}") if p_oe < 1e-4 else round(float(p_oe), 5),
        },
        "structural_contrasts": {
            "n_lines": _mw("n_lines"),
            "n_body_tokens": _mw("n_toks"),
            "qo_prefix_pct": _mw("qo_pct"),
            "line0_pf_header_pct": _mw("pf_l0_pct"),
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    run_exp564()
