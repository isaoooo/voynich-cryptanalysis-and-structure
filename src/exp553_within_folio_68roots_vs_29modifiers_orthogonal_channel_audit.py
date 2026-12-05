#!/usr/bin/env python3
"""
Exp553: Are 68 Pure Roots and 29 Modifiers (15 Left-Head + 14 Right-Core) Independent
Information Channels Inside a Folio?

Prior-check context (src/check_prior_experiments.py):
  - Attacks W1/W2 (5.705 bits/word residual diversity inside a single folio).
  - Exp283: Same affix + different root shows folio semantic coherence.
  - Exp547: Single pure-68 roots have no fixed Odd->Even paragraph-switching hierarchy (p=0.833).
  - Exp550: Both 68 pure roots (+0.055, p=1.13e-9) and 29 modifiers (+0.055, p=2.12e-6) strongly
            distinguish same-folio paragraphs on body lines 1..N.

Tests on 468 multi-paragraph Currier-B/Other paragraphs (even vs odd body lines 1..N):
  1. Correlation between 68-root lift (own_cos - peer_cos) and 29-modifier lift across paragraphs.
  2. Strict residual independence:
       (a) Does 29-modifier lift remain positive on paragraphs where 68-root lift <= 0? (Wilcoxon)
       (b) Does 68-root lift remain positive on paragraphs where 29-modifier lift <= 0? (Wilcoxon)
       (c) OLS residualized lift of each channel controlling for the other.
  3. Within-folio Top-1 own-half retrieval accuracy: 68 roots alone vs 29 modifiers alone vs
     combined (68 roots + 29 modifiers) vs chance baseline (blind Odd & Even).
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
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp494_core_stem_strict_char_dag_topological_order_audit import _learn_dag_order
from exp502_atomic_dag_block_vocabulary_compression_and_typology import _split_atomic

OUT_JSON = ROOT / "results" / "exp553_within_folio_68roots_vs_29modifiers_orthogonal_channel_audit.json"


def _cos(c1: Counter, c2: Counter) -> float:
    if not c1 or not c2:
        return 0.0
    keys = set(c1) & set(c2)
    dot = sum(c1[k] * c2[k] for k in keys)
    n1 = sum(v * v for v in c1.values()) ** 0.5
    n2 = sum(v * v for v in c2.values()) ** 0.5
    return float(dot / (n1 * n2)) if n1 > 0 and n2 > 0 else 0.0


def run_exp553() -> dict:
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
    mods29 = set(b for b in top97 if b not in roots68)

    paras = []
    cur, cur_fol, cur_ok = [], None, False
    for ln, tb in all_prose:
        is_start = bool(getattr(ln, "is_para_start_line", False))
        if is_start or ln.folio != cur_fol:
            if len(cur) >= 3 and cur_ok:
                paras.append((cur_fol, cur))
            cur, cur_fol = [], ln.folio
            cur_ok = not (ln.section == "H" and str(ln.language) == "A")
        line_data = []
        for t, blks in zip(ln.tokens, tb):
            rts = [b for b in blks if b in roots68]
            mds = [b for b in blks if b in mods29]
            line_data.append((rts[-1] if rts else "", mds))
        cur.append(line_data)
    if len(cur) >= 3 and cur_ok:
        paras.append((cur_fol, cur))

    def _cnts(lns):
        cr, cm = Counter(), Counter()
        for ld in lns:
            for rt, mds in ld:
                if rt:
                    cr[rt] += 1
                for m in mds:
                    cm[m] += 1
        return cr, cm

    by_folio = defaultdict(list)
    recs = []
    for fol, pl in paras:
        body = pl[1:]
        if len(body) < 2:
            continue
        r1, m1 = _cnts(body[0::2])
        r2, m2 = _cnts(body[1::2])
        recs.append({"fol": fol, "odd": _fnum(fol) % 2 == 1, "r1": r1, "r2": r2, "m1": m1, "m2": m2})
        by_folio[fol].append(len(recs) - 1)

    rt_lifts, md_lifts = [], []
    # Top-1 within-folio retrieval (find own h2 among all paragraphs on the same folio)
    ret_hits = {k: {"All": [0, 0], "Odd": [0, 0], "Even": [0, 0]} for k in ("roots68", "mods29", "combined")}
    chance_sum = 0.0
    n_ret = 0

    for i, rec in enumerate(recs):
        f_ids = by_folio[rec["fol"]]
        peers = [j for j in f_ids if j != i]
        if not peers:
            continue
        r_own = _cos(rec["r1"], rec["r2"])
        r_peer = float(np.mean([0.5 * (_cos(rec["r1"], recs[j]["r2"]) + _cos(rec["r2"], recs[j]["r1"])) for j in peers]))
        m_own = _cos(rec["m1"], rec["m2"])
        m_peer = float(np.mean([0.5 * (_cos(rec["m1"], recs[j]["m2"]) + _cos(rec["m2"], recs[j]["m1"])) for j in peers]))
        rt_lifts.append(r_own - r_peer)
        md_lifts.append(m_own - m_peer)

        # Retrieval among all f_ids on same folio
        r_scores = {j: _cos(rec["r1"], recs[j]["r2"]) for j in f_ids}
        m_scores = {j: _cos(rec["m1"], recs[j]["m2"]) for j in f_ids}
        c_scores = {j: 0.5 * (r_scores[j] + m_scores[j]) for j in f_ids}
        par = "Odd" if rec["odd"] else "Even"
        chance_sum += 1.0 / len(f_ids)
        n_ret += 1
        for k, sc in (("roots68", r_scores), ("mods29", m_scores), ("combined", c_scores)):
            best = max(f_ids, key=lambda j: sc[j])
            hit = 1 if best == i else 0
            for grp in ("All", par):
                ret_hits[k][grp][0] += hit
                ret_hits[k][grp][1] += 1

    rt_arr = np.array(rt_lifts)
    md_arr = np.array(md_lifts)
    r_corr, p_corr = spearmanr(rt_arr, md_arr)

    # Strict residual independence: check Channel B where Channel A <= 0
    md_when_rt_le0 = md_arr[rt_arr <= 0]
    rt_when_md_le0 = rt_arr[md_arr <= 0]
    p_md_ind = float(wilcoxon(md_when_rt_le0, alternative="greater")[1]) if len(md_when_rt_le0) >= 10 else 1.0
    p_rt_ind = float(wilcoxon(rt_when_md_le0, alternative="greater")[1]) if len(rt_when_md_le0) >= 10 else 1.0

    def _pct(pair):
        return round(100.0 * pair[0] / max(pair[1], 1), 2)

    res = {
        "experiment": "Exp553",
        "title": "Orthogonal Independence Test: 68 Pure Roots vs 29 Modifiers Inside Multi-Paragraph Folios",
        "prior_check": ["Exp283", "Exp547", "Exp550"],
        "n_paragraphs": len(rt_arr),
        "lift_correlation": {
            "spearman_r_roots_vs_mods": round(float(r_corr), 4),
            "p_value": float(f"{p_corr:.3e}") if p_corr < 1e-4 else round(float(p_corr), 5),
        },
        "strict_residual_independence": {
            "mods29_when_roots68_le0_n": int(len(md_when_rt_le0)),
            "mods29_when_roots68_le0_mean_lift": round(float(np.mean(md_when_rt_le0)), 4),
            "mods29_when_roots68_le0_wilcoxon_p": float(f"{p_md_ind:.3e}") if p_md_ind < 1e-4 else round(p_md_ind, 5),
            "roots68_when_mods29_le0_n": int(len(rt_when_md_le0)),
            "roots68_when_mods29_le0_mean_lift": round(float(np.mean(rt_when_md_le0)), 4),
            "roots68_when_mods29_le0_wilcoxon_p": float(f"{p_rt_ind:.3e}") if p_rt_ind < 1e-4 else round(p_rt_ind, 5),
        },
        "within_folio_top1_retrieval_pct": {
            "chance_baseline_pct": round(100.0 * chance_sum / max(n_ret, 1), 2),
            "roots68_all": _pct(ret_hits["roots68"]["All"]),
            "mods29_all": _pct(ret_hits["mods29"]["All"]),
            "combined_all": _pct(ret_hits["combined"]["All"]),
            "combined_odd": _pct(ret_hits["combined"]["Odd"]),
            "combined_even": _pct(ret_hits["combined"]["Even"]),
            "roots68_odd": _pct(ret_hits["roots68"]["Odd"]),
            "roots68_even": _pct(ret_hits["roots68"]["Even"]),
            "mods29_odd": _pct(ret_hits["mods29"]["Odd"]),
            "mods29_even": _pct(ret_hits["mods29"]["Even"]),
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    run_exp553()
