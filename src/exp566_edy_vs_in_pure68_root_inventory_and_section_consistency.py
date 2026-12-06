#!/usr/bin/env python3
"""
Exp566: Pure-68 Root Inventory & Strict Suffix-Disjoint Control for EDY_HIGH vs IN_HIGH Paragraphs.

Prior-check context (src/check_prior_experiments.py):
  - Attacks W4 (identifying which specific pure-68 roots drive paragraph-level mode shifts).
  - Exp564 established that within-folio EDY_HIGH vs IN_HIGH paragraphs (456 paragraphs) differ
    sharply in body pure-68 roots (JSD p=0.002, blind Odd->Even r=+0.443) and qo- rate (17.9% vs 14.6%).

Crucial Anti-Circularity Control:
  Because some pure-68 roots (like `aiin`/`iin`) mechanically co-occur with the `-in` suffix,
  we test body pure-68 root differences STRICTLY ON DISJOINT TOKENS (tokens ending in NEITHER
  `-edy` NOR `-in`!) while still classifying each paragraph by its folio-centered `(-edy - -in)` rate.
  We also test cross-section agreement (Q20 vs Balneo) and blind Odd->Even replication.
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp494_core_stem_strict_char_dag_topological_order_audit import _learn_dag_order
from exp502_atomic_dag_block_vocabulary_compression_and_typology import _split_atomic

OUT_JSON = ROOT / "results" / "exp566_edy_vs_in_pure68_root_inventory_and_section_consistency.json"


def _jsd(c1: Counter, c2: Counter, vocab: list[str]) -> float:
    p = np.array([c1[k] for k in vocab], dtype=float) + 0.5
    q = np.array([c2[k] for k in vocab], dtype=float) + 0.5
    p /= p.sum()
    q /= q.sum()
    m = 0.5 * (p + q)
    return float(0.5 * np.sum(p * np.log2(p / m)) + 0.5 * np.sum(q * np.log2(q / m)))


def _log_or_vec(recs: list[dict], vocab: list[str], key: str) -> dict[str, float]:
    c_e, c_i = Counter(), Counter()
    for r in recs:
        (c_e if r["grp"] == "EDY_HIGH" else c_i).update(r[key])
    te = sum(c_e[k] for k in vocab) + 0.5 * len(vocab)
    ti = sum(c_i[k] for k in vocab) + 0.5 * len(vocab)
    return {k: float(np.log2(((c_e[k] + 0.5) / te) / ((c_i[k] + 0.5) / ti))) for k in vocab}


def _section_group(sec: str, lang: str) -> str:
    if sec == "S":
        return "Q20"
    if sec == "B":
        return "Balneo"
    if sec == "H" and str(lang) == "B":
        return "HerbalB"
    return "Other"


def run_exp566() -> dict:
    rng = random.Random(566)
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
    cur, cur_fol, cur_sec, cur_ok = [], None, "", False
    for ln, tb in all_prose:
        is_start = bool(getattr(ln, "is_para_start_line", False))
        if is_start or ln.folio != cur_fol:
            if len(cur) >= 3 and cur_ok:
                paras.append((cur_fol, cur_sec, cur))
            cur, cur_fol = [], ln.folio
            cur_sec = _section_group(ln.section, str(ln.language))
            cur_ok = not (ln.section == "H" and str(ln.language) == "A")
        toks = []
        for t, blks in zip(ln.tokens, tb):
            cands = [b for b in blks if b in roots68]
            toks.append((t.word, cands[-1] if cands else ""))
        cur.append(toks)
    if len(cur) >= 3 and cur_ok:
        paras.append((cur_fol, cur_sec, cur))

    by_fol = defaultdict(list)
    raw_recs = []
    for fol, sec, pl in paras:
        bd = [x for ln_ in pl[1:] for x in ln_]
        if len(bd) < 10:
            continue
        edy_r = sum(1 for w, _ in bd if w.endswith("edy")) / len(bd)
        in_r = sum(1 for w, _ in bd if w.endswith("in")) / len(bd)
        rts_all = [rt for _, rt in bd if rt]
        # STRICT SUFFIX-DISJOINT TOKENS: exclude all tokens ending in -edy or -in
        rts_disj = [rt for w, rt in bd if rt and not w.endswith("edy") and not w.endswith("in")]
        qo_disj = [w for w, _ in bd if not w.endswith("edy") and not w.endswith("in")]
        qo_disj_pct = 100.0 * sum(1 for w in qo_disj if w.startswith("qo")) / max(len(qo_disj), 1)
        raw_recs.append({
            "fol": fol, "sec": sec, "odd": _fnum(fol) % 2 == 1,
            "score": edy_r - in_r,
            "rts_all": rts_all, "rts_disj": rts_disj,
            "qo_disj_pct": qo_disj_pct,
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

    # Top-40 pure-68 roots among STRICT SUFFIX-DISJOINT tokens
    vocab_disj = [r for r, _ in Counter(rt for rec in recs for rt in rec["rts_disj"]).most_common(40)]

    ce_d, ci_d = Counter(), Counter()
    for r in recs:
        (ce_d if r["grp"] == "EDY_HIGH" else ci_d).update(r["rts_disj"])
    obs_jsd_disj = _jsd(ce_d, ci_d, vocab_disj)

    fol_idxs = defaultdict(list)
    for idx, r in enumerate(recs):
        fol_idxs[r["fol"]].append(idx)

    n_perm = 500
    ge = 0
    for _ in range(n_perm):
        pe, pi = Counter(), Counter()
        for idxs in fol_idxs.values():
            labs = [recs[i]["grp"] for i in idxs]
            rng.shuffle(labs)
            for i, lb in zip(idxs, labs):
                (pe if lb == "EDY_HIGH" else pi).update(recs[i]["rts_disj"])
        if _jsd(pe, pi, vocab_disj) >= obs_jsd_disj - 1e-12:
            ge += 1
    perm_p_disj = (ge + 1) / (n_perm + 1)

    # Blind Odd -> Even replication on STRICT SUFFIX-DISJOINT roots
    lor_all_disj = _log_or_vec(recs, vocab_disj, "rts_disj")
    lor_odd = _log_or_vec([r for r in recs if r["odd"]], vocab_disj, "rts_disj")
    lor_evn = _log_or_vec([r for r in recs if not r["odd"]], vocab_disj, "rts_disj")
    r_oe, p_oe = spearmanr([lor_odd[k] for k in vocab_disj], [lor_evn[k] for k in vocab_disj])

    # Cross-section Q20 vs Balneo consistency on STRICT SUFFIX-DISJOINT roots
    q20_recs = [r for r in recs if r["sec"] == "Q20"]
    bal_recs = [r for r in recs if r["sec"] == "Balneo"]
    lor_q20 = _log_or_vec(q20_recs, vocab_disj, "rts_disj")
    lor_bal = _log_or_vec(bal_recs, vocab_disj, "rts_disj")
    r_qb, p_qb = spearmanr([lor_q20[k] for k in vocab_disj], [lor_bal[k] for k in vocab_disj])

    # Also check qo- rate on disjoint (non-edy, non-in) tokens
    from scipy.stats import mannwhitneyu
    q_e = [r["qo_disj_pct"] for r in recs if r["grp"] == "EDY_HIGH"]
    q_i = [r["qo_disj_pct"] for r in recs if r["grp"] == "IN_HIGH"]
    _, p_qo_disj = mannwhitneyu(q_e, q_i)

    # Rank roots by log-OR (disjoint)
    ranked = sorted(vocab_disj, key=lambda k: -lor_all_disj[k])
    top_edy_roots = [
        {"root": k, "log2_or": round(lor_all_disj[k], 3), "n_edy": ce_d[k], "n_in": ci_d[k],
         "q20_lor": round(lor_q20[k], 3), "bal_lor": round(lor_bal[k], 3)}
        for k in ranked[:8]
    ]
    top_in_roots = [
        {"root": k, "log2_or": round(lor_all_disj[k], 3), "n_edy": ce_d[k], "n_in": ci_d[k],
         "q20_lor": round(lor_q20[k], 3), "bal_lor": round(lor_bal[k], 3)}
        for k in reversed(ranked[-8:])
    ]

    out = {
        "experiment": "Exp566: Pure-68 Root Inventory & Strict Suffix-Disjoint Control for EDY_HIGH vs IN_HIGH Paragraphs",
        "n_paragraphs": len(recs),
        "n_q20": len(q20_recs),
        "n_balneo": len(bal_recs),
        "strict_disjoint_root_jsd_bits": round(obs_jsd_disj, 5),
        "strict_disjoint_within_folio_perm_p": round(perm_p_disj, 5),
        "strict_disjoint_odd_even_spearman_r": round(float(r_oe), 4),
        "strict_disjoint_odd_even_p": float(f"{p_oe:.3e}"),
        "strict_disjoint_q20_vs_balneo_spearman_r": round(float(r_qb), 4),
        "strict_disjoint_q20_vs_balneo_p": float(f"{p_qb:.3e}"),
        "disjoint_qo_pct_edy_high": round(float(np.mean(q_e)), 2),
        "disjoint_qo_pct_in_high": round(float(np.mean(q_i)), 2),
        "disjoint_qo_mwu_p": float(f"{p_qo_disj:.3e}"),
        "top8_edy_high_disjoint_roots": top_edy_roots,
        "top8_in_high_disjoint_roots": top_in_roots,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp566: Strict-Disjoint JSD={obs_jsd_disj:.5f}b (perm p={perm_p_disj:.4f}) | "
          f"Odd->Even r={r_oe:+.4f} (p={p_oe:.2e}) | Q20<->Balneo r={r_qb:+.4f} (p={p_qb:.2e}) | "
          f"Disjoint qo-: {np.mean(q_e):.2f}% vs {np.mean(q_i):.2f}% (p={p_qo_disj:.2e})")
    print("  Top EDY_HIGH disjoint roots:", [(d["root"], d["log2_or"]) for d in top_edy_roots[:6]])
    print("  Top IN_HIGH  disjoint roots:", [(d["root"], d["log2_or"]) for d in top_in_roots[:6]])
    return out


if __name__ == "__main__":
    run_exp566()
