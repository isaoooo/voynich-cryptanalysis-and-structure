#!/usr/bin/env python3
"""
Exp552: Line-0 p-Only vs f-Only Header Functional Dissection (Same-Line Partners, Body & Sections).

Prior-check context (src/check_prior_experiments.py):
  - Exp294: {p, f} concentrate in paragraph headers vs {k, t} in body.
  - Exp543 & Exp545: Line-0 p/f words are a distinct header lexicon (not cosmetic wrappers, null preview).
  - Exp549: p-words sit earlier on Line 0 (0.414, 29.8% W0) than f-words (0.513, 9.7% W0, p=5e-5),
            and p/f stems co-occur selectively with non-p/f pure roots (MI p=0.002).

Tests on Currier-B/Other prose paragraphs (>= 3 lines):
  Classify each paragraph's Line 0 into: P_ONLY (has p, no f), F_ONLY (has f, no p), BOTH, NONE.
  1. Compare P_ONLY vs F_ONLY on same-Line-0 non-p/f pure-68 root profile (JSD + 500x within-section perm).
  2. Compare P_ONLY vs F_ONLY on paragraph BODY pure-68 root profile (Lines 1..N; JSD + 500x within-section perm)
     and paragraph length (Mann-Whitney).
  3. Test section distribution of p vs f tokens across Balneo, Q20, Herbal_B, Other_Prose (chi2).
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import chi2_contingency, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp494_core_stem_strict_char_dag_topological_order_audit import _learn_dag_order
from exp502_atomic_dag_block_vocabulary_compression_and_typology import _split_atomic

OUT_JSON = ROOT / "results" / "exp552_line0_p_vs_f_partners_and_body_contrast.json"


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


def _jsd(c1: Counter, c2: Counter, vocab: list) -> float:
    p = np.array([c1[k] for k in vocab], dtype=float) + 0.5
    q = np.array([c2[k] for k in vocab], dtype=float) + 0.5
    p /= p.sum()
    q /= q.sum()
    m = 0.5 * (p + q)
    return float(0.5 * np.sum(p * np.log2(p / m)) + 0.5 * np.sum(q * np.log2(q / m)))


def run_exp552() -> dict:
    rng = random.Random(552)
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
    cur, cur_fol, cur_sec = [], None, None
    for ln, tb in all_prose:
        sec = _sec(ln)
        is_start = bool(getattr(ln, "is_para_start_line", False))
        if is_start or ln.folio != cur_fol:
            if len(cur) >= 3 and cur_sec != "Herbal_A":
                paras.append((cur_fol, cur_sec, cur))
            cur, cur_fol, cur_sec = [], ln.folio, sec
        toks = []
        for t, blks in zip(ln.tokens, tb):
            cands = [b for b in blks if b in roots68]
            toks.append((t.word, cands[-1] if cands else ""))
        cur.append(toks)
    if len(cur) >= 3 and cur_sec != "Herbal_A":
        paras.append((cur_fol, cur_sec, cur))

    sec_pf_toks = defaultdict(lambda: [0, 0])  # [p_count, f_count]
    pf_recs = []
    group_counts = Counter()

    for fol, sec, pl in paras:
        l0 = pl[0]
        has_p = any("p" in w for w, _ in l0)
        has_f = any("f" in w for w, _ in l0)
        for w, _ in l0:
            if "p" in w and "f" not in w:
                sec_pf_toks[sec][0] += 1
            elif "f" in w and "p" not in w:
                sec_pf_toks[sec][1] += 1
        grp = "BOTH" if (has_p and has_f) else ("P_ONLY" if has_p else ("F_ONLY" if has_f else "NONE"))
        group_counts[grp] += 1
        if grp in ("P_ONLY", "F_ONLY"):
            l0_nonpf = [rt for w, rt in l0 if rt and "p" not in w and "f" not in w]
            body_rts = [rt for ln_ in pl[1:] for _, rt in ln_ if rt]
            pf_recs.append({
                "sec": sec, "grp": grp, "l0_nonpf": l0_nonpf, "body": body_rts, "n_lines": len(pl),
            })

    # 1 & 2: P_ONLY vs F_ONLY within-section permutation tests
    l0_vocab = [r for r, _ in Counter(r for rec in pf_recs for r in rec["l0_nonpf"]).most_common(30)]
    body_vocab = [r for r, _ in Counter(r for rec in pf_recs for r in rec["body"]).most_common(40)]

    def _stat(labels, field, vocab):
        cp, cf = Counter(), Counter()
        for rec, lab in zip(pf_recs, labels):
            (cp if lab == "P_ONLY" else cf).update(rec[field])
        return _jsd(cp, cf, vocab)

    obs_labs = [r["grp"] for r in pf_recs]
    obs_l0 = _stat(obs_labs, "l0_nonpf", l0_vocab)
    obs_bd = _stat(obs_labs, "body", body_vocab)

    idx_by_sec = defaultdict(list)
    for i, r in enumerate(pf_recs):
        idx_by_sec[r["sec"]].append(i)

    ge_l0 = ge_bd = 0
    n_perm = 500
    for _ in range(n_perm):
        perm = list(obs_labs)
        for s, ids in idx_by_sec.items():
            vals = [obs_labs[i] for i in ids]
            rng.shuffle(vals)
            for i, v in zip(ids, vals):
                perm[i] = v
        if _stat(perm, "l0_nonpf", l0_vocab) >= obs_l0 - 1e-12:
            ge_l0 += 1
        if _stat(perm, "body", body_vocab) >= obs_bd - 1e-12:
            ge_bd += 1

    p_lens = [r["n_lines"] for r in pf_recs if r["grp"] == "P_ONLY"]
    f_lens = [r["n_lines"] for r in pf_recs if r["grp"] == "F_ONLY"]
    p_len_mw = float(mannwhitneyu(p_lens, f_lens, alternative="two-sided")[1])

    # 3. Section p vs f token ratio chi2
    secs = ["Q20", "Balneo", "Herbal_B", "Other_Prose"]
    mat = [[sec_pf_toks[s][0], sec_pf_toks[s][1]] for s in secs]
    chi2_sec, p_sec, _, _ = chi2_contingency(mat)
    sec_summary = {
        s: {"p_tokens": sec_pf_toks[s][0], "f_tokens": sec_pf_toks[s][1],
            "f_share_pct": round(100.0 * sec_pf_toks[s][1] / max(sum(sec_pf_toks[s]), 1), 2)}
        for s in secs
    }

    res = {
        "experiment": "Exp552",
        "title": "Line-0 p-Only vs f-Only Header Functional Dissection (Partners, Body & Sections)",
        "prior_check": ["Exp294", "Exp543", "Exp545", "Exp549"],
        "line0_group_counts": dict(group_counts),
        "p_only_vs_f_only_tests": {
            "n_p_only": len(p_lens),
            "n_f_only": len(f_lens),
            "same_line0_nonpf_jsd_bits": round(obs_l0, 5),
            "same_line0_nonpf_perm_p_500x": round((ge_l0 + 1) / (n_perm + 1), 4),
            "body_roots_jsd_bits": round(obs_bd, 5),
            "body_roots_perm_p_500x": round((ge_bd + 1) / (n_perm + 1), 4),
            "p_only_mean_lines": round(float(np.mean(p_lens)), 2),
            "f_only_mean_lines": round(float(np.mean(f_lens)), 2),
            "para_len_mw_p": round(p_len_mw, 5),
        },
        "section_p_vs_f_distribution": {
            "chi2": round(float(chi2_sec), 3),
            "p_value": float(f"{p_sec:.3e}") if p_sec < 1e-4 else round(float(p_sec), 5),
            "by_section": sec_summary,
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    run_exp552()
