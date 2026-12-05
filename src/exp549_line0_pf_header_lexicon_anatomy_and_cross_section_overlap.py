#!/usr/bin/env python3
"""
Exp549: Anatomy of Line-0's Distinct p/f Header Lexicon — Position, Cross-Section Sharing & Co-Occurrence.

Prior-check context (src/check_prior_experiments.py):
  - Exp294: Gallows {p, f} concentrate in paragraph headers vs {k, t} in body.
  - Exp540: p/f gallows are 17.3x enriched across Line-0 Words 1..end.
  - Exp543 & Exp545: Line-0 p/f words are NOT cosmetic wrappers over own-body words (p=0.209)
    and do NOT preview own body (p=0.596) -> they are a distinct header lexicon.

Tests on Currier-B/Other prose Line 0 (>= 3-line paragraphs):
  1. p-words vs f-words internal positioning along Line 0 (Word 0 vs Words 1..end & normalized pos).
  2. Cross-section vocabulary sharing of Line-0 p/f peeled stems (Balneo vs Q20 vs Other_Prose),
     plus blind Odd->Even frequency replication of Line-0 p/f stems.
  3. Same-line co-occurrence: do specific Line-0 p/f stems pair selectively with specific non-p/f
     pure-68 roots on the same Line 0? (mean max-PMI vs 500x line-permutation null).
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp494_core_stem_strict_char_dag_topological_order_audit import _learn_dag_order
from exp502_atomic_dag_block_vocabulary_compression_and_typology import _split_atomic

OUT_JSON = ROOT / "results" / "exp549_line0_pf_header_lexicon_anatomy_and_cross_section_overlap.json"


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


def _cos(c1: Counter, c2: Counter) -> float:
    keys = set(c1) & set(c2)
    dot = sum(c1[k] * c2[k] for k in keys)
    n1 = sum(v * v for v in c1.values()) ** 0.5
    n2 = sum(v * v for v in c2.values()) ** 0.5
    return float(dot / (n1 * n2)) if n1 > 0 and n2 > 0 else 0.0


def run_exp549() -> dict:
    rng = random.Random(549)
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
            toks.append((t.word, _peel(t.word, ROT_PREFS, CLOSE_SUFS), cands[-1] if cands else ""))
        cur.append(toks)
    if len(cur) >= 3 and cur_sec != "Herbal_A":
        paras.append((cur_fol, cur_sec, cur))

    # 1. p vs f positioning on Line 0
    p_pos, f_pos = [], []
    p_w0 = p_w1 = f_w0 = f_w1 = 0
    sec_pf = defaultdict(Counter)
    oe_pf = {"Odd": Counter(), "Even": Counter()}
    line_pairs = []  # (set of pf_stems, set of non_pf roots)

    for fol, sec, pl in paras:
        l0 = pl[0]
        L = len(l0)
        par = "Odd" if _fnum(fol) % 2 == 1 else "Even"
        pf_set, nonpf_set = set(), set()
        for wi, (w, st, rt) in enumerate(l0):
            has_p = "p" in w
            has_f = "f" in w
            rel = wi / max(L - 1, 1)
            if has_p and not has_f:
                p_pos.append(rel)
                if wi == 0:
                    p_w0 += 1
                else:
                    p_w1 += 1
            elif has_f and not has_p:
                f_pos.append(rel)
                if wi == 0:
                    f_w0 += 1
                else:
                    f_w1 += 1
            if has_p or has_f:
                sec_pf[sec][st] += 1
                oe_pf[par][st] += 1
                pf_set.add(st)
            elif rt:
                nonpf_set.add(rt)
        if pf_set and nonpf_set:
            line_pairs.append((pf_set, nonpf_set))

    p_pos_mw = float(mannwhitneyu(p_pos, f_pos, alternative="two-sided")[1])
    or_w0, p_w0_f = fisher_exact([[p_w0, p_w1], [f_w0, f_w1]])

    # 2. Cross-section sharing & blind Odd->Even frequency replication
    all_pf = sec_pf["Balneo"] + sec_pf["Q20"] + sec_pf["Herbal_B"] + sec_pf["Other_Prose"]
    top_pf = [s for s, c in all_pf.most_common(40) if c >= 3]
    r_oe, p_oe = spearmanr([oe_pf["Odd"][s] for s in top_pf], [oe_pf["Even"][s] for s in top_pf])
    cos_bq = _cos(sec_pf["Balneo"], sec_pf["Q20"])
    cos_qo = _cos(sec_pf["Q20"], sec_pf["Other_Prose"])
    cos_bo = _cos(sec_pf["Balneo"], sec_pf["Other_Prose"])
    r_bq, p_bq = spearmanr([sec_pf["Balneo"][s] for s in top_pf], [sec_pf["Q20"][s] for s in top_pf])

    # 3. Same-line co-occurrence between p/f stems and non-p/f pure roots (MI / excess pair count)
    pf_top15 = set(s for s, _ in all_pf.most_common(15))
    rt_cnt = Counter(r for _, rs in line_pairs for r in rs)
    rt_top20 = set(r for r, _ in rt_cnt.most_common(20))

    def _mi_stat(pairs_list):
        joint = Counter()
        mp = Counter()
        mr = Counter()
        N = 0
        for ps, rs in pairs_list:
            pf_f = [p for p in ps if p in pf_top15]
            rt_f = [r for r in rs if r in rt_top20]
            for p in pf_f:
                for r in rt_f:
                    joint[(p, r)] += 1
                    mp[p] += 1
                    mr[r] += 1
                    N += 1
        if N == 0:
            return 0.0
        mi = 0.0
        for (p, r), c in joint.items():
            pxy = c / N
            px = mp[p] / N
            py = mr[r] / N
            mi += pxy * np.log2(pxy / (px * py))
        return float(mi)

    obs_mi = _mi_stat(line_pairs)
    ge = 0
    n_perm = 500
    p_lists = [ps for ps, _ in line_pairs]
    r_lists = [rs for _, rs in line_pairs]
    null_mis = []
    for _ in range(n_perm):
        r_shuf = list(r_lists)
        rng.shuffle(r_shuf)
        m = _mi_stat(list(zip(p_lists, r_shuf)))
        null_mis.append(m)
        if m >= obs_mi - 1e-12:
            ge += 1

    res = {
        "experiment": "Exp549",
        "title": "Anatomy of Line-0 Distinct p/f Header Lexicon (Position, Cross-Section Overlap & Co-Occurrence)",
        "prior_check": ["Exp294", "Exp540", "Exp543", "Exp545"],
        "n_line0_paragraphs": len(paras),
        "p_vs_f_positioning": {
            "n_p_tokens": len(p_pos),
            "n_f_tokens": len(f_pos),
            "p_mean_rel_pos": round(float(np.mean(p_pos)), 4),
            "f_mean_rel_pos": round(float(np.mean(f_pos)), 4),
            "pos_mw_p": round(p_pos_mw, 5),
            "p_word0_share_pct": round(100.0 * p_w0 / max(p_w0 + p_w1, 1), 2),
            "f_word0_share_pct": round(100.0 * f_w0 / max(f_w0 + f_w1, 1), 2),
            "word0_fisher_or": round(float(or_w0), 3),
            "word0_fisher_p": round(float(p_w0_f), 5),
        },
        "cross_section_pf_lexicon_sharing": {
            "n_top_pf_stems": len(top_pf),
            "blind_odd_even_freq_spearman_r": round(float(r_oe), 4),
            "blind_odd_even_freq_p": float(f"{p_oe:.3e}") if p_oe < 1e-4 else round(float(p_oe), 5),
            "balneo_vs_q20_cosine": round(cos_bq, 4),
            "balneo_vs_q20_spearman_r": round(float(r_bq), 4),
            "balneo_vs_q20_spearman_p": float(f"{p_bq:.3e}") if p_bq < 1e-4 else round(float(p_bq), 5),
            "q20_vs_other_prose_cosine": round(cos_qo, 4),
            "balneo_vs_other_prose_cosine": round(cos_bo, 4),
            "top10_line0_pf_stems": all_pf.most_common(10),
        },
        "same_line0_pf_to_nonpf_cooccurrence": {
            "n_lines_with_both": len(line_pairs),
            "observed_mi_bits": round(obs_mi, 4),
            "null_mean_mi_bits": round(float(np.mean(null_mis)), 4),
            "perm_p_500x": round((ge + 1) / (n_perm + 1), 4),
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    run_exp549()
