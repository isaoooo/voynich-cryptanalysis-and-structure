#!/usr/bin/env python3
"""
Exp546: Length-Matched Continuing -m vs Non-m Line Anatomy & Next-Line Coupling.

Prior-check context (src/check_prior_experiments.py):
  - Exp13: Across mid-paragraph line wraps, char-level Ending->Onset domino MI resets to ~0% (p=0.489).
  - Exp65: Physical right-margin slack does NOT drive -m (p=0.898).
  - Exp121B: Interior post-m/-g slot reset is NULL (p=0.957).
  - Exp542: Even matched by exact word count (3..14), continuing lines use -m at 1.78x the odds
            of paragraph-final lines (CMH p=0.00307), and -m rises steeply with continuing length (r=+0.944).

Tests on Currier-B/Other continuing body lines (8..12 words, exact length-stratified):
  1. Interior pure-68 root profile (Words 0..L-2, excluding final word) of -m-ending vs non-m-ending
     continuing lines (JSD + 500x within-length-stratum permutation + blind Odd->Even root log-OR).
  2. Next-line coupling: compare the NEXT line (same paragraph, line i+1) after an -m line vs after
     a non-m line:
       (a) Next-line first word w0 prefix/root JSD (500x within-length-stratum perm).
       (b) Next-line length (words) & probability that the NEXT line is the paragraph-final line!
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

OUT_JSON = ROOT / "results" / "exp546_length_matched_m_vs_nonm_line_anatomy_and_next_line_coupling.json"
STRATA = [8, 9, 10, 11, 12]


def _jsd_counts(c1: Counter, c2: Counter, vocab: list) -> float:
    p = np.array([c1[k] for k in vocab], dtype=float) + 0.5
    q = np.array([c2[k] for k in vocab], dtype=float) + 0.5
    p /= p.sum()
    q /= q.sum()
    m = 0.5 * (p + q)
    return float(0.5 * np.sum(p * np.log2(p / m)) + 0.5 * np.sum(q * np.log2(q / m)))


def _pref(w: str) -> str:
    for p in ("qo", "ch", "sh", "ot", "ok", "da", "ol", "o"):
        if w.startswith(p):
            return p
    return "other"


def run_exp546() -> dict:
    rng = random.Random(546)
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

    # Collect continuing body lines (exclude Line 0 and exclude final line) with len in 8..12
    items = []
    for fol, pl in paras:
        odd = _fnum(fol) % 2 == 1
        for li in range(1, len(pl) - 1):
            ws = pl[li]
            n = len(ws)
            if n not in STRATA:
                continue
            is_m = ws[-1][0].endswith("m")
            int_roots = [rt for _, rt in ws[:-1] if rt]
            nxt = pl[li + 1]
            nxt_is_final = (li + 1 == len(pl) - 1)
            nxt_w0_pref = _pref(nxt[0][0])
            nxt_w0_root = nxt[0][1] or "OTHER"
            items.append({
                "odd": odd, "n": n, "is_m": is_m,
                "int_roots": int_roots,
                "nxt_len": len(nxt),
                "nxt_is_final": nxt_is_final,
                "nxt_w0_pref": nxt_w0_pref,
                "nxt_w0_root": nxt_w0_root,
            })

    # Vocabularies
    root_vocab = [r for r, _ in Counter(r for it in items for r in it["int_roots"]).most_common(40)]
    pref_vocab = ["qo", "ch", "sh", "ot", "ok", "da", "ol", "o", "other"]

    def _int_jsd(flags):
        c_m, c_nm = Counter(), Counter()
        for it, fl in zip(items, flags):
            (c_m if fl else c_nm).update(it["int_roots"])
        return _jsd_counts(c_m, c_nm, root_vocab)

    def _nxt_pref_jsd(flags):
        c_m, c_nm = Counter(), Counter()
        for it, fl in zip(items, flags):
            (c_m if fl else c_nm)[it["nxt_w0_pref"]] += 1
        return _jsd_counts(c_m, c_nm, pref_vocab)

    obs_flags = [it["is_m"] for it in items]
    obs_int_jsd = _int_jsd(obs_flags)
    obs_nxt_pref_jsd = _nxt_pref_jsd(obs_flags)

    idx_by_n = defaultdict(list)
    for i, it in enumerate(items):
        idx_by_n[it["n"]].append(i)

    ge_int = ge_nxt = 0
    n_perm = 500
    for _ in range(n_perm):
        perm = list(obs_flags)
        for n, ids in idx_by_n.items():
            vals = [obs_flags[i] for i in ids]
            rng.shuffle(vals)
            for i, v in zip(ids, vals):
                perm[i] = v
        if _int_jsd(perm) >= obs_int_jsd - 1e-12:
            ge_int += 1
        if _nxt_pref_jsd(perm) >= obs_nxt_pref_jsd - 1e-12:
            ge_nxt += 1

    # Blind Odd->Even log-OR replication of interior pure roots in -m vs non-m lines
    def _root_lor(sub):
        cm, cnm = Counter(), Counter()
        tm = tnm = 0
        for it in sub:
            if it["is_m"]:
                cm.update(it["int_roots"]); tm += len(it["int_roots"])
            else:
                cnm.update(it["int_roots"]); tnm += len(it["int_roots"])
        return [float(np.log(((cm[r] + 1) / (tm + 40)) / ((cnm[r] + 1) / (tnm + 40)))) for r in root_vocab]

    r_oe_int, p_oe_int = spearmanr(_root_lor([it for it in items if it["odd"]]),
                                   _root_lor([it for it in items if not it["odd"]]))

    # Next-line length & next-line-is-paragraph-final test
    m_nxt_lens = [it["nxt_len"] for it in items if it["is_m"]]
    nm_nxt_lens = [it["nxt_len"] for it in items if not it["is_m"]]
    p_nxt_len = float(mannwhitneyu(m_nxt_lens, nm_nxt_lens, alternative="two-sided")[1])

    a = sum(1 for it in items if it["is_m"] and it["nxt_is_final"])
    b = sum(1 for it in items if it["is_m"] and not it["nxt_is_final"])
    c = sum(1 for it in items if not it["is_m"] and it["nxt_is_final"])
    d = sum(1 for it in items if not it["is_m"] and not it["nxt_is_final"])
    or_penult, p_penult = fisher_exact([[a, b], [c, d]])

    # Odd / Even penultimate check
    oe_pen = {}
    for par_lbl, flag in (("Odd", True), ("Even", False)):
        sub = [it for it in items if it["odd"] == flag]
        aa = sum(1 for it in sub if it["is_m"] and it["nxt_is_final"])
        bb = sum(1 for it in sub if it["is_m"] and not it["nxt_is_final"])
        cc = sum(1 for it in sub if not it["is_m"] and it["nxt_is_final"])
        dd = sum(1 for it in sub if not it["is_m"] and not it["nxt_is_final"])
        orr, pp = fisher_exact([[aa, bb], [cc, dd]])
        oe_pen[par_lbl] = {"m_next_final_pct": round(100 * aa / max(aa + bb, 1), 2),
                           "nonm_next_final_pct": round(100 * cc / max(cc + dd, 1), 2),
                           "or": round(float(orr), 3), "p": round(float(pp), 5)}

    res = {
        "experiment": "Exp546",
        "title": "Length-Matched Continuing -m vs Non-m Line Anatomy & Next-Line Coupling",
        "prior_check": ["Exp13", "Exp65", "Exp121", "Exp541", "Exp542"],
        "n_continuing_body_lines_8_to_12w": len(items),
        "n_m_lines": sum(obs_flags),
        "n_nonm_lines": len(items) - sum(obs_flags),
        "interior_root_anatomy_excl_final_word": {
            "jsd_bits": round(obs_int_jsd, 5),
            "length_stratified_perm_p_500x": round((ge_int + 1) / (n_perm + 1), 4),
            "blind_odd_even_root_lor_r": round(float(r_oe_int), 4),
            "blind_odd_even_root_lor_p": round(float(p_oe_int), 5),
        },
        "next_line_coupling": {
            "next_w0_prefix_jsd_bits": round(obs_nxt_pref_jsd, 5),
            "next_w0_prefix_perm_p_500x": round((ge_nxt + 1) / (n_perm + 1), 4),
            "m_mean_next_line_words": round(float(np.mean(m_nxt_lens)), 2),
            "nonm_mean_next_line_words": round(float(np.mean(nm_nxt_lens)), 2),
            "next_line_len_mw_p": round(p_nxt_len, 5),
            "m_followed_by_para_final_pct": round(100.0 * a / max(a + b, 1), 2),
            "nonm_followed_by_para_final_pct": round(100.0 * c / max(c + d, 1), 2),
            "penultimate_fisher_or": round(float(or_penult), 3),
            "penultimate_fisher_p": round(float(p_penult), 5),
            "blind_odd_even_penultimate": oe_pen,
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    run_exp546()
