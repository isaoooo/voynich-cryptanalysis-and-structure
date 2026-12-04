#!/usr/bin/env python3
"""
Exp541: Paragraph-Closing Short Line Marker vs Natural Wrap-Truncation Audit!

Exp532 showed that Q20 starred recipes end on a markedly short closing line (~6.7 words
vs ~11.4 words in Mid Body). Exp536 showed that removing Line 0 collapses the global
Balneo<->Q20 vertical correlation to r=+0.052 (null).
Here we test the SPECIFIC closing-line hypothesis directly with strict controls:
  1. PARAGRAPH-FINAL WORD vs BODY LINE-FINAL WORD (controls for ordinary line-finality!):
     Does the very last word of a paragraph carry special endings (-m, -g, -y, -n, -r, -l,
     -s, -dy, -in, -ol, -ar, -al, -or) or closing roots at rates significantly different
     from ordinary line-final words on Body lines (Lines 1..L-2)?
  2. LENGTH-MATCHED TRUNCATION CONTROL:
     Compare Closing Line interior (excluding final word) against the FIRST K WORDS
     (length-matched!) of Body lines (Lines 1..L-2) using JSD & permutation test.
     If JSD is null once length-matched, then the closing line interior is pure wrap-truncation!
  3. Blind Odd -> Even folio replication of any paragraph-final word marker!
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import chi2_contingency, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp494_core_stem_strict_char_dag_topological_order_audit import _learn_dag_order
from exp502_atomic_dag_block_vocabulary_compression_and_typology import _split_atomic

OUT_JSON = ROOT / "results" / "exp541_paragraph_closing_short_line_marker_and_truncation_test.json"


def _jsd(c1: Counter, c2: Counter) -> float:
    keys = set(c1.keys()) | set(c2.keys())
    n1 = max(sum(c1.values()), 1)
    n2 = max(sum(c2.values()), 1)
    js = 0.0
    for k in keys:
        p = c1[k] / n1
        q = c2[k] / n2
        m = 0.5 * (p + q)
        if p > 0:
            js += 0.5 * p * np.log2(p / m)
        if q > 0:
            js += 0.5 * q * np.log2(q / m)
    return float(js)


def _ending_bucket(w: str) -> str:
    for suf in ("edy", "ody", "ain", "aiin", "am", "om", "im", "ar", "al", "or", "ol", "dy", "in", "hy", "ey"):
        if w.endswith(suf):
            return "-" + suf
    if w:
        return "-" + w[-1]
    return "-other"


def run_exp541() -> dict:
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

    # Build multi-line paragraphs (n_lines >= 3) across Balneo, Q20, Herbal_B, Other_Prose
    paras = []
    cur, cur_fol, cur_sec = [], None, None
    for ln, tb in all_prose:
        fn = _fnum(ln.folio)
        if 75 <= fn <= 84:
            sec = "Balneo"
        elif 103 <= fn <= 116:
            sec = "Q20"
        elif ln.section == "H" and str(ln.language) == "B":
            sec = "Herbal_B"
        elif ln.section == "H" and str(ln.language) == "A":
            sec = "Herbal_A"
        else:
            sec = "Other_Prose"

        is_start = bool(getattr(ln, "is_para_start_line", False))
        if is_start or ln.folio != cur_fol:
            if len(cur) >= 3:
                paras.append((cur_fol, cur_sec, cur))
            cur, cur_fol, cur_sec = [], ln.folio, sec
        tok_list = []
        for t, blks in zip(ln.tokens, tb):
            cands = [b for b in blks if b in roots68]
            rt = cands[-1] if cands else ""
            tok_list.append((t.word, rt))
        cur.append(tok_list)
    if len(cur) >= 3:
        paras.append((cur_fol, cur_sec, cur))

    # Focus on Currier-B / Other Prose (where 2-stage header->body holds) AND test Q20/Balneo individually
    b_paras = [(f, s, p) for f, s, p in paras if s in ("Balneo", "Q20", "Herbal_B", "Other_Prose")]

    # 1. Paragraph-Final Word vs Body Line-Final Word (Lines 1..L-2)
    pf_end = Counter()
    bf_end = Counter()
    pf_end_odd, bf_end_odd = Counter(), Counter()
    pf_end_even, bf_end_even = Counter(), Counter()
    pf_len, bf_len = [], []
    pf_line_lens, bf_line_lens = [], []

    # Track specific candidate closing endings
    cand_sufs = ["-m", "-am", "-om", "-y", "-dy", "-edy", "-n", "-in", "-ain", "-r", "-ar", "-or", "-l", "-al", "-ol", "-s"]
    pf_cand = Counter()
    bf_cand = Counter()
    n_pf, n_bf = 0, 0

    for fol, sec, plines in b_paras:
        is_odd = (_fnum(fol) % 2 == 1)
        # Body lines: 1 .. L-2
        for bl in plines[1:-1]:
            if not bl:
                continue
            w = bl[-1][0]
            eb = _ending_bucket(w)
            bf_end[eb] += 1
            if is_odd:
                bf_end_odd[eb] += 1
            else:
                bf_end_even[eb] += 1
            bf_len.append(len(w))
            bf_line_lens.append(len(bl))
            n_bf += 1
            for cs in cand_sufs:
                if w.endswith(cs[1:]):
                    bf_cand[cs] += 1

        # Closing line: L-1
        cl = plines[-1]
        if cl:
            w = cl[-1][0]
            eb = _ending_bucket(w)
            pf_end[eb] += 1
            if is_odd:
                pf_end_odd[eb] += 1
            else:
                pf_end_even[eb] += 1
            pf_len.append(len(w))
            pf_line_lens.append(len(cl))
            n_pf += 1
            for cs in cand_sufs:
                if w.endswith(cs[1:]):
                    pf_cand[cs] += 1

    # Chi-square on each candidate closing ending: Paragraph-Final vs Body Line-Final
    ending_tests = {}
    for cs in cand_sufs:
        c1, c2 = pf_cand[cs], bf_cand[cs]
        r1 = 100.0 * c1 / max(n_pf, 1)
        r2 = 100.0 * c2 / max(n_bf, 1)
        ratio = r1 / max(r2, 1e-6)
        if (c1 + c2) >= 10:
            _, pv, _, _ = chi2_contingency([[c1, n_pf - c1], [c2, n_bf - c2]])
        else:
            pv = 1.0
        ending_tests[cs] = {
            "para_final_pct": round(r1, 2),
            "body_line_final_pct": round(r2, 2),
            "ratio_pf_over_bf": round(ratio, 3),
            "p_value": float(f"{pv:.3e}") if pv < 1e-4 else round(float(pv), 5),
        }

    # Blind Odd -> Even replication of log-ratio of ending buckets (Para-Final / Body Line-Final)
    common_eb = [e for e in sorted(set(pf_end.keys()) | set(bf_end.keys())) if (pf_end[e] + bf_end[e]) >= 20]
    def _lrat(c1, c2, keys):
        n1, n2 = max(sum(c1.values()), 1), max(sum(c2.values()), 1)
        return [float(np.log2(((c1[k] + 0.5) / (n1 + 1.0)) / ((c2[k] + 0.5) / (n2 + 1.0)))) for k in keys]

    odd_lr = _lrat(pf_end_odd, bf_end_odd, common_eb)
    even_lr = _lrat(pf_end_even, bf_end_even, common_eb)
    r_oe, p_oe = spearmanr(odd_lr, even_lr) if len(common_eb) >= 6 else (0.0, 1.0)

    # 2. LENGTH-MATCHED TRUNCATION CONTROL on Closing Line Interior (excluding final word)
    # For each paragraph, take Closing Line words[:-1] (length k) and compare pure roots against
    # the FIRST k words of Body Lines 1..L-2 (strictly length-matched!)
    rng = np.random.default_rng(42)
    cl_int_roots = []
    bd_trunc_roots = []
    bd_full_roots = []
    for fol, sec, plines in b_paras:
        cl = plines[-1]
        k = len(cl) - 1
        if k < 1:
            continue
        c_seq = [rt for _, rt in cl[:-1] if rt]
        if c_seq:
            cl_int_roots.append(c_seq)
        for bl in plines[1:-1]:
            bt = [rt for _, rt in bl[:k] if rt]
            if bt:
                bd_trunc_roots.append(bt)
            bf = [rt for _, rt in bl[:-1] if rt]
            if bf:
                bd_full_roots.append(bf)

    c_cl = Counter(r for s in cl_int_roots for r in s)
    c_bt = Counter(r for s in bd_trunc_roots for r in s)
    c_bf = Counter(r for s in bd_full_roots for r in s)

    jsd_trunc = _jsd(c_cl, c_bt)
    jsd_full = _jsd(c_cl, c_bf)

    # Permutation test for JSD(Closing Interior vs Length-Matched Body Prefix)
    pool = cl_int_roots + bd_trunc_roots
    n_cl_lines = len(cl_int_roots)
    ge = 0
    n_perm = 500
    for _ in range(n_perm):
        perm = rng.permutation(len(pool))
        a = Counter(r for idx in perm[:n_cl_lines] for r in pool[idx])
        b = Counter(r for idx in perm[n_cl_lines:] for r in pool[idx])
        if _jsd(a, b) >= jsd_trunc - 1e-12:
            ge += 1
    p_jsd_trunc = (ge + 1) / (n_perm + 1)

    # Also test JSD(Para-Final Word Endings vs Body Line-Final Word Endings) with permutation
    pf_eb_list = [_ending_bucket(pl[-1][-1][0]) for _, _, pl in b_paras if pl[-1]]
    bf_eb_list = [_ending_bucket(bl[-1][0]) for _, _, pl in b_paras for bl in pl[1:-1] if bl]
    jsd_pf_bf = _jsd(Counter(pf_eb_list), Counter(bf_eb_list))
    eb_pool = pf_eb_list + bf_eb_list
    n_p = len(pf_eb_list)
    ge_eb = 0
    for _ in range(n_perm):
        perm = rng.permutation(len(eb_pool))
        a = Counter(eb_pool[idx] for idx in perm[:n_p])
        b = Counter(eb_pool[idx] for idx in perm[n_p:])
        if _jsd(a, b) >= jsd_pf_bf - 1e-12:
            ge_eb += 1
    p_jsd_pf_bf = (ge_eb + 1) / (n_perm + 1)

    res = {
        "experiment": "Exp541",
        "title": "Paragraph-Closing Short Line Marker vs Natural Wrap-Truncation Control",
        "n_currier_b_other_paras_ge3lines": len(b_paras),
        "mean_closing_line_words": round(float(np.mean(pf_line_lens)), 2),
        "mean_body_line_words": round(float(np.mean(bf_line_lens)), 2),
        "para_final_vs_body_line_final_word": {
            "n_para_final_words": n_pf,
            "n_body_line_final_words": n_bf,
            "mean_para_final_word_chars": round(float(np.mean(pf_len)), 2),
            "mean_body_line_final_word_chars": round(float(np.mean(bf_len)), 2),
            "ending_jsd_bits": round(jsd_pf_bf, 4),
            "ending_jsd_perm_p": round(p_jsd_pf_bf, 4),
            "odd_to_even_ending_enrichment_r": round(float(r_oe), 4),
            "odd_to_even_ending_enrichment_p": float(f"{p_oe:.3e}") if p_oe < 1e-4 else round(float(p_oe), 5),
            "candidate_endings": ending_tests,
        },
        "length_matched_truncation_control": {
            "closing_interior_vs_full_body_jsd_bits": round(jsd_full, 4),
            "closing_interior_vs_length_matched_body_prefix_jsd_bits": round(jsd_trunc, 4),
            "length_matched_perm_p": round(p_jsd_trunc, 4),
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    run_exp541()
