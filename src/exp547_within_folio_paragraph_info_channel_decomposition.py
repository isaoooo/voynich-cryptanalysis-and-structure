#!/usr/bin/env python3
"""
Exp547: Within-Folio Paragraph-to-Paragraph Information Channel Decomposition of Pure 68 Roots.

Prior-check context (src/check_prior_experiments.py):
  - Attacks W1/W2 (5.705 bits/word residual diversity inside a single folio).
  - Exp314: Within-5-slot residual folio lock was null on Scribe 1 (p=0.299).
  - Exp514: Split 68 pure roots into 22 Universal vs 46 Specialist across sections.
  - Exp524: 68 pure roots form a smooth continuum (not discrete islands, p=0.293).
  - Exp539/540: Line 0 is Header Mode -> here we strictly use BODY lines (Lines 1..N) only!

Tests on multi-paragraph Currier-B/Other folios (>= 3 paragraphs of >= 3 lines each):
  1. For each pure-68 root on body lines (1..N), compute its within-folio paragraph-switching
     index = excess chi2 / token-count concentration across paragraphs of the SAME folio
     (observed mean within-folio variance / multinomial null expectation, i.e. within-folio
     paragraph Fano dispersion).
  2. Test whether the ranking of 68 pure roots into Paragraph-Switching Topic Roots vs
     Folio-Constant Operator Roots replicates blind Odd -> Even folios (Spearman r, p).
  3. Test whether paragraph-switching dispersion correlates with cross-section IDF / Universal-22
     status (Exp514) and horizontal line position (Exp515).
"""
import json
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

OUT_JSON = ROOT / "results" / "exp547_within_folio_paragraph_info_channel_decomposition.json"


def run_exp547() -> dict:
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
    roots68 = sorted(b for b in top97 if (role_cnt[b]["STANDALONE"] / max(sum(role_cnt[b].values()), 1) >= 0.50))
    r68_set = set(roots68)

    # Track horizontal mean position & folio IDF for each pure-68 root
    pos_sum = defaultdict(float)
    pos_n = defaultdict(int)
    fol_doc = defaultdict(set)
    all_fols = set()

    paras = []
    cur, cur_fol, cur_ok = [], None, False
    for ln, tb in all_prose:
        is_start = bool(getattr(ln, "is_para_start_line", False))
        if is_start or ln.folio != cur_fol:
            if len(cur) >= 3 and cur_ok:
                paras.append((cur_fol, cur))
            cur, cur_fol = [], ln.folio
            cur_ok = not (ln.section == "H" and str(ln.language) == "A")
        all_fols.add(ln.folio)
        L = len(ln.tokens)
        toks = []
        for wi, (t, blks) in enumerate(zip(ln.tokens, tb)):
            cands = [b for b in blks if b in r68_set]
            rt = cands[-1] if cands else ""
            if rt:
                pos_sum[rt] += wi / max(L - 1, 1)
                pos_n[rt] += 1
                fol_doc[rt].add(ln.folio)
            toks.append(rt)
        cur.append(toks)
    if len(cur) >= 3 and cur_ok:
        paras.append((cur_fol, cur))

    # Group body-only (Lines 1..N) root counts by folio
    by_folio = defaultdict(list)
    for fol, pl in paras:
        body_roots = [rt for ln_ in pl[1:] for rt in ln_ if rt]
        if len(body_roots) >= 5:
            by_folio[fol].append(Counter(body_roots))

    multi_fols = {fol: plist for fol, plist in by_folio.items() if len(plist) >= 3}

    def _compute_dispersion(fol_subset: dict) -> dict:
        # For each root, pool Pearson chi2 / df across folios where root appears >= 3 times
        chi_sum = defaultdict(float)
        df_sum = defaultdict(int)
        tot_occ = defaultdict(int)
        for fol, plist in fol_subset.items():
            p_lens = np.array([sum(c.values()) for c in plist], dtype=float)
            N_fol = p_lens.sum()
            probs = p_lens / N_fol
            K = len(plist)
            for rt in roots68:
                obs = np.array([c[rt] for c in plist], dtype=float)
                n_rt = obs.sum()
                if n_rt < 3:
                    continue
                exp = n_rt * probs
                # Pearson chi2 / (K - 1) = within-folio paragraph dispersion ratio (>1 = paragraph-clustered)
                chi2 = float(np.sum((obs - exp) ** 2 / np.maximum(exp, 1e-9)))
                chi_sum[rt] += chi2
                df_sum[rt] += (K - 1)
                tot_occ[rt] += int(n_rt)
        out = {}
        for rt in roots68:
            if df_sum[rt] >= 5:
                out[rt] = {"disp": chi_sum[rt] / df_sum[rt], "df": df_sum[rt], "occ": tot_occ[rt]}
        return out

    disp_all = _compute_dispersion(multi_fols)
    disp_odd = _compute_dispersion({f: p for f, p in multi_fols.items() if _fnum(f) % 2 == 1})
    disp_even = _compute_dispersion({f: p for f, p in multi_fols.items() if _fnum(f) % 2 == 0})

    shared = sorted(set(disp_odd) & set(disp_even))
    r_oe, p_oe = spearmanr([disp_odd[r]["disp"] for r in shared],
                           [disp_even[r]["disp"] for r in shared]) if len(shared) >= 5 else (0.0, 1.0)

    # Pooled test: is median dispersion across roots > 1.0?
    all_vals = [v["disp"] for v in disp_all.values()]
    gt1 = sum(1 for v in all_vals if v > 1.0)

    # Correlate dispersion with folio-IDF and horizontal line position
    n_f = len(all_fols)
    ranked = []
    for rt, d in disp_all.items():
        idf = float(np.log2(n_f / max(len(fol_doc[rt]), 1)))
        hpos = pos_sum[rt] / max(pos_n[rt], 1)
        ranked.append({
            "root": rt,
            "within_folio_para_dispersion": round(d["disp"], 3),
            "df": d["df"],
            "occ": d["occ"],
            "folio_idf_bits": round(idf, 3),
            "mean_horiz_pos": round(hpos, 3),
        })
    ranked.sort(key=lambda x: -x["within_folio_para_dispersion"])

    r_idf, p_idf = spearmanr([x["within_folio_para_dispersion"] for x in ranked],
                             [x["folio_idf_bits"] for x in ranked])
    r_hpos, p_hpos = spearmanr([x["within_folio_para_dispersion"] for x in ranked],
                               [x["mean_horiz_pos"] for x in ranked])

    # Q20-only vs Balneo-only check
    q20_fols = {f: p for f, p in multi_fols.items() if 103 <= _fnum(f) <= 116}
    bal_fols = {f: p for f, p in multi_fols.items() if 75 <= _fnum(f) <= 84}
    dq = _compute_dispersion(q20_fols)
    db = _compute_dispersion(bal_fols)
    sh_qb = sorted(set(dq) & set(db))
    r_qb, p_qb = spearmanr([dq[r]["disp"] for r in sh_qb], [db[r]["disp"] for r in sh_qb]) if len(sh_qb) >= 5 else (0.0, 1.0)

    res = {
        "experiment": "Exp547",
        "title": "Within-Folio Paragraph-to-Paragraph Information Channel Decomposition (Pure 68 Roots, Body Lines Only)",
        "prior_check": ["Exp314", "Exp514", "Exp515", "Exp524", "Exp530", "Exp539"],
        "n_multi_paragraph_folios": len(multi_fols),
        "n_roots_evaluated": len(ranked),
        "mean_dispersion": round(float(np.mean(all_vals)), 3),
        "median_dispersion": round(float(np.median(all_vals)), 3),
        "roots_above_null_1_0": f"{gt1}/{len(all_vals)}",
        "blind_odd_even_replication": {
            "n_shared_roots": len(shared),
            "spearman_r": round(float(r_oe), 4),
            "p_value": float(f"{p_oe:.3e}") if p_oe < 1e-4 else round(float(p_oe), 5),
        },
        "cross_section_q20_vs_balneo": {
            "n_shared_roots": len(sh_qb),
            "spearman_r": round(float(r_qb), 4),
            "p_value": round(float(p_qb), 5),
        },
        "correlations": {
            "dispersion_vs_folio_idf_r": round(float(r_idf), 4),
            "dispersion_vs_folio_idf_p": float(f"{p_idf:.3e}") if p_idf < 1e-4 else round(float(p_idf), 5),
            "dispersion_vs_horiz_pos_r": round(float(r_hpos), 4),
            "dispersion_vs_horiz_pos_p": round(float(p_hpos), 5),
        },
        "top10_paragraph_switching_topic_roots": ranked[:10],
        "bottom10_folio_constant_operator_roots": ranked[-10:],
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    run_exp547()
