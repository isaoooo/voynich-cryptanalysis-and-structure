#!/usr/bin/env python3
"""
Exp533: Decoding the Role of Q20 Opening-Card vs Closing-Card Roots —
Testing Pharma Lf/Lc Labels, Herbal-A Share & Horizontal-vs-Vertical Fractal Alignment!

Exp532 proved that Q20 starred paragraphs (n=231) progress vertically from Opening
to Closing cards (Blind Odd->Even vertical root pos r=+0.5013, p=1.79e-4).
Here we correlate each Q20 root's vertical paragraph position (0=Opening .. 1=Closing)
against 4 independent external coordinates:
  1. Pharma_Lf plant-part label enrichment (are Opening cards ingredients?)
  2. Pharma_Lc jar label enrichment (are Closing cards containers/storage?)
  3. Herbal-A vs Q20 prose share (are Opening cards botanical?)
  4. Horizontal 1-line position (0=Line-Start .. 1=Line-End) — testing whether
     vertical paragraph progression mirrors horizontal 1-line progression!
"""
import json
import math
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

OUT_JSON = ROOT / "results" / "exp533_q20_opening_vs_closing_roots_vs_pharma_labels_and_herbal_map.json"


def run_exp533() -> dict:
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
    prose_lines = []
    lf_toks, lc_toks = [], []

    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        if "P" in lt and len(ln.tokens) >= 2:
            tb = [_split_atomic(_peel(t.word, ROT_PREFS, CLOSE_SUFS), pos, cset) for t in ln.tokens]
            for blks in tb:
                for bi, b in enumerate(blks):
                    tot_blk[b] += 1
                    role_cnt[b]["STANDALONE" if len(blks) == 1 else ("LEFT_A" if bi == 0 else "RIGHT_B")] += 1
            prose_lines.append((ln, tb))
        elif ln.section == "P" and "Lf" in lt:
            for t in ln.tokens:
                lf_toks.append(_split_atomic(_peel(t.word, ROT_PREFS, CLOSE_SUFS), pos, cset))
        elif ln.section == "P" and "Lc" in lt:
            for t in ln.tokens:
                lc_toks.append(_split_atomic(_peel(t.word, ROT_PREFS, CLOSE_SUFS), pos, cset))

    top97 = [b for b, _ in tot_blk.most_common(97)]
    roots68 = set(b for b in top97 if (role_cnt[b]["STANDALONE"] / max(sum(role_cnt[b].values()), 1) >= 0.50))

    # Gather Q20 vertical positions, horizontal inline positions, Herbal-A share, and Lf/Lc enrichment
    hpos = defaultdict(list)
    sec_cnt = defaultdict(Counter)
    prose_cnt = Counter()
    q20_paras = []
    cur, cur_fol = [], None

    for ln, tb in prose_lines:
        fn = _fnum(ln.folio)
        n = len(tb)
        seq = []
        for j, blks in enumerate(tb):
            cands = [b for b in blks if b in roots68]
            if cands:
                rt = cands[-1]
                seq.append(rt)
                prose_cnt[rt] += 1
                if n >= 3:
                    hpos[rt].append(j / (n - 1))
                if ln.section == "H" and str(ln.language) == "A":
                    sec_cnt[rt]["Herbal_A"] += 1
                elif 103 <= fn <= 116:
                    sec_cnt[rt]["Q20"] += 1
        if 103 <= fn <= 116:
            is_start = bool(getattr(ln, "is_para_start_line", False))
            if is_start or ln.folio != cur_fol:
                if len(cur) >= 3:
                    q20_paras.append(cur)
                cur, cur_fol = [], ln.folio
            cur.append(seq)
    if len(cur) >= 3:
        q20_paras.append(cur)

    vpos = defaultdict(list)
    for plines in q20_paras:
        m = len(plines)
        for li, seq in enumerate(plines):
            vrel = li / (m - 1)
            for rt in seq:
                vpos[rt].append(vrel)

    lf_cnt, lc_cnt = Counter(), Counter()
    for blks in lf_toks:
        cands = [b for b in blks if b in roots68]
        if cands:
            lf_cnt[cands[-1]] += 1
    for blks in lc_toks:
        cands = [b for b in blks if b in roots68]
        if cands:
            lc_cnt[cands[-1]] += 1

    tot_lf = max(sum(lf_cnt.values()), 1)
    tot_lc = max(sum(lc_cnt.values()), 1)
    tot_pr = max(sum(prose_cnt.values()), 1)

    tested = [r for r in sorted(roots68) if len(vpos[r]) >= 20]
    v_vec, h_vec, lf_vec, lc_vec, ha_vec = [], [], [], [], []
    for r in tested:
        v_vec.append(float(np.mean(vpos[r])))
        h_vec.append(float(np.mean(hpos[r])) if hpos[r] else 0.5)
        p_pr = (prose_cnt[r] + 0.5) / (tot_pr + 34.0)
        lf_vec.append(math.log2(((lf_cnt[r] + 0.5) / (tot_lf + 34.0)) / p_pr))
        lc_vec.append(math.log2(((lc_cnt[r] + 0.5) / (tot_lc + 34.0)) / p_pr))
        ha_vec.append(sec_cnt[r]["Herbal_A"] / max(sec_cnt[r]["Herbal_A"] + sec_cnt[r]["Q20"], 1))

    def _sp(x, y):
        rv, pv = spearmanr(x, y)
        return {"spearman_r": round(float(rv), 4), "p_value": float(f"{pv:.3e}") if pv < 1e-4 else round(float(pv), 5)}

    corrs = {
        "vertical_pos_vs_horizontal_inline_pos": _sp(v_vec, h_vec),
        "vertical_pos_vs_pharma_Lf_enrichment": _sp(v_vec, lf_vec),
        "vertical_pos_vs_pharma_Lc_enrichment": _sp(v_vec, lc_vec),
        "vertical_pos_vs_herbalA_share": _sp(v_vec, ha_vec),
    }

    out = {
        "experiment": "Exp533",
        "n_q20_roots_tested": len(tested),
        "correlations_with_q20_vertical_paragraph_pos": corrs,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp533 (Q20 Vertical Opening/Closing Roots External Role Audit) saved to {OUT_JSON}")
    for k, d in corrs.items():
        print(f"  {k:40s}: r={d['spearman_r']:+.4f} (p={d['p_value']})")
    return out


if __name__ == "__main__":
    run_exp533()
