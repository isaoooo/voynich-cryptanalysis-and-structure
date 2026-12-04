#!/usr/bin/env python3
"""
Exp540: Line-0 Internal Slot Anatomy & Word-0 Removal Confound Control!

Exp536 proved that the shared Balneo<->Q20 vertical paragraph grammar lives 100% on
Line 0 (@P0), driven by Top-6 Opening Roots (fch, pch, pa, tsh, ted, to), qo- prefix,
and gallows (p/f/k/t).
CRITICAL CONFOUND QUESTION:
  Is Line 0 a true FULL-LINE HEADER (special across Words 1..end), OR is it merely a
  SINGLE PARAGRAPH-INITIAL WORD (Word 0 — like a medieval rubricated/gallows drop-cap),
  with Words 1..end of Line 0 behaving identically to ordinary Body lines?

We dissect Line 0 vs Body across 4 intra-line slots:
  - Slot 0 (very first word of the line, index 0)
  - Slot Early (words 1..2)
  - Slot Mid (middle words)
  - Slot Final (very last word of the line)
And we run the decisive WORD-0 REMOVAL TEST:
  1. Re-run Balneo<->Q20 vertical correlation after removing ONLY Word 0 of Line 0
     (keeping Words 1..end of Line 0 + all Body lines)!
  2. Compare Line 0 (Words 1..end) vs Body (Words 1..end) for Top-6 Opening Roots,
     p/f-gallows, k/t-gallows, qo- prefix, and -edy suffix!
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

OUT_JSON = ROOT / "results" / "exp540_line0_header_internal_slot_grammar_and_opening_roots.json"
TOP6_OPEN = {"fch", "pch", "pa", "tsh", "ted", "to"}


def _slot_of(idx: int, n: int) -> str:
    if idx == 0:
        return "Slot0_FirstWord"
    if idx == n - 1:
        return "Slot3_FinalWord"
    if idx <= 2:
        return "Slot1_Early_w1_2"
    return "Slot2_Mid"


def _feat_flags(w: str, rt: str) -> dict:
    return {
        "top6_open_root": int(rt in TOP6_OPEN),
        "pf_gallows": int(("p" in w) or ("f" in w)),
        "kt_gallows": int(("k" in w) or ("t" in w)),
        "qo_prefix": int(w.startswith("qo")),
        "edy_suffix": int(w.endswith("edy")),
    }


def _rate_compare(c_l0: int, n_l0: int, c_bd: int, n_bd: int) -> dict:
    r0 = 100.0 * c_l0 / max(n_l0, 1)
    rb = 100.0 * c_bd / max(n_bd, 1)
    ratio = r0 / max(rb, 1e-6)
    table = [[c_l0, max(n_l0 - c_l0, 0)], [c_bd, max(n_bd - c_bd, 0)]]
    if min(n_l0, n_bd) >= 5 and (c_l0 + c_bd) > 0 and (n_l0 - c_l0 + n_bd - c_bd) > 0:
        _, pv, _, _ = chi2_contingency(table)
    else:
        pv = 1.0
    return {
        "line0_pct": round(r0, 2),
        "body_pct": round(rb, 2),
        "ratio_l0_over_body": round(ratio, 3),
        "p_value": float(f"{pv:.3e}") if pv < 1e-4 else round(float(pv), 5),
    }


def run_exp540() -> dict:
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

    # Build paragraphs for Balneo & Q20 (plus all Currier-B prose for slot anatomy)
    sec_paras = defaultdict(list)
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
                sec_paras[cur_sec].append((cur_fol, cur))
            cur, cur_fol, cur_sec = [], ln.folio, sec

        tok_list = []
        for t, blks in zip(ln.tokens, tb):
            cands = [b for b in blks if b in roots68]
            rt = cands[-1] if cands else ""
            tok_list.append((t.word, rt))
        cur.append(tok_list)
    if len(cur) >= 3:
        sec_paras[cur_sec].append((cur_fol, cur))

    # 1. Slot anatomy across Balneo + Q20 (and separately Odd vs Even folios)
    feats = ["top6_open_root", "pf_gallows", "kt_gallows", "qo_prefix", "edy_suffix"]
    slots = ["Slot0_FirstWord", "Slot1_Early_w1_2", "Slot2_Mid", "Slot3_FinalWord"]

    slot_cnt = {kind: {sl: Counter() for sl in slots} for kind in ("L0", "BODY")}
    slot_n = {kind: Counter() for kind in ("L0", "BODY")}

    w1plus_cnt = {kind: Counter() for kind in ("L0", "BODY")}
    w1plus_n = Counter()
    # Odd vs Even blind split for W1..end
    w1plus_oe = {par: {kind: Counter() for kind in ("L0", "BODY")} for par in ("Odd", "Even")}
    w1plus_oe_n = {par: Counter() for par in ("Odd", "Even")}

    for sec in ("Balneo", "Q20"):
        for fol, plines in sec_paras[sec]:
            par = "Odd" if _fnum(fol) % 2 == 1 else "Even"
            for li, tok_list in enumerate(plines):
                kind = "L0" if li == 0 else "BODY"
                n = len(tok_list)
                for wi, (w, rt) in enumerate(tok_list):
                    sl = _slot_of(wi, n)
                    fl = _feat_flags(w, rt)
                    slot_n[kind][sl] += 1
                    for f in feats:
                        slot_cnt[kind][sl][f] += fl[f]
                    if wi >= 1:
                        w1plus_n[kind] += 1
                        w1plus_oe_n[par][kind] += 1
                        for f in feats:
                            w1plus_cnt[kind][f] += fl[f]
                            w1plus_oe[par][kind][f] += fl[f]

    slot_anatomy = {}
    for sl in slots:
        slot_anatomy[sl] = {
            "n_line0_tokens": int(slot_n["L0"][sl]),
            "n_body_tokens": int(slot_n["BODY"][sl]),
            "features": {
                f: _rate_compare(slot_cnt["L0"][sl][f], slot_n["L0"][sl], slot_cnt["BODY"][sl][f], slot_n["BODY"][sl])
                for f in feats
            },
        }

    words1plus_control = {
        "n_line0_w1plus_tokens": int(w1plus_n["L0"]),
        "n_body_w1plus_tokens": int(w1plus_n["BODY"]),
        "features": {
            f: _rate_compare(w1plus_cnt["L0"][f], w1plus_n["L0"], w1plus_cnt["BODY"][f], w1plus_n["BODY"])
            for f in feats
        },
        "blind_odd_vs_even_ratio_l0_over_body": {
            f: {
                "odd_ratio": _rate_compare(
                    w1plus_oe["Odd"]["L0"][f], w1plus_oe_n["Odd"]["L0"],
                    w1plus_oe["Odd"]["BODY"][f], w1plus_oe_n["Odd"]["BODY"],
                )["ratio_l0_over_body"],
                "even_ratio": _rate_compare(
                    w1plus_oe["Even"]["L0"][f], w1plus_oe_n["Even"]["L0"],
                    w1plus_oe["Even"]["BODY"][f], w1plus_oe_n["Even"]["BODY"],
                )["ratio_l0_over_body"],
            }
            for f in feats
        },
    }

    # 2. DECISIVE WORD-0 REMOVAL VERTICAL CORRELATION TEST (Balneo <-> Q20)
    # Remove ONLY Word 0 of Line 0 (keep Words 1..end of Line 0 + all Body lines!)
    vpos_full = {s: defaultdict(list) for s in ("Balneo", "Q20")}
    vpos_no_w0 = {s: defaultdict(list) for s in ("Balneo", "Q20")}
    for sec in ("Balneo", "Q20"):
        for _, plines in sec_paras[sec]:
            m = len(plines)
            for li, tok_list in enumerate(plines):
                for wi, (w, rt) in enumerate(tok_list):
                    if not rt:
                        continue
                    vpos_full[sec][rt].append(li / (m - 1))
                    if not (li == 0 and wi == 0):
                        vpos_no_w0[sec][rt].append(li / (m - 1))

    sh_full = [r for r in sorted(roots68) if len(vpos_full["Balneo"][r]) >= 10 and len(vpos_full["Q20"][r]) >= 10]
    r_full, p_full = spearmanr(
        [float(np.mean(vpos_full["Balneo"][r])) for r in sh_full],
        [float(np.mean(vpos_full["Q20"][r])) for r in sh_full],
    )
    sh_nw0 = [r for r in sorted(roots68) if len(vpos_no_w0["Balneo"][r]) >= 10 and len(vpos_no_w0["Q20"][r]) >= 10]
    r_nw0, p_nw0 = spearmanr(
        [float(np.mean(vpos_no_w0["Balneo"][r])) for r in sh_nw0],
        [float(np.mean(vpos_no_w0["Q20"][r])) for r in sh_nw0],
    )

    res = {
        "experiment": "Exp540",
        "title": "Line-0 Internal Slot Anatomy & Word-0 Removal Confound Control",
        "slot_anatomy_balneo_q20": slot_anatomy,
        "line0_words1plus_vs_body_words1plus": words1plus_control,
        "word0_removal_vertical_correlation_test": {
            "full_paragraph_balneo_q20_r": round(float(r_full), 4),
            "full_paragraph_p": float(f"{p_full:.3e}") if p_full < 1e-4 else round(float(p_full), 5),
            "no_line0_word0_balneo_q20_r": round(float(r_nw0), 4),
            "no_line0_word0_p": float(f"{p_nw0:.3e}") if p_nw0 < 1e-4 else round(float(p_nw0), 5),
            "n_shared_roots_no_w0": len(sh_nw0),
            "verdict": (
                "FULL_LINE0_HEADER_SURVIVES_WITHOUT_WORD0"
                if (r_nw0 > 0.35 and p_nw0 < 0.01)
                else "WORD0_ONLY_DROP_CAP"
            ),
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    run_exp540()
