#!/usr/bin/env python3
"""
Exp532: Quire 20 Starred-Paragraph Card Progression Audit — Opening Card (Line 1)
vs Middle Cards vs Closing Card (Last Line)!

Quire 20 (f103r-f116r) consists of short starred paragraphs (recipes/entries),
typically 3-7 lines long. Here we test whether the cards inside a single starred
paragraph follow a systematic top-to-bottom progression (Opening -> Middle -> Closing):
  1. Pure-68 root vocabulary JSD (500x perm): Opening vs Middle, Closing vs Middle,
     and Opening vs Closing!
  2. Structural card shifts across Opening / Middle / Closing: mean tokens per card,
     Early-root share, Late-root share, and Left-Head rate.
  3. Blind Odd -> Even replication of per-root paragraph-vertical position
     (mean vertical rank 0.0=Opening .. 1.0=Closing across the 68 pure roots)!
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
from exp527_1line_templates_by_section_and_paragraph_header_vs_body import _perm_jsd_p

OUT_JSON = ROOT / "results" / "exp532_q20_star_paragraph_line_progression_first_vs_mid_vs_last_card.json"


def run_exp532() -> dict:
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

    # Group Q20 (f103..f116) lines into paragraphs using is_para_start_line
    paragraphs = []
    cur = []
    cur_fol = None
    for ln, tb in all_prose:
        fn = _fnum(ln.folio)
        if not (103 <= fn <= 116):
            continue
        is_start = bool(getattr(ln, "is_para_start_line", False))
        if is_start or ln.folio != cur_fol:
            if len(cur) >= 3:
                paragraphs.append((cur_fol, cur))
            cur = []
            cur_fol = ln.folio
        seq = [cands[-1] for blks in tb if (cands := [b for b in blks if b in roots68])]
        cur.append((len(ln.tokens), seq))
    if len(cur) >= 3:
        paragraphs.append((cur_fol, cur))

    open_roots, mid_roots, close_roots = [], [], []
    open_lens, mid_lens, close_lens = [], [], []
    vpos_odd = defaultdict(list)
    vpos_even = defaultdict(list)

    for fol, plines in paragraphs:
        is_odd = (_fnum(fol) % 2 == 1)
        m = len(plines)
        for li, (tok_len, seq) in enumerate(plines):
            vrel = li / (m - 1)
            for r in seq:
                (vpos_odd if is_odd else vpos_even)[r].append(vrel)
            if li == 0:
                open_roots.extend(seq)
                open_lens.append(tok_len)
            elif li == m - 1:
                close_roots.extend(seq)
                close_lens.append(tok_len)
            else:
                mid_roots.extend(seq)
                mid_lens.append(tok_len)

    jsd_om, p_om = _perm_jsd_p(open_roots, mid_roots, seed=5321, n_perm=500)
    jsd_cm, p_cm = _perm_jsd_p(close_roots, mid_roots, seed=5322, n_perm=500)
    jsd_oc, p_oc = _perm_jsd_p(open_roots, close_roots, seed=5323, n_perm=500)

    # Blind Odd -> Even vertical paragraph position replication across Q20 roots
    cm_roots = [r for r in roots68 if len(vpos_odd[r]) >= 10 and len(vpos_even[r]) >= 10]
    r_vpos, p_vpos = spearmanr(
        [float(np.mean(vpos_odd[r])) for r in cm_roots],
        [float(np.mean(vpos_even[r])) for r in cm_roots],
    ) if len(cm_roots) >= 10 else (0.0, 1.0)

    # Top Opening-biased vs Closing-biased roots in Q20
    ranked_v = sorted(
        [(float(np.mean(vpos_odd[r] + vpos_even[r])), r, len(vpos_odd[r] + vpos_even[r])) for r in cm_roots]
    )

    out = {
        "experiment": "Exp532",
        "n_q20_paragraphs_ge3_lines": len(paragraphs),
        "card_length_tokens": {
            "Opening_mean_len": round(float(np.mean(open_lens)), 2),
            "Middle_mean_len": round(float(np.mean(mid_lens)), 2),
            "Closing_mean_len": round(float(np.mean(close_lens)), 2),
        },
        "pure68_root_jsd_progression": {
            "Opening_vs_Middle": {"jsd_bits": round(jsd_om, 4), "perm_p_500x": round(p_om, 4)},
            "Closing_vs_Middle": {"jsd_bits": round(jsd_cm, 4), "perm_p_500x": round(p_cm, 4)},
            "Opening_vs_Closing": {"jsd_bits": round(jsd_oc, 4), "perm_p_500x": round(p_oc, 4)},
        },
        "blind_odd_even_vertical_root_pos": {
            "n_roots_tested": len(cm_roots),
            "spearman_r": round(float(r_vpos), 4),
            "p_value": float(f"{p_vpos:.3e}") if p_vpos < 1e-4 else round(float(p_vpos), 5),
        },
        "top5_opening_roots": [{"root": r, "mean_vpos": round(vp, 3), "count": c} for vp, r, c in ranked_v[:5]],
        "top5_closing_roots": [{"root": r, "mean_vpos": round(vp, 3), "count": c} for vp, r, c in ranked_v[-5:][::-1]],
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp532 (Q20 Starred-Paragraph Card Progression) saved to {OUT_JSON}")
    print(f"  n={len(paragraphs)} Q20 paragraphs | Len: Open={out['card_length_tokens']['Opening_mean_len']} | Mid={out['card_length_tokens']['Middle_mean_len']} | Close={out['card_length_tokens']['Closing_mean_len']}")
    print(f"  JSD: Open-Mid={jsd_om:.4f}b (p={p_om}) | Close-Mid={jsd_cm:.4f}b (p={p_cm}) | Open-Close={jsd_oc:.4f}b (p={p_oc})")
    print(f"  Blind Odd->Even vertical root pos: r={r_vpos:+.4f} (p={p_vpos:.3e}, n={len(cm_roots)})")
    return out


if __name__ == "__main__":
    run_exp532()
