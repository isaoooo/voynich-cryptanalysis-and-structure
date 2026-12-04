#!/usr/bin/env python3
"""
Exp537: Zero-Shot Transfer of the Balneo+Q20 Vertical Paragraph Grammar to
Unseen Sections (Herbal-B, Astro/Cosmo/Pharma & Herbal-A Contrast)!

Exp535-536 established a shared vertical opening->closing root order across
Balneo (Scribe 2) and Q20 (Scribe 3). Here we freeze the Balneo+Q20 vertical
root vector and test STRICTLY ZERO-SHOT whether the exact same roots open and
close paragraphs in unseen sections of MS 408:
  1. Herbal-B (Currier B herbal folios)
  2. Other Prose (Cosmological, Pharmaceutical & Astro prose, excluding Balneo/Q20/Herbal-A)
  3. Herbal-A (Currier A contrast)
"""
import json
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

OUT_JSON = ROOT / "results" / "exp537_herbalB_and_astro_paragraph_vertical_progression_transfer.json"


def run_exp537() -> dict:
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

    def _bucket(ln):
        fn = _fnum(ln.folio)
        if 75 <= fn <= 84 or 103 <= fn <= 116:
            return "Train_Balneo_Q20"
        if ln.section == "H" and str(ln.language) == "B":
            return "Unseen_Herbal_B"
        if ln.section == "H" and str(ln.language) == "A":
            return "Contrast_Herbal_A"
        return "Unseen_Other_Prose"

    bkt_paras = defaultdict(list)
    cur, cur_fol, cur_bkt = [], None, None
    for ln, tb in all_prose:
        bkt = _bucket(ln)
        is_start = bool(getattr(ln, "is_para_start_line", False))
        if is_start or ln.folio != cur_fol:
            if len(cur) >= 3 and cur_bkt is not None:
                bkt_paras[cur_bkt].append(cur)
            cur, cur_fol, cur_bkt = [], ln.folio, bkt
        seq = [cands[-1] for blks in tb if (cands := [b for b in blks if b in roots68])]
        cur.append(seq)
    if len(cur) >= 3 and cur_bkt is not None:
        bkt_paras[cur_bkt].append(cur)

    vpos = {k: defaultdict(list) for k in ("Train_Balneo_Q20", "Unseen_Herbal_B", "Unseen_Other_Prose", "Contrast_Herbal_A")}
    for k, plist in bkt_paras.items():
        for plines in plist:
            m = len(plines)
            for li, seq in enumerate(plines):
                for r in seq:
                    vpos[k][r].append(li / (m - 1))

    transfers = {}
    for tgt in ("Unseen_Herbal_B", "Unseen_Other_Prose", "Contrast_Herbal_A"):
        cm = [r for r in sorted(roots68) if len(vpos["Train_Balneo_Q20"][r]) >= 15 and len(vpos[tgt][r]) >= 5]
        if len(cm) >= 8:
            rv, pv = spearmanr(
                [float(np.mean(vpos["Train_Balneo_Q20"][r])) for r in cm],
                [float(np.mean(vpos[tgt][r])) for r in cm],
            )
        else:
            rv, pv = 0.0, 1.0
        transfers[tgt] = {
            "n_paragraphs": len(bkt_paras[tgt]),
            "n_shared_roots": len(cm),
            "zero_shot_spearman_r": round(float(rv), 4),
            "p_value": float(f"{pv:.3e}") if pv < 1e-4 else round(float(pv), 5),
        }

    out = {
        "experiment": "Exp537",
        "n_train_balneo_q20_paragraphs": len(bkt_paras["Train_Balneo_Q20"]),
        "zero_shot_transfers": transfers,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp537 (Zero-Shot Vertical Grammar Transfer) saved to {OUT_JSON}")
    for k, d in transfers.items():
        print(f"  {k:20s} (n_para={d['n_paragraphs']:3d}, n_roots={d['n_shared_roots']:2d}): r={d['zero_shot_spearman_r']:+.4f} (p={d['p_value']})")
    return out


if __name__ == "__main__":
    run_exp537()
