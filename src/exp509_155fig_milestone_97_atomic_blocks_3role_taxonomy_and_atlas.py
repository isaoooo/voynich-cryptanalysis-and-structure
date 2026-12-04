#!/usr/bin/env python3
"""
Exp509 (155-Figure Milestone): Complete 3-Role Taxonomy of MS 408's 97 Core Atomic
DAG Blocks (Covering 95% of All MS 408 Prose)!

Exp502 proved that just 97 Atomic DAG Blocks cover 95% of all 34,685 MS 408 prose
core stems. Here we classify every one of those 97 blocks into 3 structural roles:
  1. LEFT_HEAD_DOMINANT  (appears primarily as Block A in 2-block compounds)
  2. RIGHT_CORE_DOMINANT (appears primarily as Block B in 2-block compounds)
  3. STANDALONE_UNIVERSAL (appears standalone >= 50% of the time)

Tests:
  1. Blind Odd -> Even replication of each block's Left-share, Right-share, and
     Standalone-share across all 97 core atomic blocks (Spearman r, p)!
  2. Role-level comparison of Mean Line Position & Mean Folio IDF across the 3 classes.
  3. Exports the clean 97-block structural summary inside the JSON.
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

OUT_JSON = ROOT / "results" / "exp509_155fig_milestone_97_atomic_blocks_3role_taxonomy_and_atlas.json"


def run_exp509() -> dict:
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
    roles_odd = defaultdict(Counter)
    roles_even = defaultdict(Counter)
    blk_pos = defaultdict(list)
    blk_folios = defaultdict(set)
    all_folios = set()

    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3:
            continue
        fn = _fnum(ln.folio)
        all_folios.add(ln.folio)
        n = len(ln.tokens)
        is_odd = (fn % 2 == 1)
        for j, t in enumerate(ln.tokens):
            pl = _peel(t.word, ROT_PREFS, CLOSE_SUFS)
            blks = _split_atomic(pl, pos, cset)
            rel = j / (n - 1)
            for bi, b in enumerate(blks):
                tot_blk[b] += 1
                blk_pos[b].append(rel)
                blk_folios[b].add(ln.folio)
                if len(blks) == 1:
                    r_lbl = "STANDALONE"
                elif bi == 0:
                    r_lbl = "LEFT_A"
                else:
                    r_lbl = "RIGHT_B"
                if is_odd:
                    roles_odd[b][r_lbl] += 1
                else:
                    roles_even[b][r_lbl] += 1

    top97 = [b for b, _ in tot_blk.most_common(97)]
    n_fols = max(len(all_folios), 1)
    tot_all = max(sum(tot_blk.values()), 1)
    cov97 = sum(tot_blk[b] for b in top97) / tot_all * 100.0

    # Odd vs Even replication vectors
    o_st, e_st = [], []
    o_la, e_la = [], []
    o_rb, e_rb = [], []

    atlas = []
    class_counts = Counter()
    class_stats = defaultdict(lambda: {"pos": [], "idf": [], "blocks": []})

    for b in top97:
        ro, re_ = roles_odd[b], roles_even[b]
        to = max(sum(ro.values()), 1)
        te = max(sum(re_.values()), 1)
        t_all = to + te
        s_st = (ro["STANDALONE"] + re_["STANDALONE"]) / t_all
        s_la = (ro["LEFT_A"] + re_["LEFT_A"]) / t_all
        s_rb = (ro["RIGHT_B"] + re_["RIGHT_B"]) / t_all

        o_st.append(ro["STANDALONE"] / to)
        e_st.append(re_["STANDALONE"] / te)
        o_la.append(ro["LEFT_A"] / to)
        e_la.append(re_["LEFT_A"] / te)
        o_rb.append(ro["RIGHT_B"] / to)
        e_rb.append(re_["RIGHT_B"] / te)

        if s_st >= 0.50:
            cls = "STANDALONE_UNIVERSAL"
        elif s_la >= s_rb:
            cls = "LEFT_HEAD_DOMINANT"
        else:
            cls = "RIGHT_CORE_DOMINANT"
        class_counts[cls] += 1
        m_pos = float(np.mean(blk_pos[b]))
        idf = float(math.log2(n_fols / max(len(blk_folios[b]), 1)))
        class_stats[cls]["pos"].append(m_pos)
        class_stats[cls]["idf"].append(idf)
        class_stats[cls]["blocks"].append(b)

        atlas.append({
            "block": b,
            "count": int(tot_blk[b]),
            "role_class": cls,
            "standalone_pct": round(s_st * 100.0, 1),
            "left_A_pct": round(s_la * 100.0, 1),
            "right_B_pct": round(s_rb * 100.0, 1),
            "mean_pos": round(m_pos, 3),
            "folio_idf_bits": round(idf, 3),
        })

    r_st, p_st = spearmanr(o_st, e_st)
    r_la, p_la = spearmanr(o_la, e_la)
    r_rb, p_rb = spearmanr(o_rb, e_rb)

    role_summary = {}
    for cls in ("LEFT_HEAD_DOMINANT", "RIGHT_CORE_DOMINANT", "STANDALONE_UNIVERSAL"):
        st = class_stats[cls]
        role_summary[cls] = {
            "n_blocks": int(class_counts[cls]),
            "mean_line_pos": round(float(np.mean(st["pos"])), 3) if st["pos"] else 0.5,
            "mean_folio_idf_bits": round(float(np.mean(st["idf"])), 3) if st["idf"] else 0.0,
            "top8_blocks": st["blocks"][:8],
        }

    out = {
        "experiment": "Exp509_155Fig_Milestone",
        "n_blocks_classified": len(top97),
        "prose_token_coverage_pct": round(cov97, 2),
        "blind_odd_even_97block_replication": {
            "standalone_share_r": round(float(r_st), 4),
            "standalone_share_p": float(f"{p_st:.3e}"),
            "left_A_share_r": round(float(r_la), 4),
            "left_A_share_p": float(f"{p_la:.3e}"),
            "right_B_share_r": round(float(r_rb), 4),
            "right_B_share_p": float(f"{p_rb:.3e}"),
        },
        "three_role_summary": role_summary,
        "top20_atlas_preview": atlas[:20],
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp509 (155-Fig Milestone: 97 Atomic Blocks 3-Role Taxonomy, cov={cov97:.2f}%) saved to {OUT_JSON}")
    print(f"  Blind Odd->Even (97 blocks): Standalone r={r_st:+.4f} (p={p_st:.2e}) | Left_A r={r_la:+.4f} (p={p_la:.2e}) | Right_B r={r_rb:+.4f} (p={p_rb:.2e})")
    for cls, s in role_summary.items():
        print(f"  {cls:22s}: n={s['n_blocks']:2d} | pos={s['mean_line_pos']:.3f} | IDF={s['mean_folio_idf_bits']:.3f}b | top={s['top8_blocks'][:6]}")
    return out


if __name__ == "__main__":
    run_exp509()
