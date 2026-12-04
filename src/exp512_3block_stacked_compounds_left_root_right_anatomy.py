#!/usr/bin/env python3
"""
Exp512: Anatomy of 3-Block Stacked Compounds ([Left | Mid | Right]) in MS 408!

When MS 408 dual-peeled core stems are split at Odd-learned backward DAG seams
(Exp502), ~70% are 1-block atomic stems, ~27% are 2-block compounds, and a
distinct subset are 3+ block stacked compounds ([Left | Mid | Right]).
This experiment dissects every 3-block compound in MS 408 prose:
  1. Frequency & Section Distribution: Where do 3-block compounds concentrate
     (Herbal-A vs Balneo vs Q20)?
  2. Line-Position Comparison: Do 3-block compounds sit significantly earlier or
     later in the line than 1-block atomic stems (Mann-Whitney U test)?
  3. Internal Slot Anatomy (Left vs Mid vs Right):
     Compare vocabulary size (V_Left, V_Mid, V_Right) and folio specificity (IDF)
     across all 3 slots (Friedman / Wilcoxon paired test) to see which of the 3
     slots holds the page-specific content!
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp494_core_stem_strict_char_dag_topological_order_audit import _learn_dag_order
from exp502_atomic_dag_block_vocabulary_compression_and_typology import _split_atomic

OUT_JSON = ROOT / "results" / "exp512_3block_stacked_compounds_left_root_right_anatomy.json"


def run_exp512() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    odd_core = []
    for ln in lines_obj:
        if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and _fnum(ln.folio) % 2 == 1:
            for t in ln.tokens:
                odd_core.append(_peel(t.word, ROT_PREFS, CLOSE_SUFS))
    order = _learn_dag_order([list(w) for w in odd_core], max_chars=16)
    pos = {c: i for i, c in enumerate(order)}
    cset = set(order)

    blk_folios = defaultdict(set)
    all_folios = set()
    sec_tot = Counter()
    sec_3blk = Counter()
    pos_by_nblk = defaultdict(list)
    triples = []  # (folio, sec, rel_pos, word, L, M, R)

    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3:
            continue
        fn = _fnum(ln.folio)
        all_folios.add(ln.folio)
        sec = (
            "Herbal_A" if (ln.section == "H" and str(ln.language) == "A")
            else ("Balneo" if 75 <= fn <= 84 else ("Q20" if 103 <= fn <= 116 else "Other"))
        )
        n = len(ln.tokens)
        for j, t in enumerate(ln.tokens):
            pl = _peel(t.word, ROT_PREFS, CLOSE_SUFS)
            blks = _split_atomic(pl, pos, cset)
            for b in blks:
                blk_folios[b].add(ln.folio)
            nb = min(len(blks), 3)
            pos_by_nblk[nb].append(j / (n - 1))
            sec_tot[sec] += 1
            if len(blks) >= 3:
                sec_3blk[sec] += 1
                triples.append((ln.folio, sec, j / (n - 1), pl, blks[0], blks[1], blks[-1]))

    n_fols = max(len(all_folios), 1)
    def _idf(b: str) -> float:
        return float(math.log2(n_fols / max(len(blk_folios[b]), 1)))

    idf_L = np.array([_idf(x[4]) for x in triples], dtype=float)
    idf_M = np.array([_idf(x[5]) for x in triples], dtype=float)
    idf_R = np.array([_idf(x[6]) for x in triples], dtype=float)

    w_RL = wilcoxon(idf_R - idf_L) if len(triples) >= 10 else None
    w_RM = wilcoxon(idf_R - idf_M) if len(triples) >= 10 else None

    mw_3v1 = mannwhitneyu(pos_by_nblk[3], pos_by_nblk[1], alternative="two-sided")

    cnt_L = Counter(x[4] for x in triples)
    cnt_M = Counter(x[5] for x in triples)
    cnt_R = Counter(x[6] for x in triples)
    top_3words = Counter(f"{x[3]} -> {x[4]}+{x[5]}+{x[6]}" for x in triples)

    sec_rates = {
        s: round(sec_3blk[s] / max(sec_tot[s], 1) * 100.0, 2)
        for s in ("Herbal_A", "Balneo", "Q20")
    }

    out = {
        "experiment": "Exp512",
        "n_3plus_block_tokens": len(triples),
        "pct_of_all_prose": round(len(triples) / max(sum(sec_tot.values()), 1) * 100.0, 2),
        "section_3block_rates_pct": sec_rates,
        "line_position_by_block_count": {
            "mean_pos_1block": round(float(np.mean(pos_by_nblk[1])), 4),
            "mean_pos_2block": round(float(np.mean(pos_by_nblk[2])), 4),
            "mean_pos_3plus_block": round(float(np.mean(pos_by_nblk[3])), 4),
            "mw_p_3block_vs_1block": float(f"{mw_3v1.pvalue:.3e}") if mw_3v1.pvalue < 1e-4 else round(float(mw_3v1.pvalue), 5),
        },
        "slot_3way_anatomy": {
            "V_Left": len(cnt_L),
            "V_Mid": len(cnt_M),
            "V_Right": len(cnt_R),
            "mean_IDF_Left_bits": round(float(idf_L.mean()), 4),
            "mean_IDF_Mid_bits": round(float(idf_M.mean()), 4),
            "mean_IDF_Right_bits": round(float(idf_R.mean()), 4),
            "wilcoxon_p_Right_vs_Left_IDF": float(f"{w_RL.pvalue:.3e}") if (w_RL and w_RL.pvalue < 1e-4) else 1.0,
            "wilcoxon_p_Right_vs_Mid_IDF": float(f"{w_RM.pvalue:.3e}") if (w_RM and w_RM.pvalue < 1e-4) else 1.0,
            "top6_Left": [[k, int(v)] for k, v in cnt_L.most_common(6)],
            "top6_Mid": [[k, int(v)] for k, v in cnt_M.most_common(6)],
            "top6_Right": [[k, int(v)] for k, v in cnt_R.most_common(6)],
        },
        "top10_3block_compounds": [[k, int(v)] for k, v in top_3words.most_common(10)],
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    sa = out["slot_3way_anatomy"]
    lp = out["line_position_by_block_count"]
    print(f"Exp512 (3-Block Stacked Compounds, n={len(triples)}, {out['pct_of_all_prose']}%) saved to {OUT_JSON}")
    print(f"  Section rates: {sec_rates} | Line pos: 1blk={lp['mean_pos_1block']:.3f}, 2blk={lp['mean_pos_2block']:.3f}, 3blk={lp['mean_pos_3plus_block']:.3f} (p={lp['mw_p_3block_vs_1block']})")
    print(f"  3-Slot V: L={sa['V_Left']} | M={sa['V_Mid']} | R={sa['V_Right']} | IDF: L={sa['mean_IDF_Left_bits']:.2f}b | M={sa['mean_IDF_Mid_bits']:.2f}b | R={sa['mean_IDF_Right_bits']:.2f}b (R vs L p={sa['wilcoxon_p_Right_vs_Left_IDF']})")
    return out


if __name__ == "__main__":
    run_exp512()
