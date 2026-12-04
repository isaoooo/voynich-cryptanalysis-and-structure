#!/usr/bin/env python3
"""
Exp530 (530-Experiment Milestone): Pure 68-Root 1-Line Card Similarity &
Within-Folio vs Cross-Folio Clustering Audit!

Exp529 showed that MS 408 matches authentic C3 97-Code Latin formatted as
independent 1-line cards across all 3 gates.
Here we represent every prose line (len >= 4 pure-68 roots) as its 1-line card
and measure pairwise Jaccard similarity across Herbal-A, Balneo, and Q20:
  1. Same-folio card pairs vs Different-folio (same-section) card pairs:
     mean Jaccard, near-duplicate rate (Jaccard >= 0.50), and Mann-Whitney p.
  2. Adjacent cards (line i vs i+1) vs Non-adjacent cards on the SAME folio:
     testing whether cards chain topically down a page despite hard Ending->Onset
     line-wrap reset!
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp494_core_stem_strict_char_dag_topological_order_audit import _learn_dag_order
from exp502_atomic_dag_block_vocabulary_compression_and_typology import _split_atomic

OUT_JSON = ROOT / "results" / "exp530_530exp_milestone_pure68_1line_card_similarity_and_within_folio_clustering.json"


def _jaccard(s1: frozenset, s2: frozenset) -> float:
    u = len(s1 | s2)
    return float(len(s1 & s2) / u) if u > 0 else 0.0


def run_exp530() -> dict:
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
    parsed = []
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 4:
            continue
        fn = _fnum(ln.folio)
        sec = "Herbal_A" if (ln.section == "H" and str(ln.language) == "A") else ("Balneo" if 75 <= fn <= 84 else ("Q20" if 103 <= fn <= 116 else "Other"))
        tb = [_split_atomic(_peel(t.word, ROT_PREFS, CLOSE_SUFS), pos, cset) for t in ln.tokens]
        for blks in tb:
            for bi, b in enumerate(blks):
                tot_blk[b] += 1
                role_cnt[b]["STANDALONE" if len(blks) == 1 else ("LEFT_A" if bi == 0 else "RIGHT_B")] += 1
        parsed.append((sec, ln.folio, tb))

    top97 = [b for b, _ in tot_blk.most_common(97)]
    roots68 = set(b for b in top97 if (role_cnt[b]["STANDALONE"] / max(sum(role_cnt[b].values()), 1) >= 0.50))

    sec_cards = defaultdict(list)
    for sec, folio, tb in parsed:
        if sec not in ("Herbal_A", "Balneo", "Q20"):
            continue
        seq = [cands[-1] for blks in tb if (cands := [b for b in blks if b in roots68])]
        if len(seq) >= 4:
            sec_cards[sec].append((folio, frozenset(seq)))

    rng = np.random.default_rng(530)
    sec_res = {}
    for sec in ("Herbal_A", "Balneo", "Q20"):
        cards = sec_cards[sec]
        by_fol = defaultdict(list)
        for fol, cset_l in cards:
            by_fol[fol].append(cset_l)

        same_adj, same_nonadj, diff_fol = [], [], []
        for fol, clist in by_fol.items():
            for i in range(len(clist)):
                for j in range(i + 1, len(clist)):
                    jv = _jaccard(clist[i], clist[j])
                    if j == i + 1:
                        same_adj.append(jv)
                    else:
                        same_nonadj.append(jv)
        same_all = same_adj + same_nonadj

        # Sample matched number of different-folio pairs deterministically
        n_samp = min(len(same_all), 15000)
        n_c = len(cards)
        tries = 0
        while len(diff_fol) < n_samp and tries < n_samp * 5:
            i = int(rng.integers(0, n_c))
            j = int(rng.integers(0, n_c))
            tries += 1
            if cards[i][0] != cards[j][0]:
                diff_fol.append(_jaccard(cards[i][1], cards[j][1]))

        mw_sf = mannwhitneyu(same_all, diff_fol, alternative="greater")
        mw_adj = mannwhitneyu(same_adj, same_nonadj, alternative="greater")
        nd_same = 100.0 * sum(1 for x in same_all if x >= 0.50) / max(len(same_all), 1)
        nd_diff = 100.0 * sum(1 for x in diff_fol if x >= 0.50) / max(len(diff_fol), 1)

        sec_res[sec] = {
            "n_cards": len(cards),
            "same_folio_mean_jaccard": round(float(np.mean(same_all)), 4),
            "diff_folio_mean_jaccard": round(float(np.mean(diff_fol)), 4),
            "same_over_diff_ratio": round(float(np.mean(same_all)) / max(float(np.mean(diff_fol)), 1e-9), 3),
            "mw_p_same_gt_diff": float(f"{mw_sf.pvalue:.3e}") if mw_sf.pvalue < 1e-4 else round(float(mw_sf.pvalue), 5),
            "same_folio_neardup_ge050_pct": round(nd_same, 2),
            "diff_folio_neardup_ge050_pct": round(nd_diff, 2),
            "adjacent_mean_jaccard": round(float(np.mean(same_adj)), 4),
            "nonadjacent_same_folio_mean_jaccard": round(float(np.mean(same_nonadj)), 4),
            "mw_p_adj_gt_nonadj": float(f"{mw_adj.pvalue:.3e}") if mw_adj.pvalue < 1e-4 else round(float(mw_adj.pvalue), 5),
        }

    out = {
        "experiment": "Exp530",
        "milestone": "530-Experiment Milestone",
        "total_experiments_completed": 530,
        "by_section": sec_res,
        "plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp530 (530-Exp Milestone: Pure-68 1-Line Card Similarity) saved to {OUT_JSON}")
    for sec, d in sec_res.items():
        print(f"  {sec:8s} (n={d['n_cards']:4d}): same={d['same_folio_mean_jaccard']:.4f} vs diff={d['diff_folio_mean_jaccard']:.4f} ({d['same_over_diff_ratio']}x, p={d['mw_p_same_gt_diff']}) | nd>=0.5: {d['same_folio_neardup_ge050_pct']}% vs {d['diff_folio_neardup_ge050_pct']}% | adj={d['adjacent_mean_jaccard']:.4f} vs nonadj={d['nonadjacent_same_folio_mean_jaccard']:.4f} (p={d['mw_p_adj_gt_nonadj']})")
    return out


if __name__ == "__main__":
    run_exp530()
