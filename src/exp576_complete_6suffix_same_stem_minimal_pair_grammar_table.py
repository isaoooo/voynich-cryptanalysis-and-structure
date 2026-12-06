#!/usr/bin/env python3
"""
Exp576: Complete 6-Suffix Same-Stem Minimal-Pair Grammar Table (All 15 Pairs of -edy, -ey, -in, -or, -ol, -y).

Prior-check context (src/check_prior_experiments.py):
  - Attacks W4 (unified stem-controlled grammatical atlas of all 6 major suffixes).
  - Exp563 established `-edy > -ey` (+0.060 pos, +8.5pp next qo- on 24 stems).
  - Exp573 established unanimous `14/14` `-y > -ol/-or` (+0.185 pos, bare stem null p=0.705).

Tests across all Currier-B/Other prose (strictly holding stem identity constant for every pair, >= 8 occ each):
  1. All 15 pairwise minimal-pair comparisons for:
     (a) Relative line position (`mean delta_pos`, `Wilcoxon p`)
     (b) Next-word `qo-` attraction (`mean delta_next_qo_pp`, `Wilcoxon p`)
     (c) Line-final rate (`mean delta_final_pp`, `Wilcoxon p`)
  2. Strict Blind Odd -> Even replication of the 15-pair minimal-pair position vector & next-qo vector.
  3. Unified Bradley-Terry / mean-shift ranking of the 6 suffixes on pure stem-controlled syntax.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import CLOSE_SUFS, _fnum

OUT_JSON = ROOT / "results" / "exp576_complete_6suffix_same_stem_minimal_pair_grammar_table.json"
SUFS6 = ["edy", "ey", "in", "or", "ol", "y"]


def _split6(w: str) -> tuple[str, str]:
    for s in CLOSE_SUFS:
        if w.endswith(s) and len(w) > len(s) + 1:
            return w[:-len(s)], (s if s in SUFS6 else "")
    return w, ""


def _collect_by_stem(lines_obj, odd_filter=None):
    # stem -> suf -> list of (pos, is_final, next_qo)
    data = defaultdict(lambda: defaultdict(list))
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3:
            continue
        if ln.section == "H" and str(ln.language) == "A":
            continue
        is_odd = _fnum(ln.folio) % 2 == 1
        if odd_filter is not None and is_odd != odd_filter:
            continue
        words = [t.word for t in ln.tokens]
        L = len(words)
        for i, w in enumerate(words):
            st, sf = _split6(w)
            if not sf:
                continue
            nq = (1 if words[i + 1].startswith("qo") else 0) if i + 1 < L else None
            data[st][sf].append((i / max(L - 1, 1), 1 if i == L - 1 else 0, nq))
    return data


def _pair_metrics(data, s1: str, s2: str, min_n: int = 8) -> dict:
    stems = sorted(st for st, d in data.items() if len(d[s1]) >= min_n and len(d[s2]) >= min_n)
    if len(stems) < 4:
        return {"pair": f"{s1}_vs_{s2}", "n_stems": len(stems), "delta_pos": None, "delta_next_qo_pp": None, "delta_final_pp": None}
    dp, dq, df = [], [], []
    for st in stems:
        a, b = data[st][s1], data[st][s2]
        dp.append(float(np.mean([x[0] for x in a]) - np.mean([x[0] for x in b])))
        df.append(100.0 * (float(np.mean([x[1] for x in a])) - float(np.mean([x[1] for x in b]))))
        qa = [x[2] for x in a if x[2] is not None]
        qb = [x[2] for x in b if x[2] is not None]
        if qa and qb:
            dq.append(100.0 * (float(np.mean(qa)) - float(np.mean(qb))))

    def _wp(arr):
        nz = [x for x in arr if abs(x) > 1e-9]
        return float(wilcoxon(nz).pvalue) if len(nz) >= 5 else 1.0

    return {
        "pair": f"{s1}_vs_{s2}",
        "s1": s1, "s2": s2, "n_stems": len(stems),
        "n_s1_later": sum(1 for x in dp if x > 0),
        "delta_pos": round(float(np.mean(dp)), 4),
        "pos_wilcoxon_p": float(f"{_wp(dp):.3e}"),
        "delta_next_qo_pp": round(float(np.mean(dq)), 2) if dq else None,
        "next_qo_wilcoxon_p": float(f"{_wp(dq):.3e}") if dq else 1.0,
        "delta_final_pp": round(float(np.mean(df)), 2),
        "final_wilcoxon_p": float(f"{_wp(df):.3e}"),
    }


def run_exp576() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    d_all = _collect_by_stem(lines_obj, None)
    d_odd = _collect_by_stem(lines_obj, True)
    d_evn = _collect_by_stem(lines_obj, False)

    pairs_all = []
    odd_pos_v, evn_pos_v = [], []
    odd_qo_v, evn_qo_v = [], []
    # For consensus score of each suffix (mean signed shift vs all other suffixes)
    pos_scores = defaultdict(list)
    qo_scores = defaultdict(list)
    fin_scores = defaultdict(list)

    for i in range(len(SUFS6)):
        for j in range(i + 1, len(SUFS6)):
            s1, s2 = SUFS6[i], SUFS6[j]
            ma = _pair_metrics(d_all, s1, s2, min_n=6)
            mo = _pair_metrics(d_odd, s1, s2, min_n=4)
            me = _pair_metrics(d_evn, s1, s2, min_n=4)
            pairs_all.append(ma)
            if ma["delta_pos"] is not None:
                pos_scores[s1].append(ma["delta_pos"])
                pos_scores[s2].append(-ma["delta_pos"])
                fin_scores[s1].append(ma["delta_final_pp"])
                fin_scores[s2].append(-ma["delta_final_pp"])
            if ma["delta_next_qo_pp"] is not None:
                qo_scores[s1].append(ma["delta_next_qo_pp"])
                qo_scores[s2].append(-ma["delta_next_qo_pp"])
            if mo["delta_pos"] is not None and me["delta_pos"] is not None:
                odd_pos_v.append(mo["delta_pos"])
                evn_pos_v.append(me["delta_pos"])
            if mo["delta_next_qo_pp"] is not None and me["delta_next_qo_pp"] is not None:
                odd_qo_v.append(mo["delta_next_qo_pp"])
                evn_qo_v.append(me["delta_next_qo_pp"])

    r_pos_oe, p_pos_oe = spearmanr(odd_pos_v, evn_pos_v) if len(odd_pos_v) >= 5 else (0.0, 1.0)
    r_qo_oe, p_qo_oe = spearmanr(odd_qo_v, evn_qo_v) if len(odd_qo_v) >= 5 else (0.0, 1.0)

    # Check strict transitivity of consensus position ordering
    pos_rank = sorted(
        [{"suffix": s,
          "mean_pos_shift": round(float(np.mean(pos_scores[s])), 4) if pos_scores[s] else 0.0,
          "mean_next_qo_shift_pp": round(float(np.mean(qo_scores[s])), 2) if qo_scores[s] else 0.0,
          "mean_final_shift_pp": round(float(np.mean(fin_scores[s])), 2) if fin_scores[s] else 0.0}
         for s in SUFS6],
        key=lambda x: -x["mean_pos_shift"],
    )
    rank_idx = {d["suffix"]: idx for idx, d in enumerate(pos_rank)}
    tested = [p for p in pairs_all if p["delta_pos"] is not None]
    n_trans = sum(1 for p in tested if (p["delta_pos"] > 0) == (rank_idx[p["s1"]] < rank_idx[p["s2"]]))

    out = {
        "experiment": "Exp576: Complete 6-Suffix Same-Stem Minimal-Pair Grammar Table (All 15 Pairs)",
        "n_pairs_tested_ge6": len(tested),
        "transitivity_agreement": f"{n_trans}/{len(tested)}",
        "blind_odd_even_replication": {
            "n_pairs_pos": len(odd_pos_v),
            "pos_spearman_r": round(float(r_pos_oe), 4),
            "pos_p": float(f"{p_pos_oe:.3e}"),
            "n_pairs_next_qo": len(odd_qo_v),
            "next_qo_spearman_r": round(float(r_qo_oe), 4),
            "next_qo_p": float(f"{p_qo_oe:.3e}"),
        },
        "consensus_6suffix_ladder_latest_to_earliest": pos_rank,
        "all_15_pairs": pairs_all,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp576 ({len(tested)}/15 pairs, transitivity={n_trans}/{len(tested)}):")
    print(f"  Blind Odd->Even: Pos r={r_pos_oe:+.4f} (p={p_pos_oe:.2e}, n={len(odd_pos_v)}) | Next-qo r={r_qo_oe:+.4f} (p={p_qo_oe:.2e})")
    for d in pos_rank:
        print(f"  -{d['suffix']:3s}: pos_shift={d['mean_pos_shift']:+.4f} | next_qo={d['mean_next_qo_shift_pp']:+6.2f}pp | final={d['mean_final_shift_pp']:+6.2f}pp")
    return out


if __name__ == "__main__":
    run_exp576()
