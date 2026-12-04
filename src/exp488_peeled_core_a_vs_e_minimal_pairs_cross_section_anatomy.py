#!/usr/bin/env python3
"""
Exp488: Peeled-Core `a` vs `e` Minimal Pairs Cross-Section Anatomy.

Exp485 showed that the Zodiac Pre- vs Post-Solstice `a/e` dial survives INSIDE
the dual-peeled core stems at OR = 14.71 (p < 1e-20).
This experiment dissects ALL `a <-> e` minimal pairs (stems differing at a single
position `a -> e`, both attested >= 10 times in prose) across:
  1. Line-position shift: does `s_a` sit systematically earlier or later in the line
     than its exact `s_e` twin? (Paired Wilcoxon signed-rank test)
  2. Section & Currier A vs B shift: does the `a/(a+e)` ratio shift sharply between
     Herbal-A (Currier A) and Balneo/Q20 (Currier B)?
  3. Blind Odd -> Even folio replication of per-pair `a/(a+e)` ratios (Spearman r, p).
  4. Zodiac Solstice transfer: do the exact skeletons active in Zodiac Lz flip in
     the same direction between Herbal-A and Balneo/Q20?
  5. Internal Negative Control: exact same paired tests on `k <-> t` minimal pairs.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)

OUT_JSON = ROOT / "results" / "exp488_peeled_core_a_vs_e_minimal_pairs_cross_section_anatomy.json"
PRE_SOLSTICE = {"f70v2", "f70v1", "f71r", "f71v", "f72r1", "f72r2", "f72r3"}
POST_SOLSTICE = {"f72v3", "f72v2", "f72v1", "f73r", "f73v"}


def _find_minimal_pairs(counts: Counter, c1: str, c2: str, min_cnt: int = 10) -> list[tuple[str, str]]:
    """Find all unique (s1, s2) pairs differing at exactly one index where s1[i]==c1 and s2[i]==c2."""
    vocab = {s for s, c in counts.items() if c >= min_cnt}
    pairs = []
    seen = set()
    for s1 in sorted(vocab):
        for i, ch in enumerate(s1):
            if ch == c1:
                s2 = s1[:i] + c2 + s1[i + 1:]
                if s2 in vocab and (s1, s2) not in seen:
                    seen.add((s1, s2))
                    pairs.append((s1, s2))
    return pairs


def _analyze_pair_family(
    pairs: list[tuple[str, str]],
    stem_pos: dict[str, list[float]],
    sec_counts: dict[str, Counter],
    odd_counts: Counter,
    even_counts: Counter,
    label_a: str,
    label_b: str,
) -> dict:
    pos_diffs = []
    odd_fracs, even_fracs = [], []
    herb_fracs, bal_fracs, q20_fracs = [], [], []
    pair_details = []

    for s1, s2 in pairs:
        p1 = float(np.mean(stem_pos[s1])) if stem_pos[s1] else 0.5
        p2 = float(np.mean(stem_pos[s2])) if stem_pos[s2] else 0.5
        pos_diffs.append(p1 - p2)

        o1, o2 = odd_counts[s1], odd_counts[s2]
        e1, e2 = even_counts[s1], even_counts[s2]
        if (o1 + o2) >= 5 and (e1 + e2) >= 5:
            odd_fracs.append(o1 / (o1 + o2))
            even_fracs.append(e1 / (e1 + e2))

        h1, h2 = sec_counts["Herbal_A"][s1], sec_counts["Herbal_A"][s2]
        b1, b2 = sec_counts["Balneo"][s1], sec_counts["Balneo"][s2]
        q1, q2 = sec_counts["Q20"][s1], sec_counts["Q20"][s2]
        hf = h1 / (h1 + h2) if (h1 + h2) >= 3 else None
        bf = b1 / (b1 + b2) if (b1 + b2) >= 3 else None
        qf = q1 / (q1 + q2) if (q1 + q2) >= 3 else None
        if hf is not None and bf is not None:
            herb_fracs.append(hf)
            bal_fracs.append(bf)
        if hf is not None and qf is not None:
            q20_fracs.append((hf, qf))

        pair_details.append({
            "pair": f"{s1}/{s2}",
            "n_1": int(odd_counts[s1] + even_counts[s1]),
            "n_2": int(odd_counts[s2] + even_counts[s2]),
            "pos_1": round(p1, 3),
            "pos_2": round(p2, 3),
            "pos_diff_1_minus_2": round(p1 - p2, 3),
            "herbalA_frac_1": round(hf, 3) if hf is not None else None,
            "balneo_frac_1": round(bf, 3) if bf is not None else None,
            "q20_frac_1": round(qf, 3) if qf is not None else None,
        })

    pos_diffs_arr = np.array(pos_diffs, dtype=float)
    w_pos = wilcoxon(pos_diffs_arr) if len(pos_diffs_arr) >= 6 else None
    r_oe, p_oe = spearmanr(odd_fracs, even_fracs) if len(odd_fracs) >= 6 else (0.0, 1.0)
    w_hb = wilcoxon(np.array(herb_fracs) - np.array(bal_fracs)) if len(herb_fracs) >= 6 else None
    w_hq = wilcoxon(np.array([x[0] for x in q20_fracs]) - np.array([x[1] for x in q20_fracs])) if len(q20_fracs) >= 6 else None

    pair_details.sort(key=lambda d: -(d["n_1"] + d["n_2"]))
    return {
        "contrast": f"{label_a}_vs_{label_b}",
        "n_pairs": len(pairs),
        "line_position_shift": {
            "mean_pos_1_minus_2": round(float(pos_diffs_arr.mean()), 4) if len(pos_diffs_arr) else 0.0,
            "median_pos_1_minus_2": round(float(np.median(pos_diffs_arr)), 4) if len(pos_diffs_arr) else 0.0,
            "frac_pairs_1_later_than_2": round(float((pos_diffs_arr > 0).mean()), 4) if len(pos_diffs_arr) else 0.0,
            "wilcoxon_p": round(float(w_pos.pvalue), 8) if w_pos is not None else 1.0,
        },
        "blind_odd_even_ratio_replication": {
            "n_pairs_tested": len(odd_fracs),
            "spearman_r": round(float(r_oe), 4),
            "p_value": float(f"{p_oe:.3e}") if p_oe < 1e-4 else round(float(p_oe), 5),
        },
        "herbalA_vs_balneo_frac1_shift": {
            "n_pairs_tested": len(herb_fracs),
            "mean_herbalA_frac1": round(float(np.mean(herb_fracs)), 4) if herb_fracs else 0.0,
            "mean_balneo_frac1": round(float(np.mean(bal_fracs)), 4) if bal_fracs else 0.0,
            "mean_diff_herbalA_minus_balneo": round(float(np.mean(herb_fracs) - np.mean(bal_fracs)), 4) if herb_fracs else 0.0,
            "wilcoxon_p": float(f"{w_hb.pvalue:.3e}") if (w_hb is not None and w_hb.pvalue < 1e-4) else (round(float(w_hb.pvalue), 5) if w_hb is not None else 1.0),
        },
        "herbalA_vs_q20_frac1_shift": {
            "n_pairs_tested": len(q20_fracs),
            "mean_herbalA_frac1": round(float(np.mean([x[0] for x in q20_fracs])), 4) if q20_fracs else 0.0,
            "mean_q20_frac1": round(float(np.mean([x[1] for x in q20_fracs])), 4) if q20_fracs else 0.0,
            "wilcoxon_p": float(f"{w_hq.pvalue:.3e}") if (w_hq is not None and w_hq.pvalue < 1e-4) else (round(float(w_hq.pvalue), 5) if w_hq is not None else 1.0),
        },
        "top12_pairs": pair_details[:12],
    }


def run_exp488() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    all_counts = Counter()
    odd_counts = Counter()
    even_counts = Counter()
    sec_counts = defaultdict(Counter)
    stem_pos = defaultdict(list)
    zod_pre, zod_post = Counter(), Counter()

    for ln in lines_obj:
        fn = _fnum(ln.folio)
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if ln.section == "Z" and "Lz" in lt:
            for w in ws:
                pl = _peel(w, ROT_PREFS, CLOSE_SUFS)
                if ln.folio in PRE_SOLSTICE:
                    zod_pre[pl] += 1
                elif ln.folio in POST_SOLSTICE:
                    zod_post[pl] += 1
            continue
        if "P" not in lt or len(ws) < 3:
            continue
        sec = (
            "Herbal_A" if (ln.section == "H" and str(ln.language) == "A")
            else ("Balneo" if 75 <= fn <= 84 else ("Q20" if 103 <= fn <= 116 else "Other"))
        )
        n = len(ws)
        for j, w in enumerate(ws):
            pl = _peel(w, ROT_PREFS, CLOSE_SUFS)
            all_counts[pl] += 1
            if fn % 2 == 1:
                odd_counts[pl] += 1
            else:
                even_counts[pl] += 1
            sec_counts[sec][pl] += 1
            stem_pos[pl].append(j / (n - 1))

    ae_pairs = _find_minimal_pairs(all_counts, "a", "e", min_cnt=10)
    kt_pairs = _find_minimal_pairs(all_counts, "k", "t", min_cnt=10)

    ae_res = _analyze_pair_family(ae_pairs, stem_pos, sec_counts, odd_counts, even_counts, "a", "e")
    kt_res = _analyze_pair_family(kt_pairs, stem_pos, sec_counts, odd_counts, even_counts, "k", "t")

    # Zodiac Solstice transfer on exact a<->e minimal pairs
    zod_active = []
    for s1, s2 in ae_pairs:
        pre_tot = zod_pre[s1] + zod_pre[s2]
        post_tot = zod_post[s1] + zod_post[s2]
        if pre_tot >= 2 and post_tot >= 2:
            pre_a = zod_pre[s1] / pre_tot
            post_a = zod_post[s1] / post_tot
            h_tot = sec_counts["Herbal_A"][s1] + sec_counts["Herbal_A"][s2]
            b_tot = sec_counts["Balneo"][s1] + sec_counts["Balneo"][s2]
            zod_active.append({
                "pair": f"{s1}/{s2}",
                "zod_pre_a_frac": round(pre_a, 3),
                "zod_post_a_frac": round(post_a, 3),
                "zod_drop_pre_minus_post": round(pre_a - post_a, 3),
                "herbalA_a_frac": round(sec_counts["Herbal_A"][s1] / h_tot, 3) if h_tot > 0 else None,
                "balneo_a_frac": round(sec_counts["Balneo"][s1] / b_tot, 3) if b_tot > 0 else None,
            })

    out = {
        "experiment": "Exp488",
        "a_vs_e_minimal_pairs": ae_res,
        "k_vs_t_control_minimal_pairs": kt_res,
        "zodiac_solstice_active_ae_pairs": {
            "n_active_pairs": len(zod_active),
            "n_dropping_pre_to_post": sum(1 for d in zod_active if d["zod_drop_pre_minus_post"] > 0),
            "pairs": zod_active,
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp488 (Peeled-Core a/e Minimal Pairs) saved to {OUT_JSON}")
    print(f"  a<->e pairs (n={ae_res['n_pairs']}): pos_diff={ae_res['line_position_shift']['mean_pos_1_minus_2']:+.4f} (p={ae_res['line_position_shift']['wilcoxon_p']}) | Odd->Even r={ae_res['blind_odd_even_ratio_replication']['spearman_r']:+.4f} (p={ae_res['blind_odd_even_ratio_replication']['p_value']})")
    print(f"    Herbal-A vs Balneo a-frac: {ae_res['herbalA_vs_balneo_frac1_shift']['mean_herbalA_frac1']:.3f} vs {ae_res['herbalA_vs_balneo_frac1_shift']['mean_balneo_frac1']:.3f} (p={ae_res['herbalA_vs_balneo_frac1_shift']['wilcoxon_p']})")
    print(f"  k<->t Ctrl  (n={kt_res['n_pairs']}): pos_diff={kt_res['line_position_shift']['mean_pos_1_minus_2']:+.4f} (p={kt_res['line_position_shift']['wilcoxon_p']}) | Herbal-A vs Balneo k-frac: {kt_res['herbalA_vs_balneo_frac1_shift']['mean_herbalA_frac1']:.3f} vs {kt_res['herbalA_vs_balneo_frac1_shift']['mean_balneo_frac1']:.3f} (p={kt_res['herbalA_vs_balneo_frac1_shift']['wilcoxon_p']})")
    print(f"  Zodiac active a<->e pairs: {len(zod_active)} ({sum(1 for d in zod_active if d['zod_drop_pre_minus_post'] > 0)}/{len(zod_active)} drop Pre->Post)")
    return out


if __name__ == "__main__":
    run_exp488()
