#!/usr/bin/env python3
"""
Exp573: Same-Stem Minimal-Pair Control (`X+y` vs `X+ol/or`) for Pharma `@Lf` Line-Position Split.

Prior-check context (src/check_prior_experiments.py):
  - Attacks W3/W4 (separating suffix positional grammar from bare-stem identity).
  - Exp571 Part B proved that Pharma `@Lf` plant-part labels ending in `-y` sit late in prose
    (Q20: 0.715 vs `-ol/-or` 0.451, p=1.99e-09; Herbal-A: 0.552 vs 0.432, p=1.71e-06).

Two-Way Decomposition:
  1. Strict Same-Stem Minimal Pairs (`X+y` vs `X+ol` and `X+y` vs `X+or`, >= 10 occ each) across
     Currier-B/Other, Q20 Recipes, and Herbal-A Prose (paired Wilcoxon + Odd/Even).
     -> Measures the PURE SUFFIX EFFECT holding stem identity 100% constant!
  2. Bare-Stem Control on Pharma `@Lf` Labels:
     Strip `-y` and `-ol/-or` off `Lf_Y` vs `Lf_OLOR` labels, and measure the mean Q20/Herbal-A
     line position of those bare stems when they occur with OTHER suffixes (excluding `-y, -ol, -or`)!
     -> Measures whether `Lf_Y` and `Lf_OLOR` stems themselves also differ in prose position!
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import CLOSE_SUFS, _fnum

OUT_JSON = ROOT / "results" / "exp573_same_stem_minimal_pairs_y_vs_ol_or_line_position_control.json"


def _split(w: str) -> tuple[str, str]:
    for s in CLOSE_SUFS:
        if w.endswith(s) and len(w) > len(s) + 1:
            return w[:-len(s)], s
    return w, "other"


def _minimal_pair_test(pos_map: dict, suf_a: str, suf_b: str, min_n: int = 10) -> dict:
    stems = sorted(st for st, d in pos_map.items() if len(d[suf_a]) >= min_n and len(d[suf_b]) >= min_n)
    if len(stems) < 5:
        return {"n_pairs": len(stems)}
    diffs = [float(np.mean(pos_map[st][suf_a]) - np.mean(pos_map[st][suf_b])) for st in stems]
    n_pos = sum(1 for d in diffs if d > 0)
    nz = [d for d in diffs if abs(d) > 1e-9]
    pv = float(wilcoxon(nz).pvalue) if len(nz) >= 5 else 1.0
    top = sorted(
        [{"stem": st, "n_a": len(pos_map[st][suf_a]), "n_b": len(pos_map[st][suf_b]),
          "pos_a": round(float(np.mean(pos_map[st][suf_a])), 3),
          "pos_b": round(float(np.mean(pos_map[st][suf_b])), 3),
          "diff": round(float(np.mean(pos_map[st][suf_a]) - np.mean(pos_map[st][suf_b])), 3)}
         for st in stems],
        key=lambda x: -(x["n_a"] + x["n_b"]),
    )
    return {
        "n_pairs": len(stems),
        "n_y_later": n_pos,
        "mean_diff_y_minus_other": round(float(np.mean(diffs)), 4),
        "median_diff": round(float(np.median(diffs)), 4),
        "wilcoxon_p": float(f"{pv:.3e}"),
        "top6_pairs": top[:6],
    }


def run_exp573() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Collect Pharma @Lf bare stems for Lf_Y vs Lf_OLOR
    lf_y_stems, lf_olor_stems = set(), set()
    cb_pos = defaultdict(lambda: defaultdict(list))
    cb_pos_odd = defaultdict(lambda: defaultdict(list))
    cb_pos_evn = defaultdict(lambda: defaultdict(list))
    q20_pos = defaultdict(lambda: defaultdict(list))
    ha_pos = defaultdict(lambda: defaultdict(list))

    # For bare-stem control: positions of stem X when suffix NOT in {y, ol, or}
    q20_other_pos = defaultdict(list)
    ha_other_pos = defaultdict(list)

    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        sec = ln.section
        if "L" in lt and sec == "P" and ("Lf" in lt or "Lp" in lt):
            for t in ln.tokens:
                st, sf = _split(t.word)
                if sf == "y":
                    lf_y_stems.add(st)
                elif sf in ("ol", "or"):
                    lf_olor_stems.add(st)
        elif "P" in lt and len(ln.tokens) >= 3:
            words = [t.word for t in ln.tokens]
            L = len(words)
            odd = _fnum(ln.folio) % 2 == 1
            is_ha = (sec == "H" and str(ln.language) == "A")
            for i, w in enumerate(words):
                p = i / max(L - 1, 1)
                st, sf = _split(w)
                grp = "olor" if sf in ("ol", "or") else sf
                if is_ha:
                    ha_pos[st][sf].append(p)
                    ha_pos[st][grp].append(p)
                    if sf not in ("y", "ol", "or"):
                        ha_other_pos[st].append(p)
                else:
                    cb_pos[st][sf].append(p)
                    cb_pos[st][grp].append(p)
                    (cb_pos_odd if odd else cb_pos_evn)[st][grp].append(p)
                    if sec == "S":
                        q20_pos[st][sf].append(p)
                        q20_pos[st][grp].append(p)
                        if sf not in ("y", "ol", "or"):
                            q20_other_pos[st].append(p)

    # Disjoint bare stems of Pharma Lf_Y vs Lf_OLOR
    only_y_stems = lf_y_stems - lf_olor_stems
    only_ol_stems = lf_olor_stems - lf_y_stems
    q20_stem_y = [p for st in only_y_stems for p in q20_other_pos.get(st, [])]
    q20_stem_ol = [p for st in only_ol_stems for p in q20_other_pos.get(st, [])]
    _, p_q20_stem = mannwhitneyu(q20_stem_y, q20_stem_ol) if q20_stem_y and q20_stem_ol else (0, 1.0)

    ha_stem_y = [p for st in only_y_stems for p in ha_other_pos.get(st, [])]
    ha_stem_ol = [p for st in only_ol_stems for p in ha_other_pos.get(st, [])]
    _, p_ha_stem = mannwhitneyu(ha_stem_y, ha_stem_ol) if ha_stem_y and ha_stem_ol else (0, 1.0)

    out = {
        "experiment": "Exp573: Same-Stem Minimal-Pair Control (X+y vs X+ol/or) for Pharma @Lf Line-Position Split",
        "part1_same_stem_minimal_pairs_y_vs_olor": {
            "currier_b_all": _minimal_pair_test(cb_pos, "y", "olor", min_n=10),
            "currier_b_odd": _minimal_pair_test(cb_pos_odd, "y", "olor", min_n=6),
            "currier_b_even": _minimal_pair_test(cb_pos_evn, "y", "olor", min_n=6),
            "q20_only": _minimal_pair_test(q20_pos, "y", "olor", min_n=6),
            "herbal_a_only": _minimal_pair_test(ha_pos, "y", "olor", min_n=6),
            "currier_b_y_vs_ol_only": _minimal_pair_test(cb_pos, "y", "ol", min_n=10),
            "currier_b_y_vs_or_only": _minimal_pair_test(cb_pos, "y", "or", min_n=10),
        },
        "part2_bare_stem_control_excluding_y_ol_or_suffixes": {
            "n_disjoint_lf_y_stems": len(only_y_stems),
            "n_disjoint_lf_olor_stems": len(only_ol_stems),
            "q20_other_suffix_pos_lf_y_stems": round(float(np.mean(q20_stem_y)), 4) if q20_stem_y else None,
            "q20_other_suffix_pos_lf_olor_stems": round(float(np.mean(q20_stem_ol)), 4) if q20_stem_ol else None,
            "q20_other_suffix_n": [len(q20_stem_y), len(q20_stem_ol)],
            "q20_other_suffix_mwu_p": float(f"{p_q20_stem:.3e}"),
            "herbalA_other_suffix_pos_lf_y_stems": round(float(np.mean(ha_stem_y)), 4) if ha_stem_y else None,
            "herbalA_other_suffix_pos_lf_olor_stems": round(float(np.mean(ha_stem_ol)), 4) if ha_stem_ol else None,
            "herbalA_other_suffix_n": [len(ha_stem_y), len(ha_stem_ol)],
            "herbalA_other_suffix_mwu_p": float(f"{p_ha_stem:.3e}"),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    p1 = out["part1_same_stem_minimal_pairs_y_vs_olor"]
    p2 = out["part2_bare_stem_control_excluding_y_ol_or_suffixes"]
    print(f"Exp573 Part 1 (Same-Stem X+y vs X+ol/or):")
    for k in ("currier_b_all", "currier_b_odd", "currier_b_even", "q20_only", "herbal_a_only"):
        d = p1[k]
        print(f"  {k:15s}: {d.get('n_y_later',0)}/{d['n_pairs']} y-later, diff={d.get('mean_diff_y_minus_other',0):+.4f}, p={d.get('wilcoxon_p',1)}")
    print(f"Exp573 Part 2 (Bare-Stem Control on OTHER suffixes):")
    print(f"  Q20     : Lf_Y stems {p2['q20_other_suffix_pos_lf_y_stems']} (n={p2['q20_other_suffix_n'][0]}) vs Lf_OLOR {p2['q20_other_suffix_pos_lf_olor_stems']} (n={p2['q20_other_suffix_n'][1]}) | p={p2['q20_other_suffix_mwu_p']}")
    print(f"  HerbalA : Lf_Y stems {p2['herbalA_other_suffix_pos_lf_y_stems']} (n={p2['herbalA_other_suffix_n'][0]}) vs Lf_OLOR {p2['herbalA_other_suffix_pos_lf_olor_stems']} (n={p2['herbalA_other_suffix_n'][1]}) | p={p2['herbalA_other_suffix_mwu_p']}")
    return out


if __name__ == "__main__":
    run_exp573()
