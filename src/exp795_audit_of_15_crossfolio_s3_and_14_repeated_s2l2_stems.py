#!/usr/bin/env python3
"""
Exp795 (Solid 2): Exhaustive Forensic Audit of the 15 Cross-Folio S3 (Lev>2)
Stems & 14 Within-Folio Repeated S2_L2 (Lev==2) Stems
============================================================================
Exp792 proved that MS 408 has ZERO within-folio S3 (Lev>2) repeats (0/560 =
0.00%) and a 3.42x cliff from S2_L1 (4.10%) to S2_L2 (1.20%).

Here we exhaustively audit the ONLY two tiny repeating exceptions outside
S1 + S2_L1:
  1. All 15 cross-folio repeating S3 (Lev>2) stems (df >= 2 out of 541 S3 types):
     Do they cluster on same-leaf R/V pairs, same-section folios, conjoint
     bifolia, or diagram labels, OR are they random collisions?
  2. All 14 within-folio repeated S2_L2 (Lev==2) instances:
     Do they occur on the same line / adjacent line (local echo) or across
     distant lines of a folio?
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split
from exp761_herbalA_exclusive_rv_stems_ortho_echo_vs_distinct_vocab import lev


def run_exp795() -> dict:
    print("=== Exp795 (Solid 2): Audit of 15 Cross-Folio S3 & 14 Repeated S2_L2 Stems ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    fol_lines = defaultdict(list)
    fol_sec = {}
    label_stems = Counter()
    for r in lines:
        if not r.tokens:
            continue
        sec = map_section(r.section, r.language)
        if r.locus_class == "P" and sec in ("Herbal_A", "Herbal_B", "Balneo", "Pharma", "Stars"):
            fol_sec[r.folio] = sec
            fol_lines[r.folio].append([ms_split(t.word)[0] for t in r.tokens])
        elif r.locus_class == "L":
            for t in r.tokens:
                label_stems[ms_split(t.word)[0]] += 1

    valid_fols = [f for f in sorted(fol_lines.keys()) if len(fol_lines[f]) >= 6 and sum(len(l) for l in fol_lines[f]) >= 40]
    fol_idx = {f: i for i, f in enumerate(valid_fols)}
    all_cnt = Counter(w for f in valid_fols for ln in fol_lines[f] for w in ln if len(w) >= 3)
    top30 = {w for w, _ in all_cnt.most_common(30)}
    top100 = {w for w, _ in all_cnt.most_common(100)}

    s2_l2_set, s3_set = set(), set()
    for w in all_cnt:
        if w in top100:
            continue
        if any(lev(w, t) == 1 for t in top100):
            continue
        if any(lev(w, t) == 2 for t in top100):
            s2_l2_set.add(w)
        else:
            s3_set.add(w)

    # 1. Audit all cross-folio S3 stems (df >= 2)
    s3_fols = defaultdict(list)
    for f in valid_fols:
        seen = {w for ln in fol_lines[f] for w in ln if w in s3_set}
        for w in seen:
            s3_fols[w].append(f)

    cross_s3 = []
    n_same_leaf = n_same_sec = n_adj_fol = n_in_labels = 0
    for w, fs in sorted(s3_fols.items()):
        if len(fs) < 2:
            continue
        secs = [fol_sec[f] for f in fs]
        is_rv = any(fs[i][:-1] == fs[j][:-1] and fs[i][-1] != fs[j][-1] for i in range(len(fs)) for j in range(i + 1, len(fs)))
        is_same_sec = len(set(secs)) == 1
        min_gap = min(abs(fol_idx[fs[i]] - fol_idx[fs[j]]) for i in range(len(fs)) for j in range(i + 1, len(fs)))
        if is_rv:
            n_same_leaf += 1
        if is_same_sec:
            n_same_sec += 1
        if min_gap <= 2:
            n_adj_fol += 1
        if label_stems[w] > 0:
            n_in_labels += 1
        cross_s3.append({
            "stem": w, "len": len(w), "folios": fs, "sections": secs,
            "same_leaf_rv": is_rv, "same_section": is_same_sec,
            "min_folio_gap": min_gap, "in_labels": label_stems[w],
        })

    # Compute exact random-pair baseline for same-section rate across valid_fols
    sec_cnt = Counter(fol_sec[f] for f in valid_fols)
    N = len(valid_fols)
    exp_same_sec_pct = 100.0 * sum(c * (c - 1) for c in sec_cnt.values()) / max(N * (N - 1), 1)
    obs_same_sec_pct = 100.0 * n_same_sec / max(len(cross_s3), 1)

    print(f"  --- 1. All {len(cross_s3)} Cross-Folio S3 (Lev>2) Stems (of {len(s3_set)} S3 types) ---")
    print(f"    Same-Leaf R/V={n_same_leaf}/{len(cross_s3)} | Adj(<=2)={n_adj_fol}/{len(cross_s3)} | Same-Section={n_same_sec}/{len(cross_s3)} ({obs_same_sec_pct:.1f}% vs rand {exp_same_sec_pct:.1f}%) | In Labels={n_in_labels}/{len(cross_s3)}")
    for x in cross_s3:
        print(f"    {x['stem']:10s} (L={x['len']}): {x['folios']} ({x['sections']}) RV={x['same_leaf_rv']} gap={x['min_folio_gap']} lbl={x['in_labels']}")

    # 2. Audit all within-folio repeated S2_L2 (Lev==2) instances
    rep_l2 = []
    n_same_line = n_adj_line = n_dist_line = 0
    for f in valid_fols:
        pos_map = defaultdict(list)
        for li, ln in enumerate(fol_lines[f]):
            for w in ln:
                if w in s2_l2_set:
                    pos_map[w].append(li)
        for w, lis in pos_map.items():
            if len(lis) >= 2:
                min_ld = min(abs(lis[i + 1] - lis[i]) for i in range(len(lis) - 1))
                if min_ld == 0:
                    n_same_line += 1
                elif min_ld == 1:
                    n_adj_line += 1
                else:
                    n_dist_line += 1
                rep_l2.append({
                    "stem": w, "folio": f, "section": fol_sec[f],
                    "line_indices": lis, "min_line_dist": min_ld,
                })

    print(f"  --- 2. All {len(rep_l2)} Within-Folio Repeated S2_L2 Stems ---")
    print(f"    Same-Line (d=0)={n_same_line} | Adj-Line (d=1)={n_adj_line} | Distant (d>=2)={n_dist_line}")
    for x in rep_l2[:10]:
        print(f"    {x['stem']:10s} on {x['folio']:5s} ({x['section']:8s}): lines={x['line_indices']} (min_d={x['min_line_dist']})")

    res = {
        "experiment": "Exp795_Audit_of_15_CrossFolio_S3_and_14_Repeated_S2L2_Stems",
        "cross_folio_s3": {
            "n_types": len(cross_s3),
            "same_leaf_rv": n_same_leaf,
            "adj_le2": n_adj_fol,
            "same_section": n_same_sec,
            "obs_same_sec_pct": round(obs_same_sec_pct, 1),
            "exp_same_sec_pct": round(exp_same_sec_pct, 1),
            "in_diagram_labels": n_in_labels,
            "items": cross_s3,
        },
        "within_folio_repeated_s2_l2": {
            "n_instances": len(rep_l2),
            "same_line_d0": n_same_line,
            "adj_line_d1": n_adj_line,
            "distant_d2plus": n_dist_line,
            "local_d0_or_d1_pct": round(100.0 * (n_same_line + n_adj_line) / max(len(rep_l2), 1), 1),
            "items": rep_l2,
        },
    }
    out_p = ROOT / "results/exp795_audit_of_15_crossfolio_s3_and_14_repeated_s2l2_stems.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp795()
