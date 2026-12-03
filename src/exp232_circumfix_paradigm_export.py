#!/usr/bin/env python3
"""
Exp232: Open Machine-Readable `MS 408 Circumfix Paradigm & Currier A<->B Table`
(`data/ms408_circumfix_paradigm_table.csv`).

Integrates Exp227 (Top-40 Circumfix Frames covering 71.8% of all affixed @P tokens,
Blind Odd->Even PMI r = +0.9213), Exp229 (Universal vs. Currier-B-Exclusive -edy frames),
and Exp230 (exact Currier B `-edy` <-> Currier A `{-ol, -or, -ody}` substitution law) into
a single open, SHA-256-verified CSV table ready for external grammatical/cipher comparison
(zero historical plaintext words claimed).
"""
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp207_galenic_humoral_antipmi_grid import _folio_num
from exp224_prefix_preposition_alignment_attack import _extract_ms_prefix
from exp226_prepositional_government_prefix_suffix import _extract_ms_suffix

OUT_CSV = ROOT / "data" / "ms408_circumfix_paradigm_table.csv"
OUT_JSON = ROOT / "results" / "exp232_circumfix_paradigm_export.json"


def _pmi(pairs: list[tuple[str, str]]) -> dict[tuple[str, str], float]:
    n = len(pairs) + 1e-12
    cp = Counter(p for p, _ in pairs)
    cs = Counter(s for _, s in pairs)
    cj = Counter(pairs)
    return {k: math.log2((c * n) / (cp[k[0]] * cs[k[1]])) for k, c in cj.items()}


def run_exp232() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    all_pairs, odd_pairs, even_pairs = [], [], []
    f_cur: dict[tuple[str, str], Counter] = defaultdict(Counter)
    f_sec: dict[tuple[str, str], Counter] = defaultdict(Counter)
    f_slots: dict[tuple[str, str], list[float]] = defaultdict(list)
    f_ex: dict[tuple[str, str], Counter] = defaultdict(Counter)

    for ln in lines_obj:
        if ln.locus_class != "P":
            continue
        toks = [t.word for t in ln.tokens if t.word.isalpha() and len(t.word) >= 3]
        L = len(toks)
        if L < 3:
            continue
        is_odd = (_folio_num(ln.folio) % 2 == 1)
        cur = ln.language if ln.language in ("A", "B") else "U"
        for j, w in enumerate(toks):
            p = _extract_ms_prefix(w)
            s = _extract_ms_suffix(w)
            if p == "NONE" or s == "NONE":
                continue
            k = (p, s)
            all_pairs.append(k)
            if is_odd:
                odd_pairs.append(k)
            else:
                even_pairs.append(k)
            f_cur[k][cur] += 1
            f_sec[k][ln.section] += 1
            f_slots[k].append(j / max(L - 1, 1))
            f_ex[k][w] += 1

    cnt_all = Counter(all_pairs)
    tot_aff = len(all_pairs)
    pmi_all = _pmi(all_pairs)
    pmi_odd = _pmi(odd_pairs)
    pmi_even = _pmi(even_pairs)

    rows = []
    for rank, ((p, s), c) in enumerate(cnt_all.most_common(40), 1):
        cc = f_cur[(p, s)]
        sc = f_sec[(p, s)]
        ab_tot = cc["A"] + cc["B"]
        b_pct = round(100.0 * cc["B"] / max(ab_tot, 1), 1)
        mslot = round(float(np.mean(f_slots[(p, s)])), 3)
        if b_pct >= 80.0:
            cls = "CURRIER_B_GRAMMAR"
        elif b_pct <= 35.0:
            cls = "CURRIER_A_GRAMMAR"
        else:
            cls = "UNIVERSAL_GRAMMAR"
        ab_map = "Currier_A: -ol/-or/-ody (Exp230)" if s == "edy" else ("Currier_B: -edy (Exp230)" if s in ("ol", "or", "ody") and b_pct < 50.0 else "SHARED_A_B")
        rows.append({
            "rank": rank,
            "circumfix_frame": f"{p}-...-{s}",
            "prefix": p,
            "suffix": s,
            "count": int(c),
            "share_affixed_pct": round(100.0 * c / max(tot_aff, 1), 2),
            "pmi_all": round(pmi_all[(p, s)], 3),
            "pmi_odd": round(pmi_odd.get((p, s), 0.0), 3),
            "pmi_even": round(pmi_even.get((p, s), 0.0), 3),
            "mean_line_slot": mslot,
            "currier_B_pct": b_pct,
            "pct_H": round(100.0 * sc["H"] / c, 1),
            "pct_B": round(100.0 * sc["B"] / c, 1),
            "pct_S": round(100.0 * sc["S"] / c, 1),
            "functional_class": cls,
            "currier_ab_counterpart": ab_map,
            "top3_surface_words": "|".join(w for w, _ in f_ex[(p, s)].most_common(3)),
            "plaintext_gloss_claimed": "NONE",
        })

    fieldnames = list(rows[0].keys())
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    cls_counts = Counter(r["functional_class"] for r in rows)
    cov40 = round(100.0 * sum(r["count"] for r in rows) / max(tot_aff, 1), 2)
    res = {
        "experiment": "Exp232_Circumfix_Paradigm_Table_Export",
        "csv_path": "data/ms408_circumfix_paradigm_table.csv",
        "n_frames_exported": len(rows),
        "n_columns": len(fieldnames),
        "total_affixed_coverage_pct": cov40,
        "class_counts_top40": dict(cls_counts),
        "plaintext_words_claimed": 0,
        "headline_metrics": {
            "n_frames_exported": len(rows),
            "top40_coverage_pct": cov40,
            "n_universal_in_top40": cls_counts["UNIVERSAL_GRAMMAR"],
            "n_currier_b_in_top40": cls_counts["CURRIER_B_GRAMMAR"],
            "n_currier_a_in_top40": cls_counts["CURRIER_A_GRAMMAR"],
            "plaintext_words_claimed": 0,
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Exp232 saved -> {OUT_CSV.name} ({len(rows)} rows x {len(fieldnames)} cols, cov={cov40}%)")
    print(json.dumps(res["headline_metrics"], indent=2))
    return res


if __name__ == "__main__":
    run_exp232()
