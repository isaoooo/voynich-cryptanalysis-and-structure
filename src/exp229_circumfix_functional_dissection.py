#!/usr/bin/env python3
"""
Exp229: Functional Dissection of MS 408's Top-15 Circumfix Frames —
Universal Grammar vs. Currier A/B Dialect vs. Thematic Section.

Exp227 cataloged MS 408's circumfix frames (79.1% of @P tokens; Blind Odd->Even PMI
r = +0.9213, p = 0.001). Exp229 tests what linguistic function these Top-15 circumfix
frames actually perform:
  - Are they UNIVERSAL GRAMMAR frames (stable across Currier A & B and all sections,
    like Latin case/preposition frames)?
  - Or are they DIALECT-LOCKED (`Currier B` vs `Currier A`) or SECTION-LOCKED frames?

For each of the Top-15 circumfix frames by frequency, computes:
  - Currier B share (%) and chi-square / Fisher separation vs corpus baseline
  - Section distribution (%H, %B, %S, %P, %ZA) and normalized section entropy
  - Mean line slot & slot standard deviation
  - Classification: UNIVERSAL_GRAMMAR vs. CURRIER_B_GRAMMAR vs. CURRIER_A_GRAMMAR
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import chi2_contingency

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp224_prefix_preposition_alignment_attack import _extract_ms_prefix
from exp226_prepositional_government_prefix_suffix import _extract_ms_suffix

OUT_JSON = ROOT / "results" / "exp229_circumfix_functional_dissection.json"


def _sec_entropy(sc: Counter, tot: int) -> float:
    ent = 0.0
    for k in ("H", "B", "S", "P", "Z", "A", "C"):
        c = sc[k]
        if c > 0:
            p = c / tot
            ent -= p * math.log2(p)
    return ent


def run_exp229() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    r227 = json.loads((ROOT / "results/exp227_circumfix_inventory_and_replication.json").read_text(encoding="utf-8"))
    top15 = [(x["prefix"], x["suffix"], x["frame"]) for x in r227["top20_circumfix_frames_by_freq"][:15]]
    top15_set = {(p, s) for p, s, _ in top15}

    frame_cur: dict[tuple[str, str], Counter] = defaultdict(Counter)
    frame_sec: dict[tuple[str, str], Counter] = defaultdict(Counter)
    frame_slots: dict[tuple[str, str], list[float]] = defaultdict(list)
    base_cur = Counter()

    for ln in lines_obj:
        if ln.locus_class != "P":
            continue
        toks = [t.word for t in ln.tokens if t.word.isalpha() and len(t.word) >= 3]
        L = len(toks)
        if L < 3:
            continue
        cur = ln.language if ln.language in ("A", "B") else "U"
        for j, w in enumerate(toks):
            p = _extract_ms_prefix(w)
            s = _extract_ms_suffix(w)
            if p == "NONE" or s == "NONE":
                continue
            base_cur[cur] += 1
            if (p, s) in top15_set:
                frame_cur[(p, s)][cur] += 1
                frame_sec[(p, s)][ln.section] += 1
                frame_slots[(p, s)].append(j / max(L - 1, 1))

    # Global contingency chi-square across Top-15 frames x Currier A/B
    ab_table = [[frame_cur[(p, s)]["A"], frame_cur[(p, s)]["B"]] for p, s, _ in top15]
    chi2_ab, p_ab, _, _ = chi2_contingency(ab_table)

    base_b_pct = 100.0 * base_cur["B"] / max(base_cur["A"] + base_cur["B"], 1)

    rows = []
    cls_cnt = Counter()
    for p, s, fname in top15:
        cc = frame_cur[(p, s)]
        sc = frame_sec[(p, s)]
        tot = sum(sc.values())
        ab_tot = cc["A"] + cc["B"]
        b_pct = round(100.0 * cc["B"] / max(ab_tot, 1), 1)
        ent = round(_sec_entropy(sc, tot), 3)
        mslot = round(float(np.mean(frame_slots[(p, s)])), 3)
        sdslot = round(float(np.std(frame_slots[(p, s)])), 3)

        if b_pct >= 80.0:
            cls = "CURRIER_B_GRAMMAR"
        elif b_pct <= 35.0:
            cls = "CURRIER_A_GRAMMAR"
        else:
            cls = "UNIVERSAL_GRAMMAR"
        cls_cnt[cls] += 1

        rows.append({
            "frame": fname,
            "count": int(tot),
            "currier_B_pct": b_pct,
            "delta_B_vs_baseline_pp": round(b_pct - base_b_pct, 1),
            "section_entropy_bits": ent,
            "pct_H": round(100.0 * sc["H"] / tot, 1),
            "pct_B": round(100.0 * sc["B"] / tot, 1),
            "pct_S": round(100.0 * sc["S"] / tot, 1),
            "mean_slot": mslot,
            "slot_sd": sdslot,
            "functional_class": cls,
        })

    res = {
        "experiment": "Exp229_Circumfix_Functional_Dissection",
        "corpus_affixed_currier_B_baseline_pct": round(base_b_pct, 1),
        "top15_x_currier_ab_chi2": round(float(chi2_ab), 2),
        "top15_x_currier_ab_p": float(f"{p_ab:.3e}"),
        "class_counts_of_15": dict(cls_cnt),
        "top15_dissection": rows,
        "headline_metrics": {
            "n_universal_grammar_frames": cls_cnt["UNIVERSAL_GRAMMAR"],
            "n_currier_b_frames": cls_cnt["CURRIER_B_GRAMMAR"],
            "n_currier_a_frames": cls_cnt["CURRIER_A_GRAMMAR"],
            "top15_currier_ab_chi2": round(float(chi2_ab), 2),
            "top15_currier_ab_p": float(f"{p_ab:.3e}"),
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Exp229 saved -> {OUT_JSON.name}")
    print(f"  Baseline Currier B = {base_b_pct:.1f}% | Top-15 x Currier A/B chi2 = {chi2_ab:.1f} (p = {p_ab:.3e})")
    print(f"  Classes of Top-15: {dict(cls_cnt)}")
    for r in rows[:10]:
        print(f"    {r['frame']:11s} | n={r['count']:4d} | B={r['currier_B_pct']:5.1f}% (d={r['delta_B_vs_baseline_pp']:+5.1f}) | H_sec={r['section_entropy_bits']:.2f}b | slot={r['mean_slot']:.2f} | {r['functional_class']}")
    return res


if __name__ == "__main__":
    run_exp229()
