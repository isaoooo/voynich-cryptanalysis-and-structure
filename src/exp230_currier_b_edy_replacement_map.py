#!/usr/bin/env python3
"""
Exp230: Currier B `-edy` Circumfix Replacement Map — What Replaces `-edy` in Currier A
on the EXACT Same Peeled Content Cores?

Exp229 proved that Currier A and B share 10/15 Universal Circumfix Frames while Currier B
overlays 5/15 frames dominated by 99.2–99.7% Currier-B-exclusive `-edy` circumfixes
(`qo-...-edy`, `o-...-edy`, `ch-...-edy`).

Exp230 isolates every peeled content core appearing >= 5 times in Currier A AND >= 5 times
in Currier B (and taking `-edy` >= 15% of the time in Currier B), and computes the exact
paired shift `Delta(A - B)` across all suffix classes (`-edy`, `-y`, `-ey`, `-dy`, `-ol`,
`-or`, `-ar`, `-al`, `-in`, `-aiin`, `-m`, `NONE`) using paired Wilcoxon signed-rank tests!
This reveals the exact A <-> B paradigm substitution rule on identical stems.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp226_prepositional_government_prefix_suffix import _extract_ms_suffix

OUT_JSON = ROOT / "results" / "exp230_currier_b_edy_replacement_map.json"

SUFFIX_CLASSES = ["edy", "y", "ey", "dy", "ol", "or", "ar", "al", "in", "aiin", "ody", "m", "NONE"]


def run_exp230() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    core_a: dict[str, Counter] = defaultdict(Counter)
    core_b: dict[str, Counter] = defaultdict(Counter)
    core_a_tot = Counter()
    core_b_tot = Counter()

    for ln in lines_obj:
        if ln.locus_class != "P" or ln.language not in ("A", "B"):
            continue
        for t in ln.tokens:
            if not (t.word.isalpha() and len(t.word) >= 3):
                continue
            c = _peel_voynich_core(t.word)
            if len(c) < 2:
                continue
            s = _extract_ms_suffix(t.word)
            if s not in SUFFIX_CLASSES:
                s = "OTHER"
            if ln.language == "A":
                core_a[c][s] += 1
                core_a_tot[c] += 1
            else:
                core_b[c][s] += 1
                core_b_tot[c] += 1

    # Shared cores with >= 5 in A, >= 5 in B, and >= 10% -edy in B
    shared = sorted(
        c for c in core_a_tot
        if core_a_tot[c] >= 5 and core_b_tot[c] >= 5 and (core_b[c]["edy"] / core_b_tot[c]) >= 0.10
    )

    shifts = {}
    for s in SUFFIX_CLASSES:
        va = np.array([100.0 * core_a[c][s] / core_a_tot[c] for c in shared], dtype=float)
        vb = np.array([100.0 * core_b[c][s] / core_b_tot[c] for c in shared], dtype=float)
        diff = va - vb
        mean_a, mean_b, mean_d = float(va.mean()), float(vb.mean()), float(diff.mean())
        nz = diff[np.abs(diff) > 1e-9]
        if len(nz) >= 5:
            stat, pval = wilcoxon(nz)
        else:
            pval = 1.0
        shifts[s] = {
            "mean_pct_in_A": round(mean_a, 2),
            "mean_pct_in_B": round(mean_b, 2),
            "delta_A_minus_B_pp": round(mean_d, 2),
            "wilcoxon_p": float(f"{pval:.3e}"),
        }

    # Rank gainers in A (what replaces -edy in Currier A!)
    gainers = sorted(
        [{"suffix": s, **v} for s, v in shifts.items() if v["delta_A_minus_B_pp"] > 0],
        key=lambda x: -x["delta_A_minus_B_pp"],
    )

    # Top-10 exemplar cores showing the exact A <-> B switch
    exemplars = []
    for c in sorted(shared, key=lambda x: -(core_a_tot[x] + core_b_tot[x]))[:10]:
        top_a = core_a[c].most_common(2)
        top_b = core_b[c].most_common(2)
        exemplars.append({
            "peeled_core": c,
            "n_A": int(core_a_tot[c]),
            "n_B": int(core_b_tot[c]),
            "edy_pct_B": round(100.0 * core_b[c]["edy"] / core_b_tot[c], 1),
            "edy_pct_A": round(100.0 * core_a[c]["edy"] / core_a_tot[c], 1),
            "top2_suffixes_A": [f"-{s}({100.0*k/core_a_tot[c]:.0f}%)" for s, k in top_a],
            "top2_suffixes_B": [f"-{s}({100.0*k/core_b_tot[c]:.0f}%)" for s, k in top_b],
        })

    res = {
        "experiment": "Exp230_Currier_B_Edy_Replacement_Map",
        "n_shared_edy_cores": len(shared),
        "suffix_shifts_A_minus_B": shifts,
        "top_currier_A_replacements_for_edy": gainers[:6],
        "top10_exemplar_cores": exemplars,
        "headline_metrics": {
            "n_shared_edy_cores": len(shared),
            "edy_drop_A_minus_B_pp": shifts["edy"]["delta_A_minus_B_pp"],
            "edy_wilcoxon_p": shifts["edy"]["wilcoxon_p"],
            "top1_A_replacement": gainers[0]["suffix"] if gainers else "NONE",
            "top1_A_gain_pp": gainers[0]["delta_A_minus_B_pp"] if gainers else 0.0,
            "top1_A_wilcoxon_p": gainers[0]["wilcoxon_p"] if gainers else 1.0,
            "top2_A_replacement": gainers[1]["suffix"] if len(gainers) > 1 else "NONE",
            "top2_A_gain_pp": gainers[1]["delta_A_minus_B_pp"] if len(gainers) > 1 else 0.0,
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Exp230 saved -> {OUT_JSON.name}")
    print(json.dumps(res["headline_metrics"], indent=2))
    print("  Top-5 Currier A replacements for -edy:")
    for g in gainers[:5]:
        print(f"    -{g['suffix']:5s} | A={g['mean_pct_in_A']:5.1f}% vs B={g['mean_pct_in_B']:5.1f}% | delta={g['delta_A_minus_B_pp']:+5.2f} pp (p={g['wilcoxon_p']:.2e})")
    return res


if __name__ == "__main__":
    run_exp230()
