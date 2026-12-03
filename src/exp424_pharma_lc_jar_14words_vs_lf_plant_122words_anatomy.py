#!/usr/bin/env python3
"""
Exp424: Complete Structural Anatomy of Pharma Jar Labels (Lc, 0.0% in Q20) vs.
Plant-Part Labels (Lf, 39.3% in Q20) Across the Entire MS 408 Codex.

Why do 0/14 (0.0%) Pharma jar labels (Lc) appear in Q20 recipes while 48/122 (39.3%)
plant-part labels (Lf) do? Tests:
  1. Codex-wide global hapax rate (Lc vs Lf — Fisher Exact test): are jar labels unique
     compound-preparation / ointment names vs reusable plant-part ingredients?
  2. Word-length contrast (Lc vs Lf — Mann-Whitney U test).
  3. 5-dial composition comparison (Prefix P, Gallows G, Suffix S) and complete inventory
     of all 14 Lc jar labels with their global MS 408 frequencies!
"""
import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp424_pharma_lc_jar_14words_vs_lf_plant_122words_anatomy.json"


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def run_exp424() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    glob_cnt = Counter()
    prose_cnt = Counter()
    lc_list, lf_list = [], []

    for ln in lines_obj:
        fn = _fnum(ln.folio)
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        glob_cnt.update(ws)
        if "P" in lt:
            prose_cnt.update(ws)
        if 88 <= fn <= 102:
            if "Lc" in lt:
                lc_list.extend(ws)
            elif "Lf" in lt:
                lf_list.extend(ws)

    lc_uniq = sorted(set(lc_list))
    lf_uniq = sorted(set(lf_list))

    # 1. Global hapax rate (global count == 1 across ENTIRE MS 408!) & Prose-absent rate
    lc_hap = sum(1 for w in lc_uniq if glob_cnt[w] == 1)
    lf_hap = sum(1 for w in lf_uniq if glob_cnt[w] == 1)
    or_hap, p_hap = fisher_exact([[lc_hap, len(lc_uniq) - lc_hap], [lf_hap, len(lf_uniq) - lf_hap]])

    lc_in_prose = sum(1 for w in lc_uniq if prose_cnt[w] > 0)
    lf_in_prose = sum(1 for w in lf_uniq if prose_cnt[w] > 0)
    or_pr, p_pr = fisher_exact([[lc_in_prose, len(lc_uniq) - lc_in_prose], [lf_in_prose, len(lf_uniq) - lf_in_prose]])

    # 2. Word length contrast (Lc vs Lf)
    lc_lens = [len(w) for w in lc_uniq]
    lf_lens = [len(w) for w in lf_uniq]
    _, p_len = mannwhitneyu(lc_lens, lf_lens, alternative="greater")

    # 3. Full inventory of all 14 Lc jar labels
    lc_inventory = [
        {
            "word": w,
            "len": len(w),
            "global_ms408_count": glob_cnt[w],
            "any_prose_count": prose_cnt[w],
            "five_dial": "|".join(_extract_5slots(w, sub_map)),
        }
        for w in lc_uniq
    ]

    result = {
        "experiment": "Exp424",
        "counts": {"n_unique_Lc_jars": len(lc_uniq), "n_unique_Lf_plants": len(lf_uniq)},
        "codex_wide_hapax_test": {
            "Lc_hapax_pct": round(lc_hap / max(len(lc_uniq), 1) * 100.0, 2),
            "Lf_hapax_pct": round(lf_hap / max(len(lf_uniq), 1) * 100.0, 2),
            "odds_ratio": round(float(or_hap), 3),
            "fisher_p": float(f"{p_hap:.3e}"),
        },
        "codex_wide_any_prose_presence_test": {
            "Lc_in_any_prose_pct": round(lc_in_prose / max(len(lc_uniq), 1) * 100.0, 2),
            "Lf_in_any_prose_pct": round(lf_in_prose / max(len(lf_uniq), 1) * 100.0, 2),
            "odds_ratio": round(float(or_pr), 3),
            "fisher_p": float(f"{p_pr:.3e}"),
        },
        "word_length_test": {
            "Lc_mean_len": round(float(np.mean(lc_lens)), 2),
            "Lf_mean_len": round(float(np.mean(lf_lens)), 2),
            "mw_p_Lc_gt_Lf": float(f"{p_len:.3e}"),
        },
        "all_14_Lc_jar_labels": lc_inventory,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp424 (Pharma Lc Jar 14 Words vs Lf Plant 122 Words Anatomy) saved to {OUT_JSON}")
    print(f"  Global Hapax  : Lc={result['codex_wide_hapax_test']['Lc_hapax_pct']:.1f}% vs Lf={result['codex_wide_hapax_test']['Lf_hapax_pct']:.1f}% | OR={or_hap:.2f} (p={p_hap:.3e})")
    print(f"  Any Prose Hit : Lc={result['codex_wide_any_prose_presence_test']['Lc_in_any_prose_pct']:.1f}% vs Lf={result['codex_wide_any_prose_presence_test']['Lf_in_any_prose_pct']:.1f}% | OR={or_pr:.3f} (p={p_pr:.3e})")
    print(f"  Word Length   : Lc={np.mean(lc_lens):.2f} vs Lf={np.mean(lf_lens):.2f} chars (MW p={p_len:.3e})")
    return result


if __name__ == "__main__":
    run_exp424()
