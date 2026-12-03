#!/usr/bin/env python3
"""
Exp373: Universal "Labels vs. Prose" 5-Dial Polarity Law Across EVERY Labeled Section of MS 408!

Exp371-Exp372 revealed a dramatic same-page dissociation on `f66r` (Margin Labels `+1.432` Warm/
Herbal-A vs. Body Prose `-0.799` Cold/Q20, `p = 5.75e-11`).
Does **EVERY** physical-label section of MS 408 show this exact same polarity shift —
**Labels warmer / more `V:a` / more Nominal (`P:o`) than same-section Prose/Rings**?!

Tests ALL 5 labeled sections of MS 408 independently (excluding Zodiac `Lz` from training so
evaluation on Zodiac is strictly out-of-sample, OR measuring raw `V:a / (V:a + V:e)` AND
`Herbal-A vs Q20` 5-dial LLR directly!):
  1. `f66r` (Margin Labels vs. Body Prose)
  2. `Pharma` (`f88r..f102v`: Jar/Plant Labels `Lp` vs. Pharma Prose)
  3. `Balneo` (`f75r..f84v`: Nymph Labels `Lb` vs. Balneo Prose)
  4. `Astro` (`f67r..f70r`: Star/Diagram Labels `La` vs. Astro Circular/Prose)
  5. `Zodiac` (`f70v..f73v`: Nymph Labels `Lz` vs. Same-Page Circular Rings `Cz`)
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp373_all_sections_same_page_labels_vs_prose_5dial_dissociation.json"


def _train_5dial_nb(samples):
    cls_counts = Counter()
    dial_counts = defaultdict(lambda: [Counter() for _ in range(5)])
    vocab_per_dial = [set() for _ in range(5)]
    for tup, cls in samples:
        cls_counts[cls] += 1
        for i in range(5):
            dial_counts[cls][i][tup[i]] += 1
            vocab_per_dial[i].add(tup[i])
    return {"cls_counts": cls_counts, "dial_counts": dial_counts, "vocab_sizes": [len(v) for v in vocab_per_dial]}


def _log_prob_5dial(nb, tup, cls):
    tot_c = nb["cls_counts"][cls]
    return sum(math.log((nb["dial_counts"][cls][i][tup[i]] + 1.0) / (tot_c + max(nb["vocab_sizes"][i], 1))) for i in range(5))


def run_exp373() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Train clean 2-domain 5-dial NB: Herbal-A (Currier A prose) vs Q20-Recipes (Currier B prose)
    ha_q20_train = []
    sec_lbl: dict[str, list[tuple[str, ...]]] = defaultdict(list)
    sec_body: dict[str, list[tuple[str, ...]]] = defaultdict(list)

    for ln in lines_obj:
        loc = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        f = ln.folio
        m = fmeta.get(f, {})
        sec, lang = m.get("I", "?"), m.get("L", "?")
        tups = [_extract_5slots(w, sub_map) for w in ws]

        if "P" in loc:
            if sec == "H" and lang == "A":
                for t in tups:
                    ha_q20_train.append((t, "Herbal-A"))
            elif sec == "S" and str(ln.quire) == "T":
                for t in tups:
                    ha_q20_train.append((t, "Q20"))

        # Collect 5 labeled sections
        if f == "f66r":
            if "L" in loc or "R" in loc:
                sec_lbl["f66r"].extend(tups)
            elif "P" in loc:
                sec_body["f66r"].extend(tups)
        elif sec == "P":
            if "L" in loc:
                sec_lbl["Pharma"].extend(tups)
            elif "P" in loc:
                sec_body["Pharma"].extend(tups)
        elif sec == "B":
            if "L" in loc:
                sec_lbl["Balneo"].extend(tups)
            elif "P" in loc:
                sec_body["Balneo"].extend(tups)
        elif sec == "A":
            if "L" in loc:
                sec_lbl["Astro"].extend(tups)
            elif "P" in loc or "C" in loc:
                sec_body["Astro"].extend(tups)
        elif sec == "Z":
            if "L" in loc:
                sec_lbl["Zodiac"].extend(tups)
            elif "C" in loc:
                sec_body["Zodiac"].extend(tups)

    nb_ha_q20 = _train_5dial_nb(ha_q20_train)

    rows = []
    n_va_higher = 0
    n_ha_higher = 0
    for sname in ("f66r", "Pharma", "Balneo", "Astro", "Zodiac"):
        lt, bt = sec_lbl[sname], sec_body[sname]
        l_va = sum(1 for t in lt if t[2] == "V:a")
        l_ve = sum(1 for t in lt if t[2] == "V:e")
        b_va = sum(1 for t in bt if t[2] == "V:a")
        b_ve = sum(1 for t in bt if t[2] == "V:e")
        or_va, p_va = fisher_exact([[l_va, l_ve], [b_va, b_ve]])
        l_va_rate = l_va / max(l_va + l_ve, 1)
        b_va_rate = b_va / max(b_va + b_ve, 1)

        l_ha_llrs = [_log_prob_5dial(nb_ha_q20, t, "Herbal-A") - _log_prob_5dial(nb_ha_q20, t, "Q20") for t in lt]
        b_ha_llrs = [_log_prob_5dial(nb_ha_q20, t, "Herbal-A") - _log_prob_5dial(nb_ha_q20, t, "Q20") for t in bt]
        _, p_ha = mannwhitneyu(l_ha_llrs, b_ha_llrs, alternative="greater")

        l_po = 100.0 * sum(1 for t in lt if t[0] == "P:o") / max(len(lt), 1)
        b_po = 100.0 * sum(1 for t in bt if t[0] == "P:o") / max(len(bt), 1)

        if l_va_rate > b_va_rate:
            n_va_higher += 1
        if float(np.mean(l_ha_llrs)) > float(np.mean(b_ha_llrs)):
            n_ha_higher += 1

        rows.append({
            "section": sname,
            "n_labels": len(lt),
            "n_body": len(bt),
            "label_Va_over_VaVe_pct": round(100.0 * l_va_rate, 2),
            "body_Va_over_VaVe_pct": round(100.0 * b_va_rate, 2),
            "va_diff_pp": round(100.0 * (l_va_rate - b_va_rate), 2),
            "va_OR": round(float(or_va), 3),
            "va_fisher_p": float(p_va),
            "label_HerbalA_minus_Q20_llr": round(float(np.mean(l_ha_llrs)), 4),
            "body_HerbalA_minus_Q20_llr": round(float(np.mean(b_ha_llrs)), 4),
            "ha_llr_mw_p_greater": float(p_ha),
            "label_Po_pct": round(l_po, 2),
            "body_Po_pct": round(b_po, 2),
        })

    result = {
        "experiment": "Exp373",
        "n_sections_tested": len(rows),
        "n_sections_labels_higher_Va": n_va_higher,
        "n_sections_labels_more_HerbalA_than_body": n_ha_higher,
        "per_section_comparison": rows,
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp373 saved to {OUT_JSON}")
    print(f"  Labels > Body: V:a rate {n_va_higher}/5 | Herbal-A LLR {n_ha_higher}/5")
    for r in rows:
        print(f"    {r['section']:8s} (L={r['n_labels']:3d}, B={r['n_body']:4d}): Va/(Va+Ve) {r['label_Va_over_VaVe_pct']:5.1f}% vs {r['body_Va_over_VaVe_pct']:5.1f}% (OR={r['va_OR']:.2f}, p={r['va_fisher_p']:.2e}) | HA-Q20 LLR {r['label_HerbalA_minus_Q20_llr']:+.3f} vs {r['body_HerbalA_minus_Q20_llr']:+.3f} (p={r['ha_llr_mw_p_greater']:.2e}) | P:o {r['label_Po_pct']:.1f}% vs {r['body_Po_pct']:.1f}%")
    return result


if __name__ == "__main__":
    run_exp373()
