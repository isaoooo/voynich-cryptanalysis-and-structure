#!/usr/bin/env python3
"""
Exp930 ([930-Experiment Milestone — Hole L4-1 / L2-1 / L2-2]):
Atomic vs Top-100 Compound Split Across Pharma Label Bridges, Herbal-A P0_w0
Headers & All 4 Physical Diagram Label Domains
=============================================================================
Exp926/929 showed that MS 408's Rare Lev>=2 core splits cleanly into:
  - Top-100 2-part Compounds (45.9% types, 35x Latin)
  - Strictly Atomic indivisible stems (54.1% types, 3.933x Stars cohesion)

Now we test the EXACT same Atomic vs Compound split across the rest of MS 408's
anchored pockets:
  1. Pharma (@Lf/@Lc labels -> same-folio prose below, Exp884): Does the local
     label->prose bridge come from Atomic stems, Compounds, or both?
  2. Herbal-A P0_w0 paragraph-initial words vs Body (Exp890): Which class
     drives Herbal-A's unique P0_w0 header excess?
  3. All 4 physical diagram label domains (Pharma @Lf/@Lc, Zodiac @Lz,
     Balneo @Ln/@Lt, Astro @Ls) vs Prose baseline.

Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)
from exp924_bimodal_core_top50_carrier_vs_rare_tail_slot_and_morphology_anatomy import (
    min_lev_to_set,
)
from exp926_rare_lev2plus_compound_decomposition_and_stars_cohesion_survival import (
    is_2part_compound,
)


def run_exp930() -> dict:
    print("=== Exp930 (930-Exp Milestone): Atomic vs Compound Split Across Pharma, Herbal-A & All Labels ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    all_prose_ws = [
        t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)
    ]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_prose_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def strip_core(w: str) -> str:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        return rem if rem else w

    cnt = Counter(strip_core(w) for w in all_prose_ws)
    top50 = [s for s, _ in cnt.most_common(50)]
    top50_set = set(top50)
    top100_ge2 = {s for s, _ in cnt.most_common(100) if len(s) >= 2}

    cls_cache = {}

    def classify_stem(st: str) -> str:
        if st in cls_cache:
            return cls_cache[st]
        if st in top50_set:
            c = "Top50"
        elif min_lev_to_set(st, top50) == 1:
            c = "Rare_Lev1"
        elif is_2part_compound(st, top100_ge2, allow_bridge1=True):
            c = "Rare_Compound"
        else:
            c = "Rare_Atomic"
        cls_cache[st] = c
        return c

    # 1. Pharma @Lf/@Lc -> same-folio prose bridge by class
    ph_lbl = defaultdict(set)
    ph_prs = defaultdict(set)
    for r in lines:
        if r.section != "P" or not r.tokens:
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        lc = re.sub(r"^[@+*=~&]+", "", r.locus_type)
        if r.locus_class == "L" and lc in ("Lf", "Lc"):
            for w in ws:
                ph_lbl[r.folio].add(strip_core(w))
        elif r.locus_class == "P":
            for w in ws:
                ph_prs[r.folio].add(strip_core(w))

    ph_fols = sorted(set(ph_lbl) & set(ph_prs))
    pharma_bridge = {}
    for target_cls in ("Rare_Lev1", "Rare_Compound", "Rare_Atomic"):
        same_hits, same_tot = 0, 0
        diff_hits, diff_tot = 0, 0
        for f1 in ph_fols:
            lset = {s for s in ph_lbl[f1] if classify_stem(s) == target_cls}
            if not lset:
                continue
            same_hits += len(lset & ph_prs[f1])
            same_tot += len(lset)
            for f2 in ph_fols:
                if f2 == f1:
                    continue
                diff_hits += len(lset & ph_prs[f2])
                diff_tot += len(lset)
        s_rate = same_hits / max(same_tot, 1) * 100.0
        d_rate = diff_hits / max(diff_tot, 1) * 100.0
        or_v, p_v = fisher_exact([[same_hits, same_tot - same_hits], [diff_hits, diff_tot - diff_hits]])
        pharma_bridge[target_cls] = {
            "n_label_stems": same_tot,
            "same_folio_hit_pct": round(s_rate, 2),
            "diff_folio_hit_pct": round(d_rate, 2),
            "ratio": round(s_rate / max(d_rate, 1e-9), 2),
            "fisher_or": round(float(or_v), 2),
            "fisher_p": round(float(p_v), 5),
        }
        print(
            f"  Pharma Bridge [{target_cls:13s} n={same_tot:3d}]: "
            f"Same={s_rate:5.2f}% vs Diff={d_rate:5.2f}% -> {s_rate/max(d_rate,1e-9):.2f}x (p={p_v:.4f})"
        )

    # 2. Herbal-A P0_w0 vs Body
    ha_p0w0 = Counter()
    ha_body = Counter()
    for r in lines:
        if r.section == "H" and r.language == "A" and r.locus_class == "P" and r.tokens:
            ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
            if not ws:
                continue
            for idx, w in enumerate(ws):
                c = classify_stem(strip_core(w))
                if r.is_para_start_line and idx == 0:
                    ha_p0w0[c] += 1
                else:
                    ha_body[c] += 1

    n_p0 = sum(ha_p0w0.values())
    n_bd = sum(ha_body.values())
    herbal_a_p0 = {}
    for c in ("Top50", "Rare_Lev1", "Rare_Compound", "Rare_Atomic"):
        or_v, p_v = fisher_exact([[ha_p0w0[c], n_p0 - ha_p0w0[c]], [ha_body[c], n_bd - ha_body[c]]])
        herbal_a_p0[c] = {
            "p0w0_pct": round(ha_p0w0[c] / max(n_p0, 1) * 100.0, 2),
            "body_pct": round(ha_body[c] / max(n_bd, 1) * 100.0, 2),
            "fisher_or": round(float(or_v), 2),
            "fisher_p": float(p_v),
        }
    print(
        f"  Herbal-A P0_w0 (n={n_p0}) vs Body (n={n_bd}): "
        f"Atomic={herbal_a_p0['Rare_Atomic']['p0w0_pct']}% vs {herbal_a_p0['Rare_Atomic']['body_pct']}% (OR={herbal_a_p0['Rare_Atomic']['fisher_or']}, p={herbal_a_p0['Rare_Atomic']['fisher_p']:.1e}) | "
        f"Compound={herbal_a_p0['Rare_Compound']['p0w0_pct']}% vs {herbal_a_p0['Rare_Compound']['body_pct']}% (OR={herbal_a_p0['Rare_Compound']['fisher_or']}, p={herbal_a_p0['Rare_Compound']['fisher_p']:.1e})"
    )

    # 3. All 4 physical diagram label domains vs Prose baseline
    dom_cnt = defaultdict(Counter)
    for r in lines:
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.locus_class == "P":
            for w in ws:
                dom_cnt["All_Prose"][classify_stem(strip_core(w))] += 1
        elif r.locus_class == "L":
            lc = re.sub(r"^[@+*=~&]+", "", r.locus_type)
            if r.section == "P" and lc in ("Lf", "Lc"):
                d = "Pharma_LfLc"
            elif r.section == "Z":
                d = "Zodiac_Lz"
            elif r.section == "B":
                d = "Balneo_LnLt"
            elif r.section in ("A", "C"):
                d = "AstroCosmo_L"
            else:
                continue
            for w in ws:
                dom_cnt[d][classify_stem(strip_core(w))] += 1

    label_map = {}
    print("  4-Domain Physical Label vs Prose Composition:")
    for d in ("All_Prose", "Pharma_LfLc", "Zodiac_Lz", "Balneo_LnLt", "AstroCosmo_L"):
        tot = sum(dom_cnt[d].values())
        label_map[d] = {
            "n_tokens": tot,
            "Top50_pct": round(dom_cnt[d]["Top50"] / max(tot, 1) * 100.0, 2),
            "Rare_Lev1_pct": round(dom_cnt[d]["Rare_Lev1"] / max(tot, 1) * 100.0, 2),
            "Rare_Compound_pct": round(dom_cnt[d]["Rare_Compound"] / max(tot, 1) * 100.0, 2),
            "Rare_Atomic_pct": round(dom_cnt[d]["Rare_Atomic"] / max(tot, 1) * 100.0, 2),
        }
        lm = label_map[d]
        print(
            f"    [{d:13s} n={tot:5d}] Top50={lm['Top50_pct']:5.1f}% | Lev1={lm['Rare_Lev1_pct']:4.1f}% | "
            f"Compound={lm['Rare_Compound_pct']:4.1f}% | Atomic={lm['Rare_Atomic_pct']:4.1f}%"
        )

    out = {
        "experiment": "Exp930_930Exp_Milestone_Atomic_vs_Compound_Pharma_HerbalA_Labels",
        "pharma_label_to_prose_bridge": pharma_bridge,
        "herbalA_p0w0_vs_body": herbal_a_p0,
        "four_domain_label_composition": label_map,
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp930_930exp_milestone_atomic_vs_compound_across_pharma_and_herbalA_anchors.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp930()
