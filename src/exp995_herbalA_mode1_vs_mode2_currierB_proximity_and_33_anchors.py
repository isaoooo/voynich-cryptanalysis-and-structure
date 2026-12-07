#!/usr/bin/env python3
"""
Exp995 ([Hole L4-1 / L4-2]): Herbal-A Mode 1 (67) vs Mode 2 (23) — Currier-B
Proximity, V:a/V:e Polarity & 33 Physical Anchors Segregation Test
=============================================================================
Exp992 proved that Scribe 1's 90 Herbal-A folios split cleanly into Mode 1 (67)
vs Mode 2 (23) with 8/8 (100%) conjoint bifolium lock and 0/16 botanical visual
correlation.

Here we test two direct questions about Herbal-A Mode 2 (S:che, S:kh, W:o|, S:e):
  1. Is Mode 2 a Currier-B-leaning / V:e-shifted sub-mode of Scribe 1?
     We compute each Herbal-A folio's cosine similarity to the global Currier-B
     centroid (80 stem+wrapper features) + V:a/(V:a+V:e) & -edy rates (MWU).
  2. Do the frozen 33 Physical Anchors (Exp961: All-33, Pharma-12, Zodiac-26,
     Dual-5) segregate between Herbal-A Mode 1 vs Mode 2 (as they did 1.7x in
     Stars Mode 2 in Exp994)?

Honest reporting whether aligned or NULL. Zero historical plaintext words claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def run_exp995() -> dict:
    print("=== Exp995 ([Hole L4-1/L4-2]): Herbal-A Mode 1 vs Mode 2 — CurB Proximity & 33 Anchors ===")
    r992 = json.loads((ROOT / "results/exp992_herbalA_95pct_rv_mode_anatomy_quire_bifolio_scribe_and_visual16d.json").read_text(encoding="utf-8"))
    r961 = json.loads((ROOT / "results/exp961_960exp_milestone_open_layer4_physical_anchor_crib_benchmark.json").read_text(encoding="utf-8"))

    m2_fols = set(r992["mode2_folios"])
    all33 = {a["stem"] for a in r961["anchors"]}
    pharma12 = {a["stem"] for a in r961["anchors"] if a["channel"] in ("Pharma_12", "Both_Pharma_Zodiac")}
    zodiac26 = {a["stem"] for a in r961["anchors"] if a["channel"] in ("Zodiac_26", "Both_Pharma_Zodiac")}
    dual5 = set(r961["counts"]["overlap_stems"])

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def ms_split(w: str) -> tuple[str, str]:
        p, rem, s = strip_with_rings(w, r1_s, r3_s)
        return (rem if rem else w), f"{p}|{s}"

    ha_st = defaultdict(list)
    ha_wr = defaultdict(list)
    ha_ws = defaultdict(list)
    curb_st, curb_wr = [], []
    all_st, all_wr = Counter(), Counter()

    for r in lines:
        if r.locus_class != "P":
            continue
        for t in r.tokens:
            if not re.match(r"^[a-z]+$", t.word):
                continue
            st, wr = ms_split(t.word)
            all_st[st] += 1
            all_wr[wr] += 1
            if r.section == "H" and r.language == "A":
                ha_st[r.folio].append(st)
                ha_wr[r.folio].append(wr)
                ha_ws[r.folio].append(t.word)
            elif r.language == "B":
                curb_st.append(st)
                curb_wr.append(wr)

    ha_fols = [f for f in sorted(ha_st) if len(ha_st[f]) >= 50]
    m1_fols = [f for f in ha_fols if f not in m2_fols]
    m2_list = [f for f in ha_fols if f in m2_fols]

    top50_s = [w for w, _ in all_st.most_common(50)]
    top30_w = [w for w, _ in all_wr.most_common(30)]

    def vec80(sts: list[str], wrs: list[str]) -> np.ndarray:
        ns, nw = max(1, len(sts)), max(1, len(wrs))
        cs, cw = Counter(sts), Counter(wrs)
        return np.array([cs[k] / ns for k in top50_s] + [cw[k] / nw for k in top30_w], dtype=float)

    curb_vec = vec80(curb_st, curb_wr)
    cos_m1 = [cosine_sim(vec80(ha_st[f], ha_wr[f]), curb_vec) for f in m1_fols]
    cos_m2 = [cosine_sim(vec80(ha_st[f], ha_wr[f]), curb_vec) for f in m2_list]
    _, p_cos = mannwhitneyu(cos_m1, cos_m2, alternative="two-sided")

    def va_pct(ws: list[str]) -> float:
        va = sum(1 for w in ws if w.endswith(("al", "ar", "am", "an", "aiin", "ain")))
        ve = sum(1 for w in ws if w.endswith(("edy", "ey", "ee", "eey")))
        return 100.0 * va / max(1, va + ve)

    def edy_pct(ws: list[str]) -> float:
        return 100.0 * sum(1 for w in ws if w.endswith("edy")) / max(1, len(ws))

    va_m1 = [va_pct(ha_ws[f]) for f in m1_fols]
    va_m2 = [va_pct(ha_ws[f]) for f in m2_list]
    _, p_va = mannwhitneyu(va_m1, va_m2, alternative="two-sided")

    edy_m1 = [edy_pct(ha_ws[f]) for f in m1_fols]
    edy_m2 = [edy_pct(ha_ws[f]) for f in m2_list]
    _, p_edy = mannwhitneyu(edy_m1, edy_m2, alternative="two-sided")

    # 2. 33 Physical Anchors in Herbal-A Mode 1 vs Mode 2
    s1 = [st for f in m1_fols for st in ha_st[f]]
    s2 = [st for f in m2_list for st in ha_st[f]]
    n1, n2 = len(s1), len(s2)
    c1, c2 = Counter(s1), Counter(s2)

    anchor_tests = {}
    for gname, gset in [("All_33_Anchors", all33), ("Pharma_12", pharma12), ("Zodiac_26", zodiac26), ("Dual_5", dual5)]:
        k1 = sum(c1[s] for s in gset)
        k2 = sum(c2[s] for s in gset)
        orr, pv = fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])
        anchor_tests[gname] = {
            "m1_count": k1,
            "m1_rate_pct": round(100.0 * k1 / n1, 3),
            "m2_count": k2,
            "m2_rate_pct": round(100.0 * k2 / n2, 3),
            "or_m1_vs_m2": round(float(orr), 3),
            "fisher_p": float(f"{pv:.4g}"),
        }

    print(f"  Currier-B Cosine: Mode1={np.mean(cos_m1):.4f} vs Mode2={np.mean(cos_m2):.4f} (MW p={p_cos:.4g})")
    print(f"  V:a/(V:a+V:e)%  : Mode1={np.mean(va_m1):.2f}% vs Mode2={np.mean(va_m2):.2f}% (MW p={p_va:.4g})")
    print(f"  -edy Token %    : Mode1={np.mean(edy_m1):.2f}% vs Mode2={np.mean(edy_m2):.2f}% (MW p={p_edy:.4g})")
    for gname, row in anchor_tests.items():
        print(f"  {gname:16s}: M1={row['m1_count']:3d} ({row['m1_rate_pct']:.2f}%) vs M2={row['m2_count']:3d} ({row['m2_rate_pct']:.2f}%) | OR={row['or_m1_vs_m2']:.2f}, p={row['fisher_p']}")

    out = {
        "experiment": "Exp995_HerbalA_Mode1_vs_Mode2_CurrierB_Proximity_and_33_Anchors",
        "mode1_n_folios": len(m1_fols),
        "mode2_n_folios": len(m2_list),
        "currierB_proximity": {
            "mode1_mean_cos": round(float(np.mean(cos_m1)), 4),
            "mode2_mean_cos": round(float(np.mean(cos_m2)), 4),
            "mw_p": float(f"{p_cos:.4g}"),
        },
        "polarity_check": {
            "va_m1_mean": round(float(np.mean(va_m1)), 2),
            "va_m2_mean": round(float(np.mean(va_m2)), 2),
            "va_mw_p": float(f"{p_va:.4g}"),
            "edy_m1_mean": round(float(np.mean(edy_m1)), 2),
            "edy_m2_mean": round(float(np.mean(edy_m2)), 2),
            "edy_mw_p": float(f"{p_edy:.4g}"),
        },
        "anchor_tests": anchor_tests,
        "plaintext_words_claimed": 0,
    }
    res_path = ROOT / "results/exp995_herbalA_mode1_vs_mode2_currierB_proximity_and_33_anchors.json"
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {res_path}")
    return out


if __name__ == "__main__":
    run_exp995()
