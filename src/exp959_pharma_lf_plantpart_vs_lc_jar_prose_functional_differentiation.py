#!/usr/bin/env python3
"""
Exp959 ([Hole L2-1 / L4-2]): #1 Priority Crib Channel Anatomy — Pharma @Lf
(Plant-Part) vs @Lc (Jar/Container) Functional Differentiation in Codex Prose
==============================================================================
Exp957 ranked Pharma @Lf/@Lc Bridges as #1 (Utility 100.0, 22.6 mean folios,
100% spanning >=3 sections) for Layer-4 external crib hunting.

Direct structural test:
  Do rare stems appearing on Pharma plant-part labels (`@Lf/+Lf`) vs jar/
  container labels (`@Lc/+Lc`) show statistically distinct behavior when they
  appear inside codex prose (`@P`) — specifically in:
    1. Mean within-line slot position (0..1)
    2. Line-initial (`W_0`) and line-final (`W_last`) rates
    3. Currier-A (Herbal-A) vs Currier-B (Stars/Balneo/Herbal-B) section share
    4. Overlap between `@Lf` and `@Lc` vocabularies (are plant-parts and jars
       disjoint or shared?)

We run this both on ALL Pharma rare label stems AND specifically on the 12
verified Pharma bridge stems (`Exp887`). Zero historical plaintext words are
claimed; NULL differences are reported honestly.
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


def run_exp959() -> dict:
    print("=== Exp959 ([Hole L2-1/L4-2]): Pharma @Lf (Plant-Part) vs @Lc (Jar) Prose Differentiation ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def strip_core(w: str) -> str:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        return rem if rem else w

    # Index prose occurrences per stem
    prose_cnt = Counter()
    prose_pos = defaultdict(list)
    prose_w0 = Counter()
    prose_wlast = Counter()
    prose_curA = Counter()
    prose_curB = Counter()
    prose_sec = defaultdict(Counter)

    for r in lines:
        if r.locus_class != "P" or not r.tokens:
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        nw = len(ws)
        if not nw:
            continue
        for wi, w in enumerate(ws):
            st = strip_core(w)
            prose_cnt[st] += 1
            prose_pos[st].append(wi / max(nw - 1, 1))
            if wi == 0:
                prose_w0[st] += 1
            if wi == nw - 1:
                prose_wlast[st] += 1
            if r.language == "A":
                prose_curA[st] += 1
            elif r.language == "B":
                prose_curB[st] += 1
            prose_sec[st][r.section] += 1

    top50 = {s for s, _ in prose_cnt.most_common(50)}

    # Collect Pharma @Lf and @Lc rare stems
    lf_cnt = Counter()
    lc_cnt = Counter()
    for r in lines:
        if r.section != "P" or r.locus_class != "L" or not r.tokens:
            continue
        lt = r.locus_type or ""
        is_lf = lt.endswith("Lf")
        is_lc = lt.endswith("Lc")
        for t in r.tokens:
            if not re.match(r"^[a-z]+$", t.word):
                continue
            st = strip_core(t.word)
            if st in top50:
                continue
            if is_lf:
                lf_cnt[st] += 1
            elif is_lc:
                lc_cnt[st] += 1

    lf_only = sorted(s for s in lf_cnt if s not in lc_cnt and prose_cnt[s] >= 1)
    lc_only = sorted(s for s in lc_cnt if s not in lf_cnt and prose_cnt[s] >= 1)
    both_lflc = sorted(s for s in lf_cnt if s in lc_cnt)

    def pool_prose_metrics(stems: list[str]) -> dict:
        tot = sum(prose_cnt[s] for s in stems)
        w0 = sum(prose_w0[s] for s in stems)
        wl = sum(prose_wlast[s] for s in stems)
        ca = sum(prose_curA[s] for s in stems)
        cb = sum(prose_curB[s] for s in stems)
        pos_all = [p for s in stems for p in prose_pos[s]]
        ha = sum(prose_sec[s]["H"] for s in stems)
        st_s = sum(prose_sec[s]["S"] for s in stems)
        return {
            "n_stems_in_prose": len(stems),
            "n_prose_tokens": tot,
            "mean_slot": round(float(np.mean(pos_all)), 4) if pos_all else 0.0,
            "w0_pct": round(w0 / max(tot, 1) * 100.0, 2),
            "wlast_pct": round(wl / max(tot, 1) * 100.0, 2),
            "curA_pct": round(ca / max(ca + cb, 1) * 100.0, 2),
            "curB_pct": round(cb / max(ca + cb, 1) * 100.0, 2),
            "herbal_pct": round(ha / max(tot, 1) * 100.0, 2),
            "stars_pct": round(st_s / max(tot, 1) * 100.0, 2),
            "raw_counts": {"tot": tot, "w0": w0, "wl": wl, "ca": ca, "cb": cb},
        }

    m_lf = pool_prose_metrics(lf_only)
    m_lc = pool_prose_metrics(lc_only)

    # Statistical tests: Lf_only vs Lc_only in codex prose
    pos_lf = [p for s in lf_only for p in prose_pos[s]]
    pos_lc = [p for s in lc_only for p in prose_pos[s]]
    _, p_slot = mannwhitneyu(pos_lf, pos_lc, alternative="two-sided") if (pos_lf and pos_lc) else (0.0, 1.0)
    or_w0, p_w0 = fisher_exact([[m_lf["raw_counts"]["w0"], m_lf["raw_counts"]["tot"] - m_lf["raw_counts"]["w0"]],
                                [m_lc["raw_counts"]["w0"], m_lc["raw_counts"]["tot"] - m_lc["raw_counts"]["w0"]]])
    or_wl, p_wl = fisher_exact([[m_lf["raw_counts"]["wl"], m_lf["raw_counts"]["tot"] - m_lf["raw_counts"]["wl"]],
                                [m_lc["raw_counts"]["wl"], m_lc["raw_counts"]["tot"] - m_lc["raw_counts"]["wl"]]])
    or_ab, p_ab = fisher_exact([[m_lf["raw_counts"]["ca"], m_lf["raw_counts"]["cb"]],
                                [m_lc["raw_counts"]["ca"], m_lc["raw_counts"]["cb"]]])

    # Inspect the 12 verified Pharma bridges from Exp887
    r887 = json.loads((ROOT / "results/exp887_pharma_rare_matched_stems_inventory_and_herbal_folio_concentration.json").read_text(encoding="utf-8"))
    pharma12 = sorted({rec["stem"] for rec in r887["matched_records"]})
    p12_detail = []
    for st in pharma12:
        tot = prose_cnt[st]
        ca, cb = prose_curA[st], prose_curB[st]
        p12_detail.append({
            "stem": st,
            "lf_count": lf_cnt[st],
            "lc_count": lc_cnt[st],
            "label_class": "Both" if (lf_cnt[st] > 0 and lc_cnt[st] > 0) else ("Lf_Plant" if lf_cnt[st] > 0 else "Lc_Jar"),
            "prose_tokens": tot,
            "mean_slot": round(float(np.mean(prose_pos[st])), 3) if prose_pos[st] else 0.0,
            "w0_pct": round(prose_w0[st] / max(tot, 1) * 100.0, 1),
            "wlast_pct": round(prose_wlast[st] / max(tot, 1) * 100.0, 1),
            "curA_pct": round(ca / max(ca + cb, 1) * 100.0, 1),
        })

    print(f"  Pharma Rare Label Stems: Lf_only={len(lf_only)} (toks={m_lf['n_prose_tokens']}), Lc_only={len(lc_only)} (toks={m_lc['n_prose_tokens']}), Shared_Both={len(both_lflc)}")
    print(f"    Slot   : Lf={m_lf['mean_slot']:.4f} vs Lc={m_lc['mean_slot']:.4f} (MW p={p_slot:.4f})")
    print(f"    W_0    : Lf={m_lf['w0_pct']:5.2f}% vs Lc={m_lc['w0_pct']:5.2f}% (OR={or_w0:.2f}, p={p_w0:.4f})")
    print(f"    W_last : Lf={m_lf['wlast_pct']:5.2f}% vs Lc={m_lc['wlast_pct']:5.2f}% (OR={or_wl:.2f}, p={p_wl:.4f})")
    print(f"    CurA%  : Lf={m_lf['curA_pct']:5.2f}% vs Lc={m_lc['curA_pct']:5.2f}% (OR={or_ab:.2f}, p={p_ab:.4e})")
    print(f"  Verified 12 Pharma Bridges breakdown: {Counter(x['label_class'] for x in p12_detail)}")

    out = {
        "experiment": "Exp959_Pharma_Lf_PlantPart_vs_Lc_Jar_Prose_Functional_Differentiation",
        "overlap_summary": {
            "lf_total_rare_types": len(lf_cnt),
            "lc_total_rare_types": len(lc_cnt),
            "shared_lf_and_lc_types": len(both_lflc),
            "lf_only_in_prose": len(lf_only),
            "lc_only_in_prose": len(lc_only),
        },
        "lf_only_prose_profile": {k: v for k, v in m_lf.items() if k != "raw_counts"},
        "lc_only_prose_profile": {k: v for k, v in m_lc.items() if k != "raw_counts"},
        "tests_lf_vs_lc": {
            "mean_slot_mw_p": round(float(p_slot), 5),
            "w0_or": round(float(or_w0), 3),
            "w0_fisher_p": round(float(p_w0), 5),
            "wlast_or": round(float(or_wl), 3),
            "wlast_fisher_p": round(float(p_wl), 5),
            "curA_or": round(float(or_ab), 3),
            "curA_fisher_p": float(f"{p_ab:.3e}"),
        },
        "pharma12_bridge_profiles": p12_detail,
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp959_pharma_lf_plantpart_vs_lc_jar_prose_functional_differentiation.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp959()
