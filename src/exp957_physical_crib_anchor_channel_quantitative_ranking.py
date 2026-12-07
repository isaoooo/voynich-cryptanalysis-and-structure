#!/usr/bin/env python3
"""
Exp957 ([Hole L4-2]): Quantitative Crib-Utility Ranking of MS 408's Four
Physical Anchor Channels Against Exp955's Minimum Threshold (k >= 5-7 Cribs)
============================================================================
Exp955 established that crossing Layer 4 via seeded 13x13 network propagation
requires `k >= 5-7` externally verified bilingual cribs (blind k=0 has 0%
power at p < 0.01; k=7 reaches 47.3% free-node recovery & 100% power).

Here we audit and rank MS 408's 4 physical anchor channels directly on
`ZL3b-n.txt`:
  C1. Pharma @Lf/@Lc Verified Bridge Stems (12 stems, Exp887)
  C2. Stars Folio-Shared Atomic Stems (9 stems, Exp929)
  C3. Zodiac 12-Month @Lz Rare Label Stems (top rare @Lz stems, f70v2-f73v)
  C4. Herbal-A P0_w0 Folio-Unique Header Cores (24 stems, Exp890)

For each channel we measure:
  - n_candidates: distinct rare anchor stems
  - prose_attest_pct: % attested in codex prose (@P)
  - multi_section_pct: % spanning >= 3 prose sections (propagation reach)
  - mean_prose_folios: mean distinct prose folios spanned
  - median_prose_tokens: median prose occurrences (statistical leverage)
  - physical_referent_score: external visual/calendrical anchorability (0-2)

Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)


def run_exp957() -> dict:
    print("=== Exp957 ([Hole L4-2]): Quantitative Crib-Utility Ranking of 4 Physical Anchor Channels ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def strip_core(w: str) -> str:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        return rem if rem else w

    stem_prose_cnt = Counter()
    stem_prose_fols = defaultdict(set)
    stem_prose_secs = defaultdict(set)
    for r in lines:
        if r.locus_class != "P" or not r.tokens:
            continue
        for t in r.tokens:
            if not re.match(r"^[a-z]+$", t.word):
                continue
            st = strip_core(t.word)
            stem_prose_cnt[st] += 1
            stem_prose_fols[st].add(r.folio)
            stem_prose_secs[st].add(r.section)

    top50_stems = {s for s, _ in stem_prose_cnt.most_common(50)}

    # Load verified candidate sets
    r887 = json.loads((ROOT / "results/exp887_pharma_rare_matched_stems_inventory_and_herbal_folio_concentration.json").read_text(encoding="utf-8"))
    pharma12 = sorted({rec["stem"] for rec in r887["matched_records"]})

    r929 = json.loads((ROOT / "results/exp929_stars_393x_atomic_rare_stems_inventory_and_cross_section_comparison.json").read_text(encoding="utf-8"))
    stars9 = sorted({rec["core_stem"] for rec in r929["atomic_shared_inventory"]})

    # Zodiac @Lz rare label stems (excluding Top-50)
    lz_cnt = Counter()
    for r in lines:
        if r.section == "Z" and r.locus_class == "L" and r.tokens:
            for t in r.tokens:
                if re.match(r"^[a-z]+$", t.word):
                    st = strip_core(t.word)
                    if st not in top50_stems and len(st) >= 2:
                        lz_cnt[st] += 1
    zodiac_rare = [s for s, c in lz_cnt.most_common(30) if c >= 2]

    # Herbal-A P0_w0 folio-unique header cores (from Exp890 / direct extraction)
    ha_p0w0_fols = defaultdict(set)
    for r in lines:
        if r.section == "H" and r.language == "A" and r.locus_class == "P" and r.is_para_start_line and r.tokens:
            ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
            if ws:
                st = strip_core(ws[0])
                if st not in top50_stems and len(st) >= 3:
                    ha_p0w0_fols[st].add(r.folio)
    ha_unique24 = sorted([s for s, fs in ha_p0w0_fols.items() if len(fs) == 1])[:24]

    channels = [
        ("C1_Pharma_LfLc_Bridges", pharma12, "Drawn plant parts + jars (direct visual referent)", 2),
        ("C2_Stars_Shared_Atomic", stars9, "No plant drawings (prose-only folio clusters)", 0),
        ("C3_Zodiac_Lz_Rare_Labels", zodiac_rare, "12-month zodiac roundels (macro seasonal referent)", 2),
        ("C4_HerbalA_P0w0_Headers", ha_unique24, "Single drawn plant per folio (1-off title slot)", 1),
    ]

    summary = []
    for cname, stems, ref_desc, ref_score in channels:
        n_c = len(stems)
        n_att = sum(1 for s in stems if stem_prose_cnt[s] > 0)
        n_ms3 = sum(1 for s in stems if len(stem_prose_secs[s]) >= 3)
        n_ms4 = sum(1 for s in stems if len(stem_prose_secs[s]) >= 4)
        fols_list = [len(stem_prose_fols[s]) for s in stems]
        toks_list = [stem_prose_cnt[s] for s in stems]
        # Composite propagation-utility score (0-100): 40% multi-section>=3 + 30% physical referent + 30% log-folio reach
        ms3_pct = n_ms3 / max(n_c, 1) * 100.0
        mean_f = float(np.mean(fols_list)) if fols_list else 0.0
        med_t = float(np.median(toks_list)) if toks_list else 0.0
        util = round(0.40 * ms3_pct + 0.30 * (ref_score / 2.0 * 100.0) + 0.30 * min(100.0, mean_f / 20.0 * 100.0), 1)
        rec = {
            "channel": cname,
            "n_candidates": n_c,
            "prose_attest_pct": round(n_att / max(n_c, 1) * 100.0, 1),
            "multi_sec_ge3_pct": round(ms3_pct, 1),
            "multi_sec_ge4_pct": round(n_ms4 / max(n_c, 1) * 100.0, 1),
            "mean_prose_folios": round(mean_f, 1),
            "median_prose_tokens": round(med_t, 1),
            "physical_referent_score": ref_score,
            "physical_referent": ref_desc,
            "crib_utility_index": util,
            "meets_k5_network_propagation": n_ms3 >= 5 and ref_score >= 1,
        }
        summary.append(rec)

    summary.sort(key=lambda x: -x["crib_utility_index"])
    print(f"  {'Channel':26s} | {'N':>2s} | {'Prose%':>6s} | {'Sec>=3':>6s} | {'MeanFol':>7s} | {'MedTok':>6s} | {'Phys':>4s} | {'Util':>5s} | {'k>=5?'}")
    print("  " + "-" * 94)
    for r in summary:
        print(
            f"  {r['channel']:26s} | {r['n_candidates']:2d} | {r['prose_attest_pct']:5.1f}% | "
            f"{r['multi_sec_ge3_pct']:5.1f}% | {r['mean_prose_folios']:7.1f} | {r['median_prose_tokens']:6.1f} | "
            f"{r['physical_referent_score']:2d}/2 | {r['crib_utility_index']:5.1f} | {r['meets_k5_network_propagation']}"
        )

    out = {
        "experiment": "Exp957_Physical_Crib_Anchor_Channel_Quantitative_Ranking",
        "exp955_minimum_crib_threshold": "k >= 5-7 externally confirmed cribs",
        "ranked_channels": summary,
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp957_physical_crib_anchor_channel_quantitative_ranking.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp957()
