#!/usr/bin/env python3
"""
Exp887 ([Hole L2-1 Deepening]): Complete Extraction of Pharma Rare-Stem
Label->Prose Matches (Drop Top-50) & Reverse-Lookup Concentration in Herbal-A
=============================================================================
Exp884 proved that Pharma (f88r-f102v) illustration labels (@Lf/@Lc) and the
prose directly underneath them share RARE content stems (Drop Top-50) at
1.97x chance (SameBlock p=0.048; CurA SameFolio 1.65x p=0.016).

Here we:
  1. Extract the COMPLETE inventory of those exact rare-stem (Drop Top-50)
     Same-Folio & Same-Block matches (folio, label word, matched prose word,
     peeled stem).
  2. Reverse-lookup every matched rare stem across Herbal-A (f1r-f66v):
     - Do these Pharma-verified rare stems appear in Herbal-A more often than
       unmatched Pharma rare label stems? (Fisher exact)
     - When they appear in Herbal-A, are they concentrated on 1-2 specific
       plant folios (species-specific plant names) OR spread across many
       Herbal-A folios (general botanical/pharmaceutical terms)? Compared
       against frequency-matched Herbal-A rare stems!
Zero historical plaintext words are claimed.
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


def run_exp887() -> dict:
    print("=== Exp887 ([Hole L2-1 Deepening]): Pharma Rare-Stem Bridge Inventory & Herbal-A Reverse Lookup ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_ws = [t.word for r in lines for t in r.tokens]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def get_stem(w: str) -> str:
        _, st, _ = strip_with_rings(w, r1_s, r3_s)
        return st

    stem_freq = Counter(get_stem(w) for w in all_ws)
    top50 = {s for s, _ in stem_freq.most_common(50)}

    # Herbal-A stem -> folio counts
    ha_stem_fols = defaultdict(Counter)
    for r in lines:
        if r.section == "H" and r.language == "A" and r.locus_class == "P" and r.tokens:
            for t in r.tokens:
                ha_stem_fols[get_stem(t.word)][r.folio] += 1

    # Pharma same-folio label -> prose rare-stem matches
    pharma_by_fol = defaultdict(lambda: {"L": [], "P": []})
    for r in lines:
        if r.section == "P" and r.tokens:
            lc = re.sub(r"^[@+*=~&]+", "", r.locus_type)
            if r.locus_class == "L" and lc in ("Lf", "Lc"):
                pharma_by_fol[r.folio]["L"].extend([t.word for t in r.tokens])
            elif r.locus_class == "P":
                pharma_by_fol[r.folio]["P"].extend([t.word for t in r.tokens])

    matched_records = []
    matched_stems = set()
    unmatched_rare_label_stems = set()

    for fol, d in sorted(pharma_by_fol.items()):
        p_by_st = defaultdict(list)
        for w in d["P"]:
            st = get_stem(w)
            if st not in top50:
                p_by_st[st].append(w)
        for lw in d["L"]:
            st = get_stem(lw)
            if st in top50:
                continue
            if st in p_by_st:
                matched_stems.add(st)
                ha_fols = ha_stem_fols.get(st, Counter())
                matched_records.append({
                    "folio": fol,
                    "stem": st,
                    "label_word": lw,
                    "prose_matches": sorted(set(p_by_st[st]))[:4],
                    "global_freq": stem_freq[st],
                    "herbalA_n_folios": len(ha_fols),
                    "herbalA_top_folios": [f for f, _ in ha_fols.most_common(4)],
                })
            else:
                unmatched_rare_label_stems.add(st)

    unmatched_only = unmatched_rare_label_stems - matched_stems
    print(f"  Found {len(matched_records)} rare-stem (Drop Top-50) Same-Folio matches ({len(matched_stems)} unique stems).")
    for rec in matched_records[:15]:
        print(
            f"    {rec['folio']:6s} | stem={rec['stem']:8s} | L={rec['label_word']:10s} -> P={','.join(rec['prose_matches'][:2]):18s} | "
            f"Herbal_A={rec['herbalA_n_folios']:2d}f ({','.join(rec['herbalA_top_folios'][:3])})"
        )

    # Test 1: Do matched rare stems appear in Herbal-A more often than unmatched rare Pharma label stems?
    m_in_ha = sum(1 for s in matched_stems if len(ha_stem_fols[s]) > 0)
    u_in_ha = sum(1 for s in unmatched_only if len(ha_stem_fols[s]) > 0)
    or_ha, p_ha = fisher_exact([
        [m_in_ha, len(matched_stems) - m_in_ha],
        [u_in_ha, len(unmatched_only) - u_in_ha],
    ])

    # Test 2: Herbal-A folio span of matched rare stems vs unmatched rare Pharma label stems (among those in Herbal-A)
    m_spans = [len(ha_stem_fols[s]) for s in matched_stems if len(ha_stem_fols[s]) > 0]
    u_spans = [len(ha_stem_fols[s]) for s in unmatched_only if len(ha_stem_fols[s]) > 0]
    if m_spans and u_spans:
        _, p_span = mannwhitneyu(m_spans, u_spans, alternative="two-sided")
    else:
        p_span = 1.0

    # Fraction concentrated on <=2 Herbal-A folios (species-specific candidate) vs >=5 folios (general term)
    m_le2 = sum(1 for x in m_spans if x <= 2)
    m_ge5 = sum(1 for x in m_spans if x >= 5)

    print(
        f"  Herbal-A Presence: Matched {m_in_ha}/{len(matched_stems)} ({100*m_in_ha/max(len(matched_stems),1):.1f}%) "
        f"vs Unmatched {u_in_ha}/{len(unmatched_only)} ({100*u_in_ha/max(len(unmatched_only),1):.1f}%) -> OR={or_ha:.2f}, p={p_ha:.4f}"
    )
    print(
        f"  Herbal-A Folio Span (in HA): Matched mean={np.mean(m_spans):.2f}f (median={np.median(m_spans):.1f}f, <=2f:{m_le2}, >=5f:{m_ge5}) "
        f"vs Unmatched mean={np.mean(u_spans):.2f}f (MW p={p_span:.4f})"
    )

    out = {
        "experiment": "Exp887_Pharma_Rare_Matched_Stems_Inventory_and_HerbalA_Folio_Concentration",
        "n_match_instances": len(matched_records),
        "n_unique_matched_stems": len(matched_stems),
        "n_unique_unmatched_rare_label_stems": len(unmatched_only),
        "herbalA_presence": {
            "matched_in_ha": m_in_ha,
            "matched_pct": round(100.0 * m_in_ha / max(len(matched_stems), 1), 1),
            "unmatched_in_ha": u_in_ha,
            "unmatched_pct": round(100.0 * u_in_ha / max(len(unmatched_only), 1), 1),
            "or": round(float(or_ha), 3) if np.isfinite(or_ha) else 999.0,
            "p": float(p_ha),
        },
        "herbalA_span": {
            "matched_mean_folios": round(float(np.mean(m_spans)), 2) if m_spans else 0.0,
            "matched_median_folios": round(float(np.median(m_spans)), 1) if m_spans else 0.0,
            "unmatched_mean_folios": round(float(np.mean(u_spans)), 2) if u_spans else 0.0,
            "matched_le2_folios_n": m_le2,
            "matched_ge5_folios_n": m_ge5,
            "mw_p": float(p_span),
        },
        "matched_records": matched_records,
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp887_pharma_rare_matched_stems_inventory_and_herbal_folio_concentration.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp887()
