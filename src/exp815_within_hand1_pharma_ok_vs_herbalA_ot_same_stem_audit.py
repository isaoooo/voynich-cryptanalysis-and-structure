#!/usr/bin/env python3
"""
Exp815 (Solid 1 — Track A): Within-Hand-1 Forensic Dissection of Pharma Prose
78.6% ok- vs Herbal_A 52.4% ot- (Same-Stem CMH & Folio Consistency)
=============================================================================
Exp813 uncovered a massive prose dissociation between ot- and ok-
(chi2=100.95, p=6.17e-21): Pharma prose surges to 78.6% ok- (ot-=21.4%),
whereas Herbal_A — written by the EXACT SAME Hand 1! — is 52.4% ot-.

Here we test strictly INSIDE Hand 1:
  1. Same-Stem Control (ot-X <-> ok-X): Strip the leading ot-/ok- to isolate
     the exact remaining stem X. Holding BOTH Hand 1 AND exact stem X 100%
     constant, do the EXACT SAME stems flip from ot-X (Herbal_A) to ok-X
     (Pharma Prose)? (CMH common OR + Paired Wilcoxon).
  2. Folio-by-Folio Consistency: Across all Hand-1 Pharma folios vs Hand-1
     Herbal_A folios, is ok- > ot- a manuscript-wide Pharma property
     (Mann-Whitney across folios)?
  3. Diagram Coupling: Compare Hand-1 Pharma Prose ok-% to Hand-1 @Lc jars
     (64.3% ok-) vs @Lf plant labels (45.2% ok-) on shared X stems.
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section
from exp807_same_stem_within_scribe_d1_va_ve_flip_audit_h1_to_h4 import cmh_test


def run_exp815() -> dict:
    print("=== Exp815 (Solid 1 — Track A): Within-Hand-1 Pharma ok- vs Herbal_A ot- Same-Stem Audit ===")
    lines, _, meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    ph_stems = defaultdict(lambda: [0, 0])  # X -> [n_ok, n_ot]
    ha_stems = defaultdict(lambda: [0, 0])
    ph_fol = defaultdict(lambda: [0, 0])
    ha_fol = defaultdict(lambda: [0, 0])
    lc_ok_ot = [0, 0]
    lf_ok_ot = [0, 0]

    for r in lines:
        if not r.tokens:
            continue
        if meta.get(r.folio, {}).get("H", "?") != "1":
            continue
        sec = map_section(r.section, r.language)
        lc = re.sub(r'^[@+*=~&]+', '', r.locus_type)

        for t in r.tokens:
            w = t.word
            if w.startswith("ok") and len(w) >= 3:
                idx, x = 0, w[2:]
            elif w.startswith("ot") and len(w) >= 3:
                idx, x = 1, w[2:]
            else:
                continue

            if r.locus_class == "P" and sec == "Pharma":
                ph_stems[x][idx] += 1
                ph_fol[r.folio][idx] += 1
            elif r.locus_class == "P" and sec == "Herbal_A":
                ha_stems[x][idx] += 1
                ha_fol[r.folio][idx] += 1
            elif r.locus_class == "L" and lc == "Lc":
                lc_ok_ot[idx] += 1
            elif r.locus_class == "L" and lc == "Lf":
                lf_ok_ot[idx] += 1

    # 1. Pooled Hand-1 Pharma vs Herbal_A
    ph_ok = sum(v[0] for v in ph_stems.values())
    ph_ot = sum(v[1] for v in ph_stems.values())
    ha_ok = sum(v[0] for v in ha_stems.values())
    ha_ot = sum(v[1] for v in ha_stems.values())
    or_pool, p_pool = fisher_exact([[ph_ok, ph_ot], [ha_ok, ha_ot]])
    print(
        f"  1. Pooled Within-Hand-1 (len>=3): Pharma ok-={100*ph_ok/(ph_ok+ph_ot):.1f}% ({ph_ok}/{ph_ok+ph_ot}) vs "
        f"Herbal_A ok-={100*ha_ok/(ha_ok+ha_ot):.1f}% ({ha_ok}/{ha_ok+ha_ot}) | OR={or_pool:.2f} (p={p_pool:.2e})"
    )

    # 2. Same-Stem Control (exact same X after ot-/ok-)
    shared_x = sorted(set(ph_stems.keys()) & set(ha_stems.keys()))
    tables = []
    diffs = []
    n_pos = n_nz = 0
    top_flippers = []
    for x in shared_x:
        pk, pt = ph_stems[x]
        hk, ht = ha_stems[x]
        tables.append((pk, pt, hk, ht))
        d = 100.0 * pk / (pk + pt) - 100.0 * hk / (hk + ht)
        diffs.append(d)
        if abs(d) > 1e-9:
            n_nz += 1
            if d > 0:
                n_pos += 1
        top_flippers.append({
            "stem_X": x, "ph_ok": pk, "ph_ot": pt, "ha_ok": hk, "ha_ot": ht,
            "ph_ok_pct": round(100.0 * pk / (pk + pt), 1),
            "ha_ok_pct": round(100.0 * hk / (hk + ht), 1),
            "delta_ok_pp": round(d, 1),
        })
    cmh_or, cmh_p = cmh_test(tables)
    nz_diffs = [d for d in diffs if abs(d) > 1e-9]
    _, wilc_p = wilcoxon(nz_diffs, alternative="greater") if len(nz_diffs) >= 5 else (0.0, 1.0)
    top_flippers.sort(key=lambda r: -(r["ph_ok"] + r["ph_ot"] + r["ha_ok"] + r["ha_ot"]))
    print(
        f"  2. Same-Stem (ot-X <-> ok-X) Control (n={len(shared_x)} shared X): "
        f"mean_dOK={np.mean(diffs):+.2f}pp | pos={n_pos}/{n_nz} ({100*n_pos/max(n_nz,1):.1f}%) | "
        f"CMH OR={cmh_or:.2f} (p={cmh_p:.2e}) | Wilc p={wilc_p:.2e}"
    )
    for row in top_flippers[:8]:
        print(
            f"     X={row['stem_X']:8s}: Pharma ok={row['ph_ok_pct']:5.1f}% ({row['ph_ok']}/{row['ph_ok']+row['ph_ot']}) vs "
            f"Herbal_A ok={row['ha_ok_pct']:5.1f}% ({row['ha_ok']}/{row['ha_ok']+row['ha_ot']}) | d={row['delta_ok_pp']:+5.1f}pp"
        )

    # 3. Folio-Level Consistency (Mann-Whitney across Hand-1 Pharma vs Herbal_A folios with >=3 ok/ot tokens)
    ph_fol_rates = [100.0 * v[0] / (v[0] + v[1]) for v in ph_fol.values() if (v[0] + v[1]) >= 3]
    ha_fol_rates = [100.0 * v[0] / (v[0] + v[1]) for v in ha_fol.values() if (v[0] + v[1]) >= 3]
    _, mw_p = mannwhitneyu(ph_fol_rates, ha_fol_rates, alternative="greater")
    n_ph_gt50 = sum(1 for r in ph_fol_rates if r > 50.0)
    print(
        f"  3. Folio-Level Consistency: Pharma folios mean ok-={np.mean(ph_fol_rates):.1f}% ({n_ph_gt50}/{len(ph_fol_rates)} >50%) vs "
        f"Herbal_A {np.mean(ha_fol_rates):.1f}% (n={len(ha_fol_rates)}) | MW p={mw_p:.2e}"
    )
    print(
        f"  4. Hand-1 Labels: @Lc Jars ok-={100*lc_ok_ot[0]/max(sum(lc_ok_ot),1):.1f}% ({lc_ok_ot[0]}/{sum(lc_ok_ot)}) vs "
        f"@Lf Plants ok-={100*lf_ok_ot[0]/max(sum(lf_ok_ot),1):.1f}% ({lf_ok_ot[0]}/{sum(lf_ok_ot)})"
    )

    res = {
        "experiment": "Exp815_Within_Hand1_Pharma_ok_vs_HerbalA_ot_Same_Stem_Audit",
        "pooled_hand1": {
            "pharma_ok_pct": round(100.0 * ph_ok / (ph_ok + ph_ot), 1),
            "herbalA_ok_pct": round(100.0 * ha_ok / (ha_ok + ha_ot), 1),
            "or": round(float(or_pool), 3),
            "p": float(p_pool),
        },
        "same_stem_control": {
            "n_shared_x": len(shared_x),
            "n_pos": n_pos,
            "n_nz": n_nz,
            "pos_pct": round(100.0 * n_pos / max(n_nz, 1), 1),
            "mean_delta_ok_pp": round(float(np.mean(diffs)), 2),
            "cmh_or": round(float(cmh_or), 3),
            "cmh_p": float(cmh_p),
            "wilcoxon_p": float(wilc_p),
            "top8_shared_x": top_flippers[:8],
        },
        "folio_consistency": {
            "n_pharma_folios": len(ph_fol_rates),
            "n_pharma_gt50": n_ph_gt50,
            "pharma_mean_ok_pct": round(float(np.mean(ph_fol_rates)), 1),
            "n_herbalA_folios": len(ha_fol_rates),
            "herbalA_mean_ok_pct": round(float(np.mean(ha_fol_rates)), 1),
            "mw_p": float(mw_p),
        },
    }
    out_p = ROOT / "results/exp815_within_hand1_pharma_ok_vs_herbalA_ot_same_stem_audit.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp815()
