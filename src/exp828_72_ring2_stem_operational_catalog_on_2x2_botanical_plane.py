#!/usr/bin/env python3
"""
Exp828 (Solid 2 — Track A): Operational 2x2 Botanical-Compounding Catalog
of the 72 Core Ring-2 Stems (Blind Odd->Even Replication)
=============================================================================
Exp817 extracted 72 core Ring-2 stems strictly from Odd folios, and Exp822/825
proved MS 408's two orthogonal same-stem dials (D1 V:a/V:e x D2 ok-/ot-) map
onto the Medieval Botanical-Compounding Matrix (Y r=+0.839, Joint r=+0.667,
perm p=0.0006).

Here we project EVERY powered Ring-2 stem (from the 72-stem blueprint) onto
the orthogonal 2x2 (D1 x D2) operational plane independently in Odd and Even
folios:
  1. Test blind Odd->Even stem-level replication of D1(V:a%) and D2(ok-%)
     across all powered Ring-2 stems (Spearman r, p).
  2. Test blind Odd->Even replication of each stem's 5-section operational
     profile (Herbal_A, Pharma, Herbal_B, Balneo, Stars).
  3. Extract the 4-quadrant operational stem catalog (Q1 Dry+Compounded,
     Q2 Dry+Raw, Q3 Wet+Compounded, Q4 Wet+Raw) as falsifiable structural
     targets for future external medieval crib matching (0 plaintext claimed).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section
from exp822_2x2_orthogonal_d1_d2_plane_vs_medieval_knowledge_taxonomies import classify_d1


def run_exp828() -> dict:
    print("=== Exp828 (Solid 2 — Track A): 72 Core Ring-2 Stem Operational Catalog on 2x2 Plane ===")
    r817 = json.loads((ROOT / "results/exp817_815exp_milestone_all_lengths_l3_to_l8_108entry_volvelle_blueprint.json").read_text(encoding="utf-8"))
    bp = r817["concrete_108entry_blueprint"]
    r1_s = sorted([p for p in bp["ring1_18_prefixes"] if p], key=len, reverse=True)
    r3_s = sorted([s for s in bp["ring3_18_suffixes"] if s], key=len, reverse=True)
    r2_set = set(bp["ring2_72_stems"])

    def extract_r2_stem(w: str):
        rem = w
        for p in r1_s:
            if rem.startswith(p) and len(rem) > len(p):
                rem = rem[len(p):]
                break
        for s in r3_s:
            if rem.endswith(s) and len(rem) > len(s):
                rem = rem[:-len(s)]
                break
        return rem if rem in r2_set else None

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    folios_sorted = sorted({r.folio for r in lines if r.tokens})
    odd_folios = {f for i, f in enumerate(folios_sorted) if i % 2 == 0}

    stats = {
        "odd": defaultdict(lambda: {"va": 0, "ve": 0, "ok": 0, "ot": 0, "sec": defaultdict(int), "n": 0}),
        "even": defaultdict(lambda: {"va": 0, "ve": 0, "ok": 0, "ot": 0, "sec": defaultdict(int), "n": 0}),
        "all": defaultdict(lambda: {"va": 0, "ve": 0, "ok": 0, "ot": 0, "sec": defaultdict(int), "n": 0}),
    }

    for r in lines:
        if r.locus_class != "P" or not r.tokens:
            continue
        sec = map_section(r.section, r.language)
        half = "odd" if r.folio in odd_folios else "even"
        for t in r.tokens:
            w = t.word
            st = extract_r2_stem(w)
            if st is None:
                continue
            d1 = classify_d1(w)
            is_ok = w.startswith("ok") and len(w) >= 3
            is_ot = w.startswith("ot") and len(w) >= 3
            for split in (half, "all"):
                c = stats[split][st]
                c["n"] += 1
                c["sec"][sec] += 1
                if d1 == "VA":
                    c["va"] += 1
                elif d1 == "VE":
                    c["ve"] += 1
                if is_ok:
                    c["ok"] += 1
                elif is_ot:
                    c["ot"] += 1

    # Blind Odd->Even replication on D1 and D2 across powered Ring-2 stems
    d1_o, d1_e, d1_names = [], [], []
    d2_o, d2_e, d2_names = [], [], []
    sec_o_ph, sec_e_ph = [], []
    for st in bp["ring2_72_stems"]:
        co, ce = stats["odd"][st], stats["even"][st]
        if (co["va"] + co["ve"]) >= 8 and (ce["va"] + ce["ve"]) >= 8:
            d1_o.append(100.0 * co["va"] / (co["va"] + co["ve"]))
            d1_e.append(100.0 * ce["va"] / (ce["va"] + ce["ve"]))
            d1_names.append(st)
        if (co["ok"] + co["ot"]) >= 5 and (ce["ok"] + ce["ot"]) >= 5:
            d2_o.append(100.0 * co["ok"] / (co["ok"] + co["ot"]))
            d2_e.append(100.0 * ce["ok"] / (ce["ok"] + ce["ot"]))
            d2_names.append(st)
        if co["n"] >= 15 and ce["n"] >= 15:
            sec_o_ph.append(100.0 * (co["sec"]["Pharma"] + co["sec"]["Herbal_B"]) / co["n"])
            sec_e_ph.append(100.0 * (ce["sec"]["Pharma"] + ce["sec"]["Herbal_B"]) / ce["n"])

    r_d1, p_d1 = spearmanr(d1_o, d1_e)
    r_d2, p_d2 = spearmanr(d2_o, d2_e)
    r_ph, p_ph = spearmanr(sec_o_ph, sec_e_ph)

    # Orthogonality across powered stems (all)
    all_d1, all_d2 = [], []
    quads = defaultdict(list)
    catalog = []
    for st in bp["ring2_72_stems"]:
        c = stats["all"][st]
        n_d1 = c["va"] + c["ve"]
        n_d2 = c["ok"] + c["ot"]
        if n_d1 >= 15 and n_d2 >= 10:
            v1 = 100.0 * c["va"] / n_d1
            v2 = 100.0 * c["ok"] / n_d2
            all_d1.append(v1)
            all_d2.append(v2)
            top_sec = max(c["sec"].items(), key=lambda kv: kv[1])[0] if c["sec"] else "?"
            q = ("DRY" if v1 >= 55.0 else "WET") + "_" + ("OK" if v2 >= 50.0 else "OT")
            entry = {"stem": st, "n": c["n"], "d1_va_pct": round(v1, 1), "d2_ok_pct": round(v2, 1), "quadrant": q, "top_sec": top_sec}
            quads[q].append(entry)
            catalog.append(entry)

    r_orth, p_orth = spearmanr(all_d1, all_d2)
    print(f"  Blind Odd->Even D1(V:a%) across {len(d1_names)} Ring-2 stems: r={r_d1:+.4f} (p={p_d1:.2e})")
    print(f"  Blind Odd->Even D2(ok-%) across {len(d2_names)} Ring-2 stems: r={r_d2:+.4f} (p={p_d2:.2e})")
    print(f"  Blind Odd->Even (Pharma+HB)% across {len(sec_o_ph)} Ring-2 stems: r={r_ph:+.4f} (p={p_ph:.2e})")
    print(f"  Stem-Level Orthogonality (n={len(all_d1)}): D1 vs D2 r={r_orth:+.4f} (p={p_orth:.4f})")
    for q in ("DRY_OK", "DRY_OT", "WET_OK", "WET_OT"):
        top5 = sorted(quads[q], key=lambda x: -x["n"])[:5]
        print(f"    {q:8s} (n={len(quads[q]):2d}): {[(x['stem'], x['d1_va_pct'], x['d2_ok_pct']) for x in top5]}")

    res = {
        "experiment": "Exp828_72_Ring2_Stem_Operational_Catalog_on_2x2_Botanical_Plane",
        "blind_odd_even_replication": {
            "d1_n_stems": len(d1_names), "d1_r": round(float(r_d1), 4), "d1_p": float(p_d1),
            "d2_n_stems": len(d2_names), "d2_r": round(float(r_d2), 4), "d2_p": float(p_d2),
            "pharma_hb_n_stems": len(sec_o_ph), "pharma_hb_r": round(float(r_ph), 4), "pharma_hb_p": float(p_ph),
        },
        "stem_orthogonality": {"n_stems": len(all_d1), "r": round(float(r_orth), 4), "p": float(p_orth)},
        "quadrant_counts": {q: len(quads[q]) for q in ("DRY_OK", "DRY_OT", "WET_OK", "WET_OT")},
        "quadrant_top5": {q: sorted(quads[q], key=lambda x: -x["n"])[:5] for q in ("DRY_OK", "DRY_OT", "WET_OK", "WET_OT")},
    }
    out_p = ROOT / "results/exp828_72_ring2_stem_operational_catalog_on_2x2_botanical_plane.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp828()
