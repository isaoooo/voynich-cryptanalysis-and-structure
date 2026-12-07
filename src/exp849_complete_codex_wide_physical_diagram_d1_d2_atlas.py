#!/usr/bin/env python3
"""
Exp849 (Solid 2 — Track A): Complete Codex-Wide Physical Diagram D1 x D2
Atlas Across ALL 12 Circular & Non-Circular Diagram Strata
=============================================================================
Exp846 unified all circular diagrams under the Dry Label Pole (CMH OR=2.50,
p=7.31e-11). Here we extend the audit to ALL non-circular physical diagrams
(Pharma @Lf Plants, Pharma @Lc Jars, Balneo @Lt Tubes, Balneo @Ln Nymphs)
alongside all circular diagram strata (Astro f67/f70, Lunar/Solar f68-f69,
Zodiac Summer/Winter, Cosmo f57v, Rosettes <fRos>) — building the complete
12-stratum Physical Diagram D1 x D2 Atlas of MS 408!

Tests:
  1. D1(V:a%) & D2(ok-%) across all 12 physical diagram strata.
  2. Exact orthogonality of D1 vs D2 across physical diagrams (Spearman r, p).
  3. Non-circular physical contrast: Pharma Plants (@Lf) vs Balneo (@Lt+@Ln)
     on D1 and D2 (Fisher exact tests).
  4. Pooled ALL Physical Diagram Labels (Circular + Non-Circular) vs ALL
     Prose & Circular Rings on D1 (Fisher exact test).
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

from scipy.stats import fisher_exact, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp813_universal_otv_okv_paradigm_12month_solar_and_6label_test import ZODIAC_DECL
from exp822_2x2_orthogonal_d1_d2_plane_vs_medieval_knowledge_taxonomies import classify_d1
from exp846_unified_all_circular_diagrams_dry_label_vs_ring_meta_audit import extract_fros_words


def stats(ws: list[str]) -> dict:
    va = sum(1 for w in ws if classify_d1(w) == "VA")
    ve = sum(1 for w in ws if classify_d1(w) == "VE")
    ok = sum(1 for w in ws if w.startswith("ok") and len(w) >= 3)
    ot = sum(1 for w in ws if w.startswith("ot") and len(w) >= 3)
    return {
        "n_tok": len(ws),
        "va": va,
        "ve": ve,
        "d1_va_pct": round(100.0 * va / max(va + ve, 1), 1) if (va + ve) else None,
        "ok": ok,
        "ot": ot,
        "d2_ok_pct": round(100.0 * ok / max(ok + ot, 1), 1) if (ok + ot) else None,
    }


def run_exp849() -> dict:
    print("=== Exp849 (Solid 2 — Track A): Complete Codex-Wide Physical Diagram D1 x D2 Atlas (12 Strata) ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    strata = defaultdict(list)
    all_prose = []
    strata["12_Rosettes_fRos"] = extract_fros_words()

    for r in lines:
        if not r.tokens:
            continue
        fol = r.folio
        cls = r.locus_class
        lc = re.sub(r'^[@+*=~&]+', '', r.locus_type)
        ws = [t.word for t in r.tokens]

        if cls == "P":
            all_prose.extend(ws)

        # Non-circular physical diagram labels
        if cls == "L" and lc == "Lf":
            strata["01_Pharma_Lf_Plants"].extend(ws)
        elif cls == "L" and lc == "Lc":
            strata["02_Pharma_Lc_Jars"].extend(ws)
        elif cls == "L" and lc == "Lt":
            strata["03_Balneo_Lt_Tubes"].extend(ws)
        elif cls == "L" and lc == "Ln":
            strata["04_Balneo_Ln_Nymphs"].extend(ws)

        # Circular diagrams
        if fol.startswith("f67") or fol in ("f70r1", "f70r2"):
            if cls == "L":
                strata["05_Astro_f67_70_Labels"].extend(ws)
            elif cls == "C":
                strata["06_Astro_f67_70_Rings"].extend(ws)
        elif fol.startswith("f68") or fol.startswith("f69"):
            if cls == "L":
                strata["07_Lunar_f68_69_Labels"].extend(ws)
            elif cls == "C":
                strata["08_Lunar_f68_69_Rings"].extend(ws)
        elif fol in ZODIAC_DECL and cls == "L" and lc == "Lz":
            if ZODIAC_DECL[fol] >= 0:
                strata["09_Zodiac_Summer_Lz"].extend(ws)
            else:
                strata["10_Zodiac_Winter_Lz"].extend(ws)
        elif fol == "f57v":
            strata["11_Cosmo_f57v"].extend(ws)

    atlas = {}
    d1s, d2s = [], []
    for k in sorted(strata.keys()):
        st = stats(strata[k])
        atlas[k] = st
        if st["d1_va_pct"] is not None and st["d2_ok_pct"] is not None and (st["ok"] + st["ot"]) >= 5:
            d1s.append(st["d1_va_pct"])
            d2s.append(st["d2_ok_pct"])
        print(
            f"  [{k:24s}] n={st['n_tok']:4d} | D1(V:a)={str(st['d1_va_pct']):>5s}% ({st['va']:3d}/{st['va']+st['ve']:3d}) | "
            f"D2(ok-)={str(st['d2_ok_pct']):>5s}% ({st['ok']:3d}/{st['ok']+st['ot']:3d})"
        )

    r_orth, p_orth = spearmanr(d1s, d2s)
    print(f"  [12-Stratum Physical Diagram Orthogonality] n={len(d1s)} powered | Spearman r={r_orth:+.4f} (p={p_orth:.4f})")

    # Non-circular contrast: Pharma Plants (@Lf) vs Balneo (@Lt + @Ln)
    lf = atlas["01_Pharma_Lf_Plants"]
    bal_va = atlas["03_Balneo_Lt_Tubes"]["va"] + atlas["04_Balneo_Ln_Nymphs"]["va"]
    bal_ve = atlas["03_Balneo_Lt_Tubes"]["ve"] + atlas["04_Balneo_Ln_Nymphs"]["ve"]
    bal_ok = atlas["03_Balneo_Lt_Tubes"]["ok"] + atlas["04_Balneo_Ln_Nymphs"]["ok"]
    bal_ot = atlas["03_Balneo_Lt_Tubes"]["ot"] + atlas["04_Balneo_Ln_Nymphs"]["ot"]
    or_pb_d1, p_pb_d1 = fisher_exact([[lf["va"], lf["ve"]], [bal_va, bal_ve]])
    or_pb_d2, p_pb_d2 = fisher_exact([[lf["ok"], lf["ot"]], [bal_ok, bal_ot]])
    print(f"  [Non-Circular Pharma @Lf vs Balneo @Lt+@Ln] D1: {lf['d1_va_pct']}% vs {100*bal_va/max(bal_va+bal_ve,1):.1f}% (OR={or_pb_d1:.2f}, p={p_pb_d1:.3e}) | D2: {lf['d2_ok_pct']}% vs {100*bal_ok/max(bal_ok+bal_ot,1):.1f}% (OR={or_pb_d2:.2f}, p={p_pb_d2:.3e})")

    # Pooled ALL Physical Labels (01, 02, 03, 04, 05, 07, 09, 10) vs ALL Prose
    lbl_keys = [
        "01_Pharma_Lf_Plants", "02_Pharma_Lc_Jars", "03_Balneo_Lt_Tubes", "04_Balneo_Ln_Nymphs",
        "05_Astro_f67_70_Labels", "07_Lunar_f68_69_Labels", "09_Zodiac_Summer_Lz", "10_Zodiac_Winter_Lz",
    ]
    l_va = sum(atlas[k]["va"] for k in lbl_keys)
    l_ve = sum(atlas[k]["ve"] for k in lbl_keys)
    pr_st = stats(all_prose)
    or_lp, p_lp = fisher_exact([[l_va, l_ve], [pr_st["va"], pr_st["ve"]]])
    l_pct = round(100.0 * l_va / max(l_va + l_ve, 1), 1)
    print(f"  [Codex-Wide ALL Physical Labels vs ALL Prose] D1: {l_pct:.1f}% ({l_va}/{l_va+l_ve}) vs {pr_st['d1_va_pct']:.1f}% ({pr_st['va']}/{pr_st['va']+pr_st['ve']}) | OR={or_lp:.2f} (p={p_lp:.3e})")

    res = {
        "experiment": "Exp849_Complete_Codex_Wide_Physical_Diagram_D1_D2_Atlas",
        "strata_12": atlas,
        "prose_baseline": pr_st,
        "orthogonality": {"n_powered": len(d1s), "spearman_r": round(float(r_orth), 4), "p": float(p_orth)},
        "non_circular_pharma_vs_balneo": {
            "d1_or": round(float(or_pb_d1), 3), "d1_p": float(p_pb_d1),
            "d2_or": round(float(or_pb_d2), 3), "d2_p": float(p_pb_d2),
        },
        "all_physical_labels_vs_prose_d1": {
            "labels_d1_pct": l_pct, "prose_d1_pct": pr_st["d1_va_pct"],
            "or": round(float(or_lp), 3), "p": float(p_lp),
        },
    }
    out_p = ROOT / "results/exp849_complete_codex_wide_physical_diagram_d1_d2_atlas.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp849()
