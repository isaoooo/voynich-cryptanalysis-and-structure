#!/usr/bin/env python3
"""
Exp843 (Solid 2 — Track A): Folio-by-Folio & Layer D1 x D2 Audit of
Astronomical Lunar/Solar Diagrams f68r1-f69v
=============================================================================
Exp837 showed that 19/19 (100.0%) of Astronomical diagram counts match 15c
Medical Almanac integers, including f68r1 (28 lunar stars), f68r2 (23=24-1),
f68r3 (12), and f69r/v. Exp831 & Exp834 showed that Astro f67-f70 Labels
sit at the Dry Pole (D1=78.6%) vs Rings (49.0%), and flip 4/4 same-base
okV/otV prefixes.

Here we dissect the lunar/solar folios f68r1..f69v individually:
  1. Folio-by-folio D1(V:a%) and D2(ok-%) across every f68* and f69* folio.
  2. Strict Locus-Class decomposition across f68-f69:
     Labels (L) vs Circular Rings (C) vs Prose/Radial (P) on D1 and D2,
     with exact Fisher tests.
  3. Direct check of f68r1 (28 lunar mansions) and f68r3 (12 sectors):
     do their Labels lock to the Dry Label Pole (D1 > 70%)?
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp822_2x2_orthogonal_d1_d2_plane_vs_medieval_knowledge_taxonomies import classify_d1


def d1_d2_stats(ws: list[str]) -> dict:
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


def run_exp843() -> dict:
    print("=== Exp843 (Solid 2 — Track A): Astro Lunar/Solar f68-f69 Folio & Layer D1 x D2 Audit ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    by_folio = defaultdict(list)
    by_folio_cls = defaultdict(lambda: defaultdict(list))
    by_cls_all = defaultdict(list)

    for r in lines:
        if not r.tokens:
            continue
        if not (r.folio.startswith("f68") or r.folio.startswith("f69")):
            continue
        ws = [t.word for t in r.tokens]
        cls = r.locus_class if r.locus_class in ("L", "C", "P", "R") else "O"
        by_folio[r.folio].extend(ws)
        by_folio_cls[r.folio][cls].extend(ws)
        by_cls_all[cls].extend(ws)

    folio_res = {}
    for fol in sorted(by_folio.keys()):
        st = d1_d2_stats(by_folio[fol])
        cls_break = {c: d1_d2_stats(ws) for c, ws in sorted(by_folio_cls[fol].items())}
        folio_res[fol] = {"all": st, "by_class": cls_break}
        l_d1 = cls_break["L"]["d1_va_pct"] if "L" in cls_break else None
        c_d1 = cls_break["C"]["d1_va_pct"] if "C" in cls_break else None
        p_d1 = cls_break["P"]["d1_va_pct"] if "P" in cls_break else None
        print(
            f"  [{fol:6s}] n={st['n_tok']:3d} | All D1={st['d1_va_pct']}% ({st['va']}/{st['va']+st['ve']}) "
            f"D2={st['d2_ok_pct']}% ({st['ok']}/{st['ok']+st['ot']}) | "
            f"L_D1={l_d1}% | C_D1={c_d1}% | P_D1={p_d1}%"
        )

    cls_summary = {c: d1_d2_stats(ws) for c, ws in sorted(by_cls_all.items())}
    for c, st in cls_summary.items():
        print(f"  [Class {c}] n={st['n_tok']:4d} | D1={st['d1_va_pct']}% ({st['va']}/{st['va']+st['ve']}) | D2={st['d2_ok_pct']}% ({st['ok']}/{st['ok']+st['ot']})")

    # Fisher exact: Labels (L) vs Non-Labels (C + P + R) on D1 and D2 across f68-f69
    l_st = cls_summary.get("L", {"va": 0, "ve": 0, "ok": 0, "ot": 0})
    non_l_ws = [w for c, ws in by_cls_all.items() if c != "L" for w in ws]
    nl_st = d1_d2_stats(non_l_ws)

    or_d1, p_d1 = fisher_exact([[l_st["va"], l_st["ve"]], [nl_st["va"], nl_st["ve"]]])
    or_d2, p_d2 = fisher_exact([[l_st["ok"], l_st["ot"]], [nl_st["ok"], nl_st["ot"]]])
    # Also Labels (L) vs Circular Rings (C) specifically
    c_st = cls_summary.get("C", {"va": 0, "ve": 0, "ok": 0, "ot": 0})
    or_lc_d1, p_lc_d1 = fisher_exact([[l_st["va"], l_st["ve"]], [c_st["va"], c_st["ve"]]])

    print(
        f"  f68-f69 Labels vs Non-Labels: D1={l_st.get('d1_va_pct')}% vs {nl_st['d1_va_pct']}% "
        f"(OR={or_d1:.2f}, p={p_d1:.4e}) | D2={l_st.get('d2_ok_pct')}% vs {nl_st['d2_ok_pct']}% (OR={or_d2:.2f}, p={p_d2:.4f})"
    )
    print(
        f"  f68-f69 Labels vs Circular Rings (C): D1={l_st.get('d1_va_pct')}% vs {c_st.get('d1_va_pct')}% "
        f"(OR={or_lc_d1:.2f}, p={p_lc_d1:.4e})"
    )

    n_folios_l_dry = sum(
        1 for f in folio_res.values()
        if "L" in f["by_class"] and f["by_class"]["L"]["d1_va_pct"] is not None and f["by_class"]["L"]["d1_va_pct"] >= 65.0
    )
    n_folios_with_l = sum(
        1 for f in folio_res.values()
        if "L" in f["by_class"] and f["by_class"]["L"]["d1_va_pct"] is not None
    )

    res = {
        "experiment": "Exp843_Astro_Lunar_Solar_f68_f69_Folio_Ring_D1_D2_Audit",
        "folios": folio_res,
        "by_locus_class": cls_summary,
        "non_label_pooled": nl_st,
        "tests": {
            "labels_vs_nonlabels_d1": {"or": round(float(or_d1), 3), "p": float(p_d1)},
            "labels_vs_nonlabels_d2": {"or": round(float(or_d2), 3), "p": float(p_d2)},
            "labels_vs_rings_d1": {"or": round(float(or_lc_d1), 3), "p": float(p_lc_d1)},
        },
        "summary": {
            "n_folios": len(folio_res),
            "n_folios_with_labels": n_folios_with_l,
            "n_folios_labels_dry_ge65": n_folios_l_dry,
            "labels_d1_pct": l_st.get("d1_va_pct"),
            "rings_d1_pct": c_st.get("d1_va_pct"),
        },
    }
    out_p = ROOT / "results/exp843_astro_lunar_solar_f68_f69_folio_ring_d1_d2_audit.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp843()
