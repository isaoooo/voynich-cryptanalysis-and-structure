#!/usr/bin/env python3
"""
Exp861 (Solid 2 — Track A): Within-Section Page-by-Page D2 (ok-/ot-) Driver
Audit Inside Herbal_A (H1), Balneo (H2), and Stars (H3)
=============================================================================
Exp857 revealed an unexpected operational dissociation between the two
physical dials: D1(V:a%) is strongly leaf/quire-coherent (r=+0.674,
p=2.1e-12), whereas D2(ok-%) varies freely page-by-page inside each section
(same-leaf R<->V r=+0.183, p=0.207 NULL).

Here we test 6 folio-level covariates against page-by-page D2(ok-%) inside
Herbal_A (H1), Balneo (H2), and Stars (H3):
  1. Folio token count (n_tok)
  2. Paragraph count (n_para)
  3. Mean line length (mean_line_len)
  4. Line-0 p/f gallows header rate (l0_pf_pct)
  5. Recto vs Verso (is_verso)
  6. Folio D1(V:a%) (orthogonality check)
with BH-FDR correction across all 18 tests — identifying whether page-level
D2 variation is driven by layout/headers or is an independent folio dial!
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section
from exp822_2x2_orthogonal_d1_d2_plane_vs_medieval_knowledge_taxonomies import classify_d1


def bh_fdr(ps: list[float]) -> list[float]:
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    qs = [1.0] * m
    prev = 1.0
    for rank_idx in range(m - 1, -1, -1):
        i = order[rank_idx]
        val = min(prev, ps[i] * m / (rank_idx + 1))
        qs[i] = val
        prev = val
    return qs


def run_exp861() -> dict:
    print("=== Exp861 (Solid 2 — Track A): Within-Section Page-by-Page D2 (ok-/ot-) Driver Audit ===")
    lines, _, meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    by_fol = defaultdict(list)
    for r in lines:
        if r.locus_class == "P" and r.tokens:
            by_fol[r.folio].append(r)

    sec_folios = {"Herbal_A_H1": [], "Balneo_H2": [], "Stars_H3": []}
    for fol, flines in sorted(by_fol.items()):
        sec = map_section(meta.get(fol, {}).get("I", "?"), meta.get(fol, {}).get("L", "?"))
        h = meta.get(fol, {}).get("H", "?")
        key = None
        if sec == "Herbal_A" and h == "1":
            key = "Herbal_A_H1"
        elif sec == "Balneo" and h == "2":
            key = "Balneo_H2"
        elif sec == "Stars" and h == "3":
            key = "Stars_H3"
        if not key:
            continue

        ws = [t.word for r in flines for t in r.tokens]
        ok = sum(1 for w in ws if w.startswith("ok") and len(w) >= 3)
        ot = sum(1 for w in ws if w.startswith("ot") and len(w) >= 3)
        va = sum(1 for w in ws if classify_d1(w) == "VA")
        ve = sum(1 for w in ws if classify_d1(w) == "VE")
        if (ok + ot) < 8 or (va + ve) < 10:
            continue

        l0_lines = [r for r in flines if r.locus_type.startswith("@P0") or str(r.line_id) == "1"]
        l0_ws = [t.word for r in l0_lines for t in r.tokens]
        l0_pf = 100.0 * sum(1 for w in l0_ws if ("p" in w or "f" in w)) / max(len(l0_ws), 1)

        sec_folios[key].append({
            "folio": fol,
            "d2": 100.0 * ok / (ok + ot),
            "n_tok": len(ws),
            "n_para": len(l0_lines),
            "mean_line_len": len(ws) / max(len(flines), 1),
            "l0_pf_pct": l0_pf,
            "is_verso": 1.0 if fol.endswith("v") else 0.0,
            "d1": 100.0 * va / (va + ve),
        })

    covs = ["n_tok", "n_para", "mean_line_len", "l0_pf_pct", "is_verso", "d1"]
    all_tests = []
    for sk, rows in sec_folios.items():
        d2s = [x["d2"] for x in rows]
        for cv in covs:
            xs = [x[cv] for x in rows]
            if len(set(xs)) < 2:
                rv, pv = 0.0, 1.0
            else:
                rv, pv = spearmanr(xs, d2s)
            all_tests.append({
                "section": sk,
                "n_folios": len(rows),
                "covariate": cv,
                "r": round(float(rv), 4),
                "p": float(pv),
            })

    qs = bh_fdr([t["p"] for t in all_tests])
    for t, q in zip(all_tests, qs):
        t["bh_fdr_q"] = round(float(q), 4)

    n_fdr = sum(1 for t in all_tests if t["bh_fdr_q"] < 0.05)
    min_q = min(t["bh_fdr_q"] for t in all_tests)
    for sk in ("Herbal_A_H1", "Balneo_H2", "Stars_H3"):
        sub = [t for t in all_tests if t["section"] == sk]
        best = min(sub, key=lambda x: x["p"])
        print(
            f"  [{sk:11s} n={sub[0]['n_folios']:2d}] Best cov={best['covariate']} (r={best['r']:+.3f}, p={best['p']:.4f}, q={best['bh_fdr_q']:.3f}) | "
            f"D1 orth r={next(x['r'] for x in sub if x['covariate']=='d1'):+.3f}"
        )
    print(f"  Total BH-FDR < 0.05 Survivors Across 18 Within-Section D2 Tests: {n_fdr}/18 (min q={min_q:.3f})")

    res = {
        "experiment": "Exp861_Within_Section_Page_By_Page_D2_Driver_Audit_HerbalA_and_Balneo",
        "n_tests": len(all_tests),
        "n_bh_fdr_survivors": n_fdr,
        "min_bh_fdr_q": min_q,
        "tests": all_tests,
    }
    out_p = ROOT / "results/exp861_within_section_page_by_page_d2_driver_audit_herbalA_and_balneo.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp861()
