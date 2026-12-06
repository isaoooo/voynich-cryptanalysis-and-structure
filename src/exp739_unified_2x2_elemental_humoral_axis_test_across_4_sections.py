#!/usr/bin/env python3
"""
Exp739 (Core Bet): Do the 4 Physical Locks Form One Unified Orthogonal 2x2 Classifier
(Axis 1: V:a vs V:e  x  Axis 2: -l vs -r) Across All Illustrated Domains?
=====================================================================================
Tests whether the two binary affix oppositions discovered in earlier physical locks
  - Axis 1 (Vowel Polarity): V:a / (V:a + V:e)  [Zodiac Solstice OR=12.38]
  - Axis 2 (Liquid Polarity): -l / (-l + -r)    [Balneo Tubes -al vs Cosmo/Astro -r]
behave as TWO ORTHOGONAL semantic/taxonomic axes (like medieval 2x2 humoral/elemental
coordinates) across all 8 physical/illustrated domains AND within each section across
folios, OR collapse into one redundant 1D dialect axis!
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section


def axis_scores(words: list[str]) -> tuple[float, float, int, int]:
    na = ne = nl = nr = 0
    for w in words:
        has_a = ("al" in w or "ar" in w or "aiin" in w or "ain" in w)
        has_e = ("ey" in w or "edy" in w or "ee" in w)
        if has_a and not has_e:
            na += 1
        elif has_e and not has_a:
            ne += 1
        if w.endswith("al") or w.endswith("ol") or w.endswith("l"):
            nl += 1
        elif w.endswith("ar") or w.endswith("or") or w.endswith("r"):
            nr += 1
    va = na / max(na + ne, 1)
    vl = nl / max(nl + nr, 1)
    return round(100.0 * va, 2), round(100.0 * vl, 2), na + ne, nl + nr


def run_exp739() -> dict:
    print("=== Exp739 (Core Bet): Unified 2x2 (V:a/V:e x -l/-r) Orthogonal Classifier Test ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_sec = {r.folio: map_section(r.section, r.language) for r in lines if r.locus_class == "P"}

    pre_z = {"f70v2", "f70v1", "f71r", "f71v", "f72r1", "f72r2"}
    post_z = {"f72r3", "f72v3", "f72v2", "f72v1", "f73r", "f73v"}

    # 8 illustrated physical domains (Odd/Even folio split for blind 2D stability)
    dom_words_all = defaultdict(list)
    dom_words_odd = defaultdict(list)
    dom_words_even = defaultdict(list)
    fol_prose = defaultdict(list)

    all_fols = sorted({r.folio for r in lines})
    odd_fols = {f for i, f in enumerate(all_fols) if i % 2 == 0}

    for r in lines:
        ws = [t.word for t in r.tokens]
        is_odd = r.folio in odd_fols
        if r.locus_class == "P":
            fol_prose[r.folio].extend(ws)
            sec = fol_sec.get(r.folio, "Other")
            if sec in ("Herbal_A", "Balneo", "Stars", "Herbal_B", "Pharma"):
                dom_words_all[f"Prose_{sec}"].extend(ws)
                (dom_words_odd if is_odd else dom_words_even)[f"Prose_{sec}"].extend(ws)
        elif r.section == "Z" and r.locus_type.endswith("Lz"):
            dk = "Diag_Zodiac_PreSol" if r.folio in pre_z else ("Diag_Zodiac_PostSol" if r.folio in post_z else None)
            if dk:
                dom_words_all[dk].extend(ws)
                (dom_words_odd if is_odd else dom_words_even)[dk].extend(ws)
        elif r.section == "B" and r.locus_type.endswith("Lt"):
            dom_words_all["Diag_Balneo_Tubes"].extend(ws)
            (dom_words_odd if is_odd else dom_words_even)["Diag_Balneo_Tubes"].extend(ws)
        elif r.section == "B" and r.locus_type.endswith("Ln"):
            dom_words_all["Diag_Balneo_Nymphs"].extend(ws)
            (dom_words_odd if is_odd else dom_words_even)["Diag_Balneo_Nymphs"].extend(ws)
        elif r.section == "P" and r.locus_type.endswith("Lf"):
            dom_words_all["Diag_Pharma_Plants"].extend(ws)
            (dom_words_odd if is_odd else dom_words_even)["Diag_Pharma_Plants"].extend(ws)
        elif r.section in ("A", "C") and r.locus_type.endswith("Ls"):
            dom_words_all["Diag_Astro_Stars"].extend(ws)
            (dom_words_odd if is_odd else dom_words_even)["Diag_Astro_Stars"].extend(ws)

    dom_keys = sorted(dom_words_all.keys())
    dom_rows = []
    va_o, va_e, vl_o, vl_e = [], [], [], []
    for dk in dom_keys:
        va, vl, na, nl = axis_scores(dom_words_all[dk])
        vao, vlo, _, _ = axis_scores(dom_words_odd[dk])
        vae, vle, _, _ = axis_scores(dom_words_even[dk])
        va_o.append(vao)
        va_e.append(vae)
        vl_o.append(vlo)
        vl_e.append(vle)
        dom_rows.append({"domain": dk, "va_pct": va, "l_pct": vl, "n_ae": na, "n_lr": nl})
        print(f"  {dk:22s}: V:a/(a+e)={va:5.1f}% (n={na:4d}) | -l/(-l+-r)={vl:5.1f}% (n={nl:4d})")

    r_va_oe, p_va_oe = spearmanr(va_o, va_e)
    r_vl_oe, p_vl_oe = spearmanr(vl_o, vl_e)
    # Cross-domain orthogonality between Axis 1 and Axis 2
    r_dom_orth, p_dom_orth = spearmanr([d["va_pct"] for d in dom_rows], [d["l_pct"] for d in dom_rows])

    # Within-section folio-level orthogonality (are V:a/V:e and -l/-r independent inside each section?)
    within_sec = {}
    for sec in ("Herbal_A", "Balneo", "Stars", "Herbal_B"):
        vas, vls = [], []
        for fol, ws in fol_prose.items():
            if fol_sec.get(fol) == sec and len(ws) >= 40:
                va, vl, na, nl = axis_scores(ws)
                if na >= 10 and nl >= 8:
                    vas.append(va)
                    vls.append(vl)
        if len(vas) >= 8:
            r_s, p_s = spearmanr(vas, vls)
            within_sec[sec] = {"n_folios": len(vas), "orth_r": round(float(r_s), 4), "p": float(p_s)}
            print(f"  Within-{sec:8s} ({len(vas):2d} folios): Axis1 vs Axis2 r={r_s:+.4f}, p={p_s:.4f}")

    # Check how many of the 4 quadrants around the median are populated by the 11 domains
    med_va = float(np.median([d["va_pct"] for d in dom_rows]))
    med_vl = float(np.median([d["l_pct"] for d in dom_rows]))
    quads = Counter(("HighVa" if d["va_pct"] >= med_va else "LowVa", "HighL" if d["l_pct"] >= med_vl else "LowL") for d in dom_rows)
    n_quads = len(quads)

    print(f"  Blind Odd->Even stability across 11 domains: Axis1(V:a) r={r_va_oe:+.4f} (p={p_va_oe:.2e}) | Axis2(-l) r={r_vl_oe:+.4f} (p={p_vl_oe:.2e})")
    print(f"  Cross-domain Axis1 vs Axis2 orthogonality: r={r_dom_orth:+.4f} (p={p_dom_orth:.4f}) | Quadrants populated: {n_quads}/4")

    out = {
        "experiment": "Exp739_Unified_2x2_Elemental_Humoral_Axis_Test_Across_4_Sections",
        "domains": dom_rows,
        "blind_odd_even_domain_stability": {
            "axis1_va_r": round(float(r_va_oe), 4),
            "axis1_va_p": float(p_va_oe),
            "axis2_l_r": round(float(r_vl_oe), 4),
            "axis2_l_p": float(p_vl_oe),
        },
        "cross_domain_orthogonality": {
            "spearman_r": round(float(r_dom_orth), 4),
            "p": float(p_dom_orth),
            "quadrants_populated_of_4": n_quads,
            "quadrant_counts": {f"{k[0]}_{k[1]}": v for k, v in quads.items()},
        },
        "within_section_orthogonality": within_sec,
        "summary": {
            "axis1_oe_r": round(float(r_va_oe), 4),
            "axis1_oe_p": float(p_va_oe),
            "axis2_oe_r": round(float(r_vl_oe), 4),
            "axis2_oe_p": float(p_vl_oe),
            "cross_domain_orth_r": round(float(r_dom_orth), 4),
            "cross_domain_orth_p": float(p_dom_orth),
            "quadrants_populated": n_quads,
        },
        "historical_plaintext_words_claimed": 0,
    }
    (ROOT / "results/exp739_unified_2x2_elemental_humoral_axis_test_across_4_sections.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp739()
