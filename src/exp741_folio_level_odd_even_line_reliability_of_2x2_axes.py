#!/usr/bin/env python3
"""
Exp741 (Solid 2): Folio-Level Odd-vs-Even Line Split-Half Reliability of the 2x2 Axes
=====================================================================================
Exp739 showed Axis 1 (V:a/V:e) replicated blind across 11 domains (r=+0.770, p=0.0056)
while Axis 2 (-l/-r) was moderate (r=+0.436, ns) due to small diagram counts. Here we
measure the exact folio-level Odd-line vs Even-line split-half reliability of BOTH axes
across all prose folios (>= 8 lines) codex-wide AND strictly within each section!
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
from exp739_unified_2x2_elemental_humoral_axis_test_across_4_sections import axis_scores


def run_exp741() -> dict:
    print("=== Exp741: Folio-Level Odd-vs-Even Line Reliability of Axis 1 (V:a) & Axis 2 (-l) ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_sec = {r.folio: map_section(r.section, r.language) for r in lines if r.locus_class == "P"}

    fol_lns = defaultdict(list)
    for r in lines:
        if r.locus_class == "P" and r.tokens:
            fol_lns[r.folio].append([t.word for t in r.tokens])

    rows = []
    for fol, lns in sorted(fol_lns.items()):
        if len(lns) < 8:
            continue
        odd_w = [w for i, ln in enumerate(lns) if i % 2 == 0 for w in ln]
        evn_w = [w for i, ln in enumerate(lns) if i % 2 == 1 for w in ln]
        vao, vlo, nao, nlo = axis_scores(odd_w)
        vae, vle, nae, nle = axis_scores(evn_w)
        if min(nao, nae) >= 6 and min(nlo, nle) >= 4:
            rows.append({"folio": fol, "sec": fol_sec.get(fol, "Other"), "vao": vao, "vae": vae, "vlo": vlo, "vle": vle})

    r1_all, p1_all = spearmanr([r["vao"] for r in rows], [r["vae"] for r in rows])
    r2_all, p2_all = spearmanr([r["vlo"] for r in rows], [r["vle"] for r in rows])
    print(f"  Codex-Wide ({len(rows):3d} folios): Axis1(V:a) r={r1_all:+.4f} (p={p1_all:.2e}) | Axis2(-l) r={r2_all:+.4f} (p={p2_all:.2e})")

    by_sec = {}
    for sec in ("Herbal_A", "Balneo", "Stars", "Herbal_B"):
        sub = [r for r in rows if r["sec"] == sec]
        if len(sub) >= 10:
            r1, p1 = spearmanr([r["vao"] for r in sub], [r["vae"] for r in sub])
            r2, p2 = spearmanr([r["vlo"] for r in sub], [r["vle"] for r in sub])
            by_sec[sec] = {
                "n_folios": len(sub),
                "axis1_va_r": round(float(r1), 4),
                "axis1_va_p": float(p1),
                "axis2_l_r": round(float(r2), 4),
                "axis2_l_p": float(p2),
            }
            print(f"  Within-{sec:8s} ({len(sub):2d} folios): Axis1(V:a) r={r1:+.4f} (p={p1:.2e}) | Axis2(-l) r={r2:+.4f} (p={p2:.2e})")

    out = {
        "experiment": "Exp741_Folio_Level_OddEven_Line_Reliability_of_2x2_Axes",
        "n_folios_codex": len(rows),
        "codex_wide": {
            "axis1_va_r": round(float(r1_all), 4),
            "axis1_va_p": float(p1_all),
            "axis2_l_r": round(float(r2_all), 4),
            "axis2_l_p": float(p2_all),
        },
        "within_section": by_sec,
        "summary": {
            "codex_axis1_r": round(float(r1_all), 4),
            "codex_axis1_p": float(p1_all),
            "codex_axis2_r": round(float(r2_all), 4),
            "codex_axis2_p": float(p2_all),
            "balneo_axis1_r": by_sec["Balneo"]["axis1_va_r"],
            "herbalA_axis1_r": by_sec["Herbal_A"]["axis1_va_r"],
        },
        "historical_plaintext_words_claimed": 0,
    }
    (ROOT / "results/exp741_folio_level_odd_even_line_reliability_of_2x2_axes.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp741()
