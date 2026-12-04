#!/usr/bin/env python3
"""
Exp439: Codex-Wide Period-2 Alternating Rhythm Scan Across ALL 6 Major MS 408 Sections
(Q20 Recipes, Balneo, Herbal-B, Herbal-A, Pharma Prose, Astro/Cosmo Prose).

Exp436 discovered a strong period-2 alternating beat ([S:edy] [P:qo] [S:edy] [P:qo])
in Q20 and Balneo (lag-2 p=0.0010), completely absent from authentic Latin Apicius.
Is this period-2 cadence unique to Currier-B procedural sections, or does Currier-A
(Herbal-A & Pharma) exhibit an analogous period-2 beat on its own core markers
(P:ch/sh, P:qo, S:y/dy, S:ol/or, S:aiin)?
"""
import json
import random
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots
from exp436_q20_line_clause_repetition_list_vs_prose_vs_latin import _eval_stream

OUT_JSON = ROOT / "results" / "exp439_codex_wide_period2_rhythm_scan_all_sections.json"


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def run_exp439() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    sec_lines = {
        "Q20_Recipes_B": [],
        "Balneo_B": [],
        "Herbal_B": [],
        "Herbal_A": [],
        "Pharma_Prose_A": [],
        "Astro_Cosmo_Prose": [],
    }
    for ln in lines_obj:
        fn = _fnum(ln.folio)
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if "P" not in lt or len(ws) < 6:
            continue
        if 103 <= fn <= 116:
            sec_lines["Q20_Recipes_B"].append(ws)
        elif 75 <= fn <= 84:
            sec_lines["Balneo_B"].append(ws)
        elif ln.section == "H" and str(ln.language) == "B":
            sec_lines["Herbal_B"].append(ws)
        elif ln.section == "H" and str(ln.language) == "A":
            sec_lines["Herbal_A"].append(ws)
        elif 88 <= fn <= 102:
            sec_lines["Pharma_Prose_A"].append(ws)
        elif ln.section in ("A", "C", "Z"):
            sec_lines["Astro_Cosmo_Prose"].append(ws)

    # Test 3 universal markers across every section:
    #   1. P_qo       : prefix P:qo
    #   2. P_ch_sh    : bench prefix P:ch or P:sh (the Currier-A/B universal operator prefix!)
    #   3. S_y_family : suffix S:edy / S:ey / S:dy / S:y
    def _bin_lines(wlines: list[list[str]], marker: str) -> list[list[int]]:
        out = []
        for ws in wlines:
            row = []
            for w in ws:
                p, g, v, rf, s = _extract_5slots(w, sub_map)
                if marker == "P_qo":
                    row.append(1 if p == "P:qo" else 0)
                elif marker == "P_ch_sh":
                    row.append(1 if p in ("P:ch", "P:sh") else 0)
                elif marker == "S_y_family":
                    row.append(1 if s in ("S:edy", "S:ey", "S:dy", "S:y") else 0)
            out.append(row)
        return out

    results = {}
    for s_idx, (sec, wlines) in enumerate(sec_lines.items()):
        sec_res = {"n_lines_ge6": len(wlines)}
        for m_idx, marker in enumerate(("P_qo", "P_ch_sh", "S_y_family")):
            bl = _bin_lines(wlines, marker)
            if sum(sum(r) for r in bl) < 20:
                sec_res[marker] = {"rate": 0.0, "lag2_lift": 0.0, "lag2_perm_p_gt": 1.0, "cv_perm_p_lt_rhythmic": 1.0}
                continue
            ev = _eval_stream(bl, seed=43900 + s_idx * 10 + m_idx)
            sec_res[marker] = {
                "rate": ev["rate"],
                "lag1_lift": ev["lag1_to_4_lift"][0],
                "lag2_lift": ev["lag1_to_4_lift"][1],
                "lag2_perm_p_gt": ev["lag2_perm_p_gt"],
                "gap_cv": ev["gap_cv"],
                "null_gap_cv": ev["null_gap_cv"],
                "cv_perm_p_lt_rhythmic": ev["cv_perm_p_lt_rhythmic"],
            }
        results[sec] = sec_res

    out = {"experiment": "Exp439", "sections": results}
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp439 (Codex-Wide Period-2 Alternating Rhythm Scan Across All 6 Sections) saved to {OUT_JSON}")
    for sec, d in results.items():
        q = d["P_qo"]
        c = d["P_ch_sh"]
        y = d["S_y_family"]
        print(f"  {sec:18s} (n={d['n_lines_ge6']:3d}): P_qo L2={q['lag2_lift']:.3f} (p={q['lag2_perm_p_gt']:.4f}) | P_ch/sh L2={c['lag2_lift']:.3f} (p={c['lag2_perm_p_gt']:.4f}) | S_y L2={y['lag2_lift']:.3f} (p={y['lag2_perm_p_gt']:.4f})")
    return out


if __name__ == "__main__":
    run_exp439()
