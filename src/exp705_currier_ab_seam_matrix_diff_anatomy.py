#!/usr/bin/env python3
"""
Exp705 (Solid 2): What Exact (Suf_i, Pref_{i+1}) Seam Rules Differ Between Currier A and B?
===========================================================================================
Exp701 showed that post-fusion Seam PMI replicates strongly between disjoint Currier-B scribes
(Hand 2 vs Hand 3: r = +0.804) but moderately between Currier A and B (r = +0.566, p = 6.1e-12).

This experiment isolates whether the A-vs-B Seam difference is:
  (a) Purely marginal frequency differences (e.g. -edy and qo- being much rarer in A), or
  (b) True conditional-rule shifts where the SAME (Suf_i, Pref_{i+1}) cell changes its PMI
      between A and B (tested via Odd->Even blind replication of the ΔPMI = PMI_B - PMI_A vector
      and sign-flip counts across all shared cells).
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp689_4channel_affix_length_coupling_and_top_drivers import split_morph
from exp695_comma_fusion_and_it2a_adj_len_r_survival_test import parse_zl_with_seps
from exp701_post_fusion_seam_matrix_cross_scribe_and_dialect import build_seam_pmi_matrix
from exp702_selective_attested_comma_fusion_sensitivity import selective_fuse


def run_exp705() -> dict:
    print("=== Exp705: Currier A vs B Seam Matrix Difference Anatomy ===")
    meta_lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_dial = {r.folio: r.language for r in meta_lines if r.locus_class == "P"}

    zl_raw = parse_zl_with_seps(ROOT / "data/ZL3b-n.txt")
    clear_zl = set()
    for _, toks, seps in zl_raw:
        for idx, w in enumerate(toks):
            if not (idx > 0 and seps[idx - 1] == ",") and not (idx < len(seps) and seps[idx] == ","):
                clear_zl.add(w)

    folios_A = sorted({f for f, _, _ in zl_raw if fol_dial.get(f) == "A"})
    folios_B = sorted({f for f, _, _ in zl_raw if fol_dial.get(f) == "B"})
    odd_A = {f for i, f in enumerate(folios_A) if i % 2 == 0}
    odd_B = {f for i, f in enumerate(folios_B) if i % 2 == 0}

    lines_A, lines_B = [], []
    lines_A_odd, lines_A_even = [], []
    lines_B_odd, lines_B_even = [], []

    for fol, toks, seps in zl_raw:
        ws, _ = selective_fuse(toks, seps, clear_zl, fuse_all=False)
        if len(ws) < 3:
            continue
        d = fol_dial.get(fol)
        if d == "A":
            lines_A.append(ws)
            (lines_A_odd if fol in odd_A else lines_A_even).append(ws)
        elif d == "B":
            lines_B.append(ws)
            (lines_B_odd if fol in odd_B else lines_B_even).append(ws)

    pmi_A = build_seam_pmi_matrix(lines_A, min_cell=8)
    pmi_B = build_seam_pmi_matrix(lines_B, min_cell=8)
    shared = sorted(set(pmi_A.keys()) & set(pmi_B.keys()))

    r_full, p_full = spearmanr([pmi_A[k] for k in shared], [pmi_B[k] for k in shared])

    # Sign agreement vs sign flip
    same_sign = sum(1 for k in shared if (pmi_A[k] >= 0) == (pmi_B[k] >= 0))
    sign_flips = [
        {"seam": f"{k[0]}->{k[1]}", "pmi_A": round(pmi_A[k], 3), "pmi_B": round(pmi_B[k], 3), "delta_B_minus_A": round(pmi_B[k] - pmi_A[k], 3)}
        for k in shared
        if (pmi_A[k] >= 0) != (pmi_B[k] >= 0) and abs(pmi_B[k] - pmi_A[k]) >= 0.40
    ]
    sign_flips.sort(key=lambda x: -abs(x["delta_B_minus_A"]))

    # Blind Odd->Even replication of Delta_PMI = PMI_B - PMI_A
    pmi_Ao = build_seam_pmi_matrix(lines_A_odd, min_cell=5)
    pmi_Ae = build_seam_pmi_matrix(lines_A_even, min_cell=5)
    pmi_Bo = build_seam_pmi_matrix(lines_B_odd, min_cell=5)
    pmi_Be = build_seam_pmi_matrix(lines_B_even, min_cell=5)

    shared_oe = sorted(set(pmi_Ao.keys()) & set(pmi_Ae.keys()) & set(pmi_Bo.keys()) & set(pmi_Be.keys()))
    d_odd = [pmi_Bo[k] - pmi_Ao[k] for k in shared_oe]
    d_even = [pmi_Be[k] - pmi_Ae[k] for k in shared_oe]
    r_delta, p_delta = spearmanr(d_odd, d_even)

    # Top B-enriched and A-enriched seams
    deltas = sorted(
        [{"seam": f"{k[0]}->{k[1]}", "pmi_A": round(pmi_A[k], 3), "pmi_B": round(pmi_B[k], 3), "delta_B_minus_A": round(pmi_B[k] - pmi_A[k], 3)} for k in shared],
        key=lambda x: -x["delta_B_minus_A"],
    )

    # Check if dropping qo- and -edy increases A vs B correlation
    no_qo_edy = [k for k in shared if k[0] != "edy" and not k[1].startswith("qo")]
    r_noqe, p_noqe = spearmanr([pmi_A[k] for k in no_qo_edy], [pmi_B[k] for k in no_qo_edy])

    out = {
        "experiment": "Exp705_Currier_AB_Seam_Matrix_Diff_Anatomy",
        "n_shared_cells_ge8": len(shared),
        "full_A_vs_B_spearman_r": round(float(r_full), 4),
        "full_A_vs_B_p": float(p_full),
        "no_qo_edy_A_vs_B_spearman_r": round(float(r_noqe), 4),
        "no_qo_edy_n_cells": len(no_qo_edy),
        "sign_agreement_pct": round(100.0 * same_sign / len(shared), 2),
        "n_major_sign_flips_ge040": len(sign_flips),
        "blind_odd_even_delta_pmi_replication": {
            "n_shared_oe_cells": len(shared_oe),
            "spearman_r": round(float(r_delta), 4),
            "p": float(p_delta),
        },
        "top6_B_stronger_than_A": deltas[:6],
        "top6_A_stronger_than_B": deltas[-6:],
        "top6_sign_flips": sign_flips[:6],
        "summary": {
            "full_ab_pmi_r": round(float(r_full), 4),
            "sign_agreement_pct": round(100.0 * same_sign / len(shared), 2),
            "delta_pmi_odd_even_r": round(float(r_delta), 4),
            "delta_pmi_odd_even_p": float(p_delta),
            "no_qo_edy_ab_pmi_r": round(float(r_noqe), 4),
        },
        "historical_plaintext_words_claimed": 0,
    }

    out_path = ROOT / "results/exp705_currier_ab_seam_matrix_diff_anatomy.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"  CurA vs CurB ({len(shared)} cells): r={r_full:+.4f} (no qo/edy: {r_noqe:+.4f}) | Sign agree={out['summary']['sign_agreement_pct']}%")
    print(f"  Blind Odd->Even ΔPMI (B-A, {len(shared_oe)} cells): r={r_delta:+.4f}, p={p_delta:.2e}")
    top_ba = [f"{x['seam']}({x['delta_B_minus_A']:+.2f})" for x in deltas[:4]]
    top_ab = [f"{x['seam']}({x['delta_B_minus_A']:+.2f})" for x in deltas[-4:]]
    print(f"  Top B>A: {top_ba}")
    print(f"  Top A>B: {top_ab}")
    return out


if __name__ == "__main__":
    run_exp705()
