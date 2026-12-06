#!/usr/bin/env python3
"""
Exp708 (Solid 2): Do Currier A vs. B Seam Shifts Persist on IDENTICAL Shared Stems?
===================================================================================
Exp705 found real blind-replicating Seam PMI differences between Currier A and B
(ΔPMI Odd->Even r = +0.5472, p = 3.84e-9; top B>A: ly->ch, al->ch; top A>B: aiin->qot, in->qo).

This experiment controls vocabulary 100% by restricting strictly to adjacent word pairs
where BOTH words use shared stems attested >= 5 times in BOTH Currier A and Currier B,
testing whether ΔPMI_shared_stems matches ΔPMI_full (r and p) and preserves the exact same
dialect seam shifts.
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path

from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp689_4channel_affix_length_coupling_and_top_drivers import split_morph
from exp695_comma_fusion_and_it2a_adj_len_r_survival_test import parse_zl_with_seps
from exp702_selective_attested_comma_fusion_sensitivity import selective_fuse


def build_pmi_from_pairs(pairs: list[tuple[str, str]], min_cell: int = 5) -> dict[tuple[str, str], float]:
    cs, cp, csp = Counter(), Counter(), Counter()
    tot = len(pairs)
    for s1, p2 in pairs:
        cs[s1] += 1
        cp[p2] += 1
        csp[(s1, p2)] += 1
    pmi = {}
    for (s1, p2), c in csp.items():
        if c >= min_cell:
            pmi[(s1, p2)] = math.log2((c / tot) / ((cs[s1] / tot) * (cp[p2] / tot)))
    return pmi


def run_exp708() -> dict:
    print("=== Exp708: Currier A vs B Seam Shifts Controlled for Identical Shared Stems ===")
    meta_lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_dial = {r.folio: r.language for r in meta_lines if r.locus_class == "P"}

    zl_raw = parse_zl_with_seps(ROOT / "data/ZL3b-n.txt")
    clear_zl = set()
    for _, toks, seps in zl_raw:
        for idx, w in enumerate(toks):
            if not (idx > 0 and seps[idx - 1] == ",") and not (idx < len(seps) and seps[idx] == ","):
                clear_zl.add(w)

    lines_A, lines_B = [], []
    cnt_st_A, cnt_st_B = Counter(), Counter()
    for fol, toks, seps in zl_raw:
        ws, _ = selective_fuse(toks, seps, clear_zl, fuse_all=False)
        if len(ws) < 3:
            continue
        d = fol_dial.get(fol)
        if d == "A":
            lines_A.append(ws)
            cnt_st_A.update(split_morph(w)[1] or w for w in ws)
        elif d == "B":
            lines_B.append(ws)
            cnt_st_B.update(split_morph(w)[1] or w for w in ws)

    shared_stems = {st for st in cnt_st_A if cnt_st_A[st] >= 5 and cnt_st_B[st] >= 5}

    def _collect(lns, only_shared: bool):
        ps = []
        for ws in lns:
            ms = [split_morph(w) for w in ws]
            for j in range(len(ws) - 1):
                st1 = ms[j][1] or ws[j]
                st2 = ms[j + 1][1] or ws[j + 1]
                if only_shared and (st1 not in shared_stems or st2 not in shared_stems):
                    continue
                ps.append((ms[j][2] or "BARE", ms[j + 1][0] or "BARE"))
        return ps

    pairs_A_full = _collect(lines_A, False)
    pairs_B_full = _collect(lines_B, False)
    pairs_A_sh = _collect(lines_A, True)
    pairs_B_sh = _collect(lines_B, True)

    pmi_Af = build_pmi_from_pairs(pairs_A_full, min_cell=8)
    pmi_Bf = build_pmi_from_pairs(pairs_B_full, min_cell=8)
    pmi_As = build_pmi_from_pairs(pairs_A_sh, min_cell=5)
    pmi_Bs = build_pmi_from_pairs(pairs_B_sh, min_cell=5)

    # Compare A vs B on shared stems only
    cells_sh = sorted(set(pmi_As.keys()) & set(pmi_Bs.keys()))
    r_ab_sh, p_ab_sh = spearmanr([pmi_As[k] for k in cells_sh], [pmi_Bs[k] for k in cells_sh])

    # Compare Delta_PMI (B - A) on shared stems vs full corpus
    cells_both = sorted(set(pmi_Af.keys()) & set(pmi_Bf.keys()) & set(pmi_As.keys()) & set(pmi_Bs.keys()))
    d_full = [pmi_Bf[k] - pmi_Af[k] for k in cells_both]
    d_sh = [pmi_Bs[k] - pmi_As[k] for k in cells_both]
    r_delta, p_delta = spearmanr(d_full, d_sh)

    sign_agree = sum(1 for a, b in zip(d_full, d_sh) if (a >= 0) == (b >= 0))
    sign_pct = round(100.0 * sign_agree / len(cells_both), 2)

    out = {
        "experiment": "Exp708_Currier_AB_Seam_Shifts_on_Shared_Stems",
        "n_shared_stems_ge5_both": len(shared_stems),
        "n_pairs_A_shared": len(pairs_A_sh),
        "n_pairs_B_shared": len(pairs_B_sh),
        "shared_stems_A_vs_B_pmi": {
            "n_cells": len(cells_sh),
            "spearman_r": round(float(r_ab_sh), 4),
            "p": float(p_ab_sh),
        },
        "delta_pmi_full_vs_shared_stems": {
            "n_cells": len(cells_both),
            "spearman_r": round(float(r_delta), 4),
            "p": float(p_delta),
            "direction_agreement_pct": sign_pct,
        },
        "summary": {
            "n_shared_stems": len(shared_stems),
            "shared_ab_pmi_r": round(float(r_ab_sh), 4),
            "delta_full_vs_shared_r": round(float(r_delta), 4),
            "delta_full_vs_shared_p": float(p_delta),
            "direction_agreement_pct": sign_pct,
        },
        "historical_plaintext_words_claimed": 0,
    }

    out_path = ROOT / "results/exp708_currier_ab_seam_shifts_on_shared_stems.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"  Shared stems (>=5 in both A & B): {len(shared_stems)} stems | pairs A={len(pairs_A_sh)}, B={len(pairs_B_sh)}")
    print(f"  Shared-stem A vs B PMI ({len(cells_sh)} cells): r={r_ab_sh:+.4f}, p={p_ab_sh:.2e}")
    print(f"  ΔPMI (B-A) Full vs Shared-Stems ({len(cells_both)} cells): r={r_delta:+.4f}, p={p_delta:.2e} ({sign_pct}% same direction)")
    return out


if __name__ == "__main__":
    run_exp708()
