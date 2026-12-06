#!/usr/bin/env python3
"""
Exp729 (Solid 2): Does Line-Wide Orthographic Stem Echo Reset at Line Breaks?
=============================================================================
Exp725 proved MS 408 has strong line-wide orthographic stem echo (Lag-2+ z=+9.96 CurB,
+5.13 CurA) and same-line exact stem repeat (z=+6.03 / +7.59). Here we test strictly
within paragraphs whether orthographic echo (Lev<=2 or shared 2-char prefix, non-identical)
and exact stem repetition RESET at physical line breaks or persist into the next line
(dLine == 0 Same-Line vs dLine == 1 Adjacent-Line vs dLine >= 2 Distant-Line)!
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp702_selective_attested_comma_fusion_sensitivity import selective_fuse
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split
from exp716_within_paragraph_control_of_sameline_stem_cooccurrence import parse_zl_paragraphs_with_seps
from exp723_currierB_sameline_pairs_orthographic_echo_vs_lexical_audit import is_ortho_close


def cross_line_echo_test(name: str, para_lines: dict[str, list[list[str]]], n_shuf: int = 80, seed: int = 729) -> dict:
    rng = np.random.default_rng(seed)

    # Precompute exact (close, rep, tot) for every (line i, line j) pair in every paragraph ONCE!
    # Also memoize is_ortho_close for instant lookup.
    ortho_cache: dict[tuple[str, str], int] = {}

    def fast_close(a: str, b: str) -> int:
        k = (a, b) if a <= b else (b, a)
        v = ortho_cache.get(k)
        if v is None:
            v = 1 if is_ortho_close(a, b) else 0
            ortho_cache[k] = v
        return v

    d0_c = d0_r = d0_t = 0
    para_mats = []
    for lns in para_lines.values():
        nL = len(lns)
        # Same-line d0
        for li in lns:
            for a_idx in range(len(li)):
                for b_idx in range(a_idx + 1, len(li)):
                    a, b = li[a_idx], li[b_idx]
                    d0_t += 1
                    if a == b:
                        d0_r += 1
                    elif fast_close(a, b):
                        d0_c += 1
        # Cross-line pairwise matrices (nL x nL)
        mc = np.zeros((nL, nL), dtype=np.int64)
        mr = np.zeros((nL, nL), dtype=np.int64)
        mt = np.zeros((nL, nL), dtype=np.int64)
        for i in range(nL):
            li = lns[i]
            for j in range(i + 1, nL):
                lj = lns[j]
                cc = rr = tt = 0
                for a in li:
                    for b in lj:
                        tt += 1
                        if a == b:
                            rr += 1
                        elif fast_close(a, b):
                            cc += 1
                mc[i, j] = mc[j, i] = cc
                mr[i, j] = mr[j, i] = rr
                mt[i, j] = mt[j, i] = tt
        para_mats.append((nL, mc, mr, mt))

    def eval_order(perms: list[np.ndarray]) -> dict:
        c1 = r1 = t1 = 0
        c2 = r2 = t2 = 0
        for (nL, mc, mr, mt), p in zip(para_mats, perms):
            tot_c = int(mc.sum() // 2)
            tot_r = int(mr.sum() // 2)
            tot_t = int(mt.sum() // 2)
            adj_c = sum(int(mc[p[k], p[k + 1]]) for k in range(nL - 1))
            adj_r = sum(int(mr[p[k], p[k + 1]]) for k in range(nL - 1))
            adj_t = sum(int(mt[p[k], p[k + 1]]) for k in range(nL - 1))
            c1 += adj_c
            r1 += adj_r
            t1 += adj_t
            c2 += tot_c - adj_c
            r2 += tot_r - adj_r
            t2 += tot_t - adj_t
        return {
            "close_d0": 100.0 * d0_c / max(d0_t - d0_r, 1),
            "close_d1": 100.0 * c1 / max(t1 - r1, 1),
            "close_d2": 100.0 * c2 / max(t2 - r2, 1),
            "rep_d0": 100.0 * d0_r / max(d0_t, 1),
            "rep_d1": 100.0 * r1 / max(t1, 1),
            "rep_d2": 100.0 * r2 / max(t2, 1),
        }

    obs = eval_order([np.arange(nL) for nL, _, _, _ in para_mats])
    obs_d1_d2_close = obs["close_d1"] - obs["close_d2"]
    obs_d1_d2_rep = obs["rep_d1"] - obs["rep_d2"]
    null_d1_d2_close, null_d1_d2_rep = [], []
    for _ in range(n_shuf):
        perms = [rng.permutation(nL) for nL, _, _, _ in para_mats]
        sr = eval_order(perms)
        null_d1_d2_close.append(sr["close_d1"] - sr["close_d2"])
        null_d1_d2_rep.append(sr["rep_d1"] - sr["rep_d2"])

    def zstat(val: float, nulls: list[float]) -> tuple[float, float]:
        mu, sd = float(np.mean(nulls)), float(np.std(nulls))
        z = (val - mu) / sd if sd > 1e-12 else 0.0
        p = (sum(1 for x in nulls if x >= val) + 1) / (n_shuf + 1)
        return round(float(z), 2), round(float(p), 4)

    z_c, p_c = zstat(obs_d1_d2_close, null_d1_d2_close)
    z_r, p_r = zstat(obs_d1_d2_rep, null_d1_d2_rep)
    d0_d2_close = obs["close_d0"] - obs["close_d2"]
    d0_d2_rep = obs["rep_d0"] - obs["rep_d2"]
    ret_close_pct = round(100.0 * obs_d1_d2_close / max(d0_d2_close, 1e-6), 1)
    ret_rep_pct = round(100.0 * obs_d1_d2_rep / max(d0_d2_rep, 1e-6), 1)

    print(
        f"  {name:14s}: OrthoClose d0={obs['close_d0']:.2f}% d1={obs['close_d1']:.2f}% d2={obs['close_d2']:.2f}% "
        f"(d1-d2={obs_d1_d2_close:+.3f}pp, z={z_c:+.2f}, p={p_c:.4f}, ret={ret_close_pct:+.1f}%) | "
        f"ExactRep d0={obs['rep_d0']:.2f}% d1={obs['rep_d1']:.2f}% d2={obs['rep_d2']:.2f}% (z={z_r:+.2f}, p={p_r:.4f}, ret={ret_rep_pct:+.1f}%)"
    )
    return {
        "name": name,
        "n_paras_ge3lines": len(para_lines),
        "rates_pct": {k: round(v, 3) for k, v in obs.items()},
        "d0_minus_d2_close_pp": round(d0_d2_close, 3),
        "d1_minus_d2_close_pp": round(obs_d1_d2_close, 3),
        "d1_vs_d2_close_z": z_c,
        "d1_vs_d2_close_p": p_c,
        "adj_line_retention_close_pct": ret_close_pct,
        "d0_minus_d2_rep_pp": round(d0_d2_rep, 3),
        "d1_minus_d2_rep_pp": round(obs_d1_d2_rep, 3),
        "d1_vs_d2_rep_z": z_r,
        "d1_vs_d2_rep_p": p_r,
        "adj_line_retention_rep_pct": ret_rep_pct,
    }


def run_exp729() -> dict:
    print("=== Exp729: Does Line-Wide Orthographic Stem Echo Reset at Physical Line Breaks? ===")
    meta_lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_dial = {r.folio: r.language for r in meta_lines if r.locus_class == "P"}
    recs = parse_zl_paragraphs_with_seps(ROOT / "data/ZL3b-n.txt")
    clear_zl = {w for _, _, toks, seps in recs for i, w in enumerate(toks) if not (i > 0 and seps[i - 1] == ",") and not (i < len(seps) and seps[i] == ",")}

    para_A, para_B = defaultdict(list), defaultdict(list)
    for pid, fol, toks, seps in recs:
        d = fol_dial.get(fol)
        ws, _ = selective_fuse(toks, seps, clear_zl, fuse_all=False)
        if len(ws) >= 5:
            st = [ms_split(w)[0] for w in ws[1:-1]]
            if d == "B":
                para_B[pid].append(st)
            elif d == "A":
                para_A[pid].append(st)
    # Require >= 3 lines per paragraph so dLine >= 2 exists
    para_A = {k: v for k, v in para_A.items() if len(v) >= 3}
    para_B = {k: v for k, v in para_B.items() if len(v) >= 3}

    rB = cross_line_echo_test("Currier_B", para_B, n_shuf=80, seed=7291)
    rA = cross_line_echo_test("Currier_A", para_A, n_shuf=80, seed=7292)

    out = {
        "experiment": "Exp729_Cross_Line_Reset_of_Orthographic_Stem_Echo",
        "results": {"Currier_B": rB, "Currier_A": rA},
        "summary": {
            "curB_adj_line_close_z": rB["d1_vs_d2_close_z"],
            "curB_adj_line_close_p": rB["d1_vs_d2_close_p"],
            "curB_adj_line_retention_close_pct": rB["adj_line_retention_close_pct"],
            "curA_adj_line_close_z": rA["d1_vs_d2_close_z"],
            "curA_adj_line_close_p": rA["d1_vs_d2_close_p"],
            "curA_adj_line_retention_close_pct": rA["adj_line_retention_close_pct"],
        },
        "historical_plaintext_words_claimed": 0,
    }
    (ROOT / "results/exp729_cross_line_reset_of_orthographic_stem_echo.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp729()
