#!/usr/bin/env python3
"""
Exp651 (堅実2・W3): Orthogonal Variance Decomposition of the 4-Liquid Axes (`-l%` & `V:a%`)
Across All 5 Davis Scribes × All 7 Manuscript Sections
===========================================================================================
Exp648 showed that within Scribe 2 (Hand 2), Balneo (67% -l) is a sharp outlier compared to
Herbal-B (67% -r) and Quire-14 Cosmo (71% -r). Here we extend this across ALL 5 Davis Scribes
(H1..H5) and ALL 7 Sections (H_A, P, H_B, B, S, A, C, Z) at the folio level (n_liq >= 10):
  1. Nested OLS ANOVA decomposing folio-level `-l%` and `V:a%` into:
       - R^2(Scribe only), R^2(Section only), R^2(Scribe + Section)
       - Unique Section variance GIVEN Scribe: Delta_R^2(Section | Scribe) + F-test p + 2,000x perm p
       - Unique Scribe variance GIVEN Section: Delta_R^2(Scribe | Section) + F-test p + 2,000x perm p
  2. Complete Scribe x Section table showing every multi-section Scribe (H2, H3, H4) and every
     multi-scribe Section (Herbal-B, Cosmo) so scribal habit vs physical-domain signal are cleanly separated!
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import f as f_dist, fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff

LIQ4 = ("al", "ol", "ar", "or")


def get_liq(w: str) -> str | None:
    for s in LIQ4:
        if w.endswith(s):
            return s
    return None


def ols_r2(X: np.ndarray, y: np.ndarray) -> tuple[float, float, int]:
    """Return (R^2, SSE, rank) for OLS with intercept already included or added."""
    beta, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    yhat = X @ beta
    sse = float(np.sum((y - yhat) ** 2))
    sst = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - sse / sst if sst > 0 else 0.0
    return r2, sse, int(rank)


def build_design(labels: list[str], cats: list[str]) -> np.ndarray:
    """One-hot matrix (dropping first category to avoid collinearity with intercept)."""
    n = len(labels)
    cols = []
    for c in cats[1:]:
        cols.append(np.array([1.0 if lb == c else 0.0 for lb in labels], dtype=np.float64))
    return np.column_stack(cols) if cols else np.zeros((n, 0), dtype=np.float64)


def run_exp651() -> dict:
    print("=" * 72)
    print("EXP 651: 5 SCRIBES × 7 SECTIONS ORTHOGONAL VARIANCE DECOMPOSITION (-l% & V:a%)")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    fol_liq = defaultdict(Counter)
    fol_info = {}
    for ln in lines:
        fol = ln.folio
        fm = fmeta.get(fol, {})
        hand = fm.get("H", "")
        sec = fm.get("I", "")
        dial = fm.get("L", "")
        if hand not in ("1", "2", "3", "4", "5") or sec not in ("H", "P", "B", "S", "A", "C", "Z"):
            continue
        sec_key = f"H_{dial}" if (sec == "H" and dial in ("A", "B")) else sec
        fol_info[fol] = (f"H{hand}", sec_key)
        for t in ln.tokens:
            s = get_liq(t.word)
            if s:
                fol_liq[fol][s] += 1

    # Filter to folios with >= 10 liquid tokens
    rows = []
    for fol in sorted(fol_info):
        c = fol_liq[fol]
        n_liq = sum(c.values())
        if n_liq < 10:
            continue
        hand, sec_key = fol_info[fol]
        l_rate = (c["al"] + c["ol"]) / n_liq
        va_rate = (c["al"] + c["ar"]) / n_liq
        rows.append({
            "folio": fol,
            "scribe": hand,
            "section": sec_key,
            "n_liq": n_liq,
            "L_rate": l_rate,
            "Va_rate": va_rate,
            "L_cnt": c["al"] + c["ol"],
            "R_cnt": c["ar"] + c["or"],
            "Va_cnt": c["al"] + c["ar"],
            "Vo_cnt": c["ol"] + c["or"],
        })

    n_f = len(rows)
    scribes = [r["scribe"] for r in rows]
    sections = [r["section"] for r in rows]
    u_scr = sorted(set(scribes))
    u_sec = sorted(set(sections))

    ones = np.ones((n_f, 1), dtype=np.float64)
    X_scr = np.hstack([ones, build_design(scribes, u_scr)])
    X_sec = np.hstack([ones, build_design(sections, u_sec)])
    X_both = np.hstack([ones, build_design(scribes, u_scr), build_design(sections, u_sec)])

    rng = np.random.default_rng(65101)

    def decompose(y_vec: np.ndarray, name: str) -> dict:
        r2_scr, sse_scr, rk_scr = ols_r2(X_scr, y_vec)
        r2_sec, sse_sec, rk_sec = ols_r2(X_sec, y_vec)
        r2_both, sse_both, rk_both = ols_r2(X_both, y_vec)

        d_sec_given_scr = r2_both - r2_scr
        d_scr_given_sec = r2_both - r2_sec
        shared_r2 = r2_scr + r2_sec - r2_both

        df_res = n_f - rk_both
        df_sec_add = max(1, rk_both - rk_scr)
        df_scr_add = max(1, rk_both - rk_sec)

        f_sec = ((sse_scr - sse_both) / df_sec_add) / (sse_both / df_res) if sse_both > 0 else 0.0
        p_sec = float(f_dist.sf(f_sec, df_sec_add, df_res))

        f_scr = ((sse_sec - sse_both) / df_scr_add) / (sse_both / df_res) if sse_both > 0 else 0.0
        p_scr = float(f_dist.sf(f_scr, df_scr_add, df_res))

        # Within-stratum permutation p (permute section within each scribe for sec|scr, and vice versa)
        scr_groups = defaultdict(list)
        sec_groups = defaultdict(list)
        for i, (h, s) in enumerate(zip(scribes, sections)):
            scr_groups[h].append(i)
            sec_groups[s].append(i)

        ge_sec, ge_scr = 0, 0
        for _ in range(1000):
            yp1 = y_vec.copy()
            for idxs in scr_groups.values():
                if len(idxs) > 1:
                    yp1[idxs] = rng.permutation(yp1[idxs])
            r2_b1, _, _ = ols_r2(X_both, yp1)
            r2_s1, _, _ = ols_r2(X_scr, yp1)
            if (r2_b1 - r2_s1) >= d_sec_given_scr - 1e-12:
                ge_sec += 1

            yp2 = y_vec.copy()
            for idxs in sec_groups.values():
                if len(idxs) > 1:
                    yp2[idxs] = rng.permutation(yp2[idxs])
            r2_b2, _, _ = ols_r2(X_both, yp2)
            r2_c2, _, _ = ols_r2(X_sec, yp2)
            if (r2_b2 - r2_c2) >= d_scr_given_sec - 1e-12:
                ge_scr += 1

        perm_p_sec = (1 + ge_sec) / 1001.0
        perm_p_scr = (1 + ge_scr) / 1001.0

        print(f"\n  [{name}] (n={n_f} folios, {len(u_scr)} scribes, {len(u_sec)} sections):")
        print(f"    R2(Scribe)={100*r2_scr:.2f}% | R2(Section)={100*r2_sec:.2f}% | R2(Both)={100*r2_both:.2f}% | Shared={100*shared_r2:.2f}%")
        print(f"    Unique Section | Scribe: +{100*d_sec_given_scr:.2f}% (F={f_sec:.2f}, p={p_sec:.4g}, perm_p={perm_p_sec:.4f})")
        print(f"    Unique Scribe  | Section: +{100*d_scr_given_sec:.2f}% (F={f_scr:.2f}, p={p_scr:.4g}, perm_p={perm_p_scr:.4f})")

        return {
            "n_folios": n_f,
            "r2_scribe_pct": round(100.0 * r2_scr, 2),
            "r2_section_pct": round(100.0 * r2_sec, 2),
            "r2_both_pct": round(100.0 * r2_both, 2),
            "shared_confounded_pct": round(100.0 * shared_r2, 2),
            "unique_section_given_scribe_pct": round(100.0 * d_sec_given_scr, 2),
            "unique_section_F": round(float(f_sec), 3),
            "unique_section_p": float(f"{p_sec:.4g}"),
            "unique_section_perm_p": round(float(perm_p_sec), 4),
            "unique_scribe_given_section_pct": round(100.0 * d_scr_given_sec, 2),
            "unique_scribe_F": round(float(f_scr), 3),
            "unique_scribe_p": float(f"{p_scr:.4g}"),
            "unique_scribe_perm_p": round(float(perm_p_scr), 4),
        }

    dec_L = decompose(np.array([r["L_rate"] for r in rows]), "L_share (-al/-ol vs -ar/-or)")
    dec_Va = decompose(np.array([r["Va_rate"] for r in rows]), "Va_share (-al/-ar vs -ol/-or)")

    # Build complete Scribe x Section table
    cell_stats = defaultdict(lambda: {"n_fol": 0, "L": 0, "R": 0, "Va": 0, "Vo": 0})
    for r in rows:
        key = f"{r['scribe']}_{r['section']}"
        cell_stats[key]["n_fol"] += 1
        cell_stats[key]["L"] += r["L_cnt"]
        cell_stats[key]["R"] += r["R_cnt"]
        cell_stats[key]["Va"] += r["Va_cnt"]
        cell_stats[key]["Vo"] += r["Vo_cnt"]

    cells_out = {}
    print("\n  Complete Scribe × Section Liquid Table:")
    for k in sorted(cell_stats):
        d = cell_stats[k]
        tot = d["L"] + d["R"]
        cells_out[k] = {
            "n_folios": d["n_fol"],
            "n_liq": int(tot),
            "L_pct": round(100.0 * d["L"] / tot, 2),
            "Va_pct": round(100.0 * d["Va"] / tot, 2),
        }
        print(f"    {k:8s}: {d['n_fol']:2d} fols, n_liq={tot:4d} | -l={cells_out[k]['L_pct']:5.1f}%, Va={cells_out[k]['Va_pct']:5.1f}%")

    # Key direct within-scribe & within-section Fisher checks:
    # 1. Within Scribe 3: Q20 Recipes (S) vs Herbal-B (H_B)
    s3_s = cell_stats["H3_S"]
    s3_hb = cell_stats["H3_H_B"]
    or_s3_L, p_s3_L = fisher_exact([[s3_s["L"], s3_s["R"]], [s3_hb["L"], s3_hb["R"]]])
    or_s3_Va, p_s3_Va = fisher_exact([[s3_s["Va"], s3_s["Vo"]], [s3_hb["Va"], s3_hb["Vo"]]])

    # 2. Within Herbal-B: Scribe 2 vs Scribe 3 (same section, different scribes!)
    s2_hb = cell_stats["H2_H_B"]
    or_hb_s2s3_L, p_hb_s2s3_L = fisher_exact([[s2_hb["L"], s2_hb["R"]], [s3_hb["L"], s3_hb["R"]]])
    or_hb_s2s3_Va, p_hb_s2s3_Va = fisher_exact([[s2_hb["Va"], s2_hb["Vo"]], [s3_hb["Va"], s3_hb["Vo"]]])

    print(f"\n  Within Scribe 3 (Q20 S vs Herbal-B): -l OR={or_s3_L:.3f} (p={p_s3_L:.4g}), Va OR={or_s3_Va:.3f} (p={p_s3_Va:.4g})")
    print(f"  Within Herbal-B (Scribe 2 vs Scribe 3): -l OR={or_hb_s2s3_L:.3f} (p={p_hb_s2s3_L:.4g}), Va OR={or_hb_s2s3_Va:.3f} (p={p_hb_s2s3_Va:.4g})")

    out = {
        "experiment": "Exp651: Orthogonal Variance Decomposition of 4-Liquid Axes Across All 5 Scribes × 7 Sections",
        "L_share_decomposition": dec_L,
        "Va_share_decomposition": dec_Va,
        "scribe_by_section_cells": cells_out,
        "key_controls": {
            "within_Scribe3_Q20_vs_HerbalB_L": {"or": round(float(or_s3_L), 3), "p": float(f"{p_s3_L:.4g}")},
            "within_Scribe3_Q20_vs_HerbalB_Va": {"or": round(float(or_s3_Va), 3), "p": float(f"{p_s3_Va:.4g}")},
            "within_HerbalB_Scribe2_vs_Scribe3_L": {"or": round(float(or_hb_s2s3_L), 3), "p": float(f"{p_hb_s2s3_L:.4g}")},
            "within_HerbalB_Scribe2_vs_Scribe3_Va": {"or": round(float(or_hb_s2s3_Va), 3), "p": float(f"{p_hb_s2s3_Va:.4g}")},
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp651_5scribes_by_7sections_orthogonal_variance_decomposition_4liquids.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp651()
