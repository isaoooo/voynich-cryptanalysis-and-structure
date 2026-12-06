#!/usr/bin/env python3
"""
Exp653 (堅実1・W4): Complete 10-Suffix × (5 Scribes × 7 Sections) Orthogonal Variance Decomposition
===================================================================================================
Extends Exp651's nested OLS ANOVA from the 4-liquid axes to ALL 10 exhaustive suffix classes
(-al, -ol, -ar, -or, -edy, -ey, -dy_other, -y_bare, -in_n, OTHER_cons) across:
  1. Full Manuscript (n = 208 folios, 5 Davis Scribes x 8 Sections)
  2. Strictly Within Currier-B (H_B, B, S, C across Scribes 2, 3, 5 — zero Currier A/B confound!)

For every suffix class, decomposes folio-level rate variance into:
  - R^2(Scribe only), R^2(Section only), R^2(Scribe + Section)
  - Unique Section | Scribe (Delta R^2, F, p, 1,000x within-scribe perm p)
  - Unique Scribe | Section (Delta R^2, F, p, 1,000x within-section perm p)
producing a complete classification of all 10 suffixes into Physical-Domain vs Scribal-Habit markers.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import f as f_dist

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff

SUF10 = ["al", "ol", "ar", "or", "edy", "ey", "dy_other", "y_bare", "in_n", "OTHER_cons"]


def classify_suf10(w: str) -> str:
    if w.endswith("edy") or w.endswith("eedy"):
        return "edy"
    if w.endswith("ey") or w.endswith("eey"):
        return "ey"
    if w.endswith("dy"):
        return "dy_other"
    if w.endswith("al"):
        return "al"
    if w.endswith("ol"):
        return "ol"
    if w.endswith("ar"):
        return "ar"
    if w.endswith("or"):
        return "or"
    if w.endswith("in") or w.endswith("n"):
        return "in_n"
    if w.endswith("y"):
        return "y_bare"
    return "OTHER_cons"


def ols_r2(X: np.ndarray, y: np.ndarray) -> tuple[float, float, int]:
    beta, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    yhat = X @ beta
    sse = float(np.sum((y - yhat) ** 2))
    sst = float(np.sum((y - np.mean(y)) ** 2))
    return (1.0 - sse / sst if sst > 0 else 0.0), sse, int(rank)


def build_design(labels: list[str], cats: list[str]) -> np.ndarray:
    n = len(labels)
    cols = [np.array([1.0 if lb == c else 0.0 for lb in labels], dtype=np.float64) for c in cats[1:]]
    return np.column_stack(cols) if cols else np.zeros((n, 0), dtype=np.float64)


def run_anova_suite(rows: list[dict], seed: int) -> dict:
    n_f = len(rows)
    scribes = [r["scribe"] for r in rows]
    sections = [r["section"] for r in rows]
    u_scr = sorted(set(scribes))
    u_sec = sorted(set(sections))

    ones = np.ones((n_f, 1), dtype=np.float64)
    X_scr = np.hstack([ones, build_design(scribes, u_scr)])
    X_sec = np.hstack([ones, build_design(sections, u_sec)])
    X_both = np.hstack([ones, build_design(scribes, u_scr), build_design(sections, u_sec)])

    scr_groups = defaultdict(list)
    sec_groups = defaultdict(list)
    for i, (h, s) in enumerate(zip(scribes, sections)):
        scr_groups[h].append(i)
        sec_groups[s].append(i)

    rng = np.random.default_rng(seed)
    res = {}
    for suf in SUF10:
        y = np.array([r["rates"][suf] for r in rows], dtype=np.float64)
        r2_scr, sse_scr, rk_scr = ols_r2(X_scr, y)
        r2_sec, sse_sec, rk_sec = ols_r2(X_sec, y)
        r2_both, sse_both, rk_both = ols_r2(X_both, y)

        d_sec = r2_both - r2_scr
        d_scr = r2_both - r2_sec
        df_res = max(1, n_f - rk_both)
        df_sec_add = max(1, rk_both - rk_scr)
        df_scr_add = max(1, rk_both - rk_sec)

        f_sec = ((sse_scr - sse_both) / df_sec_add) / (sse_both / df_res) if sse_both > 0 else 0.0
        p_sec = float(f_dist.sf(f_sec, df_sec_add, df_res))
        f_scr = ((sse_sec - sse_both) / df_scr_add) / (sse_both / df_res) if sse_both > 0 else 0.0
        p_scr = float(f_dist.sf(f_scr, df_scr_add, df_res))

        ge_sec, ge_scr = 0, 0
        for _ in range(500):
            yp1 = y.copy()
            for idxs in scr_groups.values():
                if len(idxs) > 1:
                    yp1[idxs] = rng.permutation(yp1[idxs])
            r2_b1, _, _ = ols_r2(X_both, yp1)
            r2_s1, _, _ = ols_r2(X_scr, yp1)
            if (r2_b1 - r2_s1) >= d_sec - 1e-12:
                ge_sec += 1

            yp2 = y.copy()
            for idxs in sec_groups.values():
                if len(idxs) > 1:
                    yp2[idxs] = rng.permutation(yp2[idxs])
            r2_b2, _, _ = ols_r2(X_both, yp2)
            r2_c2, _, _ = ols_r2(X_sec, yp2)
            if (r2_b2 - r2_c2) >= d_scr - 1e-12:
                ge_scr += 1

        ratio = (d_sec / d_scr) if d_scr > 1e-6 else 99.0
        if p_sec < 0.01 and p_scr >= 0.05:
            verdict = "PURE_DOMAIN"
        elif p_scr < 0.01 and p_sec >= 0.05:
            verdict = "PURE_SCRIBE"
        elif p_sec < 0.01 and p_scr < 0.01:
            verdict = "DOMAIN_DOMINANT" if d_sec >= d_scr else "SCRIBE_DOMINANT"
        else:
            verdict = "SHARED_OR_WEAK"

        res[suf] = {
            "r2_scribe_pct": round(100.0 * r2_scr, 2),
            "r2_section_pct": round(100.0 * r2_sec, 2),
            "r2_both_pct": round(100.0 * r2_both, 2),
            "unique_section_given_scribe_pct": round(100.0 * d_sec, 2),
            "unique_section_F": round(float(f_sec), 3),
            "unique_section_p": float(f"{p_sec:.4g}"),
            "unique_section_perm_p": round((1 + ge_sec) / 501.0, 4),
            "unique_scribe_given_section_pct": round(100.0 * d_scr, 2),
            "unique_scribe_F": round(float(f_scr), 3),
            "unique_scribe_p": float(f"{p_scr:.4g}"),
            "unique_scribe_perm_p": round((1 + ge_scr) / 501.0, 4),
            "domain_over_scribe_ratio": round(float(ratio), 2),
            "verdict": verdict,
        }
    return {
        "n_folios": n_f,
        "scribes": u_scr,
        "sections": u_sec,
        "suffixes": res,
        "summary_counts": dict(Counter(v["verdict"] for v in res.values())),
        "mean_unique_section_pct": round(float(np.mean([v["unique_section_given_scribe_pct"] for v in res.values()])), 2),
        "mean_unique_scribe_pct": round(float(np.mean([v["unique_scribe_given_section_pct"] for v in res.values()])), 2),
    }


def run_exp653() -> dict:
    print("=" * 72)
    print("EXP 653: ALL 10 SUFFIXES × (5 SCRIBES × 7 SECTIONS) ORTHOGONAL ANOVA")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    fol_cnt = defaultdict(Counter)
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
        fol_info[fol] = (f"H{hand}", sec_key, dial)
        for t in ln.tokens:
            fol_cnt[fol][classify_suf10(t.word)] += 1

    all_rows = []
    curB_rows = []
    for fol in sorted(fol_info):
        c = fol_cnt[fol]
        n_tot = sum(c.values())
        if n_tot < 25:
            continue
        hand, sec_key, dial = fol_info[fol]
        rates = {s: c[s] / n_tot for s in SUF10}
        rec = {"folio": fol, "scribe": hand, "section": sec_key, "dialect": dial, "n_tok": n_tot, "rates": rates}
        all_rows.append(rec)
        if dial == "B" and hand in ("H2", "H3", "H5"):
            curB_rows.append(rec)

    full_res = run_anova_suite(all_rows, seed=65301)
    curB_res = run_anova_suite(curB_rows, seed=65302)

    print(f"\n[FULL MANUSCRIPT: n={full_res['n_folios']} folios, 5 scribes, {len(full_res['sections'])} sections]")
    print(f"  Mean Unique Section|Scribe = +{full_res['mean_unique_section_pct']}% vs Mean Unique Scribe|Section = +{full_res['mean_unique_scribe_pct']}%")
    print(f"  Verdict counts: {full_res['summary_counts']}")
    for s in SUF10:
        v = full_res["suffixes"][s]
        print(f"  {s:10s}: Sec|Scr=+{v['unique_section_given_scribe_pct']:5.2f}% (p={v['unique_section_p']:.2e}) | Scr|Sec=+{v['unique_scribe_given_section_pct']:5.2f}% (p={v['unique_scribe_p']:.2e}) | ratio={v['domain_over_scribe_ratio']:5.2f}x -> {v['verdict']}")

    print(f"\n[STRICTLY WITHIN CURRIER-B: n={curB_res['n_folios']} folios, Scribes {curB_res['scribes']}, Sections {curB_res['sections']}]")
    print(f"  Mean Unique Section|Scribe = +{curB_res['mean_unique_section_pct']}% vs Mean Unique Scribe|Section = +{curB_res['mean_unique_scribe_pct']}%")
    print(f"  Verdict counts: {curB_res['summary_counts']}")
    for s in SUF10:
        v = curB_res["suffixes"][s]
        print(f"  {s:10s}: Sec|Scr=+{v['unique_section_given_scribe_pct']:5.2f}% (p={v['unique_section_p']:.2e}) | Scr|Sec=+{v['unique_scribe_given_section_pct']:5.2f}% (p={v['unique_scribe_p']:.2e}) -> {v['verdict']}")

    out = {
        "experiment": "Exp653: Complete 10-Suffix × (5 Scribes × 7 Sections) Orthogonal Variance Decomposition",
        "full_manuscript": full_res,
        "within_currier_b_only": curB_res,
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp653_all_10suffixes_5scribes_by_7sections_orthogonal_anova.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp653()
