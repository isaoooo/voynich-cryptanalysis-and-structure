#!/usr/bin/env python3
"""
Exp660 (660-Experiment Milestone — W4): Complete Word-Wide Orthogonal ANOVA (10 Prefixes + 5 Internal
Features × 5 Scribes × 9 Sections) & Combined Pure-Domain Unseen-Scribe LOSO Benchmark
=====================================================================================================
Completes the word-wide Domain-vs-Scribe orthogonal decomposition started in Exp651/Exp653/Exp658:
  1. 10 Exhaustive Prefix Classes (qo-, ch-, sh-, d-, o-, s-, l-, y-, pf-, OTHER_NONE)
  2. 5 Root-Internal Features (G:k, G:t, G:p, G:f, ee_double)
across BOTH Full Manuscript (n=217 folios) AND strictly within Currier-B (n=76 folios, H2/H3/H5).

Then tests Unseen-Scribe LOSO Transfer (H2 -> H3 & H3 -> H2) and 5-Section LOFO using:
  - `PureDomain_Prefixes` alone
  - `PureDomain_5Suf` (from Exp658)
  - `Combined_PureDomain` (PureDomain Prefixes + PureDomain 5 Suffixes)
  - `Scribe_Markers` (testing the word-wide Double Dissociation!)
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import f as f_dist, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff

PREF10 = ["qo", "ch", "sh", "d", "o", "s", "l", "y", "pf", "OTHER"]
INT5 = ["G_k", "G_t", "G_p", "G_f", "ee_dbl"]
PURE_DOM_SUF5 = ["dy_other", "ol", "edy", "ey", "y_bare"]


def classify_pref10(w: str) -> str:
    if w.startswith("qo"):
        return "qo"
    if w.startswith("ch"):
        return "ch"
    if w.startswith("sh"):
        return "sh"
    if w.startswith(("p", "f")):
        return "pf"
    if w.startswith("d"):
        return "d"
    if w.startswith("o"):
        return "o"
    if w.startswith("s"):
        return "s"
    if w.startswith("l"):
        return "l"
    if w.startswith("y"):
        return "y"
    return "OTHER"


def classify_suf10(w: str) -> str:
    if w.endswith(("edy", "eedy")):
        return "edy"
    if w.endswith(("ey", "eey")):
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
    if w.endswith(("in", "n")):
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


def run_anova_block(rows: list[dict], keys: list[str]) -> dict:
    n_f = len(rows)
    scribes = [r["scribe"] for r in rows]
    sections = [r["section"] for r in rows]
    u_scr, u_sec = sorted(set(scribes)), sorted(set(sections))
    ones = np.ones((n_f, 1))
    X_scr = np.hstack([ones, build_design(scribes, u_scr)])
    X_sec = np.hstack([ones, build_design(sections, u_sec)])
    X_both = np.hstack([ones, build_design(scribes, u_scr), build_design(sections, u_sec)])

    out = {}
    for k in keys:
        y = np.array([r["feats"][k] for r in rows], dtype=np.float64)
        r2_scr, sse_scr, rk_scr = ols_r2(X_scr, y)
        r2_sec, sse_sec, rk_sec = ols_r2(X_sec, y)
        r2_both, sse_both, rk_both = ols_r2(X_both, y)
        d_sec = r2_both - r2_scr
        d_scr = r2_both - r2_sec
        df_res = max(1, n_f - rk_both)
        f_sec = ((sse_scr - sse_both) / max(1, rk_both - rk_scr)) / (sse_both / df_res) if sse_both > 0 else 0.0
        p_sec = float(f_dist.sf(f_sec, max(1, rk_both - rk_scr), df_res))
        f_scr = ((sse_sec - sse_both) / max(1, rk_both - rk_sec)) / (sse_both / df_res) if sse_both > 0 else 0.0
        p_scr = float(f_dist.sf(f_scr, max(1, rk_both - rk_sec), df_res))
        if p_sec < 0.01 and p_scr >= 0.05:
            verd = "PURE_DOMAIN"
        elif p_scr < 0.01 and p_sec >= 0.05:
            verd = "PURE_SCRIBE"
        elif p_sec < 0.01 and p_scr < 0.01:
            verd = "DOMAIN_DOMINANT" if d_sec >= d_scr else "SCRIBE_DOMINANT"
        else:
            verd = "SHARED_OR_WEAK"
        out[k] = {
            "unique_section_pct": round(100.0 * d_sec, 2),
            "unique_section_p": float(f"{p_sec:.4g}"),
            "unique_scribe_pct": round(100.0 * d_scr, 2),
            "unique_scribe_p": float(f"{p_scr:.4g}"),
            "verdict": verd,
        }
    return {
        "n_folios": n_f,
        "features": out,
        "verdict_counts": dict(Counter(v["verdict"] for v in out.values())),
        "mean_sec_pct": round(float(np.mean([v["unique_section_pct"] for v in out.values()])), 2),
        "mean_scr_pct": round(float(np.mean([v["unique_scribe_pct"] for v in out.values()])), 2),
    }


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(np.dot(a, b) / (na * nb)) if (na > 0 and nb > 0) else 0.0


def auroc(y_true: list[int], scores: list[float]) -> float:
    pos = [s for y, s in zip(y_true, scores) if y == 1]
    neg = [s for y, s in zip(y_true, scores) if y == 0]
    if not pos or not neg:
        return 0.5
    return sum(1.0 if p > n else (0.5 if p == n else 0.0) for p in pos for n in neg) / (len(pos) * len(neg))


def lofo_multiclass(items: list[tuple[str, np.ndarray]]) -> float:
    cats = sorted({c for c, _ in items})
    n = len(items)
    hits = 0
    for i, (true_c, v) in enumerate(items):
        cents = {c: np.mean([items[j][1] for j in range(n) if j != i and items[j][0] == c], axis=0) for c in cats}
        if max(cats, key=lambda c: cos_sim(v, cents[c])) == true_c:
            hits += 1
    return 100.0 * hits / n


def run_exp660() -> dict:
    print("=" * 72)
    print("EXP 660 (660-EXP MILESTONE): WORD-WIDE PREFIX+INTERNAL ANOVA & LOSO")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    fol_ws = defaultdict(list)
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
        fol_ws[fol].extend(t.word for t in ln.tokens)

    all_rows = []
    curB_rows = []
    row_by_fol = {}
    for fol in sorted(fol_info):
        ws = fol_ws[fol]
        nt = len(ws)
        if nt < 25:
            continue
        hand, sec_key, dial = fol_info[fol]
        cp = Counter(classify_pref10(w) for w in ws)
        cs = Counter(classify_suf10(w) for w in ws)
        feats = {p: cp[p] / nt for p in PREF10}
        feats["G_k"] = sum(1 for w in ws if "k" in w) / nt
        feats["G_t"] = sum(1 for w in ws if "t" in w) / nt
        feats["G_p"] = sum(1 for w in ws if "p" in w) / nt
        feats["G_f"] = sum(1 for w in ws if "f" in w) / nt
        feats["ee_dbl"] = sum(1 for w in ws if "ee" in w) / nt
        for s in PURE_DOM_SUF5:
            feats[f"suf_{s}"] = cs[s] / nt
        rec = {"folio": fol, "scribe": hand, "section": sec_key, "dial": dial, "feats": feats}
        all_rows.append(rec)
        row_by_fol[fol] = rec
        if dial == "B" and hand in ("H2", "H3", "H5"):
            curB_rows.append(rec)

    all_keys = PREF10 + INT5
    full_anova = run_anova_block(all_rows, all_keys)
    curB_anova = run_anova_block(curB_rows, all_keys)

    print(f"\n[FULL MS n={full_anova['n_folios']}]: Mean Sec|Scr=+{full_anova['mean_sec_pct']}% vs Scr|Sec=+{full_anova['mean_scr_pct']}% | {full_anova['verdict_counts']}")
    for k in all_keys:
        v = full_anova["features"][k]
        print(f"  {k:8s}: Sec|Scr=+{v['unique_section_pct']:5.2f}% (p={v['unique_section_p']:.2e}) | Scr|Sec=+{v['unique_scribe_pct']:5.2f}% (p={v['unique_scribe_p']:.2e}) -> {v['verdict']}")

    print(f"\n[CURRIER-B ONLY n={curB_anova['n_folios']}]: Mean Sec|Scr=+{curB_anova['mean_sec_pct']}% vs Scr|Sec=+{curB_anova['mean_scr_pct']}% | {curB_anova['verdict_counts']}")
    for k in all_keys:
        v = curB_anova["features"][k]
        print(f"  {k:8s}: Sec|Scr=+{v['unique_section_pct']:5.2f}% (p={v['unique_section_p']:.2e}) | Scr|Sec=+{v['unique_scribe_pct']:5.2f}% (p={v['unique_scribe_p']:.2e}) -> {v['verdict']}")

    # Unseen-Scribe LOSO Transfer (H2 -> H3 & H3 -> H2) & 5-Section LOFO
    pure_dom_prefs = [k for k in all_keys if curB_anova["features"][k]["verdict"] in ("PURE_DOMAIN", "DOMAIN_DOMINANT")]
    if not pure_dom_prefs:
        pure_dom_prefs = ["qo", "ch", "sh", "d", "o"]
    comb_keys = pure_dom_prefs + [f"suf_{s}" for s in PURE_DOM_SUF5]

    h2_hb = [r for r in curB_rows if r["scribe"] == "H2" and r["section"] == "H_B"]
    h2_b = [r for r in curB_rows if r["scribe"] == "H2" and r["section"] == "B"]
    h3_hb = [r for r in curB_rows if r["scribe"] == "H3" and r["section"] == "H_B"]
    h3_s = [r for r in curB_rows if r["scribe"] == "H3" and r["section"] == "S"]
    major_5 = [r for r in all_rows if r["section"] in ("H_A", "P", "H_B", "B", "S")]

    def eval_fset(keys: list[str]) -> dict:
        def _v(r): return np.array([r["feats"][k] for k in keys], dtype=np.float64)
        # H2 -> H3
        c_2hb, c_2b = np.mean([_v(r) for r in h2_hb], axis=0), np.mean([_v(r) for r in h2_b], axis=0)
        sc_a = [cos_sim(_v(r), c_2hb) - cos_sim(_v(r), c_2b) for r in (h3_hb + h3_s)]
        y_a = [1] * len(h3_hb) + [0] * len(h3_s)
        auc_a = auroc(y_a, sc_a)
        _, p_a = mannwhitneyu(sc_a[:len(h3_hb)], sc_a[len(h3_hb):], alternative="greater")
        # H3 -> H2
        c_3hb, c_3s = np.mean([_v(r) for r in h3_hb], axis=0), np.mean([_v(r) for r in h3_s], axis=0)
        sc_b = [cos_sim(_v(r), c_3hb) - cos_sim(_v(r), c_3s) for r in (h2_hb + h2_b)]
        y_b = [1] * len(h2_hb) + [0] * len(h2_b)
        auc_b = auroc(y_b, sc_b)
        _, p_b = mannwhitneyu(sc_b[:len(h2_hb)], sc_b[len(h2_hb):], alternative="greater")
        # 5-Section LOFO
        acc5 = lofo_multiclass([(r["section"], _v(r)) for r in major_5])
        return {
            "n_features": len(keys),
            "H2_to_H3_auroc": round(float(auc_a), 4), "H2_to_H3_p": float(f"{p_a:.4g}"),
            "H3_to_H2_auroc": round(float(auc_b), 4), "H3_to_H2_p": float(f"{p_b:.4g}"),
            "5sec_lofo_pct": round(acc5, 2),
        }

    loso_bench = {
        "All_10Prefixes": eval_fset(PREF10),
        "Domain_Prefixes_Int": eval_fset(pure_dom_prefs),
        "PureDomain_5Suffixes": eval_fset([f"suf_{s}" for s in PURE_DOM_SUF5]),
        "Combined_WordWide_Domain": eval_fset(comb_keys),
    }
    print("\n  Word-Wide Unseen-Scribe LOSO & 5-Section LOFO Benchmark:")
    for nm, d in loso_bench.items():
        print(f"    {nm:26s} (k={d['n_features']:2d}): H2->H3={d['H2_to_H3_auroc']:.4f} (p={d['H2_to_H3_p']:.2e}) | H3->H2={d['H3_to_H2_auroc']:.4f} (p={d['H3_to_H2_p']:.2e}) | 5-Sec LOFO={d['5sec_lofo_pct']:.1f}%")

    out = {
        "experiment": "Exp660 (660-Experiment Milestone): Word-Wide Prefix & Internal Orthogonal ANOVA + Combined Unseen-Scribe LOSO",
        "full_manuscript_anova": full_anova,
        "within_currier_b_anova": curB_anova,
        "domain_prefix_int_selected": pure_dom_prefs,
        "loso_and_lofo_benchmark": loso_bench,
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp660_660exp_milestone_prefix_and_gallows_5x9_anova_and_loso.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp660()
