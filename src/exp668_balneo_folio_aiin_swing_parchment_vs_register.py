#!/usr/bin/env python3
"""
Exp668 (堅実1・W3/W4): What Drives Hand-2 Balneo's 8.3%..81.4% Folio-to-Folio `aiin%` Swing?
=============================================================================================
Exp666 discovered that strictly inside Hand-2 Balneo (20 folios f75r-f84v, n=881), `aiin/(aiin+ain)`
is completely invariant to local syntax, line position, Recto/Verso, and front-to-back order (ALL NULL),
yet swings dramatically across folios from 8.3% to 81.4% (chi2=152.55, p=7.07e-23)!

Here we pit TWO concrete mechanistic hypotheses head-to-head across all 20 Hand-2 Balneo folios:
  1. Physical Parchment Hypothesis:
     - Same-Leaf Pairing (`f75r` vs `f75v`, ..., `f84r` vs `f84v`, n=10 leaves): Spearman r & permutation p.
     - Conjoint Bifolio Sheet (`B1..B5`, 5 sheets x 4 pages): One-way ANOVA R^2 & permutation p.
  2. Folio-Level Register / Morphological Composition Hypothesis:
     - Correlating each folio's `aiin%` against `qo-%`, `-edy%`, `-ol%`, `-al%`, `-ar%`, `-or%`,
       `-ey%`, `total_in_n%`, and `Comm_A_score = (qo% + edy%) - (ol% + ar% + ey%)`.
     - Confound Control: Re-test EVERY correlation using ONLY non-`qo-` stems (`d-, s-, o-, bare, OTHER`)
       to verify whether folio `aiin%` still tracks folio register after removing 100% of `qokain/qokaiin`!
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff


def folio_num(fol: str) -> int:
    m = re.match(r"f(\d+)", fol)
    return int(m.group(1)) if m else 0


def run_exp668() -> dict:
    print("=" * 72)
    print("EXP 668: WHAT DRIVES HAND-2 BALNEO'S 8.3%..81.4% FOLIO-TO-FOLIO aiin% SWING?")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    fol_ws = defaultdict(list)
    for ln in lines:
        fol = ln.folio
        fm = fmeta.get(fol, {})
        if fm.get("H") == "2" and 75 <= folio_num(fol) <= 84:
            fol_ws[fol].extend(t.word for t in ln.tokens)

    fols = sorted(fol_ws.keys(), key=lambda f: (folio_num(f), 0 if f.endswith("r") else 1))
    rows = []
    for f in fols:
        ws = fol_ws[f]
        nt = len(ws)
        aiin = sum(1 for w in ws if w.endswith("aiin"))
        ain = sum(1 for w in ws if w.endswith("ain") and not w.endswith("aiin"))
        aiin_nq = sum(1 for w in ws if w.endswith("aiin") and not w.startswith("qo"))
        ain_nq = sum(1 for w in ws if w.endswith("ain") and not w.endswith("aiin") and not w.startswith("qo"))

        qo_p = 100.0 * sum(1 for w in ws if w.startswith("qo")) / nt
        edy_p = 100.0 * sum(1 for w in ws if w.endswith(("edy", "eedy"))) / nt
        ey_p = 100.0 * sum(1 for w in ws if w.endswith(("ey", "eey")) and not w.endswith(("edy", "eedy"))) / nt
        ol_p = 100.0 * sum(1 for w in ws if w.endswith("ol")) / nt
        al_p = 100.0 * sum(1 for w in ws if w.endswith("al")) / nt
        ar_p = 100.0 * sum(1 for w in ws if w.endswith("ar")) / nt
        or_p = 100.0 * sum(1 for w in ws if w.endswith("or")) / nt
        in_p = 100.0 * sum(1 for w in ws if w.endswith(("in", "n"))) / nt
        comm_a = (qo_p + edy_p) - (ol_p + ar_p + ey_p)

        rows.append({
            "folio": f, "leaf": folio_num(f), "side": "R" if f.endswith("r") else "V",
            "bifolio": fmeta[f].get("B", "?"),
            "n_tokens": nt,
            "aiin_n": aiin + ain,
            "aiin_pct": round(100.0 * aiin / max(1, aiin + ain), 2),
            "aiin_noqo_n": aiin_nq + ain_nq,
            "aiin_noqo_pct": round(100.0 * aiin_nq / max(1, aiin_nq + ain_nq), 2),
            "qo_pct": round(qo_p, 2), "edy_pct": round(edy_p, 2), "ey_pct": round(ey_p, 2),
            "ol_pct": round(ol_p, 2), "al_pct": round(al_p, 2), "ar_pct": round(ar_p, 2),
            "or_pct": round(or_p, 2), "in_n_pct": round(in_p, 2),
            "comm_a": round(comm_a, 2),
        })

    by_f = {r["folio"]: r for r in rows}

    # 1A. Same-Leaf Pairing (Recto vs Verso of f75..f84, n=10 leaves)
    r_vals = [by_f[f"f{k}r"]["aiin_pct"] for k in range(75, 85)]
    v_vals = [by_f[f"f{k}v"]["aiin_pct"] for k in range(75, 85)]
    r_leaf, p_leaf = spearmanr(r_vals, v_vals)
    r_vals_nq = [by_f[f"f{k}r"]["aiin_noqo_pct"] for k in range(75, 85)]
    v_vals_nq = [by_f[f"f{k}v"]["aiin_noqo_pct"] for k in range(75, 85)]
    r_leaf_nq, p_leaf_nq = spearmanr(r_vals_nq, v_vals_nq)

    # 1B. Bifolio Sheet R^2 (B1..B5) with 5,000x permutation test
    y_all = np.array([r["aiin_pct"] for r in rows], dtype=np.float64)
    bifs = [r["bifolio"] for r in rows]

    def grp_r2(y, gs):
        sst = float(np.sum((y - y.mean()) ** 2))
        if sst <= 0:
            return 0.0
        ssb = 0.0
        for g in set(gs):
            sub = y[[i for i, x in enumerate(gs) if x == g]]
            ssb += len(sub) * (sub.mean() - y.mean()) ** 2
        return float(ssb / sst)

    r2_bif = grp_r2(y_all, bifs)
    r2_leaf_grp = grp_r2(y_all, [r["leaf"] for r in rows])
    rng = np.random.default_rng(42)
    n_perm = 5000
    ge_bif = sum(1 for _ in range(n_perm) if grp_r2(y_all, rng.permutation(bifs)) >= r2_bif)
    p_bif = (ge_bif + 1) / (n_perm + 1)
    leaf_ids = [r["leaf"] for r in rows]
    ge_lf = sum(1 for _ in range(n_perm) if grp_r2(y_all, rng.permutation(leaf_ids)) >= r2_leaf_grp)
    p_lf_grp = (ge_lf + 1) / (n_perm + 1)

    # Conjoint bifolio halves (f75<->f84, f76<->f83, f77<->f82, f78<->f81, f79<->f80)
    h1, h2 = [], []
    for a, b in [(75, 84), (76, 83), (77, 82), (78, 81), (79, 80)]:
        h1.append(0.5 * (by_f[f"f{a}r"]["aiin_pct"] + by_f[f"f{a}v"]["aiin_pct"]))
        h2.append(0.5 * (by_f[f"f{b}r"]["aiin_pct"] + by_f[f"f{b}v"]["aiin_pct"]))
    r_conj, p_conj = spearmanr(h1, h2)

    print(f"  [1] Physical Parchment Tests (n=20 Balneo folios, 10 leaves, 5 bifolio sheets):")
    print(f"      Same-Leaf Recto<->Verso : r={r_leaf:+.4f} (p={p_leaf:.4g}) | Non-qo: r={r_leaf_nq:+.4f} (p={p_leaf_nq:.4g})")
    print(f"      Same-Leaf Grouping R^2  : R^2={100.0*r2_leaf_grp:5.2f}% (perm p={p_lf_grp:.4g})")
    print(f"      Bifolio Sheet (B1..B5)  : R^2={100.0*r2_bif:5.2f}% (perm p={p_bif:.4g}) | Conjoint halves r={r_conj:+.4f} (p={p_conj:.4g})")
    for b in sorted(set(bifs)):
        sub = [r for r in rows if r["bifolio"] == b]
        print(f"        Sheet B{b}: mean={np.mean([r['aiin_pct'] for r in sub]):5.1f}% | " + ", ".join(f"{r['folio']}={r['aiin_pct']:.0f}%" for r in sub))

    # 2. Folio-Level Register / Morphological Correlations (All stems AND Non-qo Confound Control!)
    feat_keys = ["qo_pct", "edy_pct", "ey_pct", "ol_pct", "al_pct", "ar_pct", "or_pct", "in_n_pct", "comm_a"]
    y_nq = np.array([r["aiin_noqo_pct"] for r in rows], dtype=np.float64)
    corrs = {}
    print("\n  [2] Folio-Level Morphological Correlations (All Stems vs Non-qo Confound Control):")
    for k in feat_keys:
        x = np.array([r[k] for r in rows], dtype=np.float64)
        ra, pa = spearmanr(x, y_all)
        rn, pn = spearmanr(x, y_nq)
        corrs[k] = {
            "all_r": round(float(ra), 4), "all_p": float(f"{pa:.4g}"),
            "noqo_r": round(float(rn), 4), "noqo_p": float(f"{pn:.4g}"),
        }
        print(f"      {k:10s}: All r={ra:+.4f} (p={pa:.3e}) | Non-qo r={rn:+.4f} (p={pn:.3e})")

    # 3. Adjacent-Folio Autocorrelation (lag-1 across f75r..f84v)
    r_lag1, p_lag1 = spearmanr(y_all[:-1], y_all[1:])
    print(f"\n  [3] Sequential Lag-1 Folio Autocorrelation (f75r..f84v): r={r_lag1:+.4f} (p={p_lag1:.4g})")

    out = {
        "experiment": "Exp668: What Drives Hand-2 Balneo's 8.3%..81.4% Folio-to-Folio aiin% Swing?",
        "physical_parchment": {
            "same_leaf_rv_r": round(float(r_leaf), 4), "same_leaf_rv_p": float(f"{p_leaf:.4g}"),
            "same_leaf_rv_noqo_r": round(float(r_leaf_nq), 4), "same_leaf_rv_noqo_p": float(f"{p_leaf_nq:.4g}"),
            "same_leaf_r2_pct": round(100.0 * r2_leaf_grp, 2), "same_leaf_perm_p": float(f"{p_lf_grp:.4g}"),
            "bifolio_r2_pct": round(100.0 * r2_bif, 2), "bifolio_perm_p": float(f"{p_bif:.4g}"),
            "conjoint_halves_r": round(float(r_conj), 4), "conjoint_halves_p": float(f"{p_conj:.4g}"),
            "lag1_autocorr_r": round(float(r_lag1), 4), "lag1_autocorr_p": float(f"{p_lag1:.4g}"),
        },
        "folio_register_correlations": corrs,
        "folios": rows,
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp668_balneo_folio_aiin_swing_parchment_vs_register.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp668()
