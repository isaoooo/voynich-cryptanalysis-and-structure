#!/usr/bin/env python3
"""
Exp1032 (Layer-4 Pivot — Dissecting Top-50 Stem Lag-1 Chaining z=+4.20 in Stars:
Which Concrete Stems Chain Across Adjacent Paragraphs vs Switch Freely?):
In Exp1028, Stars' coarse Center-6 classes showed NULL Lag-1 chaining (z=-0.26), yet individual
Top-50 stems showed STRONG Lag-1 chaining (z=+4.20, matching Apicius +4.38).
This experiment ranks all 50 individual stems by their within-folio Lag-1 autocorrelation
(2,000x within-folio permutation + BH-FDR) and partitions them into:
  - Chaining / Local-Block Stems (high Lag-1 z, forming multi-paragraph runs inside a leaf)
  - Non-Chaining / General Operator Stems (Lag-1 z ~ 0, appearing uniformly across paragraphs)
and cross-tabulates them with C1-C6 paradigm classes & Exp961 33 physical diagram anchors.
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    qvals = np.empty(m, dtype=float)
    prev = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        q = min(prev, pvals[idx] * m / (rank + 1))
        qvals[idx] = q
        prev = q
    return [float(x) for x in qvals]


def run_exp1032() -> dict:
    print("=== Exp1032 (Layer-4 Pivot): Top-50 Individual Stem Lag-1 Chaining Ranking in Stars ===")
    r1007 = json.loads((ROOT / "results/exp1007_top50_core_and_affix_distributional_paradigm_substitution_classes.json").read_text(encoding="utf-8"))
    stem_to_cls = {m: c["class_id"] for c in r1007["stem_paradigm_classes"] for m in c["members"]}

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    stem_cnt = Counter()
    for w in all_p_ws:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        stem_cnt[rem if rem else w] += 1
    top50 = [st for st, _ in stem_cnt.most_common(50)]
    t50_idx = {st: i for i, st in enumerate(top50)}

    paras = []
    cur = None
    for r in lines:
        if r.locus_class != "P" or r.section != "S":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.is_para_start_line or cur is None or cur["folio"] != r.folio:
            if cur is not None and len(cur["stems"]) >= 8:
                paras.append(cur)
            cur = {"folio": r.folio, "stems": []}
        for w in ws:
            _, rem, _ = strip_with_rings(w, r1_s, r3_s)
            cur["stems"].append(rem if rem else w)
    if cur is not None and len(cur["stems"]) >= 8:
        paras.append(cur)

    by_fol = defaultdict(list)
    for pr in paras:
        v = np.zeros(50, dtype=float)
        n = len(pr["stems"])
        for st in pr["stems"]:
            if st in t50_idx:
                v[t50_idx[st]] += 1.0 / n
        by_fol[pr["folio"]].append(v)

    fols = sorted(f for f, pl in by_fol.items() if len(pl) >= 3)
    # Within-folio demeaned matrix per folio
    dm_by_f = {}
    for f in fols:
        V = np.array(by_fol[f], dtype=float)
        dm_by_f[f] = V - V.mean(axis=0, keepdims=True)

    # Vectorized 2,000-shuffle within-folio Lag-1 covariance for all 50 stems simultaneously!
    rng = np.random.default_rng(42)
    n_perm = 2000

    def lag1_cov_all(orders):
        num = np.zeros(50, dtype=float)
        den = 0
        for f in fols:
            M = dm_by_f[f][orders[f]]
            num += np.sum(M[:-1] * M[1:], axis=0)
            den += len(M) - 1
        return num / max(1, den)

    obs = lag1_cov_all({f: np.arange(len(dm_by_f[f])) for f in fols})
    nulls = np.empty((n_perm, 50), dtype=float)
    for t in range(n_perm):
        nulls[t] = lag1_cov_all({f: rng.permutation(len(dm_by_f[f])) for f in fols})

    n_mu = nulls.mean(axis=0)
    n_sd = np.where(nulls.std(axis=0) > 1e-12, nulls.std(axis=0), 1.0)
    zs = (obs - n_mu) / n_sd
    ps_ge = (np.sum(nulls >= obs[None, :], axis=0) + 1) / (n_perm + 1)
    qs = bh_fdr([float(p) for p in ps_ge])

    # Compute Stars frequency of each stem
    stars_cnt = Counter(st for pr in paras for st in pr["stems"])
    rows = []
    for i, st in enumerate(top50):
        rows.append({
            "stem": st,
            "class_id": stem_to_cls.get(st, "OTHER"),
            "stars_count": int(stars_cnt[st]),
            "lag1_perm_z": round(float(zs[i]), 2),
            "p_greater": float(f"{ps_ge[i]:.4e}"),
            "q_bh": float(f"{qs[i]:.4e}"),
        })
    rows.sort(key=lambda r: -r["lag1_perm_z"])

    n_sig_p05 = sum(1 for r in rows if r["p_greater"] < 0.05)
    n_sig_q05 = sum(1 for r in rows if r["q_bh"] < 0.05)
    by_cls = defaultdict(list)
    for r in rows:
        by_cls[r["class_id"]].append(r["lag1_perm_z"])
    cls_summary = {
        c: {"n": len(vs), "mean_z": round(float(np.mean(vs)), 2), "n_p05": sum(1 for r in rows if r["class_id"] == c and r["p_greater"] < 0.05)}
        for c, vs in sorted(by_cls.items())
    }
    c4_zs = by_cls["C4"]
    c5_zs = by_cls["C5"]
    _, p_c4_vs_c5 = mannwhitneyu(c4_zs, c5_zs, alternative="two-sided") if c4_zs and c5_zs else (0.0, 1.0)

    print(f"  Top-50 Chaining: {n_sig_p05}/50 p<0.05 | {n_sig_q05}/50 BH-FDR<0.05 | mean z={float(np.mean(zs)):+.2f}")
    print("  Top 10 Chaining Stems:")
    for r in rows[:10]:
        print(f"    {r['stem']:6s} ({r['class_id']}) n={r['stars_count']:4d} z={r['lag1_perm_z']:+.2f} p={r['p_greater']:.3e} q={r['q_bh']:.3e}")
    print("  By Paradigm Class:", cls_summary, f"C4 vs C5 MW p={p_c4_vs_c5:.3f}")

    out = {
        "experiment": "Exp1032",
        "title": "Top-50 Individual Stem Lag-1 Chaining Ranking in Stars (Chaining Anchors vs General Operators)",
        "n_stems": 50,
        "n_permutations": n_perm,
        "n_sig_p05": n_sig_p05,
        "n_sig_bh_fdr_005": n_sig_q05,
        "mean_z_all50": round(float(np.mean(zs)), 3),
        "class_summary": cls_summary,
        "c4_vs_c5_mw_p": float(f"{p_c4_vs_c5:.4e}"),
        "ranked_top50_stems": rows,
    }
    out_path = ROOT / "results/exp1032_stars_top50_stem_lag1_chaining_anchors_vs_operators.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    return out


if __name__ == "__main__":
    run_exp1032()
