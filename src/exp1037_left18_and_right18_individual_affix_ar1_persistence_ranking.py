#!/usr/bin/env python3
"""
Exp1037 (Layer-4 Pivot — Individual Affix AR(1) Persistence Ranking: Left-18 Prefixes & Right-18 Suffixes):
In Exp1034 & Exp1036, MS 408 Stars' longest paragraph-to-paragraph memory lived in the affix dials
(Right-18 phi=0.77..0.81, Left-18 L1 z=+7.1) rather than across 50 independent stems (meanZ=+0.17).
This experiment applies the exact vectorized 2,000-shuffle within-leaf Lag-1 & Lag-2 permutation
test + BH-FDR (<0.05) to all 18 Left Prefixes and all 18 Right Suffixes across the 11 full
Recto+Verso Stars leaves (261+ paragraphs), separating:
  - Persistent State-Parameter Affixes (BH-FDR < 0.05, carrying the AR(1) random walk)
  - Reset / Local-Grammar Affixes (Lag-1 z ~ 0, resetting every paragraph)
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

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


def rank_affix_persistence(dm_by_leaf: list[np.ndarray], names: list[str], counts: Counter, n_perm: int = 2000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    D = len(names)

    def lag_cov(orders, lag: int):
        num = np.zeros(D, dtype=float)
        den = 0
        for M, o in zip(dm_by_leaf, orders):
            Mo = M[o]
            if len(Mo) > lag:
                num += np.sum(Mo[:-lag] * Mo[lag:], axis=0)
                den += len(Mo) - lag
        return num / max(1, den)

    obs1 = lag_cov([np.arange(len(M)) for M in dm_by_leaf], 1)
    obs2 = lag_cov([np.arange(len(M)) for M in dm_by_leaf], 2)
    null1 = np.empty((n_perm, D), dtype=float)
    null2 = np.empty((n_perm, D), dtype=float)
    for t in range(n_perm):
        ords = [rng.permutation(len(M)) for M in dm_by_leaf]
        null1[t] = lag_cov(ords, 1)
        null2[t] = lag_cov(ords, 2)

    z1 = (obs1 - null1.mean(axis=0)) / np.where(null1.std(axis=0) > 1e-12, null1.std(axis=0), 1.0)
    z2 = (obs2 - null2.mean(axis=0)) / np.where(null2.std(axis=0) > 1e-12, null2.std(axis=0), 1.0)
    p1 = (np.sum(null1 >= obs1[None, :], axis=0) + 1) / (n_perm + 1)
    p2 = (np.sum(null2 >= obs2[None, :], axis=0) + 1) / (n_perm + 1)
    q1 = bh_fdr([float(p) for p in p1])
    q2 = bh_fdr([float(p) for p in p2])

    rows = []
    for i, nm in enumerate(names):
        rows.append({
            "affix": nm if nm else "NULL",
            "stars_count": int(counts[nm]),
            "lag1_z": round(float(z1[i]), 2),
            "lag1_p": float(f"{p1[i]:.4e}"),
            "lag1_q_bh": float(f"{q1[i]:.4e}"),
            "lag2_z": round(float(z2[i]), 2),
            "lag2_p": float(f"{p2[i]:.4e}"),
            "lag2_q_bh": float(f"{q2[i]:.4e}"),
        })
    rows.sort(key=lambda r: -r["lag1_z"])
    return {
        "n_affixes": D,
        "n_lag1_p05": sum(1 for r in rows if r["lag1_p"] < 0.05),
        "n_lag1_bh_fdr_005": sum(1 for r in rows if r["lag1_q_bh"] < 0.05),
        "n_lag2_bh_fdr_005": sum(1 for r in rows if r["lag2_q_bh"] < 0.05),
        "mean_lag1_z": round(float(np.mean(z1)), 3),
        "mean_lag2_z": round(float(np.mean(z2)), 3),
        "ranked": rows,
    }


def run_exp1037() -> dict:
    print("=== Exp1037 (Layer-4 Pivot): Left-18 & Right-18 Individual Affix AR(1) Persistence Ranking ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    pref_list = sorted(list(r1_set), key=lambda x: (x == "", x))
    suf_list = sorted(list(r3_set), key=lambda x: (x == "", x))
    p_idx = {p: i for i, p in enumerate(pref_list)}
    s_idx = {s: i for i, s in enumerate(suf_list)}

    by_fol = defaultdict(list)
    p_cnt, s_cnt = Counter(), Counter()
    cur = None
    for r in lines:
        if r.locus_class != "P" or r.section != "S":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.is_para_start_line or cur is None or cur["folio"] != r.folio:
            if cur is not None and len(cur["toks"]) >= 8:
                by_fol[cur["folio"]].append(cur["toks"])
            cur = {"folio": r.folio, "toks": []}
        for w in ws:
            p, _, s = strip_with_rings(w, r1_s, r3_s)
            pk = p if p in p_idx else ""
            sk = s if s in s_idx else ""
            cur["toks"].append((pk, sk))
            p_cnt[pk] += 1
            s_cnt[sk] += 1
    if cur is not None and len(cur["toks"]) >= 8:
        by_fol[cur["folio"]].append(cur["toks"])

    leaf_nums = sorted({int(re.search(r"(\d+)", f).group(1)) for f in by_fol if int(re.search(r"(\d+)", f).group(1)) >= 103})
    dm_p_leaves, dm_s_leaves = [], []
    for ln in leaf_nums:
        fr, fv = f"f{ln}r", f"f{ln}v"
        if fr in by_fol and fv in by_fol:
            plist = by_fol[fr] + by_fol[fv]
            Vp = np.zeros((len(plist), 18))
            Vs = np.zeros((len(plist), 18))
            for i, toks in enumerate(plist):
                n = len(toks)
                for pk, sk in toks:
                    Vp[i, p_idx[pk]] += 1.0 / n
                    Vs[i, s_idx[sk]] += 1.0 / n
            dm_p_leaves.append(Vp - Vp.mean(axis=0, keepdims=True))
            dm_s_leaves.append(Vs - Vs.mean(axis=0, keepdims=True))

    res_l = rank_affix_persistence(dm_p_leaves, pref_list, p_cnt, n_perm=2000, seed=42)
    res_r = rank_affix_persistence(dm_s_leaves, suf_list, s_cnt, n_perm=2000, seed=42)

    print(f"  Left-18 Prefixes: {res_l['n_lag1_bh_fdr_005']}/18 BH-FDR<0.05 (p05={res_l['n_lag1_p05']}/18, meanZ1={res_l['mean_lag1_z']:+.2f}, meanZ2={res_l['mean_lag2_z']:+.2f})")
    for r in res_l["ranked"][:8]:
        print(f"    L:{r['affix']:4s} n={r['stars_count']:4d} L1_z={r['lag1_z']:+.2f} (q={r['lag1_q_bh']:.3e}) | L2_z={r['lag2_z']:+.2f} (q={r['lag2_q_bh']:.3e})")
    print(f"  Right-18 Suffixes: {res_r['n_lag1_bh_fdr_005']}/18 BH-FDR<0.05 (p05={res_r['n_lag1_p05']}/18, meanZ1={res_r['mean_lag1_z']:+.2f}, meanZ2={res_r['mean_lag2_z']:+.2f})")
    for r in res_r["ranked"][:8]:
        print(f"    R:{r['affix']:4s} n={r['stars_count']:4d} L1_z={r['lag1_z']:+.2f} (q={r['lag1_q_bh']:.3e}) | L2_z={r['lag2_z']:+.2f} (q={r['lag2_q_bh']:.3e})")

    out = {
        "experiment": "Exp1037",
        "title": "Left-18 Prefix & Right-18 Suffix Individual AR(1) Persistence Ranking (Stars Full Leaves)",
        "n_full_leaves": len(dm_p_leaves),
        "left_18_persistence": res_l,
        "right_18_persistence": res_r,
    }
    out_path = ROOT / "results/exp1037_left18_and_right18_individual_affix_ar1_persistence_ranking.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    return out


if __name__ == "__main__":
    run_exp1037()
