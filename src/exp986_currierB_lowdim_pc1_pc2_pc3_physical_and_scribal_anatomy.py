#!/usr/bin/env python3
"""
Exp986 ([Hole L4-1 / L4-2]): Physical, Sectional & Scribal Anatomy of
Currier B's Low-Dimensional Manifold (PC1, PC2, PC3 Explaining 33.1%)
=====================================================================
Exp985 proved that strictly within Currier B (60 folios x 80 stem+wrapper
features), MS 408 collapses onto a 1.5x-1.8x lower-dimensional manifold
(PR=16.82, Top-3 PCs = 33.1%) than Latin/Italian (PR=25.5-29.9).

Here we dissect PC1, PC2, and PC3 of Currier B's 60-folio space:
  1. Top positive & negative loading stems/wrappers for each axis
  2. Exact variance R^2 & ANOVA F/p explained by Section (B/H_B/S/C) vs
     Davis Scribe Hand (H2/H3/H5)
  3. Alignment with Stars' internal 25-leaf unified mode (Exp983)
  4. Same-Leaf R/V correlation along PC1, PC2, PC3!

Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import f_oneway, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)


def anova_r2(scores: np.ndarray, labels: list[str]) -> dict:
    groups = defaultdict(list)
    for sc, lb in zip(scores, labels):
        groups[lb].append(float(sc))
    valid = [v for v in groups.values() if len(v) >= 2]
    if len(valid) < 2:
        return {"r2_pct": 0.0, "f_stat": 0.0, "p_value": 1.0}
    grand = float(np.mean(scores))
    ss_tot = float(np.sum((scores - grand) ** 2))
    ss_bet = sum(len(v) * (float(np.mean(v)) - grand) ** 2 for v in groups.values())
    f_val, p_val = f_oneway(*valid)
    return {
        "r2_pct": round(ss_bet / max(ss_tot, 1e-12) * 100.0, 1),
        "f_stat": round(float(f_val), 2),
        "p_value": float(f"{p_val:.3e}") if p_val < 1e-4 else round(float(p_val), 5),
    }


def run_exp986() -> dict:
    print("=== Exp986 ([Hole L4-1/L4-2]): Currier B PC1-PC3 Physical, Sectional & Scribal Anatomy ===")
    lines, _, meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def ms_split(w: str) -> tuple[str, str]:
        p, rem, s = strip_with_rings(w, r1_s, r3_s)
        return (rem if rem else w), f"{p}|{s}"

    fol_st = defaultdict(list)
    fol_wr = defaultdict(list)
    fol_sec = {}
    fol_hand = {}
    for r in lines:
        if r.locus_class != "P" or r.language != "B":
            continue
        fol_sec[r.folio] = r.section
        fol_hand[r.folio] = meta.get(r.folio, {}).get("H", "?")
        for t in r.tokens:
            if re.match(r"^[a-z]+$", t.word):
                st, wr = ms_split(t.word)
                fol_st[r.folio].append(st)
                fol_wr[r.folio].append(wr)

    b_fols = sorted(fol_st, key=lambda f: -len(fol_st[f]))[:60]
    tot_s = Counter(w for f in b_fols for w in fol_st[f])
    tot_w = Counter(w for f in b_fols for w in fol_wr[f])
    top50_s = [w for w, _ in tot_s.most_common(50)]
    top30_w = [w for w, _ in tot_w.most_common(30)]
    feat_names = [f"S:{w}" for w in top50_s] + [f"W:{w}" for w in top30_w]

    rows = []
    for f in b_fols:
        ns, nw = max(1, len(fol_st[f])), max(1, len(fol_wr[f]))
        cs, cw = Counter(fol_st[f]), Counter(fol_wr[f])
        rows.append([cs[k] / ns for k in top50_s] + [cw[k] / nw for k in top30_w])
    X = np.array(rows, dtype=float)
    X = X - X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    sd[sd < 1e-9] = 1.0
    X = X / sd

    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    eig = S ** 2
    var_pct = eig / np.sum(eig) * 100.0
    secs = [fol_sec[f] for f in b_fols]
    hands = [fol_hand[f] for f in b_fols]

    # Paired Recto/Verso folios inside b_fols
    fol_idx = {f: i for i, f in enumerate(b_fols)}
    rv_pairs = []
    for f in b_fols:
        if f.endswith("r"):
            fv = f[:-1] + "v"
            if fv in fol_idx:
                rv_pairs.append((fol_idx[f], fol_idx[fv]))

    pcs_out = []
    for k in range(3):
        scores = U[:, k] * S[k]
        loads = Vt[k]
        top_pos = [feat_names[i] for i in np.argsort(-loads)[:5]]
        top_neg = [feat_names[i] for i in np.argsort(loads)[:5]]
        a_sec = anova_r2(scores, secs)
        a_hnd = anova_r2(scores, hands)
        rv_r, rv_p = spearmanr([scores[i] for i, _ in rv_pairs], [scores[j] for _, j in rv_pairs])
        # Within-Stars variance share of this PC
        s_scores = [scores[i] for i, f in enumerate(b_fols) if fol_sec[f] == "S"]
        s_std_ratio = round(float(np.std(s_scores) / max(float(np.std(scores)), 1e-9)), 3)
        pcs_out.append({
            "pc": f"PC{k+1}",
            "var_explained_pct": round(float(var_pct[k]), 2),
            "section_anova": a_sec,
            "scribe_anova": a_hnd,
            "same_leaf_rv_spearman_r": round(float(rv_r), 4),
            "same_leaf_rv_p": float(f"{rv_p:.3e}") if rv_p < 1e-4 else round(float(rv_p), 5),
            "within_stars_sd_ratio": s_std_ratio,
            "top5_pos_features": top_pos,
            "top5_neg_features": top_neg,
        })
        print(
            f"  PC{k+1} ({var_pct[k]:4.1f}%): Section R2={a_sec['r2_pct']:4.1f}% (p={a_sec['p_value']}) | "
            f"Scribe R2={a_hnd['r2_pct']:4.1f}% (p={a_hnd['p_value']}) | SameLeaf R/V r={rv_r:+.3f} (p={rv_p:.4f}) | StarsSD={s_std_ratio}"
        )
        print(f"       (+) {', '.join(top_pos)}  vs  (-) {', '.join(top_neg)}")

    out = {
        "experiment": "Exp986_CurrierB_LowDim_PC1_PC2_PC3_Physical_and_Scribal_Anatomy",
        "n_folios": len(b_fols),
        "n_rv_pairs": len(rv_pairs),
        "top3_cum_var_pct": round(float(np.sum(var_pct[:3])), 2),
        "pcs": pcs_out,
        "plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp986_currierB_lowdim_pc1_pc2_pc3_physical_and_scribal_anatomy.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_path}")
    return out


if __name__ == "__main__":
    run_exp986()
