#!/usr/bin/env python3
"""
Exp1035 (Layer-4 Pivot — Quire-20 Physical Bifolium vs Leaf Boundary Memory Audit):
In Exp1029, Stars' AR(1) paragraph state continued across the Same-Leaf Recto->Verso turn
(p=0.014) and reset across Open Facing Spreads (p=0.70 NULL).
What about the 6 CONJOINT BIFOLIA of Quire 20 (f103<->f116, f104<->f115, f105<->f114,
f106<->f113, f107<->f112, f108<->f111)?
Does the AR(1) paragraph-level memory span:
  - Tier 1: Same physical leaf (fXXr last para -> fXXv first para),
  - Tier 2: Conjoint bifolium sheet (left leaf fLr/fLv -> right conjoint leaf fRr/fRv, controlling
            for Mode 1/2), OR
  - Tier 3: Only the discrete Mode 1/2 lives at the bifolium level while the AR(1) paragraph walk
            resets cleanly at each individual leaf?
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings


def cos_sim(u: np.ndarray, v: np.ndarray) -> float:
    nu, nv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    if nu < 1e-12 or nv < 1e-12:
        return 0.0
    return float(np.dot(u, v) / (nu * nv))


def run_exp1035() -> dict:
    print("=== Exp1035 (Layer-4 Pivot): Quire-20 Conjoint Bifolium vs Same-Leaf AR(1) Memory Scope ===")
    r988 = json.loads((ROOT / "results/exp988_stars_25leaves_unified_mode_discrete_clusters_vs_continuous_gradient.json").read_text(encoding="utf-8"))
    stars_m1 = set(r988["k2_clusters"]["cluster_1_folios"])
    stars_m2 = set(r988["k2_clusters"]["cluster_2_folios"])

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    pref_list = sorted(list(r1_set), key=lambda x: (x == "", x))
    suf_list = sorted(list(r3_set), key=lambda x: (x == "", x))
    p_idx = {p: i for i, p in enumerate(pref_list)}
    s_idx = {s: i for i, s in enumerate(suf_list)}

    stem_cnt = Counter()
    for w in all_p_ws:
        _, rem, _ = strip_with_rings(w, r1_s, r3_s)
        stem_cnt[rem if rem else w] += 1
    top50 = [st for st, _ in stem_cnt.most_common(50)]
    t50_idx = {st: i for i, st in enumerate(top50)}

    by_fol = defaultdict(list)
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
            p, rem, s = strip_with_rings(w, r1_s, r3_s)
            st = rem if rem else w
            cur["toks"].append((p_idx[p] if p in p_idx else p_idx[""], t50_idx.get(st, -1), s_idx[s] if s in s_idx else s_idx[""]))
    if cur is not None and len(cur["toks"]) >= 8:
        by_fol[cur["folio"]].append(cur["toks"])

    def pvec(pr):
        vp, v50, vs = np.zeros(18), np.zeros(50), np.zeros(18)
        n = len(pr)
        for p, s50, sf in pr:
            vp[p] += 1.0 / n
            if 0 <= s50 < 50:
                v50[s50] += 1.0 / n
            vs[sf] += 1.0 / n
        return np.concatenate([vp, v50, vs])

    fol_pvecs = {f: [pvec(pr) for pr in plist] for f, plist in by_fol.items()}
    fol_means = {f: np.mean(vs, axis=0) for f, vs in fol_pvecs.items()}

    # Quire 20 conjoint bifolia (leaf pairs)
    bifolia = [(103, 116), (104, 115), (105, 114), (106, 113), (107, 112), (108, 111)]
    q20_leaves = sorted({x for pair in bifolia for x in pair if f"f{x}r" in fol_means})

    # 1. Whole-leaf similarity (controlling for Mode 1/2):
    #    Same-Leaf R/V vs Conjoint Bifolium (same mode) vs Non-Conjoint Same-Mode leaves
    mode_of = {}
    for ln in q20_leaves:
        f = f"f{ln}r"
        mode_of[ln] = 1 if f in stars_m1 else (2 if f in stars_m2 else 0)

    rv_sims = []
    for ln in q20_leaves:
        if f"f{ln}r" in fol_means and f"f{ln}v" in fol_means:
            rv_sims.append(cos_sim(fol_means[f"f{ln}r"], fol_means[f"f{ln}v"]))

    conj_same_mode, nonconj_same_mode = [], []
    conj_set = {tuple(sorted(p)) for p in bifolia}
    for i, a in enumerate(q20_leaves):
        for b in q20_leaves[i + 1:]:
            if mode_of[a] != mode_of[b]:
                continue
            # Average cross-leaf folio cosine (all 4 side pairs that exist)
            ps = []
            for sa in ("r", "v"):
                for sb in ("r", "v"):
                    fa, fb = f"f{a}{sa}", f"f{b}{sb}"
                    if fa in fol_means and fb in fol_means:
                        ps.append(cos_sim(fol_means[fa], fol_means[fb]))
            if not ps:
                continue
            sc = float(np.mean(ps))
            if (a, b) in conj_set:
                conj_same_mode.append(sc)
            else:
                nonconj_same_mode.append(sc)

    _, p_rv_vs_conj = mannwhitneyu(rv_sims, conj_same_mode, alternative="greater")
    _, p_conj_vs_nonconj = mannwhitneyu(conj_same_mode, nonconj_same_mode, alternative="two-sided")

    # 2. Paragraph-Boundary Test across Conjoint Bifolium (fLv last para -> fRr first para vs fRr other paras)
    #    AND (fLr first para <-> fRv last para: sheet-outer face continuity when laid flat before folding!)
    conj_lv_rr_diffs = []
    conj_lr_rv_diffs = []
    for a, b in bifolia:
        fav, fbr = f"f{a}v", f"f{b}r"
        if fav in fol_pvecs and fbr in fol_pvecs and len(fol_pvecs[fbr]) >= 2:
            pa = fol_pvecs[fav][-1]
            bd = cos_sim(pa, fol_pvecs[fbr][0])
            oth = float(np.mean([cos_sim(pa, fol_pvecs[fbr][k]) for k in range(1, len(fol_pvecs[fbr]))]))
            conj_lv_rr_diffs.append(bd - oth)
        far, fbv = f"f{a}r", f"f{b}v"
        if far in fol_pvecs and fbv in fol_pvecs and len(fol_pvecs[fbv]) >= 2:
            pa = fol_pvecs[far][0]
            bd = cos_sim(pa, fol_pvecs[fbv][-1])
            oth = float(np.mean([cos_sim(pa, fol_pvecs[fbv][k]) for k in range(len(fol_pvecs[fbv]) - 1)]))
            conj_lr_rv_diffs.append(bd - oth)

    _, p_lv_rr = wilcoxon(conj_lv_rr_diffs, alternative="two-sided") if len(conj_lv_rr_diffs) >= 3 else (0.0, 1.0)
    _, p_lr_rv = wilcoxon(conj_lr_rv_diffs, alternative="two-sided") if len(conj_lr_rv_diffs) >= 3 else (0.0, 1.0)

    print(f"  Whole-Folio 86D Cos (Within Same Mode):")
    print(f"    Same-Leaf R/V (n={len(rv_sims)}): mean={np.mean(rv_sims):.4f}")
    print(f"    Conjoint Bifolium Same-Mode (n={len(conj_same_mode)}): mean={np.mean(conj_same_mode):.4f} (RV > Conj p={p_rv_vs_conj:.3e})")
    print(f"    Non-Conjoint Same-Mode (n={len(nonconj_same_mode)}): mean={np.mean(nonconj_same_mode):.4f} (Conj vs NonConj p={p_conj_vs_nonconj:.3e})")
    print(f"  Conjoint Boundary Para Excess:")
    print(f"    fLv_last -> fRr_first (n={len(conj_lv_rr_diffs)}): exc={np.mean(conj_lv_rr_diffs):+.4f} (p={p_lv_rr:.3e})")
    print(f"    fLr_first <-> fRv_last (n={len(conj_lr_rv_diffs)}): exc={np.mean(conj_lr_rv_diffs):+.4f} (p={p_lr_rv:.3e})")

    out = {
        "experiment": "Exp1035",
        "title": "Quire-20 Conjoint Bifolium vs Same-Leaf AR(1) Memory Scope Audit",
        "within_same_mode_86d_similarity": {
            "same_leaf_rv": {"n": len(rv_sims), "mean_cos": round(float(np.mean(rv_sims)), 4)},
            "conjoint_bifolium_same_mode": {"n": len(conj_same_mode), "mean_cos": round(float(np.mean(conj_same_mode)), 4)},
            "nonconjoint_same_mode": {"n": len(nonconj_same_mode), "mean_cos": round(float(np.mean(nonconj_same_mode)), 4)},
            "mw_p_rv_gt_conjoint": float(f"{p_rv_vs_conj:.4e}"),
            "mw_p_conjoint_vs_nonconjoint": float(f"{p_conj_vs_nonconj:.4e}"),
        },
        "conjoint_paragraph_boundary_excess": {
            "fLv_last_to_fRr_first": {"n": len(conj_lv_rr_diffs), "excess": round(float(np.mean(conj_lv_rr_diffs)), 4), "wilcoxon_p": float(f"{p_lv_rr:.4e}")},
            "fLr_first_to_fRv_last": {"n": len(conj_lr_rv_diffs), "excess": round(float(np.mean(conj_lr_rv_diffs)), 4), "wilcoxon_p": float(f"{p_lr_rv:.4e}")},
        },
    }
    out_path = ROOT / "results/exp1035_quire20_conjoint_bifolium_vs_same_leaf_ar1_memory_scope.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    return out


if __name__ == "__main__":
    run_exp1035()
