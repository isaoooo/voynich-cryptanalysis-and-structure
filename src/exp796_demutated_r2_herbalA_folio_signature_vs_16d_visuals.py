#!/usr/bin/env python3
"""
Exp796 (Core Bet): De-Mutated (r=2) Herbal-A Folio-Signature Core Stems vs
16D Botanical Visual Features & Same-Leaf R/V Visual-Text Coupling
===========================================================================
Exp745 found 0/32 BH-FDR links between raw 2D (V:a, -l) coordinates and 16D
botanical visuals in Scribe-1 Herbal_A (n=85 folios). However, Exp777 proved
that r=2 reverse-collapse DOUBLES blind folio retrieval by stripping local
orthographic mutations!

Here we apply r=2 de-mutation to all Scribe-1 Herbal_A folios with 16D visual
descriptors and test 3 high-power Layer-2/4 visual-text links:
  1. Mantel Correlation (1,000 perms): Does r=2 de-mutated core-parent cosine
     similarity correlate with 16D botanical visual similarity (before vs after
     r=2 de-mutation, and partial controlling for folio order)?
  2. Top-15 Herbal_A Signature Core Parents x 16D Botanical Features (240 tests,
     BH-FDR corrected, partial Spearman controlling for folio order): Does
     stripping mutation noise reveal ANY hidden parent <-> plant-feature link?
  3. Same-Leaf R/V Visual-vs-Text Coupling: On Herbal_A same-leaf R/V pairs,
     does r=2 de-mutated R/V core-parent sharing track 16D visual similarity
     between Recto and Verso plants?
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split
from exp761_herbalA_exclusive_rv_stems_ortho_echo_vs_distinct_vocab import lev


def bh_fdr(pvals: list[float]) -> list[float]:
    n = len(pvals)
    order = np.argsort(pvals)
    q = np.empty(n, dtype=float)
    prev = 1.0
    for rank in range(n - 1, -1, -1):
        idx = order[rank]
        val = min(prev, pvals[idx] * n / (rank + 1))
        q[idx] = val
        prev = val
    return [float(x) for x in q]


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[float, float]:
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    rz = np.argsort(np.argsort(z)).astype(float)
    rz_c = rz - rz.mean()
    denom = float(np.dot(rz_c, rz_c)) + 1e-12
    ex = rx - rx.mean() - (np.dot(rx - rx.mean(), rz_c) / denom) * rz_c
    ey = ry - ry.mean() - (np.dot(ry - ry.mean(), rz_c) / denom) * rz_c
    r, p = spearmanr(ex, ey)
    return (0.0, 1.0) if np.isnan(r) else (float(r), float(p))


def run_exp796() -> dict:
    print("=== Exp796 (Core Bet): De-Mutated (r=2) Herbal-A Core Signatures vs 16D Botanical Visuals ===")
    lines, _, meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    vis_data = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))
    feat_names = vis_data["feature_names_16d"]
    vis_fols = vis_data["folios"]

    fol_stems = defaultdict(list)
    fol_sec = {}
    for r in lines:
        if r.locus_class == "P" and r.tokens:
            sec = map_section(r.section, r.language)
            if sec in ("Herbal_A", "Herbal_B", "Balneo", "Pharma", "Stars"):
                fol_sec[r.folio] = sec
                for t in r.tokens:
                    fol_stems[r.folio].append(ms_split(t.word)[0])

    all_cnt = Counter(w for f, ws in fol_stems.items() if len(ws) >= 40 for w in ws if len(w) >= 3)
    top30 = {w for w, _ in all_cnt.most_common(30)}
    top100 = {w for w, _ in all_cnt.most_common(100)}
    r31_100 = sorted(top100 - top30)
    r31_set = set(r31_100)

    p1_map, p2_map = {}, {}
    for s in all_cnt:
        if s in top100 or len(s) < 3:
            continue
        ps1 = [t for t in r31_100 if lev(s, t) == 1]
        if ps1:
            p1_map[s] = ps1
        else:
            ps2 = [t for t in r31_100 if lev(s, t) == 2]
            if ps2:
                p2_map[s] = ps2

    def collapse_r2(ws: list[str]) -> list[str]:
        active = {w for w in ws if w in r31_set}
        out = []
        for w in ws:
            if w in p1_map:
                ps = [p for p in p1_map[w] if p in active]
                if ps:
                    out.append(max(ps, key=lambda x: all_cnt[x]))
                    continue
            if w in p2_map:
                ps = [p for p in p2_map[w] if p in active]
                if ps:
                    out.append(max(ps, key=lambda x: all_cnt[x]))
                    continue
            out.append(w)
        return out

    # Strictly Scribe-1 Herbal_A folios present in 16D visual dataset
    ha_fols = [
        f for f in sorted(fol_stems.keys())
        if fol_sec[f] == "Herbal_A" and meta.get(f, {}).get("H") == "1"
        and len(fol_stems[f]) >= 30 and f in vis_fols and "features_16d" in vis_fols[f]
    ]
    N = len(ha_fols)
    print(f"  Scribe-1 Herbal_A folios with 16D visuals: n = {N}")

    # Build raw (r=0) and de-mutated (r=2) R31..100 rate matrices & 16D visual matrix
    V16 = np.array([[float(vis_fols[f]["features_16d"][k]) for k in feat_names] for f in ha_fols])
    V16_z = (V16 - V16.mean(axis=0)) / np.maximum(V16.std(axis=0), 1e-9)

    raw_cnts = [Counter(w for w in fol_stems[f] if w in r31_set) for f in ha_fols]
    dem_cnts = [Counter(w for w in collapse_r2(fol_stems[f]) if w in r31_set) for f in ha_fols]
    tot_lens = np.array([max(len(fol_stems[f]), 1) for f in ha_fols], dtype=float)

    M_raw = np.array([[c[p] / tot_lens[i] for p in r31_100] for i, c in enumerate(raw_cnts)])
    M_dem = np.array([[c[p] / tot_lens[i] for p in r31_100] for i, c in enumerate(dem_cnts)])

    # 1. Pairwise Mantel Correlation (r=0 vs r=2 text cosine vs 16D visual cosine, controlling for folio order)
    def cos_mat(X):
        Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
        return Xn @ Xn.T

    C_vis = cos_mat(V16_z)
    C_raw = cos_mat(M_raw)
    C_dem = cos_mat(M_dem)
    iu = np.triu_indices(N, k=1)
    v_vec = C_vis[iu]
    r0_vec = C_raw[iu]
    r2_vec = C_dem[iu]
    gap_vec = np.abs(iu[0] - iu[1]).astype(float)

    r_raw_vis, p_raw_vis = partial_spearman(r0_vec, v_vec, gap_vec)
    r_dem_vis, p_dem_vis = partial_spearman(r2_vec, v_vec, gap_vec)

    # Permutation Mantel p-value for r=2 vs 16D (1,000 node permutations!)
    rng = np.random.default_rng(796)
    obs_mantel = float(spearmanr(r2_vec, v_vec).statistic)
    perm_rs = []
    for _ in range(1000):
        perm = rng.permutation(N)
        C_sh = C_dem[np.ix_(perm, perm)]
        perm_rs.append(float(spearmanr(C_sh[iu], v_vec).statistic))
    mantel_p = float((np.sum(np.array(perm_rs) >= obs_mantel) + 1) / 1001)
    print(f"  1. Mantel (16D Visual vs Core Cos): Raw partial r={r_raw_vis:+.4f} (p={p_raw_vis:.4f}) | DeMut r=2 partial r={r_dem_vis:+.4f} (p={p_dem_vis:.4f}) | Node-Perm Mantel r={obs_mantel:+.4f} (p={mantel_p:.4f})")

    # 2. Top-15 Herbal_A De-Mutated Core Parents x 16D Visual Features (240 tests, BH-FDR)
    ha_tot = Counter()
    for c in dem_cnts:
        ha_tot.update(c)
    top15_p = [p for p, _ in ha_tot.most_common(15)]
    fol_order = np.arange(N, dtype=float)

    cells = []
    for p in top15_p:
        pi = r31_100.index(p)
        yv = M_dem[:, pi]
        for fi, fn in enumerate(feat_names):
            xv = V16[:, fi]
            pr, pp = partial_spearman(xv, yv, fol_order)
            cells.append({"stem": p, "feature": fn, "partial_r": round(pr, 4), "p": pp})

    qs = bh_fdr([c["p"] for c in cells])
    for c, qv in zip(cells, qs):
        c["q_fdr"] = round(qv, 4)
        c["sig_fdr_005"] = bool(qv < 0.05)

    cells.sort(key=lambda x: x["p"])
    n_fdr = sum(1 for c in cells if c["sig_fdr_005"])
    print(f"  2. Top-15 De-Mutated Parents x 16D Visuals (240 partial tests): {n_fdr}/240 BH-FDR < 0.05 (min q={cells[0]['q_fdr']:.4f})")
    for c in cells[:5]:
        print(f"     {c['stem']:6s} x {c['feature']:28s}: partial_r={c['partial_r']:+.4f} (p={c['p']:.4f}, q={c['q_fdr']:.4f})")

    # 3. Same-Leaf R/V Visual-vs-Text Coupling (does R/V visual similarity predict R/V r=2 text similarity?)
    rv_vis, rv_txt = [], []
    for i in range(N):
        for j in range(i + 1, N):
            f1, f2 = ha_fols[i], ha_fols[j]
            if f1[:-1] == f2[:-1] and f1[-1] != f2[-1]:
                rv_vis.append(float(C_vis[i, j]))
                rv_txt.append(float(C_dem[i, j]))
    rv_r, rv_p = spearmanr(rv_vis, rv_txt) if len(rv_vis) >= 5 else (0.0, 1.0)
    print(f"  3. Same-Leaf R/V Visual vs DeMut Text Coupling (n={len(rv_vis)} leaves): r={rv_r:+.4f} (p={rv_p:.4f})")

    res = {
        "experiment": "Exp796_Demutated_r2_HerbalA_Folio_Signature_vs_16D_Visuals",
        "n_folios": N,
        "mantel_16d_vs_core_cos": {
            "raw_partial_r": round(r_raw_vis, 4),
            "raw_partial_p": round(p_raw_vis, 4),
            "demut_r2_partial_r": round(r_dem_vis, 4),
            "demut_r2_partial_p": round(p_dem_vis, 4),
            "demut_r2_node_perm_r": round(obs_mantel, 4),
            "demut_r2_node_perm_p": round(mantel_p, 4),
        },
        "top15_x_16d_scan": {
            "n_tests": len(cells),
            "n_fdr_005": n_fdr,
            "min_q_fdr": cells[0]["q_fdr"],
            "top5": cells[:5],
        },
        "same_leaf_rv_visual_vs_text": {
            "n_leaves": len(rv_vis),
            "spearman_r": round(float(rv_r), 4),
            "p": round(float(rv_p), 4),
        },
    }
    out_p = ROOT / "results/exp796_demutated_r2_herbalA_folio_signature_vs_16d_visuals.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp796()
