#!/usr/bin/env python3
"""
Exp878 (Solid 1 — Track A): Functional & 2x2-Plane Anatomy of the K*=4
Closed-72 Ring-2 Stem Clusters (C1..C4) Across Sections, Diagrams & D1/D2
=============================================================================
Exp876 discovered that MS 408's closed 72-stem Ring-2 inventory peaks sharply
at K*=4 functional clusters (Silhouette = 0.2685 = 2.18x Celsus Latin; blind
Odd->Even ARI = +0.2594, p = 0.0020).

Here we dissect the exact identity of all 4 clusters (C1..C4):
  1. Section profile (Herbal_A, Herbal_B, Pharma, Balneo, Stars, Astro/Zodiac),
     Class L Label rate, W_0 / W_last rate, mean line position, D1(V:a%), and
     D2(ok-%) for each cluster C1..C4.
  2. Contingency tests:
       - 4 Clusters x 6 Sections (chi2, Cramer's V, p)
       - 4 Clusters x Class L Labels vs Class P Prose (chi2, V, p)
       - 4 Clusters x D1(V:a vs V:e) (chi2, V, p)
       - 4 Clusters x D2(ok- vs ot-) (chi2, V, p)
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.stats import chi2_contingency

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp822_2x2_orthogonal_d1_d2_plane_vs_medieval_knowledge_taxonomies import classify_d1
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)
from exp876_closed_72_stem_inventory_functional_cluster_structure import (
    SECS_6,
    build_stem_profiles,
    map_sec6,
)


def run_exp878() -> dict:
    print("=== Exp878 (Solid 1 — Track A): Functional & 2x2-Plane Anatomy of K*=4 Closed-72 Clusters ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_ws = [t.word for r in lines for t in r.tokens]
    r1_set, r2_set, r3_set, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    stems_72 = sorted(r2_set)

    recs_all = []
    for r in lines:
        if not r.tokens:
            continue
        sc = map_sec6(r.section, r.language)
        is_l = 1 if r.locus_class == "L" else 0
        n = len(r.tokens)
        for j, t in enumerate(r.tokens):
            _, st, _ = strip_with_rings(t.word, r1_s, r3_s)
            ptag = 0 if j == 0 else (2 if j == n - 1 else 1)
            pf = j / max(n - 1, 1)
            recs_all.append((st, sc, is_l, ptag, pf))

    X_all = build_stem_profiles(recs_all, stems_72)
    Z_all = linkage(X_all, method="ward")
    lab4 = fcluster(Z_all, 4, criterion="maxclust")
    stem_to_c = {stems_72[i]: int(lab4[i]) for i in range(len(stems_72))}

    # Accumulate token-level stats per cluster
    c_tot = Counter()
    c_sec = {c: Counter() for c in range(1, 5)}
    c_lab = Counter()
    c_prs = Counter()
    c_w0 = Counter()
    c_wl = Counter()
    c_pos = {c: [] for c in range(1, 5)}
    c_va = Counter()
    c_ve = Counter()
    c_ok = Counter()
    c_ot = Counter()

    for r in lines:
        if not r.tokens:
            continue
        sc = map_sec6(r.section, r.language)
        n = len(r.tokens)
        for j, t in enumerate(r.tokens):
            _, st, _ = strip_with_rings(t.word, r1_s, r3_s)
            if st not in stem_to_c:
                continue
            cid = stem_to_c[st]
            c_tot[cid] += 1
            c_sec[cid][sc] += 1
            if r.locus_class == "L":
                c_lab[cid] += 1
            elif r.locus_class == "P":
                c_prs[cid] += 1
                if n >= 2:
                    c_pos[cid].append(j / (n - 1))
                    if j == 0:
                        c_w0[cid] += 1
                    if j == n - 1:
                        c_wl[cid] += 1
            d1 = classify_d1(t.word)
            if d1 == "VA":
                c_va[cid] += 1
            elif d1 == "VE":
                c_ve[cid] += 1
            if t.word.startswith("ok") and len(t.word) >= 3:
                c_ok[cid] += 1
            elif t.word.startswith("ot") and len(t.word) >= 3:
                c_ot[cid] += 1

    # Contingency tests
    sec_mat = [[c_sec[c][sc] for sc in SECS_6] for c in range(1, 5)]
    chi2_sec, p_sec, _, _ = chi2_contingency(sec_mat)
    v_sec = float(np.sqrt(chi2_sec / max(sum(sum(x) for x in sec_mat) * 3, 1)))

    lp_mat = [[c_lab[c], c_prs[c]] for c in range(1, 5)]
    chi2_lp, p_lp, _, _ = chi2_contingency(lp_mat)
    v_lp = float(np.sqrt(chi2_lp / max(sum(sum(x) for x in lp_mat), 1)))

    d1_mat = [[c_va[c], c_ve[c]] for c in range(1, 5)]
    chi2_d1, p_d1, _, _ = chi2_contingency(d1_mat)
    v_d1 = float(np.sqrt(chi2_d1 / max(sum(sum(x) for x in d1_mat), 1)))

    d2_mat = [[c_ok[c], c_ot[c]] for c in range(1, 5)]
    chi2_d2, p_d2, _, _ = chi2_contingency(d2_mat)
    v_d2 = float(np.sqrt(chi2_d2 / max(sum(sum(x) for x in d2_mat), 1)))

    print(f"  4-Cluster x 6-Section: chi2={chi2_sec:.1f}, V={v_sec:.4f}, p={p_sec:.2e}")
    print(f"  4-Cluster x Label/Prose: chi2={chi2_lp:.1f}, V={v_lp:.4f}, p={p_lp:.2e}")
    print(f"  4-Cluster x D1(V:a%): chi2={chi2_d1:.1f}, V={v_d1:.4f}, p={p_d1:.2e}")
    print(f"  4-Cluster x D2(ok-%): chi2={chi2_d2:.1f}, V={v_d2:.4f}, p={p_d2:.2e}")

    profiles = {}
    for c in range(1, 5):
        members = [s for s in stems_72 if stem_to_c[s] == c]
        tot = max(c_tot[c], 1)
        prs = max(len(c_pos[c]), 1)
        sec_pcts = {sc: round(100.0 * c_sec[c][sc] / tot, 1) for sc in SECS_6}
        dom_sec = max(SECS_6, key=lambda sc: sec_pcts[sc])
        lab_pct = round(100.0 * c_lab[c] / max(c_lab[c] + c_prs[c], 1), 2)
        d1_pct = round(100.0 * c_va[c] / max(c_va[c] + c_ve[c], 1), 1)
        d2_pct = round(100.0 * c_ok[c] / max(c_ok[c] + c_ot[c], 1), 1)
        m_pos = round(float(np.mean(c_pos[c])), 3) if c_pos[c] else 0.5
        w0_pct = round(100.0 * c_w0[c] / prs, 1)
        wl_pct = round(100.0 * c_wl[c] / prs, 1)
        profiles[f"C{c}"] = {
            "n_stems": len(members),
            "n_tokens": c_tot[c],
            "dominant_section": dom_sec,
            "section_pcts": sec_pcts,
            "label_pct": lab_pct,
            "mean_line_pos": m_pos,
            "w0_pct": w0_pct,
            "wlast_pct": wl_pct,
            "d1_va_pct": d1_pct,
            "d2_ok_pct": d2_pct,
            "sample_stems": members[:12],
        }
        print(
            f"  [C{c}] stems={len(members):2d} tok={c_tot[c]:5d} | #1={dom_sec:8s}({sec_pcts[dom_sec]:4.1f}%) | "
            f"Lab={lab_pct:5.2f}% | pos={m_pos:.3f} (W0={w0_pct:4.1f}% WL={wl_pct:4.1f}%) | "
            f"D1={d1_pct:4.1f}% D2={d2_pct:4.1f}%"
        )

    out = {
        "experiment": "Exp878_Closed72_K4_Functional_Clusters_vs_2x2_Plane_and_Diagrams",
        "tests": {
            "section_chi2": round(float(chi2_sec), 2),
            "section_v": round(v_sec, 4),
            "section_p": float(p_sec),
            "label_prose_chi2": round(float(chi2_lp), 2),
            "label_prose_v": round(v_lp, 4),
            "label_prose_p": float(p_lp),
            "d1_chi2": round(float(chi2_d1), 2),
            "d1_v": round(v_d1, 4),
            "d1_p": float(p_d1),
            "d2_chi2": round(float(chi2_d2), 2),
            "d2_v": round(v_d2, 4),
            "d2_p": float(p_d2),
        },
        "clusters": profiles,
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp878_closed72_k4_functional_clusters_vs_2x2_plane_and_diagrams.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp878()
