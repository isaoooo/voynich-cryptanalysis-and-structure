#!/usr/bin/env python3
"""
Exp1020 (1,020-Experiment Milestone — Right Suffix Dial 18 Unified Coordinate Test):
Do Zodiac 12-Month Solar Declination, Bifolium Modes (Stars/Herbal-A/Herbal-B) & Physical Labels
All Operate on ONE Shared 18-Suffix Axis, or on Orthogonal Axes?

Research Question:
  Exp1017 showed that MS 408's Right Suffix Dial (18 suffixes) is 92%-96% independent of Prefix
  and leads the Stars Mode 1 <-> Mode 2 flip (1.46x Prefix) as well as the Zodiac 12-month
  solstice wave (Exp1011).
  Here we compute 5 completely independent 18-dimensional Right-Suffix shift vectors:
    V1. Zodiac 12-Month Solar Declination: Spearman r(suf_j, SolarDecl) across 12 Zodiac folios
    V2. Stars Bifolium Mode 2 (V:a) vs Mode 1 (V:e): log2-OR across 18 suffixes
    V3. Herbal-A Bifolium Mode 2 vs Mode 1: log2-OR across 18 suffixes
    V4. Herbal-B Bifolium Mode 2 vs Mode 1: log2-OR across 18 suffixes
    V5. Physical Diagram Labels (@L) vs Prose (@P): log2-OR across 18 suffixes
  and test all 10 pairwise alignments (Spearman r & p-value) plus PCA of the 5x18 matrix!
  Zero historical plaintext words are claimed.
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings
from exp1011_all_6_diagram_labels_and_zodiac_12m_c1_c6_paradigm_and_4zone_atlas import ZODIAC_MONTHS


def log2_or_vec(c_pos: Counter, c_neg: Counter, suf_list: list[str]) -> np.ndarray:
    t1 = sum(c_pos.values())
    t2 = sum(c_neg.values())
    out = []
    for s in suf_list:
        a = c_pos[s] + 0.5
        b = (t1 - c_pos[s]) + 0.5
        c = c_neg[s] + 0.5
        d = (t2 - c_neg[s]) + 0.5
        out.append(math.log2((a * d) / (b * c)))
    return np.array(out, dtype=float)


def ward_k2_mode_split(fol_sufs: dict[str, list[str]], suf_list: list[str]) -> tuple[set[str], set[str]]:
    fols = sorted(f for f, ss in fol_sufs.items() if len(ss) >= 20)
    s_idx = {s: i for i, s in enumerate(suf_list)}
    X = np.zeros((len(fols), len(suf_list)), dtype=float)
    for i, f in enumerate(fols):
        n = len(fol_sufs[f])
        for s in fol_sufs[f]:
            if s in s_idx:
                X[i, s_idx[s]] += 1.0 / n
    mu = X.mean(axis=0)
    sd = np.where(X.std(axis=0) > 1e-9, X.std(axis=0), 1.0)
    labs = fcluster(linkage((X - mu) / sd, method="ward"), t=2, criterion="maxclust")
    c1 = {f for f, lb in zip(fols, labs) if lb == 1}
    c2 = {f for f, lb in zip(fols, labs) if lb == 2}
    # Orient so c2 has higher V:a ('ar'/'al'/'am'/'ain'/'aiin') vs c1 ('edy'/'ey'/'dy')
    va_set = {"ar", "al", "am", "ain", "aiin", "a"}
    r1 = sum(1 for f in c1 for s in fol_sufs[f] if s in va_set) / max(1, sum(len(fol_sufs[f]) for f in c1))
    r2 = sum(1 for f in c2 for s in fol_sufs[f] if s in va_set) / max(1, sum(len(fol_sufs[f]) for f in c2))
    return (c1, c2) if r2 >= r1 else (c2, c1)


def run_exp1020() -> dict:
    print("=== Exp1020 (1,020-Exp Milestone): Right Suffix Dial (18) Zodiac vs Bifolium Modes Alignment ===")
    r988 = json.loads((ROOT / "results/exp988_stars_25leaves_unified_mode_discrete_clusters_vs_continuous_gradient.json").read_text(encoding="utf-8"))
    stars_m1 = set(r988["k2_clusters"]["cluster_1_folios"])
    stars_m2 = set(r988["k2_clusters"]["cluster_2_folios"])

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    suf_list = sorted(list(r3_set), key=lambda x: (x == "", x))  # 18 suffixes

    zod_fol_sufs = defaultdict(Counter)
    zod_set = {f for f, _, _ in ZODIAC_MONTHS}
    stars_c1, stars_c2 = Counter(), Counter()
    ha_fol_sufs, hb_fol_sufs = defaultdict(list), defaultdict(list)
    lbl_sufs, prose_sufs = Counter(), Counter()

    for r in lines:
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        for w in ws:
            _, _, s = strip_with_rings(w, r1_s, r3_s)
            sf = s if s in r3_set else ""
            if r.locus_class == "L":
                lbl_sufs[sf] += 1
                if r.folio in zod_set:
                    zod_fol_sufs[r.folio][sf] += 1
            elif r.locus_class == "P":
                prose_sufs[sf] += 1
                if r.section == "S":
                    if r.folio in stars_m1:
                        stars_c1[sf] += 1
                    elif r.folio in stars_m2:
                        stars_c2[sf] += 1
                elif r.section == "H" and r.language == "A":
                    ha_fol_sufs[r.folio].append(sf)
                elif r.section == "H" and r.language == "B":
                    hb_fol_sufs[r.folio].append(sf)

    # V1: Zodiac 12m Solar Declination Spearman r per suffix
    decls = [d for _, _, d in ZODIAC_MONTHS]
    v1_zod = []
    for sf in suf_list:
        rates = [zod_fol_sufs[f][sf] / max(1, sum(zod_fol_sufs[f].values())) for f, _, _ in ZODIAC_MONTHS]
        rv, _ = spearmanr(decls, rates)
        v1_zod.append(0.0 if math.isnan(rv) else float(rv))
    v1_zod = np.array(v1_zod, dtype=float)

    # V2: Stars Mode 2 (V:a) vs Mode 1 (V:e)
    v2_stars = log2_or_vec(stars_c2, stars_c1, suf_list)

    # V3: Herbal-A Mode 2 vs Mode 1
    ha_m1, ha_m2 = ward_k2_mode_split(ha_fol_sufs, suf_list)
    v3_ha = log2_or_vec(Counter(s for f in ha_m2 for s in ha_fol_sufs[f]), Counter(s for f in ha_m1 for s in ha_fol_sufs[f]), suf_list)

    # V4: Herbal-B Mode 2 vs Mode 1
    hb_m1, hb_m2 = ward_k2_mode_split(hb_fol_sufs, suf_list)
    v4_hb = log2_or_vec(Counter(s for f in hb_m2 for s in hb_fol_sufs[f]), Counter(s for f in hb_m1 for s in hb_fol_sufs[f]), suf_list)

    # V5: All Physical Diagram Labels (@L) vs Prose (@P)
    v5_lbl = log2_or_vec(lbl_sufs, prose_sufs, suf_list)

    vecs = {
        "V1_Zodiac_12m_Decl": v1_zod,
        "V2_Stars_Mode2_vs_1": v2_stars,
        "V3_HerbalA_Mode2_vs_1": v3_ha,
        "V4_HerbalB_Mode2_vs_1": v4_hb,
        "V5_Labels_vs_Prose": v5_lbl,
    }
    names = list(vecs.keys())
    pairwise = []
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            rv, pv = spearmanr(vecs[names[a]], vecs[names[b]])
            pairwise.append({
                "pair": f"{names[a]} <-> {names[b]}",
                "spearman_r": round(float(rv), 4),
                "p_value": float(f"{pv:.3e}"),
            })

    # PCA on standardized 5x18 matrix to measure 1-axis collapse (% variance explained by PC1)
    M = np.vstack([vecs[n] for n in names])
    Mz = (M - M.mean(axis=1, keepdims=True)) / np.where(M.std(axis=1, keepdims=True) > 1e-9, M.std(axis=1, keepdims=True), 1.0)
    _, sv, _ = np.linalg.svd(Mz, full_matrices=False)
    ev = (sv ** 2) / np.sum(sv ** 2)

    suf_table = []
    for j, sf in enumerate(suf_list):
        suf_table.append({
            "suffix": sf if sf else "BARE",
            "V1_zodiac_r": round(float(v1_zod[j]), 3),
            "V2_stars_log2_or": round(float(v2_stars[j]), 3),
            "V3_herbalA_log2_or": round(float(v3_ha[j]), 3),
            "V4_herbalB_log2_or": round(float(v4_hb[j]), 3),
            "V5_label_log2_or": round(float(v5_lbl[j]), 3),
        })
    suf_table.sort(key=lambda x: -x["V2_stars_log2_or"])

    print(f"  5-Domain x 18-Suffix PCA: PC1={100*ev[0]:.1f}% | PC2={100*ev[1]:.1f}% | PC1+PC2={100*(ev[0]+ev[1]):.1f}%")
    print("  Pairwise 18-Suffix Axis Alignments:")
    for row in pairwise:
        sig = "*" if row["p_value"] < 0.05 else " "
        print(f"   {sig} {row['pair']:46s}: r={row['spearman_r']:+.3f} (p={row['p_value']:.2e})")

    out = {
        "experiment": "Exp1020_1020Exp_Milestone_Right_Suffix_Dial_18_Zodiac_vs_Bifolium_Modes_Alignment",
        "pca_var_explained_pct": [round(float(100.0 * x), 1) for x in ev],
        "pairwise_alignments": pairwise,
        "suffix_18_coordinates": suf_table,
        "plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp1020_1020exp_milestone_right_suffix_dial_18_zodiac_vs_bifolium_modes_alignment.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    return out


if __name__ == "__main__":
    run_exp1020()
