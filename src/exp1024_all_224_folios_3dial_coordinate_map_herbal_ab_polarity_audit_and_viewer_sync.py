#!/usr/bin/env python3
"""
Exp1024 (Layer-4 Pivot — Full 224-Folio 3-Dial Coordinate Map & Exp1020 Herbal-A vs Herbal-B Polarity Audit):
1. Direct Polarity Audit of Exp1020's Herbal-A vs Herbal-B Mode Inversion (r = -0.505):
   Was r = -0.505 an artifact of Mode 1/2 label-sign orientation, or a genuinely distinct /
   orthogonal suffix axis? We re-orient BOTH Herbal-A and Herbal-B (plus Stars, Astro/Zodiac,
   Cosmo/Rosettes) using 3 canonical shared reference poles:
     Pole A: Canonical D1 = V:a / (V:a + V:e)
     Pole B: Global 224-folio Right-18 PC1 (Currier A <-> B axis)
     Pole C: Direct projection onto Stars Mode 2 - Mode 1
   and report exact r, |r|, angle (degrees), and per-suffix comparison!
2. Full 224-Folio 3-Dial Coordinate Map:
   Quantifies how cleanly the 7 codex sections separate on each dial's 2D PCA (Left-18, Center-6,
   Right-18) via Section R^2 (eta^2) on PC1 & PC2.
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


def log2_or_vec(c_pos: Counter, c_neg: Counter, suf_list: list[str]) -> np.ndarray:
    t1, t2 = sum(c_pos.values()), sum(c_neg.values())
    return np.array([
        math.log2(((c_pos[s] + 0.5) * (t2 - c_neg[s] + 0.5)) / ((t1 - c_pos[s] + 0.5) * (c_neg[s] + 0.5)))
        for s in suf_list
    ], dtype=float)


def ward_k2_raw(fol_sufs: dict[str, list[str]], suf_list: list[str]) -> tuple[set[str], set[str]]:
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
    return {f for f, lb in zip(fols, labs) if lb == 1}, {f for f, lb in zip(fols, labs) if lb == 2}


def d1_va_rate(sufs: list[str]) -> float:
    va = {"ar", "al", "am", "ain", "aiin", "a"}
    ve = {"edy", "ey", "eey", "ee", "e", "dy"}
    na = sum(1 for s in sufs if s in va)
    ne = sum(1 for s in sufs if s in ve)
    return na / max(1, na + ne)


def run_exp1024() -> dict:
    print("=== Exp1024 (Layer-4 Pivot): All 224-Folio 3-Dial Map & Herbal-A vs Herbal-B Polarity Audit ===")
    r1007 = json.loads((ROOT / "results/exp1007_top50_core_and_affix_distributional_paradigm_substitution_classes.json").read_text(encoding="utf-8"))
    r988 = json.loads((ROOT / "results/exp988_stars_25leaves_unified_mode_discrete_clusters_vs_continuous_gradient.json").read_text(encoding="utf-8"))
    stars_m1 = set(r988["k2_clusters"]["cluster_1_folios"])
    stars_m2 = set(r988["k2_clusters"]["cluster_2_folios"])

    stem_to_cls = {m: c["class_id"] for c in r1007["stem_paradigm_classes"] for m in c["members"]}
    cls_list = ["C1", "C2", "C3", "C4", "C5", "C6"]

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    pref_list = sorted(list(r1_set), key=lambda x: (x == "", x))
    suf_list = sorted(list(r3_set), key=lambda x: (x == "", x))
    p_idx = {p: i for i, p in enumerate(pref_list)}
    c_idx = {c: i for i, c in enumerate(cls_list)}
    s_idx = {s: i for i, s in enumerate(suf_list)}

    # Collect all 224 folios (prose + labels)
    fol_toks = defaultdict(list)
    fol_sec = {}
    fol_lang = {}
    ha_fol_sufs, hb_fol_sufs = defaultdict(list), defaultdict(list)
    stars_c1, stars_c2 = Counter(), Counter()

    for r in lines:
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        fol_sec[r.folio] = r.section
        fol_lang[r.folio] = r.language
        for w in ws:
            p, rem, s = strip_with_rings(w, r1_s, r3_s)
            pk = p if p in p_idx else ""
            ck = stem_to_cls.get(rem if rem else w, "RARE")
            sk = s if s in s_idx else ""
            fol_toks[r.folio].append((pk, ck, sk))
            if r.locus_class == "P":
                if r.section == "H" and r.language == "A":
                    ha_fol_sufs[r.folio].append(sk)
                elif r.section == "H" and r.language == "B":
                    hb_fol_sufs[r.folio].append(sk)
                elif r.section == "S":
                    if r.folio in stars_m1:
                        stars_c1[sk] += 1
                    elif r.folio in stars_m2:
                        stars_c2[sk] += 1

    fols = sorted(fol_toks.keys())
    n_f = len(fols)
    Xp = np.zeros((n_f, 18))
    Xc = np.zeros((n_f, 6))
    Xs = np.zeros((n_f, 18))
    for i, f in enumerate(fols):
        n = len(fol_toks[f])
        for p, c, s in fol_toks[f]:
            Xp[i, p_idx[p]] += 1.0 / n
            if c in c_idx:
                Xc[i, c_idx[c]] += 1.0 / n
            Xs[i, s_idx[s]] += 1.0 / n

    def pca_section_r2(mat: np.ndarray) -> tuple[dict, np.ndarray, np.ndarray]:
        mu = mat.mean(axis=0)
        sd = np.where(mat.std(axis=0) > 1e-9, mat.std(axis=0), 1.0)
        Z = (mat - mu) / sd
        U, sv, Vt = np.linalg.svd(Z, full_matrices=False)
        ev = (sv ** 2) / np.sum(sv ** 2)
        scores = U[:, :2] * sv[:2]
        sec_r2 = []
        for k in range(2):
            y = scores[:, k]
            tot = float(np.sum((y - y.mean()) ** 2))
            by_s = defaultdict(list)
            for f, v in zip(fols, y):
                by_s[fol_sec[f]].append(v)
            within = sum(float(np.sum((np.array(vs) - np.mean(vs)) ** 2)) for vs in by_s.values())
            sec_r2.append(round(100.0 * (1.0 - within / max(tot, 1e-12)), 1))
        return {
            "pc1_var_pct": round(float(100.0 * ev[0]), 1),
            "pc2_var_pct": round(float(100.0 * ev[1]), 1),
            "pc1_section_r2_pct": sec_r2[0],
            "pc2_section_r2_pct": sec_r2[1],
        }, scores, Vt[0]

    map_p, _, _ = pca_section_r2(Xp)
    map_c, _, _ = pca_section_r2(Xc)
    map_s, scores_s, right_pc1_loadings = pca_section_r2(Xs)

    # Orient right_pc1_loadings so Currier A > Currier B (i.e., Dry/V:a positive)
    curA_pc1 = np.mean([scores_s[i, 0] for i, f in enumerate(fols) if fol_lang[f] == "A"])
    curB_pc1 = np.mean([scores_s[i, 0] for i, f in enumerate(fols) if fol_lang[f] == "B"])
    if curA_pc1 < curB_pc1:
        right_pc1_loadings = -right_pc1_loadings
        scores_s[:, 0] = -scores_s[:, 0]

    # --- EXPLICIT POLARITY AUDIT OF EXP1020 HERBAL-A vs HERBAL-B (r = -0.505) ---
    v_stars = log2_or_vec(stars_c2, stars_c1, suf_list)  # Stars Mode 2 (V:a) vs Mode 1 (V:e)

    ha_c1, ha_c2 = ward_k2_raw(ha_fol_sufs, suf_list)
    hb_c1, hb_c2 = ward_k2_raw(hb_fol_sufs, suf_list)

    def orient_and_compare(c1_set, c2_set, fol_dict, name):
        s1 = [s for f in c1_set for s in fol_dict[f]]
        s2 = [s for f in c2_set for s in fol_dict[f]]
        d1_1, d1_2 = d1_va_rate(s1), d1_va_rate(s2)
        # Raw difference (c2 - c1)
        v_raw = log2_or_vec(Counter(s2), Counter(s1), suf_list)
        # Pole A: D1 = V:a / (V:a + V:e)
        sign_d1 = 1.0 if d1_2 >= d1_1 else -1.0
        v_d1 = sign_d1 * v_raw
        # Pole B: Global 224-folio Right-18 PC1 (Currier A Dry > Currier B Moist)
        f_idx = {f: i for i, f in enumerate(fols)}
        pc1_1 = float(np.mean([scores_s[f_idx[f], 0] for f in c1_set]))
        pc1_2 = float(np.mean([scores_s[f_idx[f], 0] for f in c2_set]))
        sign_pc1 = 1.0 if pc1_2 >= pc1_1 else -1.0
        v_pc1 = sign_pc1 * v_raw
        # Pole C: Direct projection onto Stars Mode 2 - Mode 1
        r_st, _ = spearmanr(v_raw, v_stars)
        sign_st = 1.0 if r_st >= 0 else -1.0
        v_st = sign_st * v_raw
        return {
            "name": name,
            "n_c1": len(c1_set), "n_c2": len(c2_set),
            "c1_d1_va_pct": round(100.0 * d1_1, 1), "c2_d1_va_pct": round(100.0 * d1_2, 1),
            "c1_pc1": round(pc1_1, 3), "c2_pc1": round(pc1_2, 3),
            "sign_d1": int(sign_d1), "sign_pc1": int(sign_pc1), "sign_stars": int(sign_st),
            "v_d1": v_d1, "v_pc1": v_pc1, "v_st": v_st,
        }

    ha_o = orient_and_compare(ha_c1, ha_c2, ha_fol_sufs, "Herbal_A")
    hb_o = orient_and_compare(hb_c1, hb_c2, hb_fol_sufs, "Herbal_B")

    r_d1, p_d1 = spearmanr(ha_o["v_d1"], hb_o["v_d1"])
    r_pc1, p_pc1 = spearmanr(ha_o["v_pc1"], hb_o["v_pc1"])
    r_st, p_st = spearmanr(ha_o["v_st"], hb_o["v_st"])

    # Also cosine & angle (degrees) between unit vectors under Pole B (Global PC1)
    cos_pc1 = float(np.dot(ha_o["v_pc1"], hb_o["v_pc1"]) / (np.linalg.norm(ha_o["v_pc1"]) * np.linalg.norm(hb_o["v_pc1"])))
    ang_pc1 = math.degrees(math.acos(max(-1.0, min(1.0, cos_pc1))))

    # Check Herbal-A & Herbal-B oriented by Global PC1 against Stars Mode 2-1
    r_ha_st, p_ha_st = spearmanr(ha_o["v_pc1"], v_stars)
    r_hb_st, p_hb_st = spearmanr(hb_o["v_pc1"], v_stars)

    # Verdict on Exp1020's r = -0.505
    verdict = (
        "POLARITY_FLIP_CONFIRMED_SAME_AXIS" if (r_pc1 > 0.35 and r_d1 > 0.35)
        else ("POLARITY_FLIP_ON_D1_BUT_DISTINCT_FROM_STARS" if r_d1 > 0.35 else "GENUINELY_DISTINCT_OR_INVERTED_AXES")
    )

    print(f"  All {n_f} Folios 3-Dial PCA Section R^2:")
    print(f"    Left-18  : PC1={map_p['pc1_var_pct']:.1f}% (Sec R2={map_p['pc1_section_r2_pct']:.1f}%) | PC2={map_p['pc2_var_pct']:.1f}% (Sec R2={map_p['pc2_section_r2_pct']:.1f}%)")
    print(f"    Center-6 : PC1={map_c['pc1_var_pct']:.1f}% (Sec R2={map_c['pc1_section_r2_pct']:.1f}%) | PC2={map_c['pc2_var_pct']:.1f}% (Sec R2={map_c['pc2_section_r2_pct']:.1f}%)")
    print(f"    Right-18 : PC1={map_s['pc1_var_pct']:.1f}% (Sec R2={map_s['pc1_section_r2_pct']:.1f}%) | PC2={map_s['pc2_var_pct']:.1f}% (Sec R2={map_s['pc2_section_r2_pct']:.1f}%)")
    print("  --- Exp1020 Herbal-A vs Herbal-B Polarity Audit ---")
    print(f"    Herbal-A (n={ha_o['n_c1']}/{ha_o['n_c2']}): D1 V:a={ha_o['c1_d1_va_pct']}% vs {ha_o['c2_d1_va_pct']}% | PC1={ha_o['c1_pc1']:+.2f} vs {ha_o['c2_pc1']:+.2f} | signs(D1,PC1,Stars)=({ha_o['sign_d1']},{ha_o['sign_pc1']},{ha_o['sign_stars']})")
    print(f"    Herbal-B (n={hb_o['n_c1']}/{hb_o['n_c2']}): D1 V:a={hb_o['c1_d1_va_pct']}% vs {hb_o['c2_d1_va_pct']}% | PC1={hb_o['c1_pc1']:+.2f} vs {hb_o['c2_pc1']:+.2f} | signs(D1,PC1,Stars)=({hb_o['sign_d1']},{hb_o['sign_pc1']},{hb_o['sign_stars']})")
    print(f"    HA <-> HB under Pole A (D1 V:a/(V:a+V:e))  : r={r_d1:+.3f} (p={p_d1:.3e})")
    print(f"    HA <-> HB under Pole B (Global 224f PC1)   : r={r_pc1:+.3f} (p={p_pc1:.3e}) | cos={cos_pc1:+.3f} (angle={ang_pc1:.1f} deg)")
    print(f"    HA <-> HB under Pole C (Stars projection)  : r={r_st:+.3f} (p={p_st:.3e})")
    print(f"    Under Global PC1: HA<->Stars r={r_ha_st:+.3f} (p={p_ha_st:.3f}) | HB<->Stars r={r_hb_st:+.3f} (p={p_hb_st:.3f})")
    print(f"    Verdict: {verdict}")

    # Per-suffix comparison under Pole B (Global PC1)
    suf_comp = [
        {
            "suffix": s if s else "BARE",
            "HA_pc1_log2_or": round(float(ha_o["v_pc1"][j]), 2),
            "HB_pc1_log2_or": round(float(hb_o["v_pc1"][j]), 2),
            "Stars_log2_or": round(float(v_stars[j]), 2),
        }
        for j, s in enumerate(suf_list)
    ]

    out = {
        "experiment": "Exp1024_All_224_Folios_3Dial_Coordinate_Map_and_HerbalAB_Polarity_Audit",
        "n_folios": n_f,
        "codex_224f_3dial_pca": {
            "Left_Prefix_18": map_p,
            "Center_Class_6": map_c,
            "Right_Suffix_18": map_s,
        },
        "exp1020_herbal_ab_polarity_audit": {
            "herbal_a_clusters": {k: ha_o[k] for k in ("n_c1", "n_c2", "c1_d1_va_pct", "c2_d1_va_pct", "c1_pc1", "c2_pc1", "sign_d1", "sign_pc1", "sign_stars")},
            "herbal_b_clusters": {k: hb_o[k] for k in ("n_c1", "n_c2", "c1_d1_va_pct", "c2_d1_va_pct", "c1_pc1", "c2_pc1", "sign_d1", "sign_pc1", "sign_stars")},
            "pole_A_D1_va_ve": {"r": round(float(r_d1), 4), "p": float(f"{p_d1:.3e}")},
            "pole_B_global_224f_PC1": {"r": round(float(r_pc1), 4), "p": float(f"{p_pc1:.3e}"), "cos": round(cos_pc1, 4), "angle_deg": round(ang_pc1, 1)},
            "pole_C_stars_proj": {"r": round(float(r_st), 4), "p": float(f"{p_st:.3e}")},
            "ha_vs_stars_under_pc1": {"r": round(float(r_ha_st), 4), "p": float(f"{p_ha_st:.3e}")},
            "hb_vs_stars_under_pc1": {"r": round(float(r_hb_st), 4), "p": float(f"{p_hb_st:.3e}")},
            "verdict": verdict,
            "suffix_18_comparison": suf_comp,
        },
        "plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp1024_all_224_folios_3dial_coordinate_map_herbal_ab_polarity_audit_and_viewer_sync.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    return out


if __name__ == "__main__":
    run_exp1024()
