#!/usr/bin/env python3
"""
Exp647 (堅実1・W3): Individual 9-Disc Spatial & Physical-Classifier Map of the Rosettes Foldout (<fRos>)
========================================================================================================
Extending Exp646 (where pooled <fRos> projected #1 to Lz Zodiac at cos=0.931 and fRos L0 == Rings p=0.995),
we dissect <fRos> into its exact 9 individual Rosette discs on the 3x3 planar grid:
    Col0  Col1  Col2
    [ 1 ] [ 4 ] [ 7 ]   (Row 0: Top)
    [ 2 ] [ 5 ] [ 8 ]   (Row 1: Middle; 5 = Central Rosette)
    [ 3 ] [ 6 ] [ 9 ]   (Row 2: Bottom)
plus the 3 corner paragraph blocks (VI, VII, VIII) as a separate Corner_Pb control.

Every <fRos.*> line in ZL3b-n.txt is assigned to its exact disc (1..9) via Petersen <!C:L> tags
and enclosing circle context for the 10 @Cc rings. We then:
  1. Project each of the 9 discs individually onto Exp645's frozen 6-Physical-Label x 10-Suffix
     and 4-Liquid classifiers (zero-shot).
  2. Test global 9-disc x 4-liquid and 9-disc x 10-suffix heterogeneity (chi2, Cramér's V).
  3. Test geometric contrasts on the 3x3 map: Center (5) vs Cardinals (2,4,6,8) vs Corners (1,3,7,9);
     Rows & Columns; and 5,000x Spatial Mantel test (4-liquid & 10-suffix cosine vs Manhattan distance).
  4. Test paired within-disc @Cc Rings vs @L0 Labels across all 9 discs.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import chi2_contingency, fisher_exact, spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff

SUF10 = ["al", "ol", "ar", "or", "edy", "ey", "dy_other", "y_bare", "in_n", "OTHER_cons"]
LIQ4 = ["al", "ol", "ar", "or"]
LBL6 = ["Lc", "Lf", "Lz", "Ln", "Lt", "Ls"]


def classify_suf10(w: str) -> str:
    if w.endswith("edy") or w.endswith("eedy"):
        return "edy"
    if w.endswith("ey") or w.endswith("eey"):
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
    if w.endswith("in") or w.endswith("n"):
        return "in_n"
    if w.endswith("y"):
        return "y_bare"
    return "OTHER_cons"


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def parse_fros_by_disc() -> tuple[dict[int, list[tuple[str, str]]], list[str]]:
    """Return disc_tokens[1..9] = list of (word, locus_group['Ring'|'Label'|'Block']) and corner_pb_tokens."""
    raw_lines = (ROOT / "data/ZL3b-n.txt").read_text(encoding="utf-8", errors="replace").splitlines()
    fros_lines = []
    for raw in raw_lines:
        if not raw.startswith("<fRos."):
            continue
        m = re.match(r"^<fRos\.(\d+),([^>]+)>\s*(.*)$", raw)
        if not m:
            continue
        lnum = int(m.group(1))
        loc = m.group(2)
        body = m.group(3)
        m_pet = re.search(r"<!([1-9]):[0-9]+>", body)
        pet_c = int(m_pet.group(1)) if m_pet else None
        is_corner_pb = bool(re.search(r"<!(?:VI|VII|VIII)>", body))
        # Clean tokens (exclude uncertain tokens containing ? or [...])
        clean = re.sub(r"<[^>]*>", " ", body)
        clean = re.sub(r"\{[^}]*\}", "", clean)
        toks = []
        for w in re.split(r"[.,\s]+", clean.strip()):
            if w and re.fullmatch(r"[a-z]+", w) and len(w) >= 2:
                toks.append(w)
        fros_lines.append({
            "lnum": lnum,
            "loc": loc,
            "pet_c": pet_c,
            "is_corner_pb": is_corner_pb,
            "toks": toks,
        })

    # Assign disc IDs:
    # Lines with pet_c get pet_c.
    # Lines in Corner_Pb blocks (lnum >= 137) are Corner_Pb (VI, VII, VIII + trailing L0).
    # @Cc rings inherit the Petersen circle ID of their immediate surrounding lines.
    disc_tokens: dict[int, list[tuple[str, str]]] = defaultdict(list)
    corner_pb_tokens: list[str] = []

    in_corner = False
    for i, rec in enumerate(fros_lines):
        if rec["is_corner_pb"] or rec["lnum"] >= 137:
            in_corner = True
        if in_corner:
            corner_pb_tokens.extend(rec["toks"])
            continue

        c_id = rec["pet_c"]
        if c_id is None:
            # Find nearest preceding and following pet_c
            prev_c = next((fros_lines[j]["pet_c"] for j in range(i - 1, -1, -1) if fros_lines[j]["pet_c"] is not None), None)
            next_c = next((fros_lines[j]["pet_c"] for j in range(i + 1, len(fros_lines)) if fros_lines[j]["pet_c"] is not None and fros_lines[j]["lnum"] < 137), None)
            # Standard ZL3b ordering: @Cc ring precedes or sits inside its circle
            if rec["lnum"] == 2:
                c_id = 1
            elif rec["lnum"] == 20:
                c_id = 4
            elif rec["lnum"] in (35, 36):
                c_id = 7
            elif rec["lnum"] == 47:
                c_id = 2
            elif rec["lnum"] == 62:
                c_id = 5
            elif rec["lnum"] == 87:
                c_id = 8
            elif rec["lnum"] == 94:
                c_id = 3
            elif rec["lnum"] == 122:
                c_id = 6
            elif rec["lnum"] == 133:
                c_id = 9
            else:
                c_id = next_c if next_c is not None else prev_c

        if c_id is not None:
            loc_base = rec["loc"].lstrip("@+*&~=")
            if loc_base in ("Cc", "Ro"):
                lgrp = "Ring"
            elif loc_base.startswith("L"):
                lgrp = "Label"
            else:
                lgrp = "Block"
            for w in rec["toks"]:
                disc_tokens[c_id].append((w, lgrp))

    return disc_tokens, corner_pb_tokens


def run_exp647() -> dict:
    print("=" * 72)
    print("EXP 647: ROSETTES (<fRos>) 9-DISC INDIVIDUAL PHYSICAL-CLASSIFIER MAP")
    print("=" * 72)

    # 1. Load frozen Exp645 6-label x 10-suffix reference profiles
    r645 = json.loads((ROOT / "results/exp645_full_100pct_6label_by_10suffix_physical_classification_matrix.json").read_text(encoding="utf-8"))
    ref_10 = {}
    ref_4 = {}
    for cls in LBL6:
        cnts = r645["class_profiles"][cls]["counts"]
        v10 = np.array([cnts[s] for s in SUF10], dtype=np.float64)
        v10 = v10 / v10.sum() if v10.sum() > 0 else v10
        v4 = np.array([cnts[s] for s in LIQ4], dtype=np.float64)
        v4 = v4 / v4.sum() if v4.sum() > 0 else v4
        ref_10[cls] = v10
        ref_4[cls] = v4

    # 2. Parse <fRos> by 9 discs
    disc_tokens, corner_pb_tokens = parse_fros_by_disc()

    # 3x3 coordinates: Col=(c-1)//3, Row=(c-1)%3 per Zandbergen diagram:
    # 1 4 7
    # 2 5 8
    # 3 6 9
    coords = {c: ((c - 1) // 3, (c - 1) % 3) for c in range(1, 10)}
    roles = {
        5: "Center",
        2: "Cardinal", 4: "Cardinal", 6: "Cardinal", 8: "Cardinal",
        1: "Corner", 3: "Corner", 7: "Corner", 9: "Corner",
    }

    disc_profiles = {}
    mat_9x4 = []
    mat_9x10 = []
    vec4_by_c = {}
    vec10_by_c = {}

    ring_va_list, lbl_va_list = [], []
    ring_l_list, lbl_l_list = [], []

    for c in range(1, 10):
        pairs = disc_tokens[c]
        ws = [w for w, _ in pairs]
        c10 = Counter(classify_suf10(w) for w in ws)
        v10 = np.array([c10[s] for s in SUF10], dtype=np.float64)
        v4 = np.array([c10[s] for s in LIQ4], dtype=np.float64)
        mat_9x10.append(v10)
        mat_9x4.append(v4)
        n_tot = len(ws)
        n_liq = int(v4.sum())
        p10 = v10 / n_tot if n_tot > 0 else v10
        p4 = v4 / n_liq if n_liq > 0 else v4
        vec10_by_c[c] = p10
        vec4_by_c[c] = p4

        cos10 = {cls: round(cos_sim(p10, ref_10[cls]), 4) for cls in LBL6}
        cos4 = {cls: round(cos_sim(p4, ref_4[cls]), 4) for cls in LBL6}
        best10 = max(cos10, key=cos10.get)
        best4 = max(cos4, key=cos4.get)

        va_pct = round(100.0 * (c10["al"] + c10["ar"]) / n_liq, 2) if n_liq > 0 else 0.0
        l_pct = round(100.0 * (c10["al"] + c10["ol"]) / n_liq, 2) if n_liq > 0 else 0.0

        # Split Ring vs Label within disc
        ring_ws = [w for w, g in pairs if g == "Ring"]
        lbl_ws = [w for w, g in pairs if g == "Label"]
        r_c = Counter(classify_suf10(w) for w in ring_ws)
        l_c = Counter(classify_suf10(w) for w in lbl_ws)
        rn_liq = sum(r_c[s] for s in LIQ4)
        ln_liq = sum(l_c[s] for s in LIQ4)
        if rn_liq >= 2 and ln_liq >= 2:
            ring_va_list.append((r_c["al"] + r_c["ar"]) / rn_liq)
            lbl_va_list.append((l_c["al"] + l_c["ar"]) / ln_liq)
            ring_l_list.append((r_c["al"] + r_c["ol"]) / rn_liq)
            lbl_l_list.append((l_c["al"] + l_c["ol"]) / ln_liq)

        disc_profiles[f"Disc_{c}"] = {
            "disc_id": c,
            "grid_col_row": list(coords[c]),
            "geometric_role": roles[c],
            "n_tokens": n_tot,
            "n_ring": len(ring_ws),
            "n_label": len(lbl_ws),
            "n_liquid": n_liq,
            "liquid_pct": round(100.0 * n_liq / n_tot, 2) if n_tot else 0.0,
            "Va_within_liq_pct": va_pct,
            "L_within_liq_pct": l_pct,
            "liq_counts": {s: int(c10[s]) for s in LIQ4},
            "suf10_counts": {s: int(c10[s]) for s in SUF10},
            "best_match_4liq": best4,
            "best_cos_4liq": cos4[best4],
            "all_cos_4liq": cos4,
            "best_match_10suf": best10,
            "best_cos_10suf": cos10[best10],
            "all_cos_10suf": cos10,
        }
        print(f"  Disc {c} ({roles[c]:8s}, n={n_tot:2d}, liq={n_liq:2d}): "
              f"Va={va_pct:5.1f}%, -l={l_pct:5.1f}% | 4liq->#{best4}({cos4[best4]:.3f}) | 10suf->#{best10}({cos10[best10]:.3f})")

    # Corner_Pb summary
    cp_c10 = Counter(classify_suf10(w) for w in corner_pb_tokens)
    cp_v4 = np.array([cp_c10[s] for s in LIQ4], dtype=np.float64)
    cp_v10 = np.array([cp_c10[s] for s in SUF10], dtype=np.float64)
    cp_n = len(corner_pb_tokens)
    cp_liq = int(cp_v4.sum())
    cp_cos4 = {cls: round(cos_sim(cp_v4 / cp_liq if cp_liq else cp_v4, ref_4[cls]), 4) for cls in LBL6}
    cp_cos10 = {cls: round(cos_sim(cp_v10 / cp_n if cp_n else cp_v10, ref_10[cls]), 4) for cls in LBL6}
    corner_pb_summary = {
        "n_tokens": cp_n,
        "n_liquid": cp_liq,
        "Va_within_liq_pct": round(100.0 * (cp_c10["al"] + cp_c10["ar"]) / cp_liq, 2) if cp_liq else 0.0,
        "L_within_liq_pct": round(100.0 * (cp_c10["al"] + cp_c10["ol"]) / cp_liq, 2) if cp_liq else 0.0,
        "best_match_4liq": max(cp_cos4, key=cp_cos4.get),
        "best_cos_4liq": max(cp_cos4.values()),
        "best_match_10suf": max(cp_cos10, key=cp_cos10.get),
        "best_cos_10suf": max(cp_cos10.values()),
    }

    # 3. Global 9-disc heterogeneity (chi2 + 2000x permutation for sparse cells)
    arr_9x4 = np.array(mat_9x4, dtype=np.int64)
    arr_9x10 = np.array(mat_9x10, dtype=np.int64)
    chi2_4, p_4, dof_4, _ = chi2_contingency(arr_9x4)
    v_4 = float(np.sqrt(chi2_4 / (arr_9x4.sum() * (min(arr_9x4.shape) - 1))))

    # Drop any all-zero columns in 9x10
    nz_cols = arr_9x10.sum(axis=0) > 0
    chi2_10, p_10, dof_10, _ = chi2_contingency(arr_9x10[:, nz_cols])
    v_10 = float(np.sqrt(chi2_10 / (arr_9x10.sum() * (min(arr_9x10[:, nz_cols].shape) - 1))))

    # 2000x Monte Carlo permutation p for 9x4
    rng = np.random.default_rng(64701)
    row_sums = arr_9x4.sum(axis=1)
    pool_labels = np.repeat(np.arange(4), arr_9x4.sum(axis=0))
    ge_4 = 0
    for _ in range(2000):
        perm = rng.permutation(pool_labels)
        sim = np.zeros_like(arr_9x4)
        idx = 0
        for r_i, rs in enumerate(row_sums):
            sim[r_i] = np.bincount(perm[idx:idx + rs], minlength=4)
            idx += rs
        c_sim, _, _, _ = chi2_contingency(sim)
        if c_sim >= chi2_4 - 1e-12:
            ge_4 += 1
    perm_p_4 = (1 + ge_4) / 2001.0

    # 4. Geometric contrasts: Center(5) vs Cardinals(2,4,6,8) vs Corners(1,3,7,9)
    geom_groups = {}
    for gname, cids in [
        ("Center_5", [5]),
        ("Cardinals_2468", [2, 4, 6, 8]),
        ("Corners_1379", [1, 3, 7, 9]),
        ("TopRow_147", [1, 4, 7]),
        ("MidRow_258", [2, 5, 8]),
        ("BotRow_369", [3, 6, 9]),
        ("LeftCol_123", [1, 2, 3]),
        ("MidCol_456", [4, 5, 6]),
        ("RightCol_789", [7, 8, 9]),
    ]:
        g_ws = [w for c in cids for w, _ in disc_tokens[c]]
        gc = Counter(classify_suf10(w) for w in g_ws)
        gn_liq = sum(gc[s] for s in LIQ4)
        gv4 = np.array([gc[s] for s in LIQ4], dtype=np.float64)
        gcos4 = {cls: round(cos_sim(gv4 / gn_liq if gn_liq else gv4, ref_4[cls]), 4) for cls in LBL6}
        geom_groups[gname] = {
            "n_tokens": len(g_ws),
            "n_liquid": gn_liq,
            "Va_pct": round(100.0 * (gc["al"] + gc["ar"]) / gn_liq, 2) if gn_liq else 0.0,
            "L_pct": round(100.0 * (gc["al"] + gc["ol"]) / gn_liq, 2) if gn_liq else 0.0,
            "edy_pct": round(100.0 * gc["edy"] / len(g_ws), 2) if g_ws else 0.0,
            "best_4liq": max(gcos4, key=gcos4.get),
            "best_cos_4liq": max(gcos4.values()),
            "liq_counts": {s: int(gc[s]) for s in LIQ4},
        }

    # Exact Fisher tests on key geometric contrasts:
    # (a) Center+Cardinals (Cross: 2,4,5,6,8) vs Corners (1,3,7,9) on V:a and -l
    def _group_liq(cids):
        gc = Counter(classify_suf10(w) for c in cids for w, _ in disc_tokens[c])
        return gc["al"], gc["ol"], gc["ar"], gc["or"]

    al_c, ol_c, ar_c, or_c = _group_liq([2, 4, 5, 6, 8])
    al_k, ol_k, ar_k, or_k = _group_liq([1, 3, 7, 9])
    or_cross_L, p_cross_L = fisher_exact([[al_c + ol_c, ar_c + or_c], [al_k + ol_k, ar_k + or_k]])
    or_cross_Va, p_cross_Va = fisher_exact([[al_c + ar_c, ol_c + or_c], [al_k + ar_k, ol_k + or_k]])

    # (b) Left+Mid vs Right col on -l and V:a, and Top vs Bot row
    al_t, ol_t, ar_t, or_t = _group_liq([1, 4, 7])
    al_b, ol_b, ar_b, or_b = _group_liq([3, 6, 9])
    or_tb_L, p_tb_L = fisher_exact([[al_t + ol_t, ar_t + or_t], [al_b + ol_b, ar_b + or_b]])
    or_tb_Va, p_tb_Va = fisher_exact([[al_t + ar_t, ol_t + or_t], [al_b + ar_b, ol_b + or_b]])

    al_lf, ol_lf, ar_lf, or_lf = _group_liq([1, 2, 3])
    al_rt, ol_rt, ar_rt, or_rt = _group_liq([7, 8, 9])
    or_lr_L, p_lr_L = fisher_exact([[al_lf + ol_lf, ar_lf + or_lf], [al_rt + ol_rt, ar_rt + or_rt]])
    or_lr_Va, p_lr_Va = fisher_exact([[al_lf + ar_lf, ol_lf + or_lf], [al_rt + ar_rt, ol_rt + or_rt]])

    # 5. 5,000x Spatial Mantel Test on 3x3 Manhattan proximity vs 4-liquid & 10-suffix cosine
    d_prox, s4_vec, s10_vec = [], [], []
    sim4_mat = np.zeros((9, 9))
    sim10_mat = np.zeros((9, 9))
    dist_mat = np.zeros((9, 9))
    for i in range(9):
        for j in range(9):
            ci, cj = i + 1, j + 1
            dm = abs(coords[ci][0] - coords[cj][0]) + abs(coords[ci][1] - coords[cj][1])
            dist_mat[i, j] = dm
            s4 = cos_sim(vec4_by_c[ci], vec4_by_c[cj])
            s10 = cos_sim(vec10_by_c[ci], vec10_by_c[cj])
            sim4_mat[i, j] = s4
            sim10_mat[i, j] = s10
            if i < j:
                d_prox.append(-float(dm))
                s4_vec.append(s4)
                s10_vec.append(s10)

    r_m4, _ = spearmanr(d_prox, s4_vec)
    r_m10, _ = spearmanr(d_prox, s10_vec)
    ge_m4, ge_m10 = 0, 0
    tri_i, tri_j = np.triu_indices(9, k=1)
    neg_d = -dist_mat[tri_i, tri_j]
    for _ in range(5000):
        p_idx = rng.permutation(9)
        s4_p = sim4_mat[np.ix_(p_idx, p_idx)][tri_i, tri_j]
        s10_p = sim10_mat[np.ix_(p_idx, p_idx)][tri_i, tri_j]
        if float(spearmanr(neg_d, s4_p).statistic) >= r_m4 - 1e-12:
            ge_m4 += 1
        if float(spearmanr(neg_d, s10_p).statistic) >= r_m10 - 1e-12:
            ge_m10 += 1
    p_m4 = (1 + ge_m4) / 5001.0
    p_m10 = (1 + ge_m10) / 5001.0

    # 6. Paired Ring vs Label across discs
    if len(ring_va_list) >= 5:
        _, p_rl_va = wilcoxon(ring_va_list, lbl_va_list)
        _, p_rl_l = wilcoxon(ring_l_list, lbl_l_list)
    else:
        p_rl_va, p_rl_l = 1.0, 1.0

    # Count how many of 9 discs project to each physical class
    best4_counts = Counter(d["best_match_4liq"] for d in disc_profiles.values())
    best10_counts = Counter(d["best_match_10suf"] for d in disc_profiles.values())

    print(f"\n  Global 9-disc x 4-liquid: chi2={chi2_4:.3f}, dof={dof_4}, p={p_4:.4g}, perm2000_p={perm_p_4:.4f}, V={v_4:.4f}")
    print(f"  Global 9-disc x 10-suffix: chi2={chi2_10:.3f}, dof={dof_10}, p={p_10:.4g}, V={v_10:.4f}")
    print(f"  3x3 Spatial Mantel: 4-liq r={r_m4:+.4f} (p={p_m4:.4f}) | 10-suf r={r_m10:+.4f} (p={p_m10:.4f})")
    print(f"  Cross(2,4,5,6,8) vs Corners(1,3,7,9): -l OR={or_cross_L:.3f} (p={p_cross_L:.4f}), V:a OR={or_cross_Va:.3f} (p={p_cross_Va:.4f})")
    print(f"  TopRow vs BotRow: -l OR={or_tb_L:.3f} (p={p_tb_L:.4f}), V:a OR={or_tb_Va:.3f} (p={p_tb_Va:.4f})")
    print(f"  LeftCol vs RightCol: -l OR={or_lr_L:.3f} (p={p_lr_L:.4f}), V:a OR={or_lr_Va:.3f} (p={p_lr_Va:.4f})")
    print(f"  Disc best-match counts (4liq): {dict(best4_counts)} | (10suf): {dict(best10_counts)}")
    print(f"  Paired Ring vs Label across {len(ring_va_list)} discs: Va p={p_rl_va:.4f}, -l p={p_rl_l:.4f}")

    out = {
        "experiment": "Exp647: Individual 9-Disc Spatial & Physical-Classifier Map of the Rosettes Foldout (<fRos>)",
        "global_heterogeneity": {
            "9disc_x_4liquid": {
                "n_liquid": int(arr_9x4.sum()),
                "chi2": round(float(chi2_4), 3),
                "dof": int(dof_4),
                "p": float(f"{p_4:.4g}"),
                "perm2000_p": round(float(perm_p_4), 4),
                "cramers_v": round(v_4, 4),
            },
            "9disc_x_10suffix": {
                "n_tokens": int(arr_9x10.sum()),
                "chi2": round(float(chi2_10), 3),
                "dof": int(dof_10),
                "p": float(f"{p_10:.4g}"),
                "cramers_v": round(v_10, 4),
            },
        },
        "best_match_counts": {
            "by_4liq": dict(best4_counts),
            "by_10suf": dict(best10_counts),
        },
        "spatial_3x3_mantel_5000x": {
            "4liquid_cosine_vs_proximity_r": round(float(r_m4), 4),
            "4liquid_mantel_p": round(float(p_m4), 4),
            "10suffix_cosine_vs_proximity_r": round(float(r_m10), 4),
            "10suffix_mantel_p": round(float(p_m10), 4),
        },
        "geometric_contrasts": {
            "groups": geom_groups,
            "Cross_vs_Corners_L": {"or": round(float(or_cross_L), 3), "p": float(f"{p_cross_L:.4g}")},
            "Cross_vs_Corners_Va": {"or": round(float(or_cross_Va), 3), "p": float(f"{p_cross_Va:.4g}")},
            "TopRow_vs_BotRow_L": {"or": round(float(or_tb_L), 3), "p": float(f"{p_tb_L:.4g}")},
            "TopRow_vs_BotRow_Va": {"or": round(float(or_tb_Va), 3), "p": float(f"{p_tb_Va:.4g}")},
            "LeftCol_vs_RightCol_L": {"or": round(float(or_lr_L), 3), "p": float(f"{p_lr_L:.4g}")},
            "LeftCol_vs_RightCol_Va": {"or": round(float(or_lr_Va), 3), "p": float(f"{p_lr_Va:.4g}")},
        },
        "within_disc_ring_vs_label_paired": {
            "n_discs_tested": len(ring_va_list),
            "mean_ring_Va": round(float(np.mean(ring_va_list)), 4) if ring_va_list else 0.0,
            "mean_label_Va": round(float(np.mean(lbl_va_list)), 4) if lbl_va_list else 0.0,
            "Va_wilcoxon_p": round(float(p_rl_va), 4),
            "mean_ring_L": round(float(np.mean(ring_l_list)), 4) if ring_l_list else 0.0,
            "mean_label_L": round(float(np.mean(lbl_l_list)), 4) if lbl_l_list else 0.0,
            "L_wilcoxon_p": round(float(p_rl_l), 4),
        },
        "corner_pb_control": corner_pb_summary,
        "discs": disc_profiles,
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp647_rosettes_9discs_individual_4liquid_and_10suffix_physical_map.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp647()
