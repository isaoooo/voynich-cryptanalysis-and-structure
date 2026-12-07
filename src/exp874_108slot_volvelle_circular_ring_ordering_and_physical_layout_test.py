#!/usr/bin/env python3
"""
Exp874 (Core Bet — Track A + Track B): Physical Circular Ordering Audit of
Ring 1 (18 Prefixes) & Ring 3 (18 Suffixes) on the 108-Slot Volvelle
=============================================================================
Can we reconstruct the PHYSICAL CIRCULAR LAYOUT (angular adjacency around the
parchment wheel) of Ring 1 (18 slots) and Ring 3 (18 slots) purely from text
transitions, and test whether the reconstructed mechanical circle aligns with
Track A's Label-vs-Prose sector specialization (Exp870)?

Tests:
  1. Blind Odd-Quire vs Even-Quire Circular Spectral Embedding of Ring 1 (18)
     and Ring 3 (18) from the 18x18 R3(t)->R1(t+1) seam PMI matrix: compute
     pairwise angular distance correlation (Mantel r + 1,000x permutation p).
  2. Cross-Signal Wheel-Arc Clustering (Track B Seam Circle vs Track A Label
     vs Prose Sectors from Exp870): do Label-Specialized slots and
     Prose-Specialized slots occupy CONTIGUOUS PHYSICAL ARCS on the mechanical
     seam circle? Quantified via mean resultant vector length R (Rayleigh/perm
     p over 2,000 random ring permutations) and Circular-Linear correlation with
     Exp870 log-odds & Exp851 within-line position!
Zero historical plaintext words are claimed.
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)


def build_seam_pmi_matrix(
    lines_triples: list[list[tuple[str, str, str]]],
    r3_list: list[str],
    r1_list: list[str],
) -> np.ndarray:
    r3_idx = {s: i for i, s in enumerate(r3_list)}
    r1_idx = {p: i for i, p in enumerate(r1_list)}
    cnt = np.ones((len(r3_list), len(r1_list)), dtype=float) * 0.5  # Laplace smooth
    for ts in lines_triples:
        for j in range(len(ts) - 1):
            s = ts[j][2]
            p = ts[j + 1][0]
            if s in r3_idx and p in r1_idx:
                cnt[r3_idx[s], r1_idx[p]] += 1.0
    tot = cnt.sum()
    p_xy = cnt / tot
    p_x = p_xy.sum(axis=1, keepdims=True)
    p_y = p_xy.sum(axis=0, keepdims=True)
    pmi = np.log2(p_xy / (p_x * p_y + 1e-12) + 1e-12)
    return pmi


def circular_angles_from_svd(M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """2D SVD angular coordinates for rows (R3) and cols (R1)."""
    M_c = M - M.mean(axis=0, keepdims=True) - M.mean(axis=1, keepdims=True) + M.mean()
    U, S, Vt = np.linalg.svd(M_c, full_matrices=False)
    ang_r3 = np.arctan2(U[:, 1], U[:, 0])  # [-pi, pi]
    ang_r1 = np.arctan2(Vt[1, :], Vt[0, :])
    return ang_r3, ang_r1


def angular_dist_vec(angles: np.ndarray) -> np.ndarray:
    n = len(angles)
    out = []
    for i in range(n):
        for j in range(i + 1, n):
            d = abs(angles[i] - angles[j])
            d = min(d, 2.0 * math.pi - d)
            out.append(d)
    return np.array(out)


def mantel_angular(a1: np.ndarray, a2: np.ndarray, rng: np.random.Generator, n_perm: int = 1000) -> tuple[float, float]:
    v1 = angular_dist_vec(a1)
    v2 = angular_dist_vec(a2)
    obs = float(spearmanr(v1, v2).statistic)
    ge = 0
    for _ in range(n_perm):
        perm = rng.permutation(len(a2))
        vp = angular_dist_vec(a2[perm])
        if float(spearmanr(v1, vp).statistic) >= obs:
            ge += 1
    return obs, (ge + 1) / (n_perm + 1)


def circular_linear_r2(angles: np.ndarray, y: np.ndarray) -> float:
    """Mardia circular-linear R^2 predicting linear y from (cos(theta), sin(theta))."""
    X = np.column_stack([np.ones(len(angles)), np.cos(angles), np.sin(angles)])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    yhat = X @ beta
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return max(0.0, 1.0 - ss_res / max(ss_tot, 1e-12))


def arc_separation_score(angles: np.ndarray, lab_mask: np.ndarray, prs_mask: np.ndarray) -> float:
    """Angular distance between circular mean of Label-Specialized vs Prose-Specialized slots."""
    if lab_mask.sum() == 0 or prs_mask.sum() == 0:
        return 0.0
    m_l = math.atan2(float(np.mean(np.sin(angles[lab_mask]))), float(np.mean(np.cos(angles[lab_mask]))))
    m_p = math.atan2(float(np.mean(np.sin(angles[prs_mask]))), float(np.mean(np.cos(angles[prs_mask]))))
    d = abs(m_l - m_p)
    d = min(d, 2.0 * math.pi - d)
    # Multiply by mean resultant lengths so diffuse clusters cannot score high
    R_l = math.hypot(float(np.mean(np.sin(angles[lab_mask]))), float(np.mean(np.cos(angles[lab_mask]))))
    R_p = math.hypot(float(np.mean(np.sin(angles[prs_mask]))), float(np.mean(np.cos(angles[prs_mask]))))
    return (d / math.pi) * 0.5 * (R_l + R_p)


def run_exp874() -> dict:
    print("=== Exp874 (Core Bet — Track A+B): Physical Circular Ordering of R1 (18) & R3 (18) ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_ws = [t.word for r in lines for t in r.tokens]
    r1_set, r2_set, r3_set, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    r1_list = sorted(r1_set)
    r3_list = sorted(r3_set)

    # Split prose lines into Odd vs Even quires
    odd_lines, evn_lines, all_lines = [], [], []
    for r in lines:
        if r.locus_class != "P" or not r.tokens:
            continue
        ts = [strip_with_rings(t.word, r1_s, r3_s) for t in r.tokens]
        all_lines.append(ts)
        q_num = (ord(r.quire[0]) - ord("A") + 1) if r.quire and r.quire[0].isalpha() else 0
        if q_num % 2 == 1:
            odd_lines.append(ts)
        elif q_num > 0:
            evn_lines.append(ts)

    M_odd = build_seam_pmi_matrix(odd_lines, r3_list, r1_list)
    M_evn = build_seam_pmi_matrix(evn_lines, r3_list, r1_list)
    M_all = build_seam_pmi_matrix(all_lines, r3_list, r1_list)

    ang_r3_odd, ang_r1_odd = circular_angles_from_svd(M_odd)
    ang_r3_evn, ang_r1_evn = circular_angles_from_svd(M_evn)
    ang_r3_all, ang_r1_all = circular_angles_from_svd(M_all)

    rng = np.random.default_rng(874)
    r1_oe_r, r1_oe_p = mantel_angular(ang_r1_odd, ang_r1_evn, rng, n_perm=1000)
    r3_oe_r, r3_oe_p = mantel_angular(ang_r3_odd, ang_r3_evn, rng, n_perm=1000)
    print(f"  Blind Odd->Even Circular Angle Mantel: R1 r={r1_oe_r:+.4f} (p={r1_oe_p:.4f}) | R3 r={r3_oe_r:+.4f} (p={r3_oe_p:.4f})")

    # Load Exp870 Label-vs-Prose sectors and compute mean within-line position per slot
    r870 = json.loads(
        (ROOT / "results/exp870_870exp_milestone_label_vs_prose_108slot_sector_specialization.json").read_text(encoding="utf-8")
    )

    # Mean line position per R1 / R3 slot
    pos_r1 = {p: [] for p in r1_list}
    pos_r3 = {s: [] for s in r3_list}
    for ts in all_lines:
        n = len(ts)
        if n < 2:
            continue
        for j, (p, _, s) in enumerate(ts):
            pos = j / (n - 1)
            if p in pos_r1:
                pos_r1[p].append(pos)
            if s in pos_r3:
                pos_r3[s].append(pos)

    ring_audit = {}
    for rname, rkey_870, slots, angs, oe_r, oe_p, pos_d in [
        ("R1_Prefix_18", "R1_Prefix_18", r1_list, ang_r1_all, r1_oe_r, r1_oe_p, pos_r1),
        ("R3_Suffix_18", "R3_Suffix_18", r3_list, ang_r3_all, r3_oe_r, r3_oe_p, pos_r3),
    ]:
        s_map = {("" if x["slot"] == "<EMPTY>" else x["slot"]): x for x in r870["rings"][rkey_870]["all_slots"]}
        log_ors = np.array([math.log(max(s_map[s]["odds_ratio"], 0.01)) for s in slots])
        lab_mask = np.array([s_map[s]["sector"] == "LABEL_SPECIALIZED" for s in slots])
        prs_mask = np.array([s_map[s]["sector"] == "PROSE_SPECIALIZED" for s in slots])
        mean_pos = np.array([float(np.mean(pos_d[s])) if pos_d[s] else 0.5 for s in slots])

        r2_lor = circular_linear_r2(angs, log_ors)
        r2_pos = circular_linear_r2(angs, mean_pos)
        arc_obs = arc_separation_score(angs, lab_mask, prs_mask)

        ge_lor, ge_pos, ge_arc = 0, 0, 0
        n_p = 2000
        for _ in range(n_p):
            perm = rng.permutation(len(slots))
            if circular_linear_r2(angs, log_ors[perm]) >= r2_lor:
                ge_lor += 1
            if circular_linear_r2(angs, mean_pos[perm]) >= r2_pos:
                ge_pos += 1
            if arc_separation_score(angs, lab_mask[perm], prs_mask[perm]) >= arc_obs:
                ge_arc += 1

        p_lor = (ge_lor + 1) / (n_p + 1)
        p_pos = (ge_pos + 1) / (n_p + 1)
        p_arc = (ge_arc + 1) / (n_p + 1)

        order_idx = np.argsort(angs)
        ordered_ring = [
            {
                "slot": slots[i] if slots[i] != "" else "<EMPTY>",
                "angle_deg": round(math.degrees(float(angs[i])) % 360.0, 1),
                "sector": s_map[slots[i]]["sector"],
                "log_or_lab_vs_prs": round(float(log_ors[i]), 3),
                "mean_line_pos": round(float(mean_pos[i]), 3),
            }
            for i in order_idx
        ]

        ring_audit[rname] = {
            "odd_even_mantel_r": round(oe_r, 4),
            "odd_even_mantel_p": round(oe_p, 4),
            "circ_lin_r2_label_log_or": round(r2_lor, 4),
            "circ_lin_p_label_log_or": round(p_lor, 4),
            "circ_lin_r2_line_pos": round(r2_pos, 4),
            "circ_lin_p_line_pos": round(p_pos, 4),
            "label_vs_prose_arc_sep": round(arc_obs, 4),
            "label_vs_prose_arc_p": round(p_arc, 4),
            "reconstructed_circular_order": ordered_ring,
        }
        print(
            f"  [{rname}] O->E Mantel r={oe_r:+.3f} (p={oe_p:.4f}) | "
            f"Circ-Lin R2(LabOR)={r2_lor:.3f} (p={p_lor:.4f}) | "
            f"R2(LinePos)={r2_pos:.3f} (p={p_pos:.4f}) | ArcSep={arc_obs:.3f} (p={p_arc:.4f})"
        )

    out = {
        "experiment": "Exp874_108Slot_Volvelle_Circular_Ring_Ordering_and_Physical_Layout_Test",
        "rings": ring_audit,
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp874_108slot_volvelle_circular_ring_ordering_and_physical_layout_test.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp874()
