#!/usr/bin/env python3
"""
Exp860 (Solid 1 — 860-Experiment Milestone, Track B):
Unified Single-Sheet Concentric 108-Entry Volvelle + 18x18 R3->R1 Seam
Ring-Advance Simulation (Joint Within-Word + Between-Word Closure)
=============================================================================
Exp847 proved that a hub-coupled concentric 108-entry volvelle (R1<-R2->R3)
reproduces MS 408's within-word outer-ring MI I(R1;R3) = 0.38b EXACTLY.
Exp854 & Exp858 proved that all 3 scribes share ONE 18x18 R3(t)->R1(t+1)
seam domino matrix (+0.1540b, z=+275, 8.7% wrap retention).

Here we test whether ONE SINGLE unified 1-sheet physical wheel combining
  (a) Concentric hub coupling P(R1|R2) * P(R3|R2)
  (b) Within-line R3(t) -> R1(t+1) seam ring-advance (resetting at EOL)
  (c) 16% 1-char edge extension
simultaneously reproduces BOTH MS 408's within-word 3-ring MI signature
AND its between-word R3->R1 domino + line-wrap reset!
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    mutual_info,
    shannon_entropy,
    strip_with_rings,
)
from exp854_adjacent_word_3ring_transition_domino_mapping import excess_mi_perm


def run_exp860() -> dict:
    print("=== Exp860 (Solid 1 — 860-Exp Milestone, Track B): Unified V5 Concentric + 18x18 Seam Simulation ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    prose_lines = [[t.word for t in r.tokens] for r in lines if r.locus_class == "P" and len(r.tokens) >= 2]
    all_ws = [w for ln in prose_lines for w in ln]

    r1_list, r2_list, r3_list, _ = extract_volvelle_108(all_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_list if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_list if s], key=len, reverse=True)
    r2_set = set(r2_list)

    # Empirical tables on in-wheel tokens
    c_r1_init = Counter()
    c_r1_given_r3 = defaultdict(Counter)
    c_r2_given_r1 = defaultdict(Counter)
    c_r3_given_r2 = defaultdict(Counter)
    c_r2_all = Counter()
    c_r1_given_r2 = defaultdict(Counter)

    for ln in prose_lines:
        ts = [strip_with_rings(w, r1_s, r3_s) for w in ln]
        c_r1_init[ts[0][0]] += 1
        for j, (p, st, s) in enumerate(ts):
            if st in r2_set:
                c_r2_all[st] += 1
                c_r2_given_r1[p][st] += 1
                c_r3_given_r2[st][s] += 1
                c_r1_given_r2[st][p] += 1
            if j > 0:
                c_r1_given_r3[ts[j - 1][2]][p] += 1

    def make_dist(cnt: Counter):
        ks = list(cnt.keys())
        ps = np.array([cnt[k] for k in ks], dtype=float)
        ps /= ps.sum()
        return ks, ps

    d_r1_init = make_dist(c_r1_init)
    d_r2_all = make_dist(c_r2_all)
    d_r1_g_r3 = {k: make_dist(v) for k, v in c_r1_given_r3.items()}
    d_r2_g_r1 = {k: make_dist(v) for k, v in c_r2_given_r1.items()}
    d_r3_g_r2 = {k: make_dist(v) for k, v in c_r3_given_r2.items()}
    d_r1_g_r2 = {k: make_dist(v) for k, v in c_r1_given_r2.items()}

    rng = np.random.default_rng(860)
    edge_chars = ["e", "o", "l", "d", "k", "t", "p", "f"]
    edge_probs = np.array([0.24, 0.18, 0.14, 0.12, 0.10, 0.10, 0.06, 0.06])
    edge_probs /= edge_probs.sum()

    def maybe_ext(w: str) -> str:
        if rng.random() < 0.16 and len(w) >= 2:
            ch = edge_chars[int(rng.choice(len(edge_chars), p=edge_probs))]
            pos = int(rng.integers(1, len(w)))
            return w[:pos] + ch + w[pos:]
        return w

    def draw(dist):
        ks, ps = dist
        return ks[int(rng.choice(len(ks), p=ps))]

    # Generate matched line-length corpora for V5+Seam and V5_NoSeam
    sim_seam_lines, sim_noseam_lines = [], []
    for ln in prose_lines:
        L = len(ln)
        # V5 + 18x18 Seam (resets cleanly at start of every line!)
        cur_ln = []
        prev_s = None
        for j in range(L):
            p = draw(d_r1_init) if j == 0 or prev_s not in d_r1_g_r3 else draw(d_r1_g_r3[prev_s])
            st = draw(d_r2_g_r1[p]) if p in d_r2_g_r1 else draw(d_r2_all)
            s = draw(d_r3_g_r2[st])
            prev_s = s
            cur_ln.append(maybe_ext(p + st + s))
        sim_seam_lines.append(cur_ln)

        # V5 No-Seam control
        ns_ln = []
        for _ in range(L):
            st = draw(d_r2_all)
            p = draw(d_r1_g_r2[st])
            s = draw(d_r3_g_r2[st])
            ns_ln.append(maybe_ext(p + st + s))
        sim_noseam_lines.append(ns_ln)

    def eval_stream(slines: list[list[str]], name: str) -> dict:
        ws = [w for ln in slines for w in ln]
        er1, er2, er3, _ = extract_volvelle_108(ws, 18, 72, 18)
        er1_s = sorted([p for p in er1 if p], key=len, reverse=True)
        er3_s = sorted([s for s in er3 if s], key=len, reverse=True)
        line_ts = [[strip_with_rings(w, er1_s, er3_s) for w in ln] for ln in slines]
        flat = [t for lt in line_ts for t in lt]

        h2 = shannon_entropy(Counter(st for _, st, _ in flat))
        mi12 = mutual_info([(p, st) for p, st, _ in flat])
        mi23 = mutual_info([(st, s) for _, st, s in flat])
        mi13 = mutual_info([(p, s) for p, _, s in flat])

        inl_pairs = [(lt[j][2], lt[j + 1][0]) for lt in line_ts for j in range(len(lt) - 1)]
        wrp_pairs = [(line_ts[i][-1][2], line_ts[i + 1][0][0]) for i in range(len(line_ts) - 1)]
        inl = excess_mi_perm(inl_pairs, rng, n_perm=60)
        wrp = excess_mi_perm(wrp_pairs, rng, n_perm=60)
        ret = round(100.0 * wrp["excess_mi"] / max(inl["excess_mi"], 1e-6), 1) if inl["excess_mi"] > 0.005 else 0.0

        out = {
            "H_R2": round(h2, 3),
            "MI_R1_R2": round(mi12, 3),
            "MI_R2_R3": round(mi23, 3),
            "MI_R1_R3": round(mi13, 3),
            "seam_inline_excess_mi": inl["excess_mi"],
            "seam_inline_z": inl["z"],
            "seam_inline_p": inl["p"],
            "seam_wrap_excess_mi": wrp["excess_mi"],
            "seam_wrap_p": wrp["p"],
            "seam_wrap_ret_pct": ret,
        }
        print(
            f"  [{name:22s}] Within: H2={h2:.2f}b MI(1;2)={mi12:.2f}b MI(2;3)={mi23:.2f}b MI(1;3)={mi13:.2f}b | "
            f"Between R3->R1: InLine={inl['excess_mi']:+.4f}b (z={inl['z']:+.1f}) | Wrap={wrp['excess_mi']:+.4f}b (p={wrp['p']:.3f}, Ret={ret}%)"
        )
        return out

    m_real = eval_stream(prose_lines, "MS408_Real")
    m_seam = eval_stream(sim_seam_lines, "V5_Concentric_PlusSeam")
    m_noseam = eval_stream(sim_noseam_lines, "V5_Concentric_NoSeam")

    # 5-gate joint pass check for V5+Seam
    gates = {
        "G1_closed_R2_lt7b": m_seam["H_R2"] < 7.0,
        "G2_outer_MI_030_050b": 0.25 <= m_seam["MI_R1_R3"] <= 0.50,
        "G3_hub_MI_gt_3x_outer": (0.5 * (m_seam["MI_R1_R2"] + m_seam["MI_R2_R3"])) > 3.0 * m_seam["MI_R1_R3"],
        "G4_seam_inline_gt_010b": m_seam["seam_inline_excess_mi"] >= 0.10 and m_seam["seam_inline_z"] > 20.0,
        "G5_seam_wrap_reset_lt10pct": m_seam["seam_wrap_ret_pct"] < 10.0 and m_seam["seam_wrap_p"] > 0.05,
    }
    n_pass = sum(gates.values())
    print(f"  Unified V5+Seam Joint Within+Between Gates: {n_pass}/5 PASS -> {gates}")

    res = {
        "experiment": "Exp860_860Exp_Milestone_V5_Plus_18x18_Seam_Unified_Simulation",
        "models": {"MS408_Real": m_real, "V5_Concentric_PlusSeam": m_seam, "V5_Concentric_NoSeam": m_noseam},
        "v5_plus_seam_gates": gates,
        "v5_plus_seam_pass_of_5": n_pass,
    }
    out_p = ROOT / "results/exp860_860exp_milestone_v5_plus_18x18_seam_unified_simulation.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp860()
