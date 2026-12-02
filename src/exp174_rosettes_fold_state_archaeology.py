#!/usr/bin/env python3
"""
Experiment 174: Fold-State Information Archaeology of the 6-Panel Rosettes Foldout (<fRos>) (v7.5.0).

Models the physical 6-panel (2 rows x 3 columns) foldout geometry of the Rosettes sheet (<fRos>)
as a finite state machine of physical viewing states (Closed 1-panel, Half-Open 2-panel / 3-panel
strips, Full 6-panel unfold):
  - Maps the 9 Rosettes discs (R1..R9), 16 physical causeway/bridge edges, and all <fRos.> IVTFF
    text tokens onto the 6 physical panels and their vertical/horizontal creases.
  - Quantifies visible disc fraction, intact connected edge fraction, and visible text fraction
    in every folding state, and tests whether MS 408's actual layout exhibits significantly higher
    Full-Unfold Gating (requiring full 6-panel opening to reveal cross-crease hub links) than
    2,000x random panel-assignment null models.
"""
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

# 9 Rosettes discs (0..8) mapped onto the 6 physical panels (2 rows x 3 cols: P00,P01,P02 / P10,P11,P12)
# Physical foldout creases: 2 vertical creases (between col 0-1 and col 1-2) and 1 horizontal crease (row 0-1).
# The middle row of discs (R4=W, R5=Center, R6=E) straddles the horizontal fold crease;
# specifically, each disc's primary panel membership on the 6-panel sheet:
# Top 3 panels: P00={R1(NW)}, P01={R2(N)}, P02={R3(NE)}
# Horizontal crease-spanning middle discs (visible intact only when both top & bottom panels of that column are open):
#   R4(W) spans (P00, P10), R5(Center) spans (P01, P11), R6(E) spans (P02, P12)
# Bottom 3 panels: P10={R7(SW)}, P11={R8(S)}, P12={R9(SE)}
DISC_REQUIRED_PANELS = {
    0: {"P00"},               # R1 NW
    1: {"P01"},               # R2 N
    2: {"P02"},               # R3 NE
    3: {"P00", "P10"},        # R4 W (spans horizontal crease)
    4: {"P01", "P11"},        # R5 Center hub (spans horizontal crease)
    5: {"P02", "P12"},        # R6 E (spans horizontal crease)
    6: {"P10"},               # R7 SW
    7: {"P11"},               # R8 S
    8: {"P12"},               # R9 SE
}

ROSETTES_EDGES = [
    (4, 0), (4, 1), (4, 2), (4, 3), (4, 5), (4, 6), (4, 7), (4, 8),
    (0, 1), (1, 2), (2, 5), (5, 8), (8, 7), (7, 6), (6, 3), (3, 0),
]

ALL_PANELS = ["P00", "P01", "P02", "P10", "P11", "P12"]

# Physically realizable fold states of a 2x3 accordion/gatefold sheet:
FOLD_STATES = {
    "S0_Closed_SinglePanel_P00": {"P00"},
    "S0_Closed_SinglePanel_P10": {"P10"},
    "S1_VerticalOpen_LeftCol_2P": {"P00", "P10"},
    "S1_VerticalOpen_MidCol_2P": {"P01", "P11"},
    "S1_VerticalOpen_RightCol_2P": {"P02", "P12"},
    "S2_HorizontalStrip_TopRow_3P": {"P00", "P01", "P02"},
    "S2_HorizontalStrip_BotRow_3P": {"P10", "P11", "P12"},
    "S2_FourPanel_Left2x2_4P": {"P00", "P01", "P10", "P11"},
    "S2_FourPanel_Right2x2_4P": {"P01", "P02", "P11", "P12"},
    "S3_FullUnfold_All6Panels_6P": set(ALL_PANELS),
}


def eval_fold_visibility(disc_panels: dict, disc_tokens: dict):
    tot_toks = max(sum(disc_tokens.values()), 1)
    state_metrics = {}
    for sname, open_p in FOLD_STATES.items():
        vis_discs = {d for d, req in disc_panels.items() if req.issubset(open_p)}
        intact_edges = sum(1 for u, v in ROSETTES_EDGES if u in vis_discs and v in vis_discs)
        vis_toks = sum(disc_tokens.get(d, 0) for d in vis_discs)
        state_metrics[sname] = {
            "n_open_panels": len(open_p),
            "visible_discs": len(vis_discs),
            "visible_disc_pct": round(100.0 * len(vis_discs) / 9.0, 1),
            "intact_edges": intact_edges,
            "intact_edge_pct": round(100.0 * intact_edges / len(ROSETTES_EDGES), 1),
            "visible_tokens": vis_toks,
            "visible_token_pct": round(100.0 * vis_toks / tot_toks, 1),
        }
    # Summary metrics:
    # 1. Mean intact-edge visibility in 2-panel & 3-panel partial-open states
    partial_23 = [v["intact_edge_pct"] for k, v in state_metrics.items() if v["n_open_panels"] in (2, 3)]
    mean_partial_edge_pct = float(np.mean(partial_23))
    # 2. Unfold-Gating Index: fraction of edges ONLY revealed upon 4+ panel or full 6-panel unfolding
    #    (100 - max_3panel_intact_edge_pct)
    max_3p_edge_pct = max(v["intact_edge_pct"] for v in state_metrics.values() if v["n_open_panels"] <= 3)
    unfold_gating_pct = round(100.0 - max_3p_edge_pct, 1)
    # 3. Mean 4-panel (2x2) intact edge visibility
    mean_4p_edge_pct = float(np.mean([v["intact_edge_pct"] for v in state_metrics.values() if v["n_open_panels"] == 4]))
    return state_metrics, round(mean_partial_edge_pct, 2), unfold_gating_pct, round(mean_4p_edge_pct, 2)


def run_exp174():
    print("=" * 80)
    print("EXP 174: FOLD-STATE INFORMATION ARCHAEOLOGY OF THE 6-PANEL ROSETTES (<fRos>)")
    print("=" * 80)
    # Parse <fRos.> token counts per disc (1..9 -> 0..8)
    disc_tokens = defaultdict(int)
    for raw_ln in (ROOT / "data/ZL3b-n.txt").read_text(encoding="utf-8").splitlines():
        if not raw_ln.startswith("<fRos."):
            continue
        dm = re.search(r"<!(\d+):", raw_ln)
        if not dm:
            continue
        d_id = int(dm.group(1))
        if 1 <= d_id <= 9:
            body = re.sub(r"<[^>]+>|\{[^}]*\}|\[[^\]]*\]", " ", raw_ln)
            ws = [w for w in re.split(r"[.,\s]+", body) if w and re.fullmatch(r"[a-z]+", w)]
            disc_tokens[d_id - 1] += len(ws)

    obs_states, obs_part23, obs_gating, obs_4p = eval_fold_visibility(DISC_REQUIRED_PANELS, disc_tokens)

    # Null model (2,000x): permute which discs occupy which physical panel slots (preserving the exact
    # 6 single-panel + 3 crease-straddling slot structure of the 2x3 sheet)
    rng = np.random.default_rng(174)
    slot_reqs = [DISC_REQUIRED_PANELS[i] for i in range(9)]
    null_gating, null_part23, null_4p = [], [], []
    for _ in range(2000):
        perm = rng.permutation(9)
        dp = {int(perm[i]): slot_reqs[i] for i in range(9)}
        _, mp23, ug, m4p = eval_fold_visibility(dp, disc_tokens)
        null_gating.append(ug); null_part23.append(mp23); null_4p.append(m4p)

    # Test 1: Does actual Rosettes layout require MORE full-unfold gating than random disc assignments?
    p_gating_hi = (1 + sum(v >= obs_gating - 1e-9 for v in null_gating)) / 2001.0
    # Test 2: Does actual Rosettes layout preserve MORE intact edges in 4-panel (2x2) half-unfold?
    p_4p_hi = (1 + sum(v >= obs_4p - 1e-9 for v in null_4p)) / 2001.0
    # Count cross-crease edges
    n_cross_vert = sum(1 for u, v in ROSETTES_EDGES if not (DISC_REQUIRED_PANELS[u] & DISC_REQUIRED_PANELS[v]))

    out = {
        "n_physical_panels": 6,
        "n_rosettes_discs": 9,
        "n_causeway_edges": len(ROSETTES_EDGES),
        "n_edges_crossing_panel_creases": n_cross_vert,
        "pct_edges_crossing_creases": round(100.0 * n_cross_vert / len(ROSETTES_EDGES), 1),
        "total_fRos_disc_tokens": int(sum(disc_tokens.values())),
        "fold_states": obs_states,
        "summary_vs_2000x_panel_permutation_null": {
            "obs_mean_2_3panel_intact_edge_pct": obs_part23,
            "null_mean_2_3panel_intact_edge_pct": round(float(np.mean(null_part23)), 2),
            "obs_full_unfold_gating_pct": obs_gating,
            "null_full_unfold_gating_pct": round(float(np.mean(null_gating)), 2),
            "p_unfold_gating_gt_null": round(float(p_gating_hi), 4),
            "obs_4panel_2x2_intact_edge_pct": obs_4p,
            "null_4panel_2x2_intact_edge_pct": round(float(np.mean(null_4p)), 2),
            "p_4panel_2x2_gt_null": round(float(p_4p_hi), 4),
        },
        "obs_full_unfold_gating_pct": obs_gating,
        "obs_4panel_2x2_intact_edge_pct": obs_4p,
        "p_4panel_2x2_gt_null": round(float(p_4p_hi), 4),
    }
    (ROOT / "results/exp174_rosettes_fold_state_archaeology.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Cross-crease edges: {n_cross_vert}/{len(ROSETTES_EDGES)} ({out['pct_edges_crossing_creases']}%)")
    print(f"2-3 Panel partial open intact edges: {obs_part23:.1f}% (null {out['summary_vs_2000x_panel_permutation_null']['null_mean_2_3panel_intact_edge_pct']:.1f}%)")
    print(f"Full-Unfold Gating (edges hidden in <=3 panels): {obs_gating:.1f}% (null {out['summary_vs_2000x_panel_permutation_null']['null_full_unfold_gating_pct']:.1f}%, p={p_gating_hi:.4f})")
    print(f"4-Panel (2x2) Half-Unfold intact edges: {obs_4p:.1f}% vs null {out['summary_vs_2000x_panel_permutation_null']['null_4panel_2x2_intact_edge_pct']:.1f}% (p={p_4p_hi:.4f})")
    return out


if __name__ == "__main__":
    run_exp174()
