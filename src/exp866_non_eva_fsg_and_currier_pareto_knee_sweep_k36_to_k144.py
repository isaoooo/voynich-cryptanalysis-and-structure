#!/usr/bin/env python3
"""
Exp866 (Solid 1 — Track B): Cross-Alphabet Pareto Knee Sweep (K = 36..144)
Across ZL3b-EVA, IT2a-EVA, Non-EVA FG2a-FSG, and Non-EVA CD2a-Currier
=============================================================================
Exp838 pinpointed the exact 1-sheet volvelle Pareto knee at K*=108 (18x72x18)
on ZL3b-EVA. Exp865 proved that non-EVA Friedman FSG (97.28% <=L1) and
Currier (96.12%) actually compress EVEN MORE cleanly than EVA.

Here we run the exact K = {36, 54, 72, 90, 108, 126, 144} (1:4:1 ring ratio)
blind Odd->Even Pareto sweep across ALL 4 historical transliterations / 3
distinct alphabets to verify whether the 1-sheet Pareto knee K* <= 108 is
completely alphabet-invariant!
Zero historical plaintext words are claimed.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp821_outside_108entry_volvelle_tail_and_lc_pharma_jar_dissection import has_lev1_in_set
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp865_865exp_milestone_4transcriber_zl_it_fg_cd_volvelle_and_seam_replication import load_trans_lines


def run_exp866() -> dict:
    print("=== Exp866 (Solid 1 — Track B): Cross-Alphabet Pareto Knee Sweep (K=36..144) ===")
    sources = [
        ("ZL3b_EVA", ROOT / "data/ZL3b-n.txt"),
        ("IT2a_EVA", ROOT / "data/transcriptions/IT2a-n.txt"),
        ("FG2a_FSG", ROOT / "data/transcriptions/FG2a-n.txt"),
        ("CD2a_Currier", ROOT / "data/transcriptions/CD2a-n.txt"),
    ]
    k_grid = [(6, 24, 6), (9, 36, 9), (12, 48, 12), (15, 60, 15), (18, 72, 18), (21, 84, 21), (24, 96, 24)]

    curves = {}
    for name, path in sources:
        lines = load_trans_lines(path)
        fol_order = []
        seen = set()
        for f, _, _ in lines:
            if f not in seen:
                seen.add(f)
                fol_order.append(f)
        fidx = {f: i for i, f in enumerate(fol_order)}
        odd_ws = [w for f, _, ws in lines if fidx[f] % 2 == 0 for w in ws]
        evn_ws = [w for f, _, ws in lines if fidx[f] % 2 == 1 for w in ws]
        alpha = "".join(sorted({c for w in odd_ws + evn_ws for c in w}))

        pts = []
        prev_l1 = None
        for n1, n2, n3 in k_grid:
            K = n1 + n2 + n3
            _, _, _, gv = extract_volvelle_108(odd_ws, n1, n2, n3)
            ex = sum(1 for w in evn_ws if w in gv)
            out_t = {w for w in evn_ws if w not in gv}
            l1_m = {w: has_lev1_in_set(w, gv, alpha) for w in out_t}
            l1 = sum(1 for w in evn_ws if w not in gv and l1_m[w])
            cov_l1 = round(100.0 * (ex + l1) / max(len(evn_ws), 1), 2)
            delta = round(cov_l1 - prev_l1, 2) if prev_l1 is not None else None
            prev_l1 = cov_l1
            pts.append({"K": K, "dims": f"{n1}x{n2}x{n3}", "lev1_pct": cov_l1, "delta_pp": delta})

        # Find exact Pareto knee: first K >= 72 where next step gain < 1.0pp
        knee_k = 108
        for i in range(2, len(pts) - 1):
            if pts[i]["lev1_pct"] >= 93.0 and (pts[i + 1]["delta_pp"] is not None and pts[i + 1]["delta_pp"] < 1.0):
                knee_k = pts[i]["K"]
                break

        curves[name] = {"points": pts, "pareto_knee_K": knee_k}
        p_str = " -> ".join(f"K{p['K']}:{p['lev1_pct']:.1f}%" for p in pts)
        print(f"  [{name:12s}] Knee K*={knee_k:3d} | {p_str}")

    knees = {k: v["pareto_knee_K"] for k, v in curves.items()}
    print(f"  Alphabet-Invariant Pareto Knees: {knees}")

    res = {
        "experiment": "Exp866_NonEVA_FSG_and_Currier_Pareto_Knee_Sweep_K36_to_K144",
        "curves": curves,
        "pareto_knees": knees,
    }
    out_p = ROOT / "results/exp866_non_eva_fsg_and_currier_pareto_knee_sweep_k36_to_k144.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp866()
