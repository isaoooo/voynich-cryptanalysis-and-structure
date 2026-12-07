#!/usr/bin/env python3
"""
Exp852 (Solid 2 — Track A): Folio-by-Folio D1 x D2 Dial Trajectory Across
the Bound Codex Quire Order (Q1..Q20): Step-Reset vs Smooth Drift
=============================================================================
How did the scribes operate the two orthogonal physical dials (D1 V:a/V:e
and D2 ok-/ot-) as they moved through the bound manuscript (Q1..Q20)?
Here we measure consecutive-folio dial jumps |ΔD1| and |ΔD2| along the
physical codex order:
  1. Within-Quire Adjacent Folios (same quire, same section)
  2. Quire-Boundary Transitions (new quire, same section)
  3. Section-Boundary Transitions (new thematic section)
and compute ANOVA variance explained (R^2) by Quire & Section across all
powered folios. Do the two dials jump sharply at section boundaries while
staying stable inside each quire?
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section
from exp822_2x2_orthogonal_d1_d2_plane_vs_medieval_knowledge_taxonomies import classify_d1


def run_exp852() -> dict:
    print("=== Exp852 (Solid 2 — Track A): Bound Codex Q1..Q20 D1 x D2 Dial Reset Trajectory ===")
    lines, _, meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    folio_order = []
    seen = set()
    by_fol = defaultdict(list)
    for r in lines:
        if not r.tokens:
            continue
        if r.folio not in seen:
            seen.add(r.folio)
            folio_order.append(r.folio)
        by_fol[r.folio].extend(t.word for t in r.tokens)

    series = []
    for fol in folio_order:
        ws = by_fol[fol]
        va = sum(1 for w in ws if classify_d1(w) == "VA")
        ve = sum(1 for w in ws if classify_d1(w) == "VE")
        ok = sum(1 for w in ws if w.startswith("ok") and len(w) >= 3)
        ot = sum(1 for w in ws if w.startswith("ot") and len(w) >= 3)
        q = str(meta.get(fol, {}).get("Q", "?"))
        sec = map_section(meta.get(fol, {}).get("I", "?"), meta.get(fol, {}).get("L", "?"))
        series.append({
            "folio": fol,
            "quire": q,
            "section": sec,
            "d1": 100.0 * va / (va + ve) if (va + ve) >= 10 else None,
            "d2": 100.0 * ok / (ok + ot) if (ok + ot) >= 8 else None,
        })

    def analyze_axis(key: str) -> dict:
        pts = [x for x in series if x[key] is not None]
        within_q, cross_q_same_sec, cross_sec = [], [], []
        for a, b in zip(pts[:-1], pts[1:]):
            diff = abs(b[key] - a[key])
            if a["section"] != b["section"]:
                cross_sec.append(diff)
            elif a["quire"] != b["quire"]:
                cross_q_same_sec.append(diff)
            else:
                within_q.append(diff)

        _, p_sec_vs_wq = mannwhitneyu(cross_sec, within_q, alternative="greater")
        _, p_cq_vs_wq = mannwhitneyu(cross_q_same_sec, within_q, alternative="greater") if cross_q_same_sec else (0.0, 1.0)

        # Variance explained R^2 by Section and by Quire
        vals = np.array([x[key] for x in pts])
        gmean = float(np.mean(vals))
        ss_tot = float(np.sum((vals - gmean) ** 2)) + 1e-9
        by_s = defaultdict(list)
        by_q = defaultdict(list)
        for x in pts:
            by_s[x["section"]].append(x[key])
            by_q[x["quire"]].append(x[key])
        r2_sec = float(sum(len(v) * (np.mean(v) - gmean) ** 2 for v in by_s.values())) / ss_tot
        r2_q = float(sum(len(v) * (np.mean(v) - gmean) ** 2 for v in by_q.values())) / ss_tot

        out = {
            "n_powered_folios": len(pts),
            "within_quire_mean_step_pp": round(float(np.mean(within_q)), 2),
            "within_quire_n": len(within_q),
            "cross_quire_same_sec_mean_step_pp": round(float(np.mean(cross_q_same_sec)), 2) if cross_q_same_sec else None,
            "cross_quire_same_sec_n": len(cross_q_same_sec),
            "cross_section_mean_step_pp": round(float(np.mean(cross_sec)), 2),
            "cross_section_n": len(cross_sec),
            "sec_vs_within_q_ratio": round(float(np.mean(cross_sec)) / max(float(np.mean(within_q)), 1e-6), 2),
            "sec_vs_within_q_mw_p": float(p_sec_vs_wq),
            "cross_q_vs_within_q_mw_p": float(p_cq_vs_wq),
            "r2_section_pct": round(100.0 * r2_sec, 1),
            "r2_quire_pct": round(100.0 * r2_q, 1),
        }
        print(
            f"  [{key.upper()}] n={len(pts)} fols | Within-Quire |Δ|={out['within_quire_mean_step_pp']:.2f}pp (n={len(within_q)}) | "
            f"Cross-Quire(same sec)={out['cross_quire_same_sec_mean_step_pp']}pp (p={p_cq_vs_wq:.3f}) | "
            f"Cross-Section={out['cross_section_mean_step_pp']:.2f}pp ({out['sec_vs_within_q_ratio']:.2f}x, MW p={p_sec_vs_wq:.3e}) | "
            f"R^2 Section={out['r2_section_pct']:.1f}% Quire={out['r2_quire_pct']:.1f}%"
        )
        return out

    d1_res = analyze_axis("d1")
    d2_res = analyze_axis("d2")

    res = {
        "experiment": "Exp852_Codex_Quire_Order_Q1_to_Q20_D1_D2_Dial_Reset_Trajectory",
        "d1_trajectory": d1_res,
        "d2_trajectory": d2_res,
    }
    out_p = ROOT / "results/exp852_codex_quire_order_q1_to_q20_d1_d2_dial_reset_trajectory.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp852()
