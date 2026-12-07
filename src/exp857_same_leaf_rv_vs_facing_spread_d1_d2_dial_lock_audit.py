#!/usr/bin/env python3
"""
Exp857 (Solid 1 — Track A): Same-Leaf Recto<->Verso vs Facing-Spread
D1 x D2 Dial-Lock Audit Across MS 408
=============================================================================
Exp855 surfaced same-leaf pairs (f40r/v in Q1, f102r2/v2 in Q3) locked
together into extreme dial corners. Here we directly compare:
  1. Same-Leaf Recto <-> Verso pairs (fNr <-> fNv, same parchment leaf)
  2. Facing-Spread pairs (fNv <-> f(N+1)r, opposite leaves on an opening)
both codex-wide and strictly within-section (removing section jumps!) on
both physical dials D1(V:a%) and D2(ok-%):
  - Pairwise Spearman r (R vs V vs Facing Spread)
  - Mean absolute dial difference |ΔD1|, |ΔD2| & 2D Euclidean distance
    (Mann-Whitney U test: Same-Leaf < Facing-Spread)
Zero historical plaintext words are claimed.
"""
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import map_section
from exp822_2x2_orthogonal_d1_d2_plane_vs_medieval_knowledge_taxonomies import classify_d1


def run_exp857() -> dict:
    print("=== Exp857 (Solid 1 — Track A): Same-Leaf R<->V vs Facing-Spread D1 x D2 Dial-Lock Audit ===")
    lines, _, meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    by_fol = defaultdict(list)
    for r in lines:
        if r.tokens:
            by_fol[r.folio].extend(t.word for t in r.tokens)

    fol_stats = {}
    for fol, ws in by_fol.items():
        va = sum(1 for w in ws if classify_d1(w) == "VA")
        ve = sum(1 for w in ws if classify_d1(w) == "VE")
        ok = sum(1 for w in ws if w.startswith("ok") and len(w) >= 3)
        ot = sum(1 for w in ws if w.startswith("ot") and len(w) >= 3)
        sec = map_section(meta.get(fol, {}).get("I", "?"), meta.get(fol, {}).get("L", "?"))
        fol_stats[fol] = {
            "section": sec,
            "d1": 100.0 * va / (va + ve) if (va + ve) >= 10 else None,
            "d2": 100.0 * ok / (ok + ot) if (ok + ot) >= 8 else None,
        }

    # Build standard numbered leaf pairs fNr <-> fNv and facing spreads fNv <-> f(N+1)r
    rv_pairs, face_pairs = [], []
    rv_same_sec, face_same_sec = [], []
    for n in range(1, 117):
        fr, fv, fnr = f"f{n}r", f"f{n}v", f"f{n+1}r"
        if fr in fol_stats and fv in fol_stats:
            rv_pairs.append((fr, fv))
            if fol_stats[fr]["section"] == fol_stats[fv]["section"]:
                rv_same_sec.append((fr, fv))
        if fv in fol_stats and fnr in fol_stats:
            face_pairs.append((fv, fnr))
            if fol_stats[fv]["section"] == fol_stats[fnr]["section"]:
                face_same_sec.append((fv, fnr))

    def eval_axis(pairs_a, pairs_b, key: str, label: str) -> dict:
        xa, ya, da = [], [], []
        for u, v in pairs_a:
            if fol_stats[u][key] is not None and fol_stats[v][key] is not None:
                xa.append(fol_stats[u][key])
                ya.append(fol_stats[v][key])
                da.append(abs(fol_stats[u][key] - fol_stats[v][key]))
        xb, yb, db = [], [], []
        for u, v in pairs_b:
            if fol_stats[u][key] is not None and fol_stats[v][key] is not None:
                xb.append(fol_stats[u][key])
                yb.append(fol_stats[v][key])
                db.append(abs(fol_stats[u][key] - fol_stats[v][key]))
        ra, pa = spearmanr(xa, ya)
        rb, pb = spearmanr(xb, yb)
        _, p_mw = mannwhitneyu(da, db, alternative="less")
        out = {
            "same_leaf_n": len(da),
            "same_leaf_r": round(float(ra), 4),
            "same_leaf_p": float(pa),
            "same_leaf_mean_abs_diff_pp": round(float(np.mean(da)), 2),
            "facing_n": len(db),
            "facing_r": round(float(rb), 4),
            "facing_p": float(pb),
            "facing_mean_abs_diff_pp": round(float(np.mean(db)), 2),
            "rv_tighter_mw_p": float(p_mw),
        }
        print(
            f"  [{label:18s}] Same-Leaf R<->V (n={len(da):2d}): r={ra:+.3f} (p={pa:.2e}) |Δ|={out['same_leaf_mean_abs_diff_pp']:5.2f}pp | "
            f"Facing (n={len(db):2d}): r={rb:+.3f} (p={pb:.2e}) |Δ|={out['facing_mean_abs_diff_pp']:5.2f}pp | MW(RV<Face) p={p_mw:.4f}"
        )
        return out

    res_all_d1 = eval_axis(rv_pairs, face_pairs, "d1", "All_Codex_D1")
    res_all_d2 = eval_axis(rv_pairs, face_pairs, "d2", "All_Codex_D2")
    res_sec_d1 = eval_axis(rv_same_sec, face_same_sec, "d1", "SameSection_D1")
    res_sec_d2 = eval_axis(rv_same_sec, face_same_sec, "d2", "SameSection_D2")

    res = {
        "experiment": "Exp857_Same_Leaf_RV_vs_Facing_Spread_D1_D2_Dial_Lock_Audit",
        "all_codex": {"d1": res_all_d1, "d2": res_all_d2},
        "within_same_section": {"d1": res_sec_d1, "d2": res_sec_d2},
    }
    out_p = ROOT / "results/exp857_same_leaf_rv_vs_facing_spread_d1_d2_dial_lock_audit.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp857()
