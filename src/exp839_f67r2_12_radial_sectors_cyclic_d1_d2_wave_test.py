#!/usr/bin/env python3
"""
Exp839 (Solid 1 — Track A): Clockwise 12-Sector Cyclic D1/D2 Wave Test on f67r2
=============================================================================
Exp837 showed that f67r2 is a pure 15c medical-almanac circular diagram with
12 sectors (@Ls=12), 27 lunar labels (@L0=27), and 35 radial prose lines
(P:Pb/P0) distributed across 12 clockwise radial panels.

Here we test:
  1. Clockwise 12-sector harmonic wave test on f67r2's radial prose panels
     (D1 V:a% around the 12 clockwise sectors, 1,000x permutation p) — does
     f67r2 carry a 12-month solstice sine wave like Zodiac @Lz, or is it
     azimuthally homogeneous (e.g., 12-hour/12-sector uniform dial)?
  2. Internal comparison of f67r2's 3 concentric layers (L:Ls 12 sectors vs
     L:L0 27 lunar labels vs P:Pb radial prose) on D1(V:a%) and D2(ok-%).
Zero historical plaintext words are claimed.
"""
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp822_2x2_orthogonal_d1_d2_plane_vs_medieval_knowledge_taxonomies import classify_d1


def run_exp839() -> dict:
    print("=== Exp839 (Solid 1 — Track A): f67r2 Clockwise 12-Sector Cyclic D1/D2 Wave Test ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    by_layer = {"L:Ls": [], "L:L0": [], "P:Prose": []}
    prose_loci = []
    for r in lines:
        if r.folio != "f67r2" or not r.tokens:
            continue
        lc = re.sub(r'^[@+*=~&]+', '', r.locus_type)
        ws = [t.word for t in r.tokens]
        if r.locus_class == "L" and lc == "Ls":
            by_layer["L:Ls"].extend(ws)
        elif r.locus_class == "L" and lc == "L0":
            by_layer["L:L0"].extend(ws)
        elif r.locus_class == "P":
            by_layer["P:Prose"].extend(ws)
            prose_loci.append((int(r.line_id), ws))

    # Layer breakdown on D1 and D2
    layer_res = {}
    for k in ("L:Ls", "L:L0", "P:Prose"):
        ws = by_layer[k]
        va = sum(1 for w in ws if classify_d1(w) == "VA")
        ve = sum(1 for w in ws if classify_d1(w) == "VE")
        ok = sum(1 for w in ws if w.startswith("ok") and len(w) >= 3)
        ot = sum(1 for w in ws if w.startswith("ot") and len(w) >= 3)
        d1 = 100.0 * va / max(va + ve, 1)
        d2 = 100.0 * ok / max(ok + ot, 1)
        layer_res[k] = {"n_tok": len(ws), "va": va, "ve": ve, "d1_va_pct": round(d1, 1), "ok": ok, "ot": ot, "d2_ok_pct": round(d2, 1)}
        print(f"  [{k:8s}] n={len(ws):3d} | D1={d1:5.1f}% ({va}/{va+ve}) | D2(ok-)={d2:5.1f}% ({ok}/{ok+ot})")

    # Fisher test: f67r2 Labels (Ls+L0) vs Radial Prose on D1
    l_va = layer_res["L:Ls"]["va"] + layer_res["L:L0"]["va"]
    l_ve = layer_res["L:Ls"]["ve"] + layer_res["L:L0"]["ve"]
    p_va = layer_res["P:Prose"]["va"]
    p_ve = layer_res["P:Prose"]["ve"]
    or_lp, p_lp = fisher_exact([[l_va, l_ve], [p_va, p_ve]])
    print(f"  f67r2 Labels vs Radial Prose D1: {100*l_va/max(l_va+l_ve,1):.1f}% vs {100*p_va/max(p_va+p_ve,1):.1f}% (OR={or_lp:.2f}, p={p_lp:.4f})")

    # Partition ordered prose loci into 12 clockwise sector bins and fit 1-harmonic circular wave
    prose_loci.sort(key=lambda x: x[0])
    n_p = len(prose_loci)
    sec_d1 = []
    for s in range(12):
        lo = int(round(s * n_p / 12.0))
        hi = int(round((s + 1) * n_p / 12.0))
        ws = [w for _, lws in prose_loci[lo:hi] for w in lws]
        va = sum(1 for w in ws if classify_d1(w) == "VA")
        ve = sum(1 for w in ws if classify_d1(w) == "VE")
        sec_d1.append(100.0 * va / max(va + ve, 1) if (va + ve) > 0 else np.nan)

    valid_idx = [i for i, v in enumerate(sec_d1) if not np.isnan(v)]
    y = np.array([sec_d1[i] for i in valid_idx])
    thetas = np.array([2.0 * math.pi * i / 12.0 for i in valid_idx])

    def harmonic_r2(yv, th):
        X = np.column_stack([np.ones_like(th), np.cos(th), np.sin(th)])
        beta, _, _, _ = np.linalg.lstsq(X, yv, rcond=None)
        pred = X @ beta
        ss_res = float(np.sum((yv - pred) ** 2))
        ss_tot = float(np.sum((yv - np.mean(yv)) ** 2)) + 1e-9
        return max(0.0, 1.0 - ss_res / ss_tot)

    obs_r2 = harmonic_r2(y, thetas)
    rng = np.random.default_rng(839)
    ge = sum(1 for _ in range(2000) if harmonic_r2(rng.permutation(y), thetas) >= obs_r2)
    p_harm = (ge + 1) / 2001.0
    print(f"  f67r2 12-Sector Clockwise Harmonic D1 Wave (n={len(y)} powered sectors): R^2={obs_r2:.3f}, perm p={p_harm:.4f} ({'WAVE' if p_harm < 0.05 else 'UNIFORM_NULL'})")

    res = {
        "experiment": "Exp839_f67r2_12_Radial_Sectors_Cyclic_D1_D2_Wave_Test",
        "layers": layer_res,
        "labels_vs_prose_d1": {"or": round(float(or_lp), 3), "p": float(p_lp)},
        "clockwise_12sector_harmonic": {
            "n_powered_sectors": len(y),
            "sector_d1_pcts": [None if np.isnan(v) else round(float(v), 1) for v in sec_d1],
            "harmonic_r2": round(obs_r2, 4),
            "perm_p": round(float(p_harm), 4),
            "verdict": "CYCLIC_WAVE" if p_harm < 0.05 else "AZIMUTHALLY_UNIFORM",
        },
    }
    out_p = ROOT / "results/exp839_f67r2_12_radial_sectors_cyclic_d1_d2_wave_test.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp839()
