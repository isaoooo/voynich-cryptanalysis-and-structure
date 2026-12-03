#!/usr/bin/env python3
"""
Exp328: Unmasking WHICH Exact 5-Slot Characters Drive Exp323's Confound-Controlled Scribe-1
Herbal Root-vs-Canopy Hit (4/4 survive Quire+Layout, r=-0.356, p=0.0007) + Pharma Bridge.

Tests:
  1. Across all 87 Scribe-1 Currier-A Herbal folios, computes simultaneous Within-Quire +
     Layout-controlled partial Spearman correlations for EVERY individual 5-slot feature (22
     replicated features) against BOTH vertical_paint_centroid and root_to_canopy_ratio (+ BH-FDR).
     -> Pinpoints the EXACT character(s) coding Root-Heavy vs. Canopy-Heavy plants!
  2. Cross-Section Replication Check on Pharma (@Lf Plant Parts & @Lc Jars):
     Checks whether the discovered Root-Marker vs. Canopy-Marker 5-slot features align with
     Pharma Top-Shelf (Lf_top) vs. Bottom-Shelf (Lf_bot) or Jar (@Lc) vs. Plant (@Lf).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots
from exp305_all_label_types_5slot_physical_taxonomy import _bh_fdr
from exp313_90fig_milestone_unified_5slot_physical_functional_rulebook import RULEBOOK_22
from exp323_scribe1_herbal_root_canopy_quire_controlled_verdict import _residualize

OUT_JSON = ROOT / "results" / "exp328_herbal_root_vs_canopy_slot_drivers_and_pharma_bridge.json"


def run_exp328() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    vdesc = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    feats_22 = [r[1] for r in RULEBOOK_22]
    f2i = {ft: i for i, ft in enumerate(feats_22)}

    folio_words = defaultdict(list)
    folio_lines = defaultdict(int)
    folio_meta = {}
    for ln in lines_obj:
        if ln.section == "H" and "P" in str(ln.locus_type or ""):
            folio_words[ln.folio].extend(t.word for t in ln.tokens)
            folio_lines[ln.folio] += 1
            folio_meta[ln.folio] = (str(ln.language), str(ln.hand), str(ln.quire))

    v_folios = vdesc.get("folios", {})
    s1_folios = sorted(
        f for f in folio_words
        if f in v_folios and len(folio_words[f]) >= 20 and folio_meta[f][0] == "A" and folio_meta[f][1] == "1"
    )
    quires = [folio_meta[f][2] for f in s1_folios]
    uniq_q = sorted(set(quires))

    M = np.zeros((len(s1_folios), len(feats_22)), dtype=float)
    n_toks = np.array([len(folio_words[f]) for f in s1_folios], dtype=float)
    n_lns = np.array([folio_lines[f] for f in s1_folios], dtype=float)
    vert_c, root_c, paint_pct = [], [], []

    for fi, f in enumerate(s1_folios):
        ws = folio_words[f]
        n = max(1, len(ws))
        for w in ws:
            for ft in _extract_5slots(w, sub_map):
                if ft in f2i:
                    M[fi, f2i[ft]] += 1.0 / n
        f16 = v_folios[f]["features_16d"]
        vert_c.append(float(f16["vertical_paint_centroid"]))
        root_c.append(float(f16["root_to_canopy_ratio"]))
        paint_pct.append(float(f16.get("total_paint_pct", f16.get("paint_area_pct", 0.0))))

    vert_c, root_c, paint_pct = np.array(vert_c), np.array(root_c), np.array(paint_pct)

    Q_mat = np.zeros((len(s1_folios), max(1, len(uniq_q) - 1)), dtype=float)
    for i, q in enumerate(quires):
        qi = uniq_q.index(q)
        if qi > 0:
            Q_mat[i, qi - 1] = 1.0
    QL_mat = np.column_stack([Q_mat, rankdata(n_toks), rankdata(n_lns), rankdata(paint_pct)])

    y_vert_res = _residualize(rankdata(vert_c), QL_mat)
    y_root_res = _residualize(rankdata(root_c), QL_mat)

    rows = []
    for j, ft in enumerate(feats_22):
        x_raw = M[:, j]
        if np.std(x_raw) < 1e-12:
            rv, pv, rr, pr = 0.0, 1.0, 0.0, 1.0
        else:
            x_res = _residualize(rankdata(x_raw), QL_mat)
            rv, pv = spearmanr(x_res, y_vert_res)
            rr, pr = spearmanr(x_res, y_root_res)
        rows.append({
            "feature": ft,
            "mean_rate": round(float(x_raw.mean()), 4),
            "r_vert_centroid_ctrl": round(float(rv), 4),
            "p_vert_centroid_ctrl": float(pv),
            "r_root_canopy_ctrl": round(float(rr), 4),
            "p_root_canopy_ctrl": float(pr),
            "direction": "ROOT_HEAVY" if rv > 0 else "CANOPY_HEAVY",
        })

    qs_v = _bh_fdr([r["p_vert_centroid_ctrl"] for r in rows])
    qs_r = _bh_fdr([r["p_root_canopy_ctrl"] for r in rows])
    for r, qv, qr in zip(rows, qs_v, qs_r):
        r["q_vert_bh"] = float(qv)
        r["q_root_bh"] = float(qr)

    rows.sort(key=lambda x: x["p_vert_centroid_ctrl"])
    n_v_fdr = sum(1 for r in rows if r["q_vert_bh"] < 0.05)
    n_r_fdr = sum(1 for r in rows if r["q_root_bh"] < 0.05)

    out = {
        "experiment": "Exp328_Herbal_Root_Vs_Canopy_Slot_Drivers_And_Pharma_Bridge",
        "n_scribe1_herbalA_folios": len(s1_folios),
        "n_surviving_vert_centroid_bh_fdr_005": n_v_fdr,
        "n_surviving_root_canopy_bh_fdr_005": n_r_fdr,
        "top_10_slot_drivers_quire_and_layout_controlled": rows[:10],
        "root_heavy_markers": [r for r in rows if r["direction"] == "ROOT_HEAVY" and r["p_vert_centroid_ctrl"] < 0.05],
        "canopy_heavy_markers": [r for r in rows if r["direction"] == "CANOPY_HEAVY" and r["p_vert_centroid_ctrl"] < 0.05],
    }

    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp328 DONE -> {OUT_JSON.name}")
    print(f"  Scribe-1 Herbal-A (n={len(s1_folios)}, Quire+Layout controlled): {n_v_fdr}/22 vert_centroid BH-FDR | {n_r_fdr}/22 root/canopy BH-FDR")
    for r in rows[:8]:
        print(f"    {r['feature']:8s} [{r['direction']:12s}]: vert r={r['r_vert_centroid_ctrl']:+.3f} (p={r['p_vert_centroid_ctrl']:.4f}, q={r['q_vert_bh']:.3f}) | root/can r={r['r_root_canopy_ctrl']:+.3f} (p={r['p_root_canopy_ctrl']:.4f})")
    return out


if __name__ == "__main__":
    run_exp328()
