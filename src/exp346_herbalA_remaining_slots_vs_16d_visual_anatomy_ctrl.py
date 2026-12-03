#!/usr/bin/env python3
"""
Exp346: Exhaustive Simultaneous Quire + Layout Controlled 22-Slot x 16D Visual Anatomy Scan
on Scribe-1 Currier-A Herbal Folios (n = 87, 352 Controlled Pairs, BH-FDR).

In Exp328, testing vertical_paint_centroid & root_to_canopy revealed both t-slots (RF:t, G:t)
code Root-Heavy plants while RF:h & P:ch code Canopy-Heavy plants.
Here we scan ALL 22 RULEBOOK_22 5-slot features against ALL 16D botanical visual features
(352 pairs) under simultaneous Within-Quire + TextLen + PaintArea control, asking:
  - Does ANY other 5-slot feature (P:d, P:s, P:y, G:p, G:f, S:ol, S:or, S:aiin, S:m, etc.)
    encode ANY other botanical visual property (blue/red/green/umber pigment, leaf serration,
    root branching, canopy blossom, horizontal asymmetry, hue entropy) after 352-way BH-FDR?
  - Or is the Root-vs-Canopy vertical axis the ONLY surviving visual-to-5-slot signal in Herbal-A?
"""
import json
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots
from exp305_all_label_types_5slot_physical_taxonomy import _bh_fdr
from exp313_90fig_milestone_unified_5slot_physical_functional_rulebook import RULEBOOK_22
from exp323_scribe1_herbal_root_canopy_quire_controlled_verdict import _residualize

OUT_JSON = ROOT / "results" / "exp346_herbalA_remaining_slots_vs_16d_visual_anatomy_ctrl.json"


def run_exp346() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    vis_db = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    feats_22 = [r[1] for r in RULEBOOK_22]
    f2i = {ft: i for i, ft in enumerate(feats_22)}

    fol_ws = defaultdict(list)
    fol_lns = defaultdict(int)
    fol_meta = {}
    for ln in lines_obj:
        if ln.section == "H" and "P" in str(ln.locus_type or ""):
            fol_ws[ln.folio].extend(t.word for t in ln.tokens)
            fol_lns[ln.folio] += 1
            fol_meta[ln.folio] = (str(ln.language), str(ln.hand), str(ln.quire))

    v_folios = vis_db.get("folios", {})
    s1_folios = sorted(
        f for f in fol_ws
        if f in v_folios and len(fol_ws[f]) >= 20 and fol_meta[f][0] == "A" and fol_meta[f][1] == "1"
    )
    n = len(s1_folios)
    quires = [fol_meta[f][2] for f in s1_folios]
    uniq_q = sorted(set(quires))
    vis_keys = sorted(v_folios[s1_folios[0]]["features_16d"].keys())

    # Build Quire + Layout covariate matrix
    X_ctrl = np.zeros((n, len(uniq_q) + 3), dtype=float)
    M_slot = np.zeros((n, len(feats_22)), dtype=float)
    M_vis = np.zeros((n, len(vis_keys)), dtype=float)
    for i, f in enumerate(s1_folios):
        X_ctrl[i, uniq_q.index(quires[i])] = 1.0
        ws = fol_ws[f]
        X_ctrl[i, len(uniq_q)] = float(len(ws))
        X_ctrl[i, len(uniq_q) + 1] = float(fol_lns[f])
        f16 = v_folios[f]["features_16d"]
        X_ctrl[i, len(uniq_q) + 2] = float(f16["total_illustration_pct"])
        for w in ws:
            for ft in _extract_5slots(w, sub_map):
                if ft in f2i:
                    M_slot[i, f2i[ft]] += 1.0 / len(ws)
        for k_idx, vk in enumerate(vis_keys):
            M_vis[i, k_idx] = float(f16[vk])

    # Residualize all slot & visual columns
    S_res = np.column_stack([_residualize(M_slot[:, j], X_ctrl) for j in range(len(feats_22))])
    V_res = np.column_stack([_residualize(M_vis[:, k], X_ctrl) for k in range(len(vis_keys))])

    # Test all 22 x 16 = 352 pairs (excluding total_illustration_pct which is controlled -> 22 x 15 = 330 pairs)
    pairs = []
    for j, ft in enumerate(feats_22):
        if np.std(M_slot[:, j]) < 1e-12:
            continue
        for k, vk in enumerate(vis_keys):
            if vk == "total_illustration_pct" or np.std(M_vis[:, k]) < 1e-12:
                continue
            r_v, p_v = spearmanr(S_res[:, j], V_res[:, k])
            pairs.append({
                "slot_feature": ft,
                "visual_feature": vk,
                "r_quire_layout_ctrl": round(float(r_v), 4),
                "p": float(p_v),
            })

    qs = _bh_fdr([p["p"] for p in pairs])
    for row, qv in zip(pairs, qs):
        row["q_bh_all"] = float(qv)
    pairs.sort(key=lambda x: x["p"])

    # Separate Root/Canopy vertical features vs Non-Vertical features (color, serration, asymmetry, hue)
    vert_set = {"vertical_paint_centroid", "root_to_canopy_ratio", "top_canopy_paint_pct", "bot_root_paint_pct"}
    non_vert_pairs = [p for p in pairs if p["visual_feature"] not in vert_set]
    qs_nv = _bh_fdr([p["p"] for p in non_vert_pairs])
    for row, qv in zip(non_vert_pairs, qs_nv):
        row["q_bh_nonvert"] = float(qv)

    out = {
        "experiment": "Exp346_HerbalA_Exhaustive_22Slot_x_15Visual_Quire_Layout_Controlled_Scan",
        "n_scribe1_herbalA_folios": n,
        "n_total_pairs_tested": len(pairs),
        "n_surviving_global_bh_fdr_005": sum(1 for p in pairs if p["q_bh_all"] < 0.05),
        "min_global_q": round(float(min(p["q_bh_all"] for p in pairs)), 4),
        "top_10_pairs_overall": pairs[:10],
        "non_vertical_visual_audit": {
            "n_nonvert_pairs": len(non_vert_pairs),
            "n_surviving_nonvert_bh_fdr_005": sum(1 for p in non_vert_pairs if p["q_bh_nonvert"] < 0.05),
            "min_nonvert_q": round(float(min(p["q_bh_nonvert"] for p in non_vert_pairs)), 4),
            "top_5_nonvert_pairs": non_vert_pairs[:5],
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON.relative_to(ROOT)}")
    print(f"\n=== EXHAUSTIVE 22-SLOT x 15-VISUAL SCAN (n={n} Scribe-1 Herbal-A, {len(pairs)} pairs) ===")
    print(f"  Global BH-FDR < 0.05 survivors: {out['n_surviving_global_bh_fdr_005']} (min q={out['min_global_q']:.4f})")
    for p in pairs[:8]:
        print(f"    {p['slot_feature']:8s} x {p['visual_feature']:28s}: r={p['r_quire_layout_ctrl']:+.4f} (p={p['p']:.4f}, q={p['q_bh_all']:.3f})")
    print(f"\n=== NON-VERTICAL VISUALS (COLOR / SERRATION / ASYMMETRY / HUE): {out['non_vertical_visual_audit']['n_surviving_nonvert_bh_fdr_005']} FDR hits (min q={out['non_vertical_visual_audit']['min_nonvert_q']:.4f}) ===")
    for p in non_vert_pairs[:5]:
        print(f"    {p['slot_feature']:8s} x {p['visual_feature']:28s}: r={p['r_quire_layout_ctrl']:+.4f} (p={p['p']:.4f}, q_nv={p['q_bh_nonvert']:.3f})")
    return out


if __name__ == "__main__":
    run_exp346()
