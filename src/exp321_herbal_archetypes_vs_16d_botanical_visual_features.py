#!/usr/bin/env python3
"""
Exp321: Testing Herbal Folio 5-Slot Recipe-Archetype Affinities (Arch0 Balneo/Fluid,
Arch1 Nominal/Timing, Arch2 Botanical/Pharma) Against Yale Beinecke 16D Visual Descriptors.

Evaluates honestly whether the visual properties of painted Herbal plants (16D pigment,
ink-density, and color-balance descriptors from data/ms408_folio_visual_descriptors.json)
correlate with each Herbal folio's 5-slot affinity for Quire-20's 3 recipe archetypes:
  1. All Herbal Folios with visual descriptors (n ~ 115, 48 tests + BH-FDR).
  2. Strictly Within Currier-B Herbal (H_B) — zero A/B dialect confound (48 tests + BH-FDR).
  3. Strictly Within Scribe-1 Currier-A Herbal (H_A) — zero scribe/dialect confound (48 tests + BH-FDR).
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

OUT_JSON = ROOT / "results" / "exp321_herbal_archetypes_vs_16d_botanical_visual_features.json"


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def run_exp321() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    r318 = json.loads((ROOT / "results/exp318_quire20_239_recipes_unsupervised_5slot_clustering.json").read_text(encoding="utf-8"))
    vdesc = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    feats_22 = [r[1] for r in RULEBOOK_22]
    f2i = {ft: i for i, ft in enumerate(feats_22)}
    arch_names = ["Archetype_0", "Archetype_1", "Archetype_2"]
    arch_vecs = {a: np.array(r318["k3_archetype_profiles"][a]["mean_22feat_raw"], dtype=float) for a in arch_names}
    mean_arch = np.mean([arch_vecs[a] for a in arch_names], axis=0)

    def _vec(words: list[str]) -> np.ndarray:
        v = np.zeros(len(feats_22), dtype=float)
        n = max(1, len(words))
        for w in words:
            for ft in _extract_5slots(w, sub_map):
                if ft in f2i:
                    v[f2i[ft]] += 1.0
        return v / n

    folio_words = defaultdict(list)
    folio_meta = {}
    for ln in lines_obj:
        if ln.section == "H" and "P" in str(ln.locus_type or ""):
            folio_words[ln.folio].extend(t.word for t in ln.tokens)
            folio_meta[ln.folio] = (str(ln.language), str(ln.hand))

    v_folios = vdesc.get("folios", {})
    # Discover 16D visual feature names
    sample_f = next(iter(v_folios.values()))
    vis_keys = sorted(sample_f["features_16d"].keys()) if isinstance(sample_f.get("features_16d"), dict) else []

    def _run_stratum(folio_list: list[str]) -> dict:
        if len(folio_list) < 10:
            return {"n_folios": len(folio_list), "n_tests": 0, "n_fdr_005": 0, "min_q": 1.0, "top_5": []}
        # Compute archetype affinity scores per folio
        aff = {a: [] for a in arch_names}
        vis_mat = {vk: [] for vk in vis_keys}
        for f in folio_list:
            v = _vec(folio_words[f])
            for a in arch_names:
                aff[a].append(_cos(v - mean_arch, arch_vecs[a] - mean_arch))
            f16 = v_folios[f]["features_16d"]
            for vk in vis_keys:
                vis_mat[vk].append(float(f16[vk]))

        rows = []
        for a in arch_names:
            for vk in vis_keys:
                rv, pv = spearmanr(aff[a], vis_mat[vk])
                if not np.isfinite(rv):
                    rv, pv = 0.0, 1.0
                rows.append({"archetype": a, "visual_feature": vk, "spearman_r": round(float(rv), 4), "p": float(pv)})
        qs = _bh_fdr([r["p"] for r in rows])
        for r, q in zip(rows, qs):
            r["q_bh"] = float(q)
        rows.sort(key=lambda x: x["p"])
        n_sig = sum(1 for r in rows if r["q_bh"] < 0.05)
        return {
            "n_folios": len(folio_list),
            "n_tests": len(rows),
            "n_fdr_005": n_sig,
            "min_q": round(float(rows[0]["q_bh"]), 4),
            "top_5": rows[:5],
        }

    all_h = sorted(f for f in folio_words if f in v_folios and len(folio_words[f]) >= 20)
    hb_list = [f for f in all_h if folio_meta[f][0] == "B"]
    ha_s1_list = [f for f in all_h if folio_meta[f][0] == "A" and folio_meta[f][1] == "1"]

    res_all = _run_stratum(all_h)
    res_hb = _run_stratum(hb_list)
    res_has1 = _run_stratum(ha_s1_list)

    out = {
        "experiment": "Exp321_Herbal_Archetypes_Vs_16D_Botanical_Visual_Features",
        "All_Herbal_Folios": res_all,
        "CurrierB_Herbal_Only": res_hb,
        "Scribe1_CurrierA_Herbal_Only": res_has1,
    }

    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp321 DONE -> {OUT_JSON.name}")
    for name, res in [("All Herbal", res_all), ("Currier-B Herbal", res_hb), ("Scribe-1 Currier-A Herbal", res_has1)]:
        top = res["top_5"][0] if res["top_5"] else {}
        print(f"  {name:26s} (n={res['n_folios']:3d}): {res['n_fdr_005']}/{res['n_tests']} BH-FDR < 0.05 (min q={res['min_q']:.4f}) | top: {top.get('archetype')} x {top.get('visual_feature')} r={top.get('spearman_r')} (p={top.get('p', 1):.4f})")
    return out


if __name__ == "__main__":
    run_exp321()
