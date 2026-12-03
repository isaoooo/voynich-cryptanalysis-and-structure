#!/usr/bin/env python3
"""
Exp348: What Drives Balneo's 6 Folio-Locked 5-Slot Settings?
Tests Visual 16D Descriptors, Conjoint Bifolia, Recto/Verso, and Same-Folio Nymph Label (`Lb`)
& Structural Layout Density across all 19 Scribe-2 Balneo Prose Folios (`f75r..f84v`).

Follows up on Exp347, which solved the Balneo Paradox by proving that sequential page order
is completely null (r = +0.0526, p = 0.740), yet blind Top-Half -> Bottom-Half PC1 replicates
(r = +0.5579, p = 0.0131) via 6 folio-locked 5-slot settings (P:ch, V:e, V:o, G:k, P:o, P:qo).

  1. Part A — Exhaustive 7 Balneo Targets (PC1 + 6 locked slots) x 16D Visual Descriptors
     (112 pairs, Spearman + Global BH-FDR) on the 19 Scribe-2 Balneo folios.
  2. Part B — Physical Codex Structure: Conjoint Bifolio Similarity (Quire 13 pairs:
     f75/f84, f76/f83, f77/f82, f78/f81, f79/f80) and Recto vs. Verso Side Test.
  3. Part C — Same-Folio Structural & Diagram Correlates: Nymph Label (`Lb`) count & density,
     Paragraph count, Tokens-per-Paragraph, Line count, and Para-Initial (`P0`) Gallows rate
     vs. Balneo PC1 and the 6 locked 5-slot settings.
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots
from exp313_90fig_milestone_unified_5slot_physical_functional_rulebook import RULEBOOK_22

OUT_JSON = ROOT / "results" / "exp348_balneo_6locked_slots_vs_16d_visual_and_bifolium_structure.json"

LOCKED_6 = ["P:ch", "V:e", "V:o", "G:k", "P:o", "P:qo"]

# Quire 13 conjoint bifolium sheets (sheet 1..5)
BIFOLIUM_SHEET = {
    "f75": 1, "f84": 1,
    "f76": 2, "f83": 2,
    "f77": 3, "f82": 3,
    "f78": 4, "f81": 4,
    "f79": 5, "f80": 5,
}


def _bh_fdr(pvals: list[float]) -> list[float]:
    n = len(pvals)
    order = sorted(range(n), key=lambda i: pvals[i])
    qvals = [1.0] * n
    prev = 1.0
    for rank_idx in range(n - 1, -1, -1):
        i = order[rank_idx]
        q = min(prev, pvals[i] * n / (rank_idx + 1))
        qvals[i] = q
        prev = q
    return qvals


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _slot_vec(words: list[str], feat_keys: list[str], sub_map: dict[str, str]) -> np.ndarray:
    c = Counter()
    for w in words:
        for ft in _extract_5slots(w, sub_map):
            c[ft] += 1
    tot = max(len(words), 1)
    return np.array([c[k] / tot for k in feat_keys], dtype=float)


def run_exp348() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    vis_db = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))

    # Collect Balneo prose tokens & structural metrics per folio
    prose_by_folio: dict[str, list[str]] = defaultdict(list)
    n_lines_by_folio: Counter = Counter()
    n_paras_by_folio: Counter = Counter()
    n_p0_gallows_by_folio: Counter = Counter()
    n_p0_lines_by_folio: Counter = Counter()
    n_lb_tokens_by_folio: Counter = Counter()
    n_lb_lines_by_folio: Counter = Counter()

    for ln in lines_obj:
        f = ln.folio
        if ln.section != "B":
            continue
        loc = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        if "L" in loc:
            n_lb_lines_by_folio[f] += 1
            n_lb_tokens_by_folio[f] += len(ws)
            continue
        if "P" not in loc:
            continue
        prose_by_folio[f].extend(ws)
        n_lines_by_folio[f] += 1
        if ln.is_para_start_line:
            n_paras_by_folio[f] += 1
            n_p0_lines_by_folio[f] += 1
            _, g0, _, _, _ = _extract_5slots(ws[0], sub_map)
            if g0 in {"G:k", "G:t", "G:p", "G:f"}:
                n_p0_gallows_by_folio[f] += 1

    # Match the exact 19 Scribe-2 Balneo prose folios present in visual descriptors (f75r..f84v, excl f76r)
    folios = sorted(f for f in prose_by_folio if f in vis_db["folios"] and len(prose_by_folio[f]) >= 50)
    n_f = len(folios)

    feat_keys = sorted(r[1] for r in RULEBOOK_22)
    X_full = np.vstack([_slot_vec(prose_by_folio[f], feat_keys, sub_map) for f in folios])
    # Compute full-folio PC1 (aligned so V:e > 0)
    Xc = X_full - X_full.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    pc1 = Xc @ vt[0]
    ve_idx = feat_keys.index("V:e")
    if spearmanr(pc1, X_full[:, ve_idx]).statistic < 0:
        pc1 = -pc1

    # Build target dictionary: PC1 + 6 locked slots
    targets = {"Balneo_PC1": pc1}
    for k in LOCKED_6:
        targets[k] = X_full[:, feat_keys.index(k)]

    # ── Part A: 7 Targets x 16D Visual Descriptors (112 pairs) ──
    vis_keys = sorted(vis_db["folios"][folios[0]]["features_16d"].keys())
    vis_mat = {vk: np.array([float(vis_db["folios"][f]["features_16d"][vk]) for f in folios]) for vk in vis_keys}

    pairs_112 = []
    for tname, tvec in targets.items():
        for vk in vis_keys:
            r, p = spearmanr(tvec, vis_mat[vk])
            pairs_112.append({
                "target": tname,
                "visual_feature": vk,
                "spearman_r": round(float(r), 4),
                "p_value": float(p),
            })
    q_all = _bh_fdr([x["p_value"] for x in pairs_112])
    for x, q in zip(pairs_112, q_all):
        x["q_global_112"] = round(float(q), 5)
    pairs_112.sort(key=lambda x: x["p_value"])
    n_vis_fdr = sum(1 for x in pairs_112 if x["q_global_112"] < 0.05)

    # Focused water/fluid visual test on PC1 (5 pre-registered visual features)
    water_keys = [
        "green_foliage_pct",
        "blue_pigment_pct",
        "total_illustration_pct",
        "vertical_paint_centroid",
        "horiz_paint_right_minus_left_pct",
    ]
    water_pc1 = [x for x in pairs_112 if x["target"] == "Balneo_PC1" and x["visual_feature"] in water_keys]
    q_water = _bh_fdr([x["p_value"] for x in water_pc1])
    for x, q in zip(water_pc1, q_water):
        x["q_water_5"] = round(float(q), 5)

    # ── Part B: Conjoint Bifolium & Recto-vs-Verso Physical Structure ──
    # Pairwise cosine on the 6 locked slots (z-scored) and full 22-slot centered
    X6 = np.column_stack([targets[k] for k in LOCKED_6])
    X6_z = (X6 - X6.mean(axis=0)) / np.where(X6.std(axis=0) > 1e-12, X6.std(axis=0), 1.0)

    conjoint_sims, non_conjoint_sims = [], []
    same_leaf_sims, diff_leaf_sims = [], []
    for i in range(n_f):
        for j in range(i + 1, n_f):
            fi, fj = folios[i], folios[j]
            li, lj = fi[:-1], fj[:-1]
            sim = _cos(X6_z[i], X6_z[j])
            if li == lj:
                same_leaf_sims.append(sim)
            else:
                diff_leaf_sims.append(sim)
            if BIFOLIUM_SHEET[li] == BIFOLIUM_SHEET[lj] and li != lj:
                conjoint_sims.append(sim)
            elif li != lj:
                non_conjoint_sims.append(sim)

    u_conj, p_conj = mannwhitneyu(conjoint_sims, non_conjoint_sims, alternative="greater")
    u_leaf, p_leaf = mannwhitneyu(same_leaf_sims, diff_leaf_sims, alternative="greater")

    # Recto vs Verso test on PC1 and each of the 6 locked slots
    recto_idx = [i for i, f in enumerate(folios) if f.endswith("r")]
    verso_idx = [i for i, f in enumerate(folios) if f.endswith("v")]
    rv_results = {}
    for tname, tvec in targets.items():
        r_vals = tvec[recto_idx]
        v_vals = tvec[verso_idx]
        _, p_rv = mannwhitneyu(r_vals, v_vals, alternative="two-sided")
        rv_results[tname] = {
            "recto_mean": round(float(np.mean(r_vals)), 4),
            "verso_mean": round(float(np.mean(v_vals)), 4),
            "diff_r_minus_v": round(float(np.mean(r_vals) - np.mean(v_vals)), 4),
            "p_value": round(float(p_rv), 5),
        }

    # ── Part C: Same-Folio Structural & Nymph-Label (`Lb`) Correlates ──
    struct_feats = {
        "n_prose_tokens": np.array([len(prose_by_folio[f]) for f in folios], dtype=float),
        "n_prose_lines": np.array([n_lines_by_folio[f] for f in folios], dtype=float),
        "n_paragraphs": np.array([n_paras_by_folio[f] for f in folios], dtype=float),
        "tokens_per_para": np.array([len(prose_by_folio[f]) / max(n_paras_by_folio[f], 1) for f in folios], dtype=float),
        "n_nymph_labels_Lb": np.array([n_lb_tokens_by_folio[f] for f in folios], dtype=float),
        "nymph_label_density_Lb_per_100tok": np.array([100.0 * n_lb_tokens_by_folio[f] / max(len(prose_by_folio[f]), 1) for f in folios], dtype=float),
        "p0_gallows_rate": np.array([n_p0_gallows_by_folio[f] / max(n_p0_lines_by_folio[f], 1) for f in folios], dtype=float),
    }

    struct_pairs = []
    for tname, tvec in targets.items():
        for sk, svec in struct_feats.items():
            if np.std(svec) < 1e-12:
                r, p = 0.0, 1.0
            else:
                r, p = spearmanr(tvec, svec)
            struct_pairs.append({
                "target": tname,
                "structural_feature": sk,
                "spearman_r": round(float(r), 4),
                "p_value": float(p),
            })
    q_struct = _bh_fdr([x["p_value"] for x in struct_pairs])
    for x, q in zip(struct_pairs, q_struct):
        x["q_struct_49"] = round(float(q), 5)
    struct_pairs.sort(key=lambda x: x["p_value"])
    n_struct_fdr = sum(1 for x in struct_pairs if x["q_struct_49"] < 0.05)

    # Folio-level summary table sorted by Balneo PC1
    folio_table = []
    for i, f in enumerate(folios):
        folio_table.append({
            "folio": f,
            "bifolium_sheet": BIFOLIUM_SHEET[f[:-1]],
            "side": f[-1],
            "pc1": round(float(pc1[i]), 4),
            "n_prose_tokens": int(struct_feats["n_prose_tokens"][i]),
            "n_paragraphs": int(struct_feats["n_paragraphs"][i]),
            "n_nymph_labels_Lb": int(struct_feats["n_nymph_labels_Lb"][i]),
            "P_ch": round(float(targets["P:ch"][i]), 4),
            "V_e": round(float(targets["V:e"][i]), 4),
            "V_o": round(float(targets["V:o"][i]), 4),
            "G_k": round(float(targets["G:k"][i]), 4),
            "P_o": round(float(targets["P:o"][i]), 4),
            "P_qo": round(float(targets["P:qo"][i]), 4),
        })
    folio_table.sort(key=lambda x: x["pc1"], reverse=True)

    result = {
        "experiment": "Exp348",
        "n_balneo_folios": n_f,
        "folios": folios,
        "partA_visual_16d_vs_7targets": {
            "n_pairs": len(pairs_112),
            "n_global_fdr_lt_005": n_vis_fdr,
            "min_q_global": pairs_112[0]["q_global_112"],
            "top_8_pairs": pairs_112[:8],
            "water_focused_pc1_5": water_pc1,
        },
        "partB_physical_codex_structure": {
            "conjoint_bifolium_cos_mean": round(float(np.mean(conjoint_sims)), 4),
            "non_conjoint_cos_mean": round(float(np.mean(non_conjoint_sims)), 4),
            "conjoint_mw_p_greater": round(float(p_conj), 5),
            "same_leaf_r_vs_v_cos_mean": round(float(np.mean(same_leaf_sims)), 4),
            "diff_leaf_cos_mean": round(float(np.mean(diff_leaf_sims)), 4),
            "same_leaf_mw_p_greater": round(float(p_leaf), 5),
            "recto_vs_verso": rv_results,
        },
        "partC_structural_and_nymph_label_correlates": {
            "n_pairs": len(struct_pairs),
            "n_fdr_lt_005": n_struct_fdr,
            "min_q_struct": struct_pairs[0]["q_struct_49"],
            "top_10_pairs": struct_pairs[:10],
        },
        "folio_summary_sorted_by_pc1": folio_table,
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp348 saved to {OUT_JSON}")
    print(f"  Part A Visual 112 pairs: {n_vis_fdr}/112 FDR<0.05 (min q={pairs_112[0]['q_global_112']}, top={pairs_112[0]['target']} x {pairs_112[0]['visual_feature']} r={pairs_112[0]['spearman_r']} p={pairs_112[0]['p_value']:.5f})")
    print(f"  Part B Conjoint cos={np.mean(conjoint_sims):.4f} vs non={np.mean(non_conjoint_sims):.4f} (p={p_conj:.5f}); Same-leaf r/v cos={np.mean(same_leaf_sims):.4f} vs diff={np.mean(diff_leaf_sims):.4f} (p={p_leaf:.5f})")
    print(f"  Part B Recto vs Verso PC1: p={rv_results['Balneo_PC1']['p_value']:.5f} (r={rv_results['Balneo_PC1']['recto_mean']:.4f}, v={rv_results['Balneo_PC1']['verso_mean']:.4f})")
    print(f"  Part C Structural 49 pairs: {n_struct_fdr}/49 FDR<0.05 (min q={struct_pairs[0]['q_struct_49']}, top={struct_pairs[0]['target']} x {struct_pairs[0]['structural_feature']} r={struct_pairs[0]['spearman_r']} p={struct_pairs[0]['p_value']:.5f})")
    return result


if __name__ == "__main__":
    run_exp348()
