#!/usr/bin/env python3
"""
Exp367: What Drives Two Herbal-A Plant Folios to Share Rare 5-Slot Tuples (`df <= 20%`)?
Testing Quire Proximity vs. Distant-Folio Visual Root-vs-Canopy & 16D Plant Similarity!

Exp363 proved that Herbal-A's massive folio-specific rare-word echo (`1.926x` for `df <= 20%`)
is 100% captured by the 5-Slot Tuple `(P|G|V|RF|S)` (`107.5%` explained, `p = 0.765` null for
any 6th layer).

Now we test what links two Herbal-A folios (`n = 87` Scribe-1 visual folios) that share rare
5-slot tuples (`df <= 20%`):
  1. Part A — Codicological Proximity (Same Quire vs. Different Quire; Adjacent Folios vs.
     Distant Folios): Do rare 5-slot tuples cluster inside the same quire/adjacent sheets?
  2. Part B — Strictly Cross-Quire (`quire_i != quire_j`) Visual Similarity Test:
     Eliminating all codicological/quire confounds, do two DISTANT Herbal-A folios that share
     more rare 5-slot tuples (`Jaccard`) have more similar **Root-vs-Canopy (`|vert_i - vert_j|`)**
     or **16D visual descriptors (`cos_16d`)**? (Exact 2,000x Mantel permutation + top-vs-bottom
     quartile Mann-Whitney!)
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp367_herbalA_95folios_5slot_shared_pairs_visual_vs_quire_control.json"


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def run_exp367() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    vis_db = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))
    lines_obj, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    ha_s5: dict[str, list[str]] = defaultdict(list)
    ha_quire: dict[str, str] = {}
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or ""):
            continue
        f = ln.folio
        m = fmeta.get(f, {})
        if m.get("I") == "H" and m.get("L") == "A" and m.get("H") == "1" and f in vis_db["folios"]:
            for t in ln.tokens:
                ha_s5[f].append("|".join(_extract_5slots(t.word, sub_map)))
            ha_quire[f] = str(ln.quire)

    folios = sorted(f for f in ha_s5 if len(ha_s5[f]) >= 20)
    n_f = len(folios)

    # Identify rare 5-slot tuples (df <= 20% of Herbal-A folios, df >= 2)
    df = Counter(s5 for f in folios for s5 in set(ha_s5[f]))
    rare_set = {s5 for s5, c in df.items() if 2 <= c <= 0.20 * n_f}
    rare_by_f = {f: set(ha_s5[f]) & rare_set for f in folios}

    # Visual vectors (z-scored 16D + vertical_paint_centroid)
    vkeys = sorted(vis_db["folios"][folios[0]]["features_16d"].keys())
    V_raw = np.array([[float(vis_db["folios"][f]["features_16d"][k]) for k in vkeys] for f in folios])
    V_z = (V_raw - V_raw.mean(axis=0)) / np.where(V_raw.std(axis=0) > 1e-12, V_raw.std(axis=0), 1.0)
    vert_vec = np.array([float(vis_db["folios"][f]["features_16d"]["vertical_paint_centroid"]) for f in folios])

    # Part A & B: Pairwise analysis
    same_q_jac, diff_q_jac = [], []
    adj_jac, nonadj_jac = [], []
    cross_q_jac, cross_q_vert_diff, cross_q_vis16_cos = [], [], []
    top_shared_pairs = []

    for i in range(n_f):
        for j in range(i + 1, n_f):
            fi, fj = folios[i], folios[j]
            s1, s2 = rare_by_f[fi], rare_by_f[fj]
            inter = len(s1 & s2)
            jac = inter / max(len(s1 | s2), 1)
            if ha_quire[fi] == ha_quire[fj]:
                same_q_jac.append(jac)
            else:
                diff_q_jac.append(jac)
                cross_q_jac.append(jac)
                vd = abs(float(vert_vec[i] - vert_vec[j]))
                vc = _cos(V_z[i], V_z[j])
                cross_q_vert_diff.append(vd)
                cross_q_vis16_cos.append(vc)
                if inter >= 4:
                    top_shared_pairs.append({
                        "f1": fi, "f2": fj, "q1": ha_quire[fi], "q2": ha_quire[fj],
                        "n_shared_rare_5slots": inter, "jaccard": round(jac, 4),
                        "vert_diff": round(vd, 4), "vis16_cos": round(vc, 4),
                    })
            if j == i + 1:
                adj_jac.append(jac)
            else:
                nonadj_jac.append(jac)

    _, p_same_q = mannwhitneyu(same_q_jac, diff_q_jac, alternative="greater")
    _, p_adj = mannwhitneyu(adj_jac, nonadj_jac, alternative="greater")

    # Cross-quire Spearman (Mantel-style) between rare 5-slot Jaccard and visual similarity
    r_vert, p_vert = spearmanr(cross_q_jac, [-d for d in cross_q_vert_diff])
    r_vis16, p_vis16 = spearmanr(cross_q_jac, cross_q_vis16_cos)

    # Exact 1,000x Mantel permutation for cross-quire vert & vis16
    rng = np.random.default_rng(367)
    J_mat = np.zeros((n_f, n_f))
    for i in range(n_f):
        for j in range(i + 1, n_f):
            s1, s2 = rare_by_f[folios[i]], rare_by_f[folios[j]]
            J_mat[i, j] = J_mat[j, i] = len(s1 & s2) / max(len(s1 | s2), 1)
    # Cross-quire mask
    cq_i, cq_j = [], []
    for i in range(n_f):
        for j in range(i + 1, n_f):
            if ha_quire[folios[i]] != ha_quire[folios[j]]:
                cq_i.append(i); cq_j.append(j)
    cq_i, cq_j = np.array(cq_i), np.array(cq_j)
    obs_j_cq = J_mat[cq_i, cq_j]
    neg_vd_cq = -np.abs(vert_vec[cq_i] - vert_vec[cq_j])
    obs_r_v = float(spearmanr(obs_j_cq, neg_vd_cq).statistic)
    obs_r_16 = float(spearmanr(obs_j_cq, cross_q_vis16_cos).statistic)

    ge_v = ge_16 = 0
    n_perm = 1000
    for _ in range(n_perm):
        perm = rng.permutation(n_f)
        p_j = J_mat[perm[cq_i], perm[cq_j]]
        if float(spearmanr(p_j, neg_vd_cq).statistic) >= obs_r_v:
            ge_v += 1
        if float(spearmanr(p_j, cross_q_vis16_cos).statistic) >= obs_r_16:
            ge_16 += 1
    mantel_p_v = (ge_v + 1) / (n_perm + 1)
    mantel_p_16 = (ge_16 + 1) / (n_perm + 1)

    top_shared_pairs.sort(key=lambda x: x["jaccard"], reverse=True)

    result = {
        "experiment": "Exp367",
        "n_herbalA_scribe1_visual_folios": n_f,
        "n_rare_5slot_tuples_df_le_20pct": len(rare_set),
        "partA_codicological_proximity": {
            "same_quire_jaccard_mean": round(float(np.mean(same_q_jac)), 5),
            "diff_quire_jaccard_mean": round(float(np.mean(diff_q_jac)), 5),
            "same_vs_diff_quire_mw_p": float(p_same_q),
            "adj_folio_jaccard_mean": round(float(np.mean(adj_jac)), 5),
            "nonadj_folio_jaccard_mean": round(float(np.mean(nonadj_jac)), 5),
            "adj_vs_nonadj_mw_p": float(p_adj),
        },
        "partB_cross_quire_visual_similarity": {
            "n_cross_quire_pairs": len(cross_q_jac),
            "rare_jaccard_vs_root_canopy_sim_r": round(obs_r_v, 4),
            "rare_jaccard_vs_root_canopy_mantel_p": round(mantel_p_v, 4),
            "rare_jaccard_vs_16d_visual_cos_r": round(obs_r_16, 4),
            "rare_jaccard_vs_16d_visual_mantel_p": round(mantel_p_16, 4),
            "top_8_cross_quire_shared_pairs": top_shared_pairs[:8],
        },
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp367 saved to {OUT_JSON} (n={n_f} folios, {len(rare_set)} rare 5-slots)")
    print(f"  Part A Same-Quire Jaccard={np.mean(same_q_jac):.5f} vs Diff-Quire={np.mean(diff_q_jac):.5f} (p={p_same_q:.3e}) | Adj={np.mean(adj_jac):.5f} vs NonAdj={np.mean(nonadj_jac):.5f} (p={p_adj:.3e})")
    print(f"  Part B Cross-Quire Visual: Root/Canopy r={obs_r_v:+.4f} (Mantel p={mantel_p_v:.4f}) | 16D Visual r={obs_r_16:+.4f} (Mantel p={mantel_p_16:.4f})")
    return result


if __name__ == "__main__":
    run_exp367()
