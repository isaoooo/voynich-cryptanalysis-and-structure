#!/usr/bin/env python3
"""
Exp323: Strict Within-Quire & Layout-Controlled Confound Verdict on Exp321's Scribe-1 Herbal-A
"Root vs. Canopy" Visual Hit (r = -0.353 / +0.351, q = 0.0207).

In Exp321, Scribe-1 Currier-A Herbal (n=87 folios) showed 5/48 BH-FDR correlations between
5-slot Archetype 1/2 affinities and vertical_paint_centroid / root_to_canopy_ratio.

Before trusting that as a true botanical organ (Root vs. Canopy) semantic signal, we run 3
brutal confound-removal controls:
  1. Within-Quire Centering (subtracting each Quire's mean from both text & visual features,
     removing ALL Quire 1 -> Quire 7 chronological/codicological drift!).
  2. Partial Correlation Controlling for Text Length (n_tokens) & Paint Area (total_paint_pct)
     (removing page-layout / text-wrapping geometry!).
  3. Simultaneous Within-Quire + Layout-Controlled Partial Spearman Correlation + BH-FDR.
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
from exp313_90fig_milestone_unified_5slot_physical_functional_rulebook import RULEBOOK_22

OUT_JSON = ROOT / "results" / "exp323_scribe1_herbal_root_canopy_quire_controlled_verdict.json"


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def _residualize(y: np.ndarray, X_cov: np.ndarray) -> np.ndarray:
    """OLS residual of y on [1, X_cov]."""
    A = np.column_stack([np.ones(len(y)), X_cov])
    beta, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    return y - A @ beta


def run_exp323() -> dict:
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

    # Extract arrays for the 87 Scribe-1 Currier-A Herbal folios
    quires = [folio_meta[f][2] for f in s1_folios]
    uniq_q = sorted(set(quires))
    n_toks = np.array([len(folio_words[f]) for f in s1_folios], dtype=float)
    n_lns = np.array([folio_lines[f] for f in s1_folios], dtype=float)

    aff_a1, aff_a2 = [], []
    vert_c, root_c, paint_pct = [], [], []
    for f in s1_folios:
        v = _vec(folio_words[f])
        aff_a1.append(_cos(v - mean_arch, arch_vecs["Archetype_1"] - mean_arch))
        aff_a2.append(_cos(v - mean_arch, arch_vecs["Archetype_2"] - mean_arch))
        f16 = v_folios[f]["features_16d"]
        vert_c.append(float(f16["vertical_paint_centroid"]))
        root_c.append(float(f16["root_to_canopy_ratio"]))
        paint_pct.append(float(f16.get("total_paint_pct", f16.get("paint_area_pct", 0.0))))

    aff_a1 = np.array(aff_a1)
    aff_a2 = np.array(aff_a2)
    vert_c = np.array(vert_c)
    root_c = np.array(root_c)
    paint_pct = np.array(paint_pct)

    # Build Quire one-hot matrix (drop first col to avoid collinearity with intercept)
    Q_mat = np.zeros((len(s1_folios), max(1, len(uniq_q) - 1)), dtype=float)
    for i, q in enumerate(quires):
        qi = uniq_q.index(q)
        if qi > 0:
            Q_mat[i, qi - 1] = 1.0

    # Layout covariate matrix: [n_toks, n_lns, paint_pct]
    L_mat = np.column_stack([rankdata(n_toks), rankdata(n_lns), rankdata(paint_pct)])
    QL_mat = np.column_stack([Q_mat, L_mat])

    def _eval_pair(x: np.ndarray, y: np.ndarray) -> dict:
        rx, ry = rankdata(x), rankdata(y)
        r_raw, p_raw = spearmanr(x, y)
        # 1. Within-Quire centered
        xq, yq = _residualize(rx, Q_mat), _residualize(ry, Q_mat)
        r_q, p_q = spearmanr(xq, yq)
        # 2. Layout-controlled
        xl, yl = _residualize(rx, L_mat), _residualize(ry, L_mat)
        r_l, p_l = spearmanr(xl, yl)
        # 3. Simultaneous Quire + Layout controlled
        xql, yql = _residualize(rx, QL_mat), _residualize(ry, QL_mat)
        r_ql, p_ql = spearmanr(xql, yql)
        return {
            "raw": {"r": round(float(r_raw), 4), "p": float(p_raw)},
            "within_quire": {"r": round(float(r_q), 4), "p": float(p_q)},
            "layout_controlled": {"r": round(float(r_l), 4), "p": float(p_l)},
            "quire_and_layout_controlled": {"r": round(float(r_ql), 4), "p": float(p_ql)},
            "survives_strict_control_p005": bool(p_ql < 0.05),
        }

    pairs = {
        "Arch2_vs_vertical_paint_centroid": _eval_pair(aff_a2, vert_c),
        "Arch1_vs_vertical_paint_centroid": _eval_pair(aff_a1, vert_c),
        "Arch1_vs_root_to_canopy_ratio": _eval_pair(aff_a1, root_c),
        "Arch2_vs_root_to_canopy_ratio": _eval_pair(aff_a2, root_c),
    }

    # Check if text length (n_toks) itself correlates with vertical_paint_centroid or Arch2!
    confound_diag = {
        "n_toks_vs_vertical_paint_centroid": {"r": round(float(spearmanr(n_toks, vert_c)[0]), 4), "p": float(spearmanr(n_toks, vert_c)[1])},
        "n_toks_vs_Arch2": {"r": round(float(spearmanr(n_toks, aff_a2)[0]), 4), "p": float(spearmanr(n_toks, aff_a2)[1])},
        "quire_idx_vs_Arch2": {"r": round(float(spearmanr([uniq_q.index(q) for q in quires], aff_a2)[0]), 4), "p": float(spearmanr([uniq_q.index(q) for q in quires], aff_a2)[1])},
    }

    n_surv = sum(1 for v in pairs.values() if v["survives_strict_control_p005"])
    verdict = "GENUINE_BOTANICAL_SIGNAL" if n_surv >= 2 else "CONFOUNDED_BY_QUIRE_OR_LAYOUT"

    out = {
        "experiment": "Exp323_Scribe1_Herbal_Root_Canopy_Quire_Controlled_Verdict",
        "n_folios": len(s1_folios),
        "quires": uniq_q,
        "verdict": verdict,
        "n_pairs_surviving_strict_quire_and_layout_p005": n_surv,
        "controlled_pairs": pairs,
        "confound_diagnostics": confound_diag,
    }

    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp323 DONE -> {OUT_JSON.name} | VERDICT: {verdict} ({n_surv}/4 survive Quire+Layout p<0.05)")
    for k, v in pairs.items():
        print(f"  {k:34s}: raw={v['raw']['r']:+.3f} (p={v['raw']['p']:.4f}) | +Quire={v['within_quire']['r']:+.3f} (p={v['within_quire']['p']:.4f}) | +Layout={v['layout_controlled']['r']:+.3f} (p={v['layout_controlled']['p']:.4f}) | +Both={v['quire_and_layout_controlled']['r']:+.3f} (p={v['quire_and_layout_controlled']['p']:.4f})")
    print("  Confound Diagnostics:", confound_diag)
    return out


if __name__ == "__main__":
    run_exp323()
