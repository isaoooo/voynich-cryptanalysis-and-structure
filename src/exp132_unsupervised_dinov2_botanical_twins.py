#!/usr/bin/env python3
"""
Experiment 132: Unsupervised DINOv2 Botanical Visual Twins Re-Match of Exp104.

Replaces human Petersen-Stolfi visual annotations with 100% unsupervised DINOv2-ViT-S/14
nearest-neighbor visual plant twins (cross-quire, non-conjoint Herbal pairs ranked purely by
DINOv2 cosine similarity on whole-plant, canopy, foliage, and root crops) and tests whether
unsupervised visual twins share rare content stems above same-dialect/same-scribe cross-quire
baselines (5,000x permutation test).
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp23_canonical_stem_peeling_and_reanalysis import learn_unsupervised_commutation_peeler
from ivtff_parser import parse_ivtff


def _jaccard(a: set, b: set) -> float:
    u = len(a | b)
    return len(a & b) / u if u else 0.0


def run_exp132() -> dict:
    print("=" * 72)
    print("EXP 132: UNSUPERVISED DINOV2 BOTANICAL VISUAL TWINS RE-MATCH (EXP104)")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    p_lines = [(l.folio, bool(l.is_para_start_line), set(), [t.word for t in l.tokens]) for l in lines if l.locus_class == "P" and len(l.tokens) >= 2]
    _, peeler, _ = learn_unsupervised_commutation_peeler(p_lines)

    # Folio rare-medium content stem sets (freq 2..40 across Herbal folios)
    herb_stems = defaultdict(set)
    scnt = Counter()
    for fol, ps, _, ws in p_lines:
        if fmeta.get(fol, {}).get("I") == "H":
            L = len(ws)
            for j, w in enumerate(ws):
                st = peeler(w, bool(ps and j == 0), j == L - 1)
                herb_stems[fol].add(st)
                scnt[st] += 1
    rare_vocab = {s for s, c in scnt.items() if 2 <= c <= 40}
    fol_rare = {f: (st & rare_vocab) for f, st in herb_stems.items()}

    dv = json.loads((ROOT / "data/ms408_line_margins_and_dinov2.json").read_text(encoding="utf-8"))["dinov2_folios"]
    rng = np.random.default_rng(13201)

    results = {}
    for view, vkey in [
        ("whole", "whole_dinov2_64d"),
        ("canopy", "canopy_dinov2_64d"),
        ("foliage", "foliage_dinov2_64d"),
        ("root", "root_dinov2_64d"),
        ("foliage_texterased_gray", "foliage_texterased_gray_dinov2_64d"),
    ]:
        fols = sorted([f for f in dv if vkey in dv[f] and f in fol_rare and len(fol_rare[f]) >= 5 and fmeta.get(f, {}).get("I") == "H"])
        V = np.vstack([np.array(dv[f][vkey], dtype=np.float64) for f in fols])
        V = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-8)
        S = V @ V.T

        # Eligible pairs: cross-quire, non-conjoint, SAME dialect & SAME scribe (zero confound!)
        elig = []
        for i in range(len(fols)):
            m1 = fmeta.get(fols[i], {})
            for j in range(i + 1, len(fols)):
                m2 = fmeta.get(fols[j], {})
                if m1.get("Q") != m2.get("Q") and m1.get("L") == m2.get("L") and m1.get("H") == m2.get("H"):
                    elig.append((float(S[i, j]), fols[i], fols[j], _jaccard(fol_rare[fols[i]], fol_rare[fols[j]])))
        elig.sort(reverse=True)
        top25 = elig[:25]
        obs_j = float(np.mean([x[3] for x in top25]))
        all_j = np.array([x[3] for x in elig], dtype=np.float64)
        base_j = float(np.mean(all_j))
        # 5,000x permutation test drawing 25 pairs from the exact same-dialect/same-scribe cross-quire pool
        ge = 0
        for _ in range(5000):
            if float(np.mean(rng.choice(all_j, size=25, replace=False))) >= obs_j - 1e-12:
                ge += 1
        perm_p = (1 + ge) / 5001.0
        results[view] = {
            "n_herbal_folios": len(fols),
            "n_same_ds_cross_quire_pairs": len(elig),
            "top25_mean_dinov2_cos": round(float(np.mean([x[0] for x in top25])), 4),
            "top25_rare_stem_jaccard": round(obs_j, 5),
            "baseline_rare_stem_jaccard": round(base_j, 5),
            "enrichment_ratio": round(obs_j / max(base_j, 1e-8), 3),
            "perm_p_5000x": round(perm_p, 5),
            "top5_unsupervised_twins": [(x[1], x[2], round(x[0], 3), round(x[3], 4)) for x in top25[:5]],
        }
        print(f"  [{view:8s}] Top-25 Twins Jaccard={obs_j:.5f} vs Base={base_j:.5f} ({obs_j/max(base_j,1e-8):.2f}x, 5000x perm p={perm_p:.4f})")

    out = {"132_unsupervised_dinov2_botanical_twins": results}
    (ROOT / "results/exp132_unsupervised_dinov2_botanical_twins.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved -> results/exp132_unsupervised_dinov2_botanical_twins.json")
    return out


if __name__ == "__main__":
    run_exp132()
