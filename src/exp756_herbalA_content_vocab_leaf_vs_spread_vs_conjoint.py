#!/usr/bin/env python3
"""
Exp756 (Solid 2): Herbal-A Content-Stem Vocabulary Sharing Across
Same-Leaf (R/V) vs Facing Spread vs Conjoint Bifolio vs Distant Same-Quire
==========================================================================
Exp752 found that Scribe-1 Herbal-A leaves share peeled content-stem
vocabulary (NoTop30, len>=3) across Recto & Verso (Jacc 0.0770 vs 0.0608,
p=0.0254). Here we compare all 4 physical codex relationships within the
same quire and scribe (Same-Leaf R/V, Facing Spread fNv<->f(N+1)r, Conjoint
Bifolio, Distant Same-Quire) to identify the exact physical unit of Herbal-A
vocabulary grouping!
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp706_order_free_stem_set_vs_ordered_affix_information_test import ms_split
from exp746_facing_spread_vs_same_leaf_2d_axis_coherence import parse_fol_num_side


def run_exp756() -> dict:
    print("=== Exp756: Herbal-A Content-Stem Jaccard — Leaf vs Facing Spread vs Conjoint vs Distant ===")
    lines, _, meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_words = defaultdict(list)
    all_stems = Counter()
    for r in lines:
        if r.locus_class == "P" and r.tokens:
            ws = [t.word for t in r.tokens]
            fol_words[r.folio].extend(ws)
            for w in ws:
                all_stems[ms_split(w)[0]] += 1
    top30 = {w for w, _ in all_stems.most_common(30)}

    # Group Herbal-A folios by quire to identify conjoint bifolio partners (f_k <-> f_{Q_max - (k - Q_min)})
    q_fnums = defaultdict(set)
    fol_info = {}
    for fol, ws in fol_words.items():
        ps = parse_fol_num_side(fol)
        m = meta.get(fol, {})
        if not ps or len(ws) < 40 or m.get("I") != "H" or m.get("L") != "A":
            continue
        q = m.get("Q", "?")
        if q == "?":
            continue
        q_fnums[q].add(ps[0])
        fol_info[fol] = {
            "fnum": ps[0],
            "side": ps[1],
            "Q": q,
            "H": m.get("H", "?"),
            "stems": {ms_split(w)[0] for w in ws if ms_split(w)[0] not in top30 and len(ms_split(w)[0]) >= 3},
        }

    q_bounds = {q: (min(ns), max(ns)) for q, ns in q_fnums.items()}
    fols = sorted(fol_info.keys())
    rv_j, face_j, conj_j, dist_j = [], [], [], []
    for i in range(len(fols)):
        c1 = fol_info[fols[i]]
        for j in range(i + 1, len(fols)):
            c2 = fol_info[fols[j]]
            if c1["Q"] != c2["Q"] or c1["H"] != c2["H"]:
                continue
            u = len(c1["stems"] | c2["stems"])
            jc = len(c1["stems"] & c2["stems"]) / max(u, 1)
            qmin, qmax = q_bounds[c1["Q"]]
            if c1["fnum"] == c2["fnum"]:
                rv_j.append(jc)
            elif (c1["side"] == "v" and c2["side"] == "r" and c2["fnum"] == c1["fnum"] + 1) or (
                c2["side"] == "v" and c1["side"] == "r" and c1["fnum"] == c2["fnum"] + 1
            ):
                face_j.append(jc)
            elif c1["fnum"] + c2["fnum"] == qmin + qmax:
                conj_j.append(jc)
            else:
                dist_j.append(jc)

    _, p_rv = mannwhitneyu(rv_j, dist_j, alternative="greater")
    _, p_face = mannwhitneyu(face_j, dist_j, alternative="greater")
    _, p_conj = mannwhitneyu(conj_j, dist_j, alternative="greater")

    print(f"  Same-Leaf R/V    (n={len(rv_j):3d}): Jacc={np.mean(rv_j):.4f} vs Dist {np.mean(dist_j):.4f} (MW p={p_rv:.4f})")
    print(f"  Facing Spread    (n={len(face_j):3d}): Jacc={np.mean(face_j):.4f} vs Dist {np.mean(dist_j):.4f} (MW p={p_face:.4f})")
    print(f"  Conjoint Bifolio (n={len(conj_j):3d}): Jacc={np.mean(conj_j):.4f} vs Dist {np.mean(dist_j):.4f} (MW p={p_conj:.4f})")

    out = {
        "experiment": "Exp756_HerbalA_Content_Vocab_Leaf_vs_Spread_vs_Conjoint",
        "groups": {
            "Same_Leaf_RV": {"n": len(rv_j), "mean_jacc": round(float(np.mean(rv_j)), 4), "mw_p_vs_dist": float(p_rv)},
            "Facing_Spread": {"n": len(face_j), "mean_jacc": round(float(np.mean(face_j)), 4), "mw_p_vs_dist": float(p_face)},
            "Conjoint_Bifolio": {"n": len(conj_j), "mean_jacc": round(float(np.mean(conj_j)), 4), "mw_p_vs_dist": float(p_conj)},
            "Distant_SameQuire": {"n": len(dist_j), "mean_jacc": round(float(np.mean(dist_j)), 4)},
        },
        "summary": {
            "rv_jacc": round(float(np.mean(rv_j)), 4),
            "rv_p": float(p_rv),
            "face_jacc": round(float(np.mean(face_j)), 4),
            "face_p": float(p_face),
            "conj_jacc": round(float(np.mean(conj_j)), 4),
            "conj_p": float(p_conj),
        },
        "historical_plaintext_words_claimed": 0,
    }
    (ROOT / "results/exp756_herbalA_content_vocab_leaf_vs_spread_vs_conjoint.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp756()
