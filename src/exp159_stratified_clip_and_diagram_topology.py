#!/usr/bin/env python3
"""
Experiment 159 (Phase 8): High-Power Stratified 5-Fold Leave-Quire-Group-Out CLIP
Across ALL 136 Paired Folios & Diagram Structural Topology Alignment.

159A (Colab GPU): Resolves Exp153's n=4 locked botanical folio power limit by running
      strict 5-Fold Leave-Quire-Group-Out CLIP across ALL 136 paired folios (RGB &
      Paint-Stripped Grayscale) + Within-Scribe-1 Herbal-A controlled subset.
159B (Local CPU): Tests non-pictorial Diagram Structural Topology (label count, ring/star
      locus complexity, circular-vs-prose layout structure) against adjacent text lexical
      entropy & word length across Zodiac, Rosettes, Pharma, and Herbal folios.
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff


def run_exp159() -> dict:
    print("=" * 72)
    print("EXP 159 (PHASE 8): 5-FOLD QUIRE-CV CLIP (136 FOLIOS) & DIAGRAM TOPOLOGY")
    print("=" * 72)

    gpu = json.loads((ROOT / "data/ms408_colab_gpu_v710_phase8_suite.json").read_text(encoding="utf-8"))
    g159 = gpu["GPU_159_stratified_5fold_quire_clip"]
    a_rgb, a_gr, s1_gr = g159["all_136_rgb"], g159["all_136_grayscale"], g159["scribe1_only_grayscale"]
    print(f"  [159A 5-Fold Quire-CV CLIP (n={a_rgb['n_blind_folios']})] RGB MRR={a_rgb['mrr']:.4f} (null={a_rgb['null_mrr']:.4f}, p={a_rgb['perm_p']:.4f}) | Gray MRR={a_gr['mrr']:.4f} (p={a_gr['perm_p']:.4f})")
    print(f"  [159A Scribe-1 Only Grayscale (n={s1_gr['n_blind_folios']})] MRR={s1_gr['mrr']:.4f} (null={s1_gr['null_mrr']:.4f}, p={s1_gr['perm_p']:.4f})")

    # [159B] Diagram Structural Topology (label/ring locus counts) vs adjacent prose complexity!
    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    f_labels = Counter()
    f_rings = Counter()
    f_prose_ws = defaultdict(list)
    for l in lines:
        if l.locus_class == "L":
            f_labels[l.folio] += 1
        elif l.locus_class in ("R", "C"):
            f_rings[l.folio] += 1
        elif l.locus_class == "P":
            f_prose_ws[l.folio].extend([t.word for t in l.tokens])

    diag_fids = sorted([f for f in f_prose_ws if (f_labels[f] + f_rings[f]) >= 2 and len(f_prose_ws[f]) >= 30])
    n_nodes, prose_ttr, prose_mlen = [], [], []
    for f in diag_fids:
        ws = f_prose_ws[f]
        n_nodes.append(f_labels[f] + f_rings[f])
        # Length-controlled TTR on first 30 words to avoid length confound!
        w30 = ws[:30]
        prose_ttr.append(len(set(w30)) / 30.0)
        prose_mlen.append(float(np.mean([len(w) for w in ws])))

    r_ttr, p_ttr = spearmanr(n_nodes, prose_ttr) if len(diag_fids) >= 8 else (0.0, 1.0)
    r_ml, p_ml = spearmanr(n_nodes, prose_mlen) if len(diag_fids) >= 8 else (0.0, 1.0)
    res_159b = {
        "n_diagram_plus_prose_folios": len(diag_fids),
        "diagram_node_count_vs_fixed30_prose_ttr_r": round(float(r_ttr), 4),
        "diagram_node_count_vs_fixed30_prose_ttr_p": float(p_ttr),
        "diagram_node_count_vs_prose_wordlen_r": round(float(r_ml), 4),
        "diagram_node_count_vs_prose_wordlen_p": float(p_ml),
    }
    print(f"  [159B Diagram Structural Topology (n={len(diag_fids)} folios)] Nodes vs Fixed-30 Prose TTR r={res_159b['diagram_node_count_vs_fixed30_prose_ttr_r']:+.4f} (p={p_ttr:.3f}) | vs WordLen r={res_159b['diagram_node_count_vs_prose_wordlen_r']:+.4f} (p={p_ml:.3f})")

    out = {
        "gpu_device": gpu["gpu_device"],
        "159A_stratified_5fold_quire_clip": g159,
        "159B_diagram_structural_topology_alignment": res_159b,
        "scribe1_gray_clip_perm_p": s1_gr["perm_p"],
    }
    (ROOT / "results/exp159_stratified_clip_and_diagram_topology.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved -> results/exp159_stratified_clip_and_diagram_topology.json")
    return out


if __name__ == "__main__":
    run_exp159()
