#!/usr/bin/env python3
"""
Experiment 129: Zero-EVA Mechanical Visual Glyph Quantization (DINOv2-ViT-S/14)
& Pure Text-Band-Only 5-Scribe LOQO Re-Audit.

129A: Evaluates 100% machine-generated visual glyph sequences (K=25, 40, 60) segmented directly
      from Yale Beinecke MS 408 PDF text bands (ZERO human EVA transcription!) for:
      - Visual glyph conditional bigram entropy H2
      - Mid-paragraph line-break reset (within-line vs across-line-wrap Ending->Onset MI)
129B: Pure text-band-only (low-saturation, horizontal text-line striped patches, ZERO plant paint)
      DINOv2 5-scribe LOQO classification across 137 folios (3,000x quire-level permutation test).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff


def _davis_scribe(fmeta: dict, fol: str) -> str:
    h = fmeta.get(fol, {}).get("H", "?")
    return f"Scribe_{h}" if h in ("1", "2", "3", "4", "5") else "Other"


def run_exp129() -> dict:
    print("=" * 72)
    print("EXP 129: ZERO-EVA DINOV2 VISUAL GLYPHS & PURE TEXT-BAND 5-SCRIBE LOQO")
    print("=" * 72)

    gpu = json.loads((ROOT / "data/ms408_colab_gpu_v660_breakthrough.json").read_text(encoding="utf-8"))
    g129 = gpu["GPU_129_zero_eva_dinov2_visual_glyphs"]
    _, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    print(f"\n[129A] Zero-EVA DINOv2 Mechanical Visual Glyph Stream ({g129['n_visual_glyphs_embedded']} ink glyphs, {g129['n_dense_prose_folios_segmented']} folios):")
    for k_lbl, kv in g129["zero_eva_quantization"].items():
        print(
            f"  {k_lbl:5s} | H2={kv['visual_glyph_H2_bits']:.3f}b | "
            f"InLine MI={kv['within_line_ending_onset_excess_mi_bits']:+.4f}b (p={kv['within_line_perm_p']:.4f}) | "
            f"Wrap MI={kv['line_wrap_ending_onset_excess_mi_bits']:+.4f}b (p={kv['line_wrap_perm_p']:.4f}) | "
            f"Retention={kv['wrap_retention_pct']:.1f}%"
        )

    # [129B] Pure Text-Band-Only 5-Scribe LOQO Classification
    fols = g129["pure_textband_folio_names"]
    X_all = np.array(g129["pure_textband_pca32"], dtype=np.float64)
    rows = []
    for i, f in enumerate(fols):
        sc = _davis_scribe(fmeta, f)
        q = fmeta.get(f, {}).get("Q", "?")
        if sc != "Other" and q != "?":
            rows.append((f, sc, q, X_all[i]))

    X = np.vstack([r[3] for r in rows])
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    scribes = [r[1] for r in rows]
    quires = [r[2] for r in rows]
    u_quires = sorted(set(quires))

    def _loqo_acc(sc_list):
        correct = 0
        for q in u_quires:
            tr = [i for i, qi in enumerate(quires) if qi != q]
            te = [i for i, qi in enumerate(quires) if qi == q]
            by_sc = defaultdict(list)
            for i in tr:
                by_sc[sc_list[i]].append(X[i])
            centroids = {s: np.mean(v, axis=0) for s, v in by_sc.items()}
            centroids = {s: v / (np.linalg.norm(v) + 1e-8) for s, v in centroids.items()}
            for i in te:
                pred = max(centroids, key=lambda s: float(np.dot(X[i], centroids[s])))
                if pred == sc_list[i]:
                    correct += 1
        return correct / max(len(rows), 1)

    obs_acc = _loqo_acc(scribes)
    # Quire-level permutation test (3,000x)
    rng = np.random.default_rng(12901)
    q_to_idx = defaultdict(list)
    for i, q in enumerate(quires):
        q_to_idx[q].append(i)
    q_majority = {q: max(set(scribes[i] for i in idxs), key=lambda s: sum(scribes[i] == s for i in idxs)) for q, idxs in q_to_idx.items()}
    q_keys = sorted(q_to_idx.keys())
    q_vals = [q_majority[q] for q in q_keys]
    ge = 0
    for _ in range(3000):
        perm_vals = rng.permutation(q_vals)
        perm_map = dict(zip(q_keys, perm_vals))
        sc_perm = [perm_map[q] for q in quires]
        if _loqo_acc(sc_perm) >= obs_acc - 1e-12:
            ge += 1
    perm_p = (1 + ge) / 3001.0

    print(f"\n[129B] Pure Text-Band-Only (Zero Plant Paint) DINOv2 LOQO 5-Scribe Classification:")
    print(f"  Accuracy = {obs_acc*100:.2f}% ({int(round(obs_acc*len(rows)))}/{len(rows)} folios, {len(u_quires)} quires, 3000x quire-perm p={perm_p:.5f})")

    out = {
        "gpu_device": gpu["gpu_device"],
        "129A_zero_eva_dinov2_visual_glyphs": {
            "n_visual_glyphs_embedded": g129["n_visual_glyphs_embedded"],
            "n_dense_prose_folios_segmented": g129["n_dense_prose_folios_segmented"],
            "quantization": g129["zero_eva_quantization"],
        },
        "129B_pure_textband_only_loqo_5scribe": {
            "n_folios_evaluated": len(rows),
            "n_quires": len(u_quires),
            "loqo_5scribe_accuracy_pct": round(obs_acc * 100.0, 2),
            "quire_perm_p_3000x": round(perm_p, 5),
        },
    }
    (ROOT / "results/exp129_zero_eva_dinov2_visual_glyphs.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved -> results/exp129_zero_eva_dinov2_visual_glyphs.json")
    return out


if __name__ == "__main__":
    run_exp129()
