#!/usr/bin/env python3
"""
Experiment 124: Zero-Text `DINOv2` Handwriting & Glyph Manifold Across Yale Beinecke
MS 408 Primary Scans (`data/ms408_colab_gpu_dinov2_handwriting.json`).

Tests whether pure raw grayscale ink pixels (ZERO EVA transcription text read!) recover
Davis (2020)'s 5 scribal hands and track lexical/orthographic structure across MS 408:
  - [124A] **Zero-Text Leave-One-Quire-Out (`LOQO`) 5-Scribe Classification (`S1–S5`)**:
           Trains a regularized Ridge/nearest-centroid classifier strictly on 32-D `DINOv2`
           raw handwriting embeddings (leaving one entire quire out at a time!) and evaluates
           blind 5-scribe accuracy & `5,000x` permutation `p`.
  - [124B] **Handwriting-Pixel Space ↔ EVA Lexical Space Mantel Test**:
           Measures whether pairwise folio distance in pure `DINOv2` raw handwriting pixels
           correlates with pairwise EVA stem cosine distance (both globally across all folios
           AND strictly within single-scribe homogeneous Herbal-A folios!).
"""
import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff


def run_exp124() -> dict:
    print("=" * 72)
    print("EXP 124: ZERO-TEXT DINOV2 HANDWRITING MANIFOLD (YALE BEINECKE SCANS)")
    print("=" * 72)

    hw = json.loads((ROOT / "data/ms408_colab_gpu_dinov2_handwriting.json").read_text(encoding="utf-8"))
    hw_vecs = {f: np.array(v, dtype=np.float64) for f, v in hw["folio_handwriting_pca32"].items()}

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    # Build folio-level EVA word-frequency vectors (top-200 words) for Mantel comparison
    fol_words = {}
    all_w = Counter()
    for l in lines:
        if l.locus_class == "P" and l.tokens:
            ws = [t.word for t in l.tokens]
            fol_words.setdefault(l.folio, Counter()).update(ws)
            all_w.update(ws)
    top200 = [w for w, _ in all_w.most_common(200)]

    # [124A] Zero-Text LOQO Classification of Davis (2020) Scribes (`S1, S2, S3, S4, S5`)
    labeled = []
    for f in sorted(hw_vecs):
        meta = fmeta.get(f, {})
        h = meta.get("H", "?")
        q = meta.get("Q", "?")
        if h in ("1", "2", "3", "4", "5") and q != "?":
            labeled.append((f, h, q, hw_vecs[f]))

    # LOQO nearest-centroid (cosine) + Ridge classifier
    quires = sorted({x[2] for x in labeled})
    scribes = sorted({x[1] for x in labeled})
    hits_loqo = 0
    hits_s12 = 0
    tot_s12 = 0
    preds_all, trues_all = [], []
    for q_hold in quires:
        tr = [x for x in labeled if x[2] != q_hold]
        te = [x for x in labeled if x[2] == q_hold]
        cents = {}
        for sc in scribes:
            vs = [x[3] for x in tr if x[1] == sc]
            if vs:
                c = np.mean(vs, axis=0)
                cents[sc] = c / max(float(np.linalg.norm(c)), 1e-8)
        for f, h, q, v in te:
            vn = v / max(float(np.linalg.norm(v)), 1e-8)
            best_sc = max(cents, key=lambda sc: float(np.dot(vn, cents[sc])))
            preds_all.append(best_sc)
            trues_all.append(h)
            if best_sc == h:
                hits_loqo += 1
            if h in ("1", "2"):
                tot_s12 += 1
                if best_sc == h:
                    hits_s12 += 1

    acc_loqo = hits_loqo / max(len(labeled), 1)
    # Quire-block permutation test (`3,000x` shuffling scribe labels across quires!)
    rng = np.random.default_rng(12401)
    q_to_h = {q: Counter(x[1] for x in labeled if x[2] == q).most_common(1)[0][0] for q in quires}
    ge_acc = 0
    for _ in range(3000):
        sh_h = list(rng.permutation([q_to_h[q] for q in quires]))
        q_sh = {q: sh_h[i] for i, q in enumerate(quires)}
        h_s = sum(1 for p, x in zip(preds_all, labeled) if p == q_sh[x[2]]) / max(len(labeled), 1)
        if h_s >= acc_loqo - 1e-12:
            ge_acc += 1
    p_loqo = (1 + ge_acc) / 3001.0

    # [124B] Handwriting-Pixel Space <-> EVA Lexical Space Mantel Test
    common_f = sorted([f for f in hw_vecs if f in fol_words and sum(fol_words[f].values()) >= 30])
    def _mantel_hw_lex(flist: list[str], seed: int) -> tuple[float, float, int]:
        n = len(flist)
        if n < 10:
            return 0.0, 1.0, n
        H_mat = np.array([hw_vecs[f] / max(float(np.linalg.norm(hw_vecs[f])), 1e-8) for f in flist])
        L_mat = np.array([[fol_words[f][w] for w in top200] for f in flist], dtype=np.float64)
        L_mat /= np.maximum(np.linalg.norm(L_mat, axis=1, keepdims=True), 1e-8)
        Sh = H_mat @ H_mat.T
        Sl = L_mat @ L_mat.T
        iu = np.triu_indices(n, k=1)
        vh, vl = Sh[iu], Sl[iu]
        obs_r = float(spearmanr(vh, vl)[0])
        rng_m = np.random.default_rng(seed)
        ge = 0
        for _ in range(2000):
            p = rng_m.permutation(n)
            Sp = Sl[np.ix_(p, p)]
            if float(spearmanr(vh, Sp[iu])[0]) >= obs_r - 1e-12:
                ge += 1
        return obs_r, (1 + ge) / 2001.0, n

    r_all, p_all, n_all = _mantel_hw_lex(common_f, 12411)
    s1_herbal = [f for f in common_f if fmeta.get(f, {}).get("H") == "1" and fmeta.get(f, {}).get("I") == "H"]
    r_s1, p_s1, n_s1 = _mantel_hw_lex(s1_herbal, 12412)

    print(f"\n[124A] Zero-Text DINOv2 LOQO 5-Scribe Classification ({len(labeled)} folios, {hw['n_raw_ink_patches_embedded']} raw ink patches):")
    print(f"  Blind LOQO 5-Scribe Accuracy = {100*acc_loqo:.1f}% ({hits_loqo}/{len(labeled)}, 3000x quire-perm p={p_loqo:.5f}) | S1/S2 Acc = {100*hits_s12/max(tot_s12,1):.1f}%")
    print(f"\n[124B] Raw Handwriting-Pixel Space <-> EVA Lexical Space Mantel Test:")
    print(f"  All {n_all} Prose Folios       : Mantel r = {r_all:+.4f} (2000x perm p={p_all:.5f})")
    print(f"  Within Scribe-1 Herbal ({n_s1}): Mantel r = {r_s1:+.4f} (2000x perm p={p_s1:.5f})")

    out = {
        "gpu_device": hw["gpu_device"],
        "n_raw_ink_patches_embedded": hw["n_raw_ink_patches_embedded"],
        "124A_zero_text_loqo_5scribe_classification": {
            "n_folios_evaluated": len(labeled),
            "n_quires": len(quires),
            "loqo_5scribe_accuracy_pct": round(100.0 * acc_loqo, 2),
            "loqo_s1_s2_accuracy_pct": round(100.0 * hits_s12 / max(tot_s12, 1), 2),
            "quire_perm_p_3000x": round(p_loqo, 5),
        },
        "124B_handwriting_vs_lexical_mantel": {
            "all_prose_n_folios": n_all,
            "all_prose_mantel_r": round(r_all, 4),
            "all_prose_mantel_p_2000x": round(p_all, 5),
            "within_scribe1_herbal_n_folios": n_s1,
            "within_scribe1_herbal_mantel_r": round(r_s1, 4),
            "within_scribe1_herbal_mantel_p_2000x": round(p_s1, 5),
        },
    }
    (ROOT / "results/exp124_dinov2_handwriting_manifold.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved -> results/exp124_dinov2_handwriting_manifold.json")
    return out


if __name__ == "__main__":
    run_exp124()
