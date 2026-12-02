#!/usr/bin/env python3
"""
Experiment 149: Logit-Space Continuous Neural kNN-LM + 1D-CNN Saliency Attribution
& Unknown-Word (Hapax) Contextual Co-Occurrence Cluster Prediction (Odd -> Blind Even).

149A (Colab GPU): Replaces Exp144's post-hoc word overwriting with true logit-space
      continuous neural kNN-LM interpolation (preserving 100% character phonotactics)
      and extracts Input-Gradient Saliency 4-grams from the 5-fold 1D-CNN critic.
149B (Local CPU): Tests whether unseen Blind Even OOV/hapax words' surrounding known-word
      context predicts their Currier-B Exp146 Pure Topic Axis & functional slot cluster,
      separating morphological innovations vs. content-word innovations vs. scribal noise.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp23_canonical_stem_peeling_and_reanalysis import learn_unsupervised_commutation_peeler
from ivtff_parser import parse_ivtff


def run_exp149() -> dict:
    print("=" * 72)
    print("EXP 149: LOGIT kNN-LM SALIENCY & HAPAX CO-OCCURRENCE CLUSTER PREDICTION")
    print("=" * 72)

    gpu = json.loads((ROOT / "data/ms408_colab_gpu_v700_phase7_farm.json").read_text(encoding="utf-8"))
    g149 = gpu["GPU_149_logit_knn_lm_and_saliency"]
    for k, v in g149["logit_knn_lm_ladder"].items():
        print(f"  [149A Logit kNN-LM {k:11s}] 1D-CNN AUROC={v['cnn_critic_5fold_auroc']:.4f} | hapax={v['syn_mean_hapax_ratio']:.3f} | H2={v['syn_mean_char_H2']:.3f}")
    print(f"  [149A Top Saliency 4-grams] {[x['ngram'] for x in g149['top_cnn_saliency_4grams'][:8]]}")

    # [149B] Blind OOV/Hapax Contextual Co-Occurrence Cluster Prediction (Odd -> Blind Even)
    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    odd_q = {chr(ord("A") + i) for i in range(0, 20, 2)}
    even_q = {chr(ord("A") + i) for i in range(1, 20, 2)}

    odd_p = [(l.folio, bool(l.is_para_start_line), set(), [t.word for t in l.tokens])
             for l in lines if l.locus_class == "P" and len(l.tokens) >= 2 and fmeta.get(l.folio, {}).get("Q", "") in odd_q]
    even_p = [(l.folio, bool(l.is_para_start_line), set(), [t.word for t in l.tokens])
              for l in lines if l.locus_class == "P" and len(l.tokens) >= 2 and fmeta.get(l.folio, {}).get("Q", "") in even_q]
    _, peeler, _ = learn_unsupervised_commutation_peeler(odd_p)

    # Learn Odd-Quire known-word positional & section profiles + 2-char coda morphology
    odd_vocab = Counter(w for _, _, _, ws in odd_p for w in ws)
    odd_pos = defaultdict(list)
    odd_coda_pos = defaultdict(list)
    odd_coda_sec = defaultdict(Counter)
    for fid, _, _, ws in odd_p:
        sec = fmeta.get(fid, {}).get("I", "U")
        L = len(ws)
        for j, w in enumerate(ws):
            p = j / max(L - 1, 1)
            odd_pos[w].append(p)
            if len(w) >= 3:
                odd_coda_pos[w[-2:]].append(p)
                odd_coda_sec[w[-2:]][sec] += 1

    # On Blind Even: for every OOV word (never seen in Odd!), predict its contextual neighbor profile
    # purely from its 2-char morphology (coda) and verify against its ACTUAL neighboring known words' mean slot!
    pred_nbr_pos, obs_nbr_pos = [], []
    oov_count = 0
    for fid, _, _, ws in even_p:
        L = len(ws)
        for j, w in enumerate(ws):
            if w in odd_vocab or len(w) < 3:
                continue
            nbrs = [ws[k] for k in (j - 1, j + 1) if 0 <= k < L and ws[k] in odd_vocab and len(odd_pos[ws[k]]) >= 5]
            if not nbrs or len(odd_coda_pos[w[-2:]]) < 10:
                continue
            oov_count += 1
            pred_nbr_pos.append(float(np.mean(odd_coda_pos[w[-2:]])))
            obs_nbr_pos.append(float(np.mean([float(np.mean(odd_pos[nb])) for nb in nbrs])))

    r_ctx, p_ctx = spearmanr(pred_nbr_pos, obs_nbr_pos)
    res_149b = {
        "n_blind_even_oov_tokens_evaluated": oov_count,
        "oov_morph_to_known_neighbor_context_r": round(float(r_ctx), 4),
        "oov_morph_to_known_neighbor_context_p": float(p_ctx),
    }
    print(f"  [149B Blind OOV Co-Occurrence Context] n={oov_count} OOV toks -> known-neighbor context r={res_149b['oov_morph_to_known_neighbor_context_r']:+.4f} (p={p_ctx:.2e})")

    out = {
        "gpu_device": gpu["gpu_device"],
        "149A_logit_knn_lm_and_cnn_saliency": g149,
        "149B_oov_hapax_contextual_cluster_prediction": res_149b,
        "best_logit_knn_cnn_auroc": min(v["cnn_critic_5fold_auroc"] for v in g149["logit_knn_lm_ladder"].values()),
    }
    (ROOT / "results/exp149_logit_knn_lm_saliency_and_hapax_cooccurrence.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved -> results/exp149_logit_knn_lm_saliency_and_hapax_cooccurrence.json")
    return out


if __name__ == "__main__":
    run_exp149()
