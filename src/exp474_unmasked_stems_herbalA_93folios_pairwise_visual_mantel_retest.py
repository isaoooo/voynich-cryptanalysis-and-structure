#!/usr/bin/env python3
"""
Exp474: Does Margin-Unmasking / Dual-Peeling Reveal a Pairwise Visual-Lexical
Similarity Correlation Across Herbal-A's 87 Plant Folios (Quire-Controlled Mantel)?

Tests across all 87 Scribe-1 Herbal-A folios in data/ms408_folio_visual_descriptors.json:
  1. Pairwise 16D standardized visual cosine similarity vs pairwise lexical TF-IDF
     cosine similarity under 3 representations:
       - Raw words
       - Margin-Unmasked words (P0 p/f, w0 rot-prefix, wLast -m/-g stripped)
       - Full Dual-Peeled stems
  2. Evaluated BOTH on all folio pairs AND strictly on DISTANT folio pairs
     (|folio_num_i - folio_num_j| >= 10, eliminating quire/bifolio proximity confounds!)
     via 1000x node-label Mantel permutation!
"""
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff

OUT_JSON = ROOT / "results" / "exp474_unmasked_stems_herbalA_93folios_pairwise_visual_mantel_retest.json"
ROT_PREFS = ("qo", "ch", "sh", "o", "d")
CLOSE_SUFS = ("aiin", "edy", "ain", "iin", "ey", "dy", "ol", "or", "al", "ar", "in", "am", "om", "ym", "m", "g", "y", "r", "l", "n", "s")


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _dual_peel(w: str) -> str:
    s = w
    for p in ROT_PREFS:
        if s.startswith(p) and len(s) > len(p) + 2:
            s = s[len(p):]
            break
    for sf in CLOSE_SUFS:
        if s.endswith(sf) and len(s) > len(sf) + 1:
            s = s[:-len(sf)]
            break
    return s


def _tfidf_cos_matrix(folios: list[str], doc_tokens: dict[str, list[str]]) -> np.ndarray:
    N = len(folios)
    df = Counter()
    tfs = []
    for f in folios:
        c = Counter(doc_tokens[f])
        tfs.append(c)
        for w in c:
            df[w] += 1
    vocab = sorted(df.keys())
    v_idx = {w: i for i, w in enumerate(vocab)}
    mat = np.zeros((N, len(vocab)), dtype=float)
    for i, c in enumerate(tfs):
        for w, cnt in c.items():
            mat[i, v_idx[w]] = cnt * math.log((N + 1.0) / (df[w] + 1.0))
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    mat /= norms
    return mat @ mat.T


def _mantel_test(V_sim: np.ndarray, L_sim: np.ndarray, mask: np.ndarray, seed: int) -> dict:
    obs_r = float(spearmanr(V_sim[mask], L_sim[mask]).statistic)
    n = V_sim.shape[0]
    rng = random.Random(seed)
    idx = list(range(n))
    null_rs = []
    v_vec = V_sim[mask]
    for _ in range(1000):
        rng.shuffle(idx)
        L_p = L_sim[np.ix_(idx, idx)]
        null_rs.append(float(spearmanr(v_vec, L_p[mask]).statistic))
    p_gt = (1 + sum(x >= obs_r - 1e-12 for x in null_rs)) / 1001.0
    return {
        "n_pairs": int(np.sum(mask)),
        "mantel_spearman_r": round(obs_r, 4),
        "null_mean_r": round(float(np.mean(null_rs)), 4),
        "perm_p_gt": round(float(p_gt), 4),
    }


def run_exp474() -> dict:
    vdesc = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))
    v_folios = vdesc["folios"]
    feat_names = vdesc["feature_names_16d"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    docs_raw = defaultdict(list)
    docs_mar = defaultdict(list)
    docs_dp = defaultdict(list)

    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if "P" not in lt or len(ws) < 3:
            continue
        if ln.section == "H" and str(ln.language) == "A" and str(ln.hand) == "1" and ln.folio in v_folios:
            for idx, w in enumerate(ws):
                docs_raw[ln.folio].append(w)
                u = w
                if idx == 0:
                    if ln.is_para_start_line and len(u) >= 4 and u[0] in ("p", "f"):
                        u = u[1:]
                    else:
                        for p in ROT_PREFS:
                            if u.startswith(p) and len(u) > len(p) + 2:
                                u = u[len(p):]
                                break
                elif idx == len(ws) - 1 and len(u) >= 3 and u[-1] in ("m", "g"):
                    u = u[:-1]
                docs_mar[ln.folio].append(u)
                docs_dp[ln.folio].append(_dual_peel(w))

    folios = sorted(f for f in docs_raw if len(docs_raw[f]) >= 15)
    N = len(folios)
    fnums = np.array([_fnum(f) for f in folios])

    # 16D standardized visual cosine similarity
    V_mat = np.array([[float(v_folios[f]["features_16d"][k]) for k in feat_names] for f in folios], dtype=float)
    V_mat = (V_mat - V_mat.mean(axis=0)) / np.where(V_mat.std(axis=0) > 0, V_mat.std(axis=0), 1.0)
    V_norms = np.linalg.norm(V_mat, axis=1, keepdims=True)
    V_norms[V_norms == 0] = 1.0
    V_sim = (V_mat / V_norms) @ (V_mat / V_norms).T

    iu = np.triu_indices(N, k=1)
    mask_all = np.zeros((N, N), dtype=bool)
    mask_all[iu] = True
    mask_dist = np.zeros((N, N), dtype=bool)
    for i, j in zip(iu[0], iu[1]):
        if abs(fnums[i] - fnums[j]) >= 10:
            mask_dist[i, j] = True

    reps = {}
    for name, d_toks, sd in (
        ("Raw_Words", docs_raw, 4741),
        ("Margin_Unmasked", docs_mar, 4742),
        ("Full_Dual_Peeled", docs_dp, 4743),
    ):
        L_sim = _tfidf_cos_matrix(folios, d_toks)
        reps[name] = {
            "all_pairs_mantel": _mantel_test(V_sim, L_sim, mask_all, seed=sd),
            "distant_ge10_folios_mantel": _mantel_test(V_sim, L_sim, mask_dist, seed=sd + 10),
        }

    result = {
        "experiment": "Exp474",
        "n_herbalA_folios": N,
        "representations": reps,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp474 (Herbal-A 16D Visual x Lexical Mantel: Raw vs Unmasked vs Dual-Peeled, n={N}) saved to {OUT_JSON}")
    for name, d in reps.items():
        a = d["all_pairs_mantel"]
        ds = d["distant_ge10_folios_mantel"]
        print(f"  {name:18s}: All r={a['mantel_spearman_r']:+.4f} (p={a['perm_p_gt']:.4f}) | Distant(|df|>=10) r={ds['mantel_spearman_r']:+.4f} (p={ds['perm_p_gt']:.4f})")
    return result


if __name__ == "__main__":
    run_exp474()
