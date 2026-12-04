#!/usr/bin/env python3
"""
Exp524: Unsupervised Functional-Family Discovery Inside MS 408's 68 Pure Roots —
Strict Odd-Folio Clustering & Blind Even-Folio Context Cohesion Test!

Exp522 proved MS 408's 68 pure roots keep 7.3x higher cross-section context
stability (0.74-0.81) than Latin stems — behaving like a coherent ~97-symbol
functional/taxonomic notation.
Here we build each root's distributional + affix-partner + position vector
STRICTLY on Odd folios, cluster the 68 roots via K-means sweep (K=3..8) to find
the silhouette-optimal K*, and test on strictly BLIND Even folios whether
same-family roots share significantly higher Even-folio neighbor cosine than
different-family roots (1,000x label permutation test)!
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import (
    ROT_PREFS, CLOSE_SUFS, _peel, _fnum,
)
from exp494_core_stem_strict_char_dag_topological_order_audit import _learn_dag_order
from exp502_atomic_dag_block_vocabulary_compression_and_typology import _split_atomic

OUT_JSON = ROOT / "results" / "exp524_68_pure_roots_unsupervised_family_clustering_and_replication.json"


def _silhouette(X: np.ndarray, labels: np.ndarray) -> float:
    n = len(labels)
    uniq = sorted(set(labels.tolist()))
    if len(uniq) < 2:
        return 0.0
    # Cosine distance matrix
    norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
    Xn = X / norms
    D = 1.0 - np.clip(Xn @ Xn.T, -1.0, 1.0)
    sils = []
    for i in range(n):
        c = labels[i]
        same = [j for j in range(n) if labels[j] == c and j != i]
        a = float(np.mean(D[i, same])) if same else 0.0
        b = min(
            float(np.mean(D[i, [j for j in range(n) if labels[j] == oc]]))
            for oc in uniq if oc != c
        )
        sils.append((b - a) / max(a, b, 1e-9))
    return float(np.mean(sils))


def _kmeans_cos(X: np.ndarray, k: int, seed: int = 524) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
    Xn = X / norms
    rng = np.random.default_rng(seed)
    best_sil, best_lbl = -2.0, np.zeros(len(X), dtype=int)
    for r in range(15):
        cents = Xn[rng.choice(len(Xn), size=k, replace=False)].copy()
        lbl = np.zeros(len(Xn), dtype=int)
        for _ in range(30):
            sims = Xn @ cents.T
            lbl = np.argmax(sims, axis=1)
            for ci in range(k):
                pts = Xn[lbl == ci]
                if len(pts) > 0:
                    m = pts.mean(axis=0)
                    cents[ci] = m / (np.linalg.norm(m) + 1e-9)
        if len(set(lbl.tolist())) == k:
            s = _silhouette(Xn, lbl)
            if s > best_sil:
                best_sil = s
                best_lbl = lbl.copy()
    return best_lbl


def run_exp524() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    odd_core = []
    for ln in lines_obj:
        if "P" in str(ln.locus_type or "") and len(ln.tokens) >= 3 and _fnum(ln.folio) % 2 == 1:
            for t in ln.tokens:
                odd_core.append(_peel(t.word, ROT_PREFS, CLOSE_SUFS))
    order = _learn_dag_order([list(w) for w in odd_core], max_chars=16)
    pos = {c: i for i, c in enumerate(order)}
    cset = set(order)

    tot_blk = Counter()
    role_cnt = defaultdict(Counter)
    parsed = []
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3:
            continue
        is_odd = (_fnum(ln.folio) % 2 == 1)
        tb = []
        for t in ln.tokens:
            blks = _split_atomic(_peel(t.word, ROT_PREFS, CLOSE_SUFS), pos, cset)
            tb.append(blks)
            for bi, b in enumerate(blks):
                tot_blk[b] += 1
                role_cnt[b]["STANDALONE" if len(blks) == 1 else ("LEFT_A" if bi == 0 else "RIGHT_B")] += 1
        parsed.append((is_odd, tb))

    top97 = [b for b, _ in tot_blk.most_common(97)]
    roots68 = [b for b in top97 if (role_cnt[b]["STANDALONE"] / max(sum(role_cnt[b].values()), 1) >= 0.50)]
    left15 = [b for b in top97 if (role_cnt[b]["STANDALONE"] / max(sum(role_cnt[b].values()), 1) < 0.50) and (role_cnt[b]["LEFT_A"] >= role_cnt[b]["RIGHT_B"])]
    right14 = [b for b in top97 if (role_cnt[b]["STANDALONE"] / max(sum(role_cnt[b].values()), 1) < 0.50) and (role_cnt[b]["RIGHT_B"] > role_cnt[b]["LEFT_A"])]
    rset = set(roots68)
    top30 = roots68[:30]
    t30_idx = {b: i for i, b in enumerate(top30)}
    l_idx = {b: i for i, b in enumerate(left15)}
    r_idx = {b: i for i, b in enumerate(right14)}
    r68_idx = {b: i for i, b in enumerate(roots68)}

    dim = 2 * len(top30) + len(left15) + len(right14) + 1
    X_odd = np.zeros((len(roots68), dim), dtype=float)
    X_even = np.zeros((len(roots68), 2 * len(top30)), dtype=float)
    pos_odd = defaultdict(list)
    pos_even = defaultdict(list)

    for is_odd, tb in parsed:
        n = len(tb)
        seq = []
        for j, blks in enumerate(tb):
            cands = [b for b in blks if b in rset]
            rt = cands[-1] if cands else None
            seq.append(rt)
            if rt is not None:
                ri = r68_idx[rt]
                rel = j / (n - 1)
                (pos_odd if is_odd else pos_even)[ri].append(rel)
                if is_odd:
                    for b in blks:
                        if b in l_idx:
                            X_odd[ri, 2 * len(top30) + l_idx[b]] += 1.0
                        if b in r_idx:
                            X_odd[ri, 2 * len(top30) + len(left15) + r_idx[b]] += 1.0
        for j, rt in enumerate(seq):
            if rt is None:
                continue
            ri = r68_idx[rt]
            if j > 0 and seq[j - 1] in t30_idx:
                (X_odd if is_odd else X_even)[ri, t30_idx[seq[j - 1]]] += 1.0
            if j + 1 < n and seq[j + 1] in t30_idx:
                (X_odd if is_odd else X_even)[ri, len(top30) + t30_idx[seq[j + 1]]] += 1.0

    # Normalize feature blocks on Odd
    for ri in range(len(roots68)):
        s1 = X_odd[ri, :2 * len(top30)].sum() + 1e-9
        X_odd[ri, :2 * len(top30)] /= s1
        s2 = X_odd[ri, 2 * len(top30):-1].sum() + 1e-9
        X_odd[ri, 2 * len(top30):-1] /= s2
        X_odd[ri, -1] = float(np.mean(pos_odd[ri])) if pos_odd[ri] else 0.5
        se = X_even[ri].sum() + 1e-9
        X_even[ri] /= se

    # Sweep K = 3..8 strictly on Odd
    sweep = {}
    best_k, best_sil, best_lbl = 4, -1.0, None
    for k in range(3, 9):
        lbl = _kmeans_cos(X_odd, k, seed=524 + k)
        sil = _silhouette(X_odd, lbl)
        sweep[f"K={k}"] = round(sil, 4)
        if sil > best_sil:
            best_sil, best_k, best_lbl = sil, k, lbl

    # Blind Even-folio cohesion test (using ONLY Even neighbor vectors X_even!)
    Xn_e = X_even / (np.linalg.norm(X_even, axis=1, keepdims=True) + 1e-9)
    sim_e = Xn_e @ Xn_e.T

    def _cohesion(lbl):
        same_v, diff_v = [], []
        for i in range(len(lbl)):
            for j in range(i + 1, len(lbl)):
                if lbl[i] == lbl[j]:
                    same_v.append(sim_e[i, j])
                else:
                    diff_v.append(sim_e[i, j])
        return float(np.mean(same_v)), float(np.mean(diff_v))

    obs_same, obs_diff = _cohesion(best_lbl)
    obs_gap = obs_same - obs_diff
    rng = np.random.default_rng(5240)
    null_gaps = []
    for _ in range(1000):
        rp = rng.permutation(best_lbl)
        s0, d0 = _cohesion(rp)
        null_gaps.append(s0 - d0)
    p_coh = float((1 + sum(1 for g in null_gaps if g >= obs_gap)) / (len(null_gaps) + 1))

    # Build family summary
    families = []
    for ci in range(best_k):
        idxs = [i for i in range(len(roots68)) if best_lbl[i] == ci]
        mpos = float(np.mean([np.mean(pos_even[i]) for i in idxs if pos_even[i]]))
        families.append({
            "family_id": ci + 1,
            "n_roots": len(idxs),
            "blind_even_mean_pos": round(mpos, 3),
            "top8_roots": [roots68[i] for i in idxs[:8]],
        })
    families.sort(key=lambda d: d["blind_even_mean_pos"])

    out = {
        "experiment": "Exp524",
        "odd_silhouette_sweep": sweep,
        "optimal_K": best_k,
        "optimal_odd_silhouette": round(best_sil, 4),
        "blind_even_family_cohesion": {
            "same_family_even_cos": round(obs_same, 4),
            "diff_family_even_cos": round(obs_diff, 4),
            "cohesion_gap": round(obs_gap, 4),
            "perm_p_1000x": round(p_coh, 4),
        },
        "discovered_families": families,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp524 (68 Pure Roots Unsupervised Families) saved to {OUT_JSON}")
    print(f"  Sweep: {sweep} -> Optimal K*={best_k} (sil={best_sil:.4f})")
    print(f"  Blind Even cohesion: same={obs_same:.4f} vs diff={obs_diff:.4f} (gap={obs_gap:+.4f}, p={p_coh:.4f})")
    for f in families:
        print(f"    Fam {f['family_id']}: n={f['n_roots']:2d} | Even pos={f['blind_even_mean_pos']:.3f} | {f['top8_roots']}")
    return out


if __name__ == "__main__":
    run_exp524()
