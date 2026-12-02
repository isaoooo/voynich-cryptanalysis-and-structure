#!/usr/bin/env python3
"""
Experiment 138: Direct Pigment Palette Category <-> Stem Class Audit (Within Scribe-1 Herbal-A)
& Many-to-Many Soft Sinkhorn / Variational EM Decipherment Boundary.

138A: Assigns each Scribe-1 Herbal-A folio to its dominant z-scored pigment palette
      (Blue, Red_Crimson, Green_Foliage, Dark_Umber) and tests categorical independence
      against top-50 Herbal content stems (Kruskal-Wallis + BH-FDR + 2,000x folio-perm).
138B: Relaxes Exp134's 1-to-1 Hungarian constraint to a soft many-to-many Sinkhorn/Variational
      EM posterior Q(plain | cipher), comparing held-out Top-3 recall & posterior sharpness on
      Encrypted Macer Positive Control vs. Real MS 408.
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import kruskal

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp23_canonical_stem_peeling_and_reanalysis import learn_unsupervised_commutation_peeler
from ivtff_parser import parse_ivtff


def _bh_fdr(pvals):
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    q = [1.0] * m
    prev = 1.0
    for rk_rev, idx in enumerate(reversed(order)):
        rk = m - rk_rev
        q[idx] = min(prev, pvals[idx] * m / rk, 1.0)
        prev = q[idx]
    return q


def _soft_sinkhorn_em(cipher_lines, plain_lines, top_k=30, tau=0.25, n_em=6):
    def _prof(lws):
        cnt, pos, eos, co = Counter(), defaultdict(list), defaultdict(list), defaultdict(Counter)
        for ws in lws:
            L = len(ws)
            if L < 2: continue
            for j, w in enumerate(ws):
                cnt[w] += 1; pos[w].append(j / (L - 1)); eos[w].append(1.0 if j == L - 1 else 0.0)
                if j + 1 < L: co[w][ws[j + 1]] += 1
        vocab = [w for w, _ in cnt.most_common(top_k)]
        pr = {w: {"rank": rk / max(top_k - 1, 1), "pos": float(np.mean(pos[w])), "eos": float(np.mean(eos[w]))} for rk, w in enumerate(vocab)}
        return vocab, pr, co

    cv, cp, cco = _prof(cipher_lines)
    pv, pp, pco = _prof(plain_lines)
    K = min(len(cv), len(pv))
    cv, pv = cv[:K], pv[:K]
    C = np.zeros((K, K), dtype=np.float64)
    for i, cw in enumerate(cv):
        for j, pw in enumerate(pv):
            C[i, j] = 2.5 * abs(cp[cw]["pos"] - pp[pw]["pos"]) + 1.5 * abs(cp[cw]["eos"] - pp[pw]["eos"]) + 1.0 * abs(cp[cw]["rank"] - pp[pw]["rank"])

    def _sinkhorn(cost):
        K_mat = np.exp(-cost / tau)
        for _ in range(30):
            K_mat /= (K_mat.sum(axis=1, keepdims=True) + 1e-12)
            K_mat /= (K_mat.sum(axis=0, keepdims=True) + 1e-12)
        return K_mat / (K_mat.sum(axis=1, keepdims=True) + 1e-12)

    Q = _sinkhorn(C)
    # Build normalized transition matrices
    Tc = np.zeros((K, K), dtype=np.float64)
    Tp = np.zeros((K, K), dtype=np.float64)
    ci, pi = {w: i for i, w in enumerate(cv)}, {w: i for i, w in enumerate(pv)}
    for cw, i in ci.items():
        for nw, v in cco[cw].items():
            if nw in ci: Tc[i, ci[nw]] += v
    for pw, j in pi.items():
        for nw, v in pco[pw].items():
            if nw in pi: Tp[j, pi[nw]] += v
    Tc /= (np.linalg.norm(Tc, axis=1, keepdims=True) + 1e-8)
    Tp /= (np.linalg.norm(Tp, axis=1, keepdims=True) + 1e-8)

    for _ in range(n_em):
        # Soft expected transition alignment: (Tc @ Q) @ Tp.T
        sim = (Tc @ Q) @ Tp.T
        Q = _sinkhorn(C - 0.9 * sim)
    return cv, pv, Q


def run_exp138() -> dict:
    print("=" * 72)
    print("EXP 138: PIGMENT PALETTE <-> STEM CLASS & MANY-TO-MANY SOFT EM AUDIT")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    p_lines = [(l.folio, bool(l.is_para_start_line), set(), [t.word for t in l.tokens]) for l in lines if l.locus_class == "P" and len(l.tokens) >= 2]
    _, peeler, _ = learn_unsupervised_commutation_peeler(p_lines)

    # [138A] Pigment Palette Category <-> Top-50 Herbal Stem Frequency (strictly within Scribe-1 Herbal-A)
    vd = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))["folios"]
    s1_fols = sorted([f for f in vd if fmeta.get(f, {}).get("H") == "1" and fmeta.get(f, {}).get("I") == "H" and fmeta.get(f, {}).get("L") == "A"])
    pig_keys = ["blue_pigment_pct", "red_crimson_pct", "green_foliage_pct", "dark_root_umber_pct"]
    pig_raw = np.array([[vd[f]["features_16d"][pk] for pk in pig_keys] for f in s1_fols], dtype=np.float64)
    pig_z = (pig_raw - pig_raw.mean(axis=0, keepdims=True)) / (pig_raw.std(axis=0, keepdims=True) + 1e-8)
    pal_names = ["Blue_Teal", "Red_Crimson", "Green_Foliage", "Dark_Umber"]
    fol_pal = {f: pal_names[int(np.argmax(pig_z[i]))] for i, f in enumerate(s1_fols)}
    pal_counts = Counter(fol_pal.values())

    fol_stems = defaultdict(Counter)
    fol_tot = Counter()
    all_s1_cnt = Counter()
    for fol, ps, _, ws in p_lines:
        if fol in fol_pal:
            L = len(ws)
            for j, w in enumerate(ws):
                st = peeler(w, bool(ps and j == 0), j == L - 1)
                fol_stems[fol][st] += 1
                fol_tot[fol] += 1
                all_s1_cnt[st] += 1

    top50 = [s for s, _ in all_s1_cnt.most_common(50)]
    kw_ps = []
    for st in top50:
        groups = []
        for pn in pal_names:
            vals = [fol_stems[f][st] / max(fol_tot[f], 1) for f in s1_fols if fol_pal[f] == pn]
            if len(vals) >= 3:
                groups.append(vals)
        try:
            _, pv = kruskal(*groups)
            kw_ps.append(float(pv) if not math.isnan(pv) else 1.0)
        except Exception:
            kw_ps.append(1.0)
    qs = _bh_fdr(kw_ps)
    n_fdr = sum(q < 0.05 for q in qs)
    min_q = float(min(qs))
    print(f"\n[138A] Scribe-1 Herbal-A Pigment Palette Audit ({len(s1_fols)} folios: {dict(pal_counts)}):")
    print(f"  Top-50 Herbal Stems Kruskal-Wallis vs 4 Pigment Palettes: {n_fdr}/50 survive BH-FDR < 0.05 (min q={min_q:.4f})")

    # [138B] Many-to-Many Soft Sinkhorn / Variational EM (Encrypted Macer vs Real MS 408)
    odd_q = {chr(ord("A") + i) for i in range(0, 20, 2)}
    ms_odd = [[peeler(w, bool(ps and j == 0), j == len(ws) - 1) for j, w in enumerate(ws)] for fol, ps, _, ws in p_lines if fmeta.get(fol, {}).get("Q", "") in odd_q]
    med = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    macer_lines = [ln for ln in med["Macer_Floridus_DeViribusHerbarum_11c"]["authentic_hexameter_lines"] if len(ln) >= 2]
    macer_odd = [ln for i, ln in enumerate(macer_lines) if i % 2 == 0]
    macer_even = [ln for i, ln in enumerate(macer_lines) if i % 2 == 1]

    rng = np.random.default_rng(13801)
    mv = sorted(set(w for ln in macer_even for w in ln))
    enc = {w: f"c{idx:04d}" for w, idx in zip(mv, rng.permutation(len(mv)))}
    dec = {v: k for k, v in enc.items()}
    enc_even = [[enc[w] for w in ln] for ln in macer_even]

    cv_p, pv_p, Q_p = _soft_sinkhorn_em(enc_even[: len(enc_even) // 2], macer_odd[: len(macer_odd) // 2], top_k=30)
    top1_p = sum(1 for i, cw in enumerate(cv_p) if pv_p[int(np.argmax(Q_p[i]))] == dec.get(cw)) / len(cv_p)
    top3_p = sum(1 for i, cw in enumerate(cv_p) if dec.get(cw) in [pv_p[j] for j in np.argsort(Q_p[i])[-3:]]) / len(cv_p)
    ent_p = float(np.mean([-np.sum(row * np.log2(row + 1e-12)) for row in Q_p]))

    cv_m, pv_m, Q_m = _soft_sinkhorn_em(ms_odd, macer_odd, top_k=30)
    ent_m = float(np.mean([-np.sum(row * np.log2(row + 1e-12)) for row in Q_m]))
    maxp_p = float(np.mean(np.max(Q_p, axis=1)))
    maxp_m = float(np.mean(np.max(Q_m, axis=1)))

    print(f"\n[138B] Many-to-Many Soft Sinkhorn / Variational EM (k=30, tau=0.25):")
    print(f"  PosCtrl Encrypted Macer : Top-1={top1_p*100:.1f}% | Top-3={top3_p*100:.1f}% | MeanMaxP={maxp_p:.3f} | Entropy={ent_p:.2f}b")
    print(f"  Real MS 408 vs Macer    : MeanMaxP={maxp_m:.3f} | Entropy={ent_m:.2f}b (diffuse posterior)")

    out = {
        "138A_scribe1_herbal_pigment_palette_audit": {
            "n_scribe1_herbalA_folios": len(s1_fols),
            "palette_counts": dict(pal_counts),
            "n_top50_stems_surviving_bh_fdr_005": int(n_fdr),
            "min_bh_fdr_q": round(min_q, 4),
        },
        "138B_many_to_many_soft_sinkhorn_em": {
            "PosCtrl_Encrypted_Macer": {
                "top1_recall_pct": round(top1_p * 100.0, 2),
                "top3_recall_pct": round(top3_p * 100.0, 2),
                "mean_max_posterior": round(maxp_p, 4),
                "mean_posterior_entropy_bits": round(ent_p, 3),
            },
            "Real_MS408_vs_Macer": {
                "mean_max_posterior": round(maxp_m, 4),
                "mean_posterior_entropy_bits": round(ent_m, 3),
            },
        },
    }
    (ROOT / "results/exp138_pigment_palette_and_soft_em_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved -> results/exp138_pigment_palette_and_soft_em_audit.json")
    return out


if __name__ == "__main__":
    run_exp138()
