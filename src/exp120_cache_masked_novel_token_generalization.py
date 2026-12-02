#!/usr/bin/env python3
"""
Experiment 120: Cache-Masked First-Occurrence-Only Generalization Audit (Zero Folio Memory).

Directly tests whether MS 408's Odd -> Blind Even generalization survives when **100% of
same-folio lexical repetitions are masked out** (evaluating strictly on the FIRST occurrence
of each word on every Blind Even folio — zero page-level caching!):
  - [120A] **Novel-on-Folio Continuous Role Transfer**: Does Odd-Quire stem position still
           predict Blind Even-Quire slot position on strictly first-occurrence tokens (`r, p`)?
  - [120B] **Novel-on-Folio `M3` vs. `M1` Generative Compression**: Does Procedural `M3`
           still beat Surface Word-Bigram `M1` across `8 / 8` Blind Even Quires when all
           repeated-on-folio tokens are excluded (`Wilcoxon p`)?
  - [120C] **Novel-on-Folio Zero-Shot `OOV` Sub-Stem Morphology**: Does Odd-trained character
           morphology still predict unseen `OOV` stems strictly from their first occurrence
           on each folio (`5,000x` perm `p`)?
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp23_canonical_stem_peeling_and_reanalysis import learn_unsupervised_commutation_peeler
from exp105_process_forensics_cognitive_load_and_slips import _fit_surprisal_scorer


def run_exp120() -> dict:
    print("=" * 72)
    print("EXP 120: CACHE-MASKED FIRST-OCCURRENCE-ONLY GENERALIZATION AUDIT")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    odd_q = {chr(ord("A") + i) for i in range(0, 20, 2)}
    even_q = {chr(ord("A") + i) for i in range(1, 20, 2)}
    odd_p = [(l.folio, bool(l.is_para_start_line), [t.word for t in l.tokens]) for l in lines if l.locus_class == "P" and len(l.tokens) >= 2 and fmeta.get(l.folio, {}).get("Q", "") in odd_q]
    even_p = [(l.folio, fmeta.get(l.folio, {}).get("Q", ""), bool(l.is_para_start_line), [t.word for t in l.tokens]) for l in lines if l.locus_class == "P" and len(l.tokens) >= 2 and fmeta.get(l.folio, {}).get("Q", "") in even_q]

    odd_recs = [(f, ps, set(), ws) for f, ps, ws in odd_p]
    _, peel_odd, _ = learn_unsupervised_commutation_peeler(odd_recs)

    # Odd-Quire stem mean positions & Unigram/Bigram M1 baseline
    odd_st_pos = defaultdict(list)
    uni_w = Counter()
    bg_w = defaultdict(Counter)
    bg_tot = Counter()
    for _, ps, ws in odd_p:
        L = len(ws)
        for j, w in enumerate(ws):
            uni_w[w] += 1
            st = peel_odd(w, bool(ps and j == 0), j == L - 1)
            odd_st_pos[st].append(j / (L - 1))
            if j > 0:
                bg_w[ws[j - 1]][w] += 1
                bg_tot[ws[j - 1]] += 1
    odd_mean_pos = {s: float(np.mean(v)) for s, v in odd_st_pos.items() if len(v) >= 5}
    V_w = len(uni_w) + 1
    tot_u = float(sum(uni_w.values()) + V_w)
    score_m3 = _fit_surprisal_scorer(odd_p)

    # Scan Blind Even Quires separating STRICTLY FIRST-OCCURRENCE-ON-FOLIO vs REPEATED-ON-FOLIO tokens!
    seen_fol = defaultdict(set)
    nov_odd_p, nov_ev_p = [], []
    rep_odd_p, rep_ev_p = [], []
    q_m1_nov, q_m3_nov = defaultdict(float), defaultdict(float)
    q_n_nov = defaultdict(int)
    oov_first_pos = defaultdict(list)

    for fol, q, ps, ws in even_p:
        L = len(ws)
        m3_bits = score_m3(ws)
        for j, (w, b3) in enumerate(zip(ws, m3_bits)):
            rel = j / (L - 1)
            st = peel_odd(w, bool(ps and j == 0), j == L - 1)
            is_novel = w not in seen_fol[fol]
            seen_fol[fol].add(w)
            # M1 surface word-bigram exact NLL
            pu = (uni_w[w] + 1.0) / tot_u
            if j > 0:
                p1 = (bg_w[ws[j - 1]][w] + 1.5 * pu) / (bg_tot[ws[j - 1]] + 1.5)
            else:
                p1 = pu
            b1 = -math.log2(max(p1, 1e-15))

            if is_novel:
                q_m1_nov[q] += b1
                q_m3_nov[q] += b3
                q_n_nov[q] += 1
                if st in odd_mean_pos:
                    nov_odd_p.append(odd_mean_pos[st])
                    nov_ev_p.append(rel)
                elif st not in odd_st_pos:
                    oov_first_pos[st].append(rel)
            else:
                if st in odd_mean_pos:
                    rep_odd_p.append(odd_mean_pos[st])
                    rep_ev_p.append(rel)

    r_nov, p_nov = spearmanr(nov_odd_p, nov_ev_p)
    r_rep, p_rep = spearmanr(rep_odd_p, rep_ev_p)
    qs = sorted(q_m1_nov.keys())
    sav_nov = [q_m1_nov[q] - q_m3_nov[q] for q in qs]
    n_q_wins = sum(1 for s in sav_nov if s > 0)
    _, pw_nov = wilcoxon(sav_nov, alternative="greater")

    # [120C] Zero-Shot OOV Ridge strictly on First-Occurrence-on-Folio unseen stems (`>=3` first-occurrences across Even folios)
    tr_stems = sorted(odd_mean_pos.keys())
    te_stems = sorted([s for s, ps in oov_first_pos.items() if len(ps) >= 3])
    feats = set()
    def _sfeats(s: str):
        fs = {f"P1:{s[0]}", f"S1:{s[-1]}"}
        if len(s) >= 2:
            fs.add(f"P2:{s[:2]}"); fs.add(f"S2:{s[-2:]}")
        for ch in set(s):
            fs.add(f"C:{ch}")
        return fs
    for s in tr_stems:
        feats.update(_sfeats(s))
    flist = sorted(feats)
    fi = {f: i for i, f in enumerate(flist)}
    Xtr = np.zeros((len(tr_stems), len(flist)), dtype=np.float64)
    ytr = np.array([odd_mean_pos[s] for s in tr_stems], dtype=np.float64)
    for i, s in enumerate(tr_stems):
        for f in _sfeats(s):
            Xtr[i, fi[f]] = 1.0
    mu = ytr.mean()
    w_coef = np.linalg.solve(Xtr.T @ Xtr + 15.0 * np.eye(len(flist)), Xtr.T @ (ytr - mu))
    Xte = np.zeros((len(te_stems), len(flist)), dtype=np.float64)
    yte = np.array([float(np.mean(oov_first_pos[s])) for s in te_stems], dtype=np.float64)
    for i, s in enumerate(te_stems):
        for f in _sfeats(s):
            if f in fi:
                Xte[i, fi[f]] = 1.0
    ypred = mu + Xte @ w_coef
    r_oov_nov = float(spearmanr(yte, ypred)[0])
    rng = np.random.default_rng(12001)
    ge = sum(1 for _ in range(3000) if float(spearmanr(rng.permutation(yte), ypred)[0]) >= r_oov_nov - 1e-12)
    p_oov_nov = (1 + ge) / 3001.0

    print(f"\n[120A] Cache-Masked First-Occurrence Token Slot Transfer ({len(nov_odd_p):,} novel vs {len(rep_odd_p):,} repeated):")
    print(f"  First-Occurrence-Only r = {r_nov:+.4f} (p={p_nov:.2e}) | Repeated-on-Folio r = {r_rep:+.4f} (p={p_rep:.2e})")
    print(f"\n[120B] Cache-Masked M3 vs M1 Compression ({sum(q_n_nov.values()):,} first-occurrence tokens):")
    print(f"  M3 saves +{sum(sav_nov):,.1f} bits over M1 across {n_q_wins}/{len(qs)} Even Quires (Wilcoxon p={pw_nov:.5f})")
    print(f"\n[120C] Cache-Masked Zero-Shot OOV Ridge ({len(te_stems)} unseen stems, first-occurrence positions only):")
    print(f"  OOV Ridge r = {r_oov_nov:+.4f} (3000x perm p={p_oov_nov:.5f})")

    out = {
        "120A_cache_masked_role_transfer": {
            "n_first_occurrence_tokens": len(nov_odd_p),
            "first_occurrence_slot_spearman_r": round(float(r_nov), 4),
            "first_occurrence_slot_p": float(p_nov),
            "n_repeated_tokens": len(rep_odd_p),
            "repeated_slot_spearman_r": round(float(r_rep), 4),
        },
        "120B_cache_masked_m3_vs_m1_compression": {
            "n_first_occurrence_tokens": int(sum(q_n_nov.values())),
            "n_even_quires_won": n_q_wins,
            "n_even_quires_total": len(qs),
            "m3_vs_m1_bit_savings_novel_only": round(float(sum(sav_nov)), 1),
            "quire_wilcoxon_p": float(pw_nov),
        },
        "120C_cache_masked_oov_ridge": {
            "n_unseen_oov_stems": len(te_stems),
            "oov_ridge_spearman_r": round(r_oov_nov, 4),
            "perm_p_3000x": round(p_oov_nov, 5),
        },
    }
    (ROOT / "results/exp120_cache_masked_generalization.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved -> results/exp120_cache_masked_generalization.json")
    return out


if __name__ == "__main__":
    run_exp120()
