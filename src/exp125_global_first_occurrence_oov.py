#!/usr/bin/env python3
"""
Experiment 125: Strict Global First-Occurrence `OOV` Generalization (Zero Cross-Folio &
Zero Within-Folio Cache) + Folio-Clustered Bootstrap 95% CI.

Tightens `Exp120` to the absolute strictest possible novelty filter:
  - Evaluates ONLY peeled stems / raw words on Blind Even Quires that:
      1. **NEVER appeared anywhere in Odd Quires** (`count_odd == 0`),
      2. **NEVER appeared on ANY earlier Even-Quire folio**, AND
      3. Are evaluated strictly on their **very first occurrence in the entire Even half**
         (so `n = 1` single token per globally novel type — zero within-folio AND zero
         cross-folio repetition!).
  - Computes both token-level `Spearman r` (`3,000x` permutation `p`) and **folio-clustered
    bootstrap 95% CI (`2,000x` resampling Even folios with replacement)**.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp23_canonical_stem_peeling_and_reanalysis import learn_unsupervised_commutation_peeler


def _sfeats(s: str) -> set[str]:
    fs = {f"P1:{s[0]}", f"S1:{s[-1]}"}
    if len(s) >= 2:
        fs.add(f"P2:{s[:2]}"); fs.add(f"S2:{s[-2:]}")
    for ch in set(s):
        fs.add(f"C:{ch}")
    return fs


def run_exp125() -> dict:
    print("=" * 72)
    print("EXP 125: STRICT GLOBAL FIRST-OCCURRENCE OOV GENERALIZATION & FOLIO CI")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    odd_q = {chr(ord("A") + i) for i in range(0, 20, 2)}
    even_q = {chr(ord("A") + i) for i in range(1, 20, 2)}
    odd_p = [(l.folio, bool(l.is_para_start_line), [t.word for t in l.tokens]) for l in lines if l.locus_class == "P" and len(l.tokens) >= 2 and fmeta.get(l.folio, {}).get("Q", "") in odd_q]
    even_p = [(l.folio, bool(l.is_para_start_line), [t.word for t in l.tokens]) for l in lines if l.locus_class == "P" and len(l.tokens) >= 2 and fmeta.get(l.folio, {}).get("Q", "") in even_q]

    odd_recs = [(f, ps, set(), ws) for f, ps, ws in odd_p]
    _, peel_odd, _ = learn_unsupervised_commutation_peeler(odd_recs)

    # Train Ridge strictly on Odd-Quire peeled stems (`>=5` occ) and raw words (`>=5` occ)
    def _fit_and_eval_global_first(use_peeled: bool, seed: int) -> dict:
        odd_pos = defaultdict(list)
        odd_all = set()
        for _, ps, ws in odd_p:
            L = len(ws)
            for j, w in enumerate(ws):
                tok = peel_odd(w, bool(ps and j == 0), j == L - 1) if use_peeled else w
                odd_all.add(tok)
                odd_pos[tok].append(j / (L - 1))
        tr_toks = sorted([t for t, ps in odd_pos.items() if len(ps) >= 5])
        feats = sorted({f for t in tr_toks for f in _sfeats(t)})
        fi = {f: i for i, f in enumerate(feats)}
        Xtr = np.zeros((len(tr_toks), len(feats)), dtype=np.float64)
        ytr = np.array([float(np.mean(odd_pos[t])) for t in tr_toks], dtype=np.float64)
        for i, t in enumerate(tr_toks):
            for f in _sfeats(t):
                Xtr[i, fi[f]] = 1.0
        mu = ytr.mean()
        w_coef = np.linalg.solve(Xtr.T @ Xtr + 15.0 * np.eye(len(feats)), Xtr.T @ (ytr - mu))

        # Collect STRICT GLOBAL FIRST OCCURRENCE in Even Quires (`tok not in odd_all and tok not in seen_even`)
        seen_even = set()
        by_fol = defaultdict(list)  # fol -> list of (true_pos, pred_pos)
        all_true, all_pred = [], []
        for fol, ps, ws in even_p:
            L = len(ws)
            for j, w in enumerate(ws):
                tok = peel_odd(w, bool(ps and j == 0), j == L - 1) if use_peeled else w
                if tok in odd_all or tok in seen_even:
                    continue
                seen_even.add(tok)
                x = np.zeros(len(feats), dtype=np.float64)
                for f in _sfeats(tok):
                    if f in fi:
                        x[fi[f]] = 1.0
                pred = float(mu + np.dot(x, w_coef))
                tp = j / (L - 1)
                all_true.append(tp)
                all_pred.append(pred)
                by_fol[fol].append((tp, pred))

        yt, yp = np.array(all_true), np.array(all_pred)
        obs_r = float(spearmanr(yt, yp)[0])
        rng = np.random.default_rng(seed)
        ge = sum(1 for _ in range(3000) if float(spearmanr(rng.permutation(yt), yp)[0]) >= obs_r - 1e-12)
        p_perm = (1 + ge) / 3001.0

        # Folio-clustered bootstrap 95% CI (`1,500x` resampling Even folios with replacement!)
        fols = sorted(by_fol.keys())
        boot_rs = []
        for _ in range(1500):
            draw = rng.choice(len(fols), size=len(fols), replace=True)
            bt, bp = [], []
            for idx in draw:
                for a, b in by_fol[fols[idx]]:
                    bt.append(a); bp.append(b)
            boot_rs.append(float(spearmanr(bt, bp)[0]))
        ci_lo, ci_hi = float(np.percentile(boot_rs, 2.5)), float(np.percentile(boot_rs, 97.5))
        return {
            "n_globally_novel_first_tokens": int(len(yt)),
            "n_even_folios": len(fols),
            "global_first_occ_spearman_r": round(obs_r, 4),
            "perm_p_3000x": round(p_perm, 5),
            "folio_clustered_bootstrap_95ci": [round(ci_lo, 4), round(ci_hi, 4)],
        }

    res_peel = _fit_and_eval_global_first(True, 12501)
    res_raw = _fit_and_eval_global_first(False, 12502)

    print(f"  Global-1st-Occ Peeled OOV ({res_peel['n_globally_novel_first_tokens']:,} singletons, {res_peel['n_even_folios']} folios): r={res_peel['global_first_occ_spearman_r']:+.4f} (p={res_peel['perm_p_3000x']:.5f}, folio 95% CI {res_peel['folio_clustered_bootstrap_95ci']})")
    print(f"  Global-1st-Occ Raw    OOV ({res_raw['n_globally_novel_first_tokens']:,} singletons, {res_raw['n_even_folios']} folios): r={res_raw['global_first_occ_spearman_r']:+.4f} (p={res_raw['perm_p_3000x']:.5f}, folio 95% CI {res_raw['folio_clustered_bootstrap_95ci']})")

    out = {
        "strict_global_first_occurrence_peeled_oov": res_peel,
        "strict_global_first_occurrence_raw_oov": res_raw,
    }
    (ROOT / "results/exp125_global_first_occurrence_oov.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved -> results/exp125_global_first_occurrence_oov.json")
    return out


if __name__ == "__main__":
    run_exp125()
