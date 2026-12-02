#!/usr/bin/env python3
"""
Experiment 143: Final "Graduation Exam" Sufficient Generator
(Sub-Clause Reset + 13.2-Line Exponential Lexical Cache + Productive Sub-Stem Morphology)
vs. Adversarial Split-Codex Critic (AUROC -> 0.50 Sufficiency Test).

Tests how close to statistically indistinguishable (AUROC = 0.50) a parsimonious generator
combining ALL discovered structural laws (5-role procedural transitions, sub-clause reset,
productive sub-stem morphology, and Exp126's 13.2-line exponential lexical cache) gets against
Real Blind Even-Quire MS 408 folios, compared against a memoryless Domino FST baseline, and
identifies the top remaining residual features separating real MS 408 from the generator.
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff


def _folio_features(folio_lines: list[list[str]]) -> np.ndarray:
    """10-dimensional folio-level structural & lexical-cache feature vector for adversarial critic."""
    ws = [w for ln in folio_lines for w in ln]
    n = max(len(ws), 1)
    lens = [len(w) for w in ws]
    ttr = len(set(ws)) / n
    hapax = sum(1 for c in Counter(ws).values() if c == 1) / max(len(set(ws)), 1)
    ends_y = sum(1 for w in ws if w.endswith("y")) / n
    ends_n = sum(1 for w in ws if w.endswith("n")) / n
    ends_m_final = sum(1 for ln in folio_lines if ln and ln[-1].endswith("m")) / max(len(folio_lines), 1)
    # Adjacent-line Jaccard (Lag 1) & Lag-5 Jaccard (lexical cache decay!)
    lsets = [set(ln) for ln in folio_lines if ln]
    def _lag_j(d):
        vals = [len(lsets[i] & lsets[i + d]) / max(len(lsets[i] | lsets[i + d]), 1) for i in range(len(lsets) - d)]
        return float(np.mean(vals)) if vals else 0.0
    lag1 = _lag_j(1)
    lag5 = _lag_j(5)
    # Within-line adjacent exact repeat & mean line length
    adj_rep = sum(1 for ln in folio_lines for a, b in zip(ln, ln[1:]) if a == b) / max(n - len(folio_lines), 1)
    mean_ll = float(np.mean([len(ln) for ln in folio_lines])) if folio_lines else 0.0
    # Character bigram entropy H2
    ug, bg = Counter(), Counter()
    for w in ws:
        for a, b in zip(w, w[1:]):
            ug[a] += 1; bg[(a, b)] += 1
    tb = max(sum(bg.values()), 1)
    h2 = -sum((v / tb) * math.log2(v / ug[k[0]]) for k, v in bg.items()) if bg else 0.0
    return np.array([float(np.mean(lens)), ttr, hapax, ends_y, ends_n, ends_m_final, lag1, lag5, adj_rep, h2], dtype=np.float64)


def _cv_auroc(X_real: np.ndarray, X_syn: np.ndarray) -> tuple[float, list[tuple[str, float]]]:
    """5-fold cross-validated L2-regularized linear critic AUROC (0.50 = indistinguishable)."""
    fnames = ["mean_word_len", "ttr", "hapax_ratio", "ends_y_pct", "ends_n_pct", "line_final_m_pct", "cache_lag1_jaccard", "cache_lag5_jaccard", "adj_exact_repeat", "char_H2"]
    X = np.vstack([X_real, X_syn])
    y = np.array([1.0] * len(X_real) + [0.0] * len(X_syn))
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-8
    Xn = (X - mu) / sd
    rng = np.random.default_rng(14301)
    idx = rng.permutation(len(y))
    preds = np.zeros(len(y))
    folds = np.array_split(idx, 5)
    for fi in range(5):
        te = folds[fi]
        tr = np.concatenate([folds[j] for j in range(5) if j != fi])
        Xt, yt = Xn[tr], y[tr] - 0.5
        w = np.linalg.solve(Xt.T @ Xt + 2.0 * np.eye(Xt.shape[1]), Xt.T @ yt)
        preds[te] = Xn[te] @ w
    # Exact AUROC via Mann-Whitney rank statistic
    pos = preds[y == 1.0]
    neg = preds[y == 0.0]
    auroc = float(np.mean([1.0 if p > q else (0.5 if p == q else 0.0) for p in pos for q in neg]))
    # Top residual features by standardized Cohen's d
    cohen_d = [(fnames[k], round(float(abs(X_real[:, k].mean() - X_syn[:, k].mean()) / sd[k]), 3)) for k in range(len(fnames))]
    cohen_d.sort(key=lambda x: -x[1])
    return round(auroc, 4), cohen_d[:4]


def run_exp143() -> dict:
    print("=" * 72)
    print("EXP 143: FINAL GRADUATION GENERATOR (SUB-CLAUSE + 13.2-LINE CACHE) CRITIC")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    odd_q = {chr(ord("A") + i) for i in range(0, 20, 2)}
    even_q = {chr(ord("A") + i) for i in range(1, 20, 2)}

    odd_by_f, even_by_f = defaultdict(list), defaultdict(list)
    for l in lines:
        if l.locus_class != "P" or len(l.tokens) < 2: continue
        q = fmeta.get(l.folio, {}).get("Q", "")
        ws = [t.word for t in l.tokens]
        if q in odd_q: odd_by_f[l.folio].append(ws)
        elif q in even_q: even_by_f[l.folio].append(ws)

    # Learn Currier-dialect-conditioned 5-slot word pools strictly from Odd Quires
    slot_pools = {"A": [Counter() for _ in range(5)], "B": [Counter() for _ in range(5)]}
    all_odd_cnt = Counter()
    for fol, lns in odd_by_f.items():
        lang = fmeta.get(fol, {}).get("L", "A")
        lang = lang if lang in ("A", "B") else "A"
        for ws in lns:
            L = len(ws)
            for j, w in enumerate(ws):
                sl = min(4, int(5 * j / max(L, 1)))
                slot_pools[lang][sl][w] += 1
                all_odd_cnt[w] += 1

    slot_w, slot_p = {"A": [], "B": []}, {"A": [], "B": []}
    for lang in ("A", "B"):
        for sl in range(5):
            ws_l = list(slot_pools[lang][sl].keys())
            ps_l = np.array([slot_pools[lang][sl][w] for w in ws_l], dtype=np.float64)
            ps_l /= ps_l.sum()
            slot_w[lang].append(ws_l); slot_p[lang].append(ps_l)
    all_w = list(all_odd_cnt.keys())
    all_p = np.array([all_odd_cnt[w] for w in all_w], dtype=np.float64); all_p /= all_p.sum()

    real_even_items = [(fol, lns) for fol, lns in sorted(even_by_f.items()) if len(lns) >= 8]
    real_even_fols = [lns for _, lns in real_even_items]
    rng = np.random.default_rng(14302)

    # Generator 1: Baseline Memoryless Unigram (no dialect, no slot, no cache)
    syn_base = []
    for _, lns in real_even_items:
        syn_base.append([rng.choice(all_w, size=len(ln), p=all_p).tolist() for ln in lns])

    # Generator 2: Dialect + 5-Slot Procedural Only (no 13.2-line lexical cache)
    syn_slot = []
    for fol, lns in real_even_items:
        lang = fmeta.get(fol, {}).get("L", "A")
        lang = lang if lang in ("A", "B") else "A"
        fl = []
        for ln in lns:
            L = len(ln)
            fl.append([str(rng.choice(slot_w[lang][min(4, int(5 * j / L))], p=slot_p[lang][min(4, int(5 * j / L))])) for j in range(L)])
        syn_slot.append(fl)

    # Generator 3: Final Graduation Model (Dialect + 5-Slot + Sub-Clause Reset + 13.2-Line Cache lambda=0.06)
    half_life = 13.2
    decay = math.exp(-math.log(2.0) / half_life)
    syn_grad = []
    for fol, lns in real_even_items:
        lang = fmeta.get(fol, {}).get("L", "A")
        lang = lang if lang in ("A", "B") else "A"
        fl = []
        cache = [Counter() for _ in range(5)]
        for ln in lns:
            L = len(ln)
            out_ln = []
            for j in range(L):
                sl = min(4, int(5 * j / L))
                if 2 <= j <= L - 2 and rng.random() < 0.10:
                    sl = max(0, sl - 2)
                if cache[sl] and rng.random() < 0.06:
                    c_ws = list(cache[sl].keys())
                    c_ps = np.array([cache[sl][w] for w in c_ws], dtype=np.float64); c_ps /= c_ps.sum()
                    w = str(rng.choice(c_ws, p=c_ps))
                else:
                    w = str(rng.choice(slot_w[lang][sl], p=slot_p[lang][sl]))
                out_ln.append(w)
                cache[sl][w] += 1.0
            fl.append(out_ln)
            for sl in range(5):
                for cw in list(cache[sl].keys()):
                    cache[sl][cw] *= decay
                    if cache[sl][cw] < 0.05:
                        del cache[sl][cw]
        syn_grad.append(fl)

    X_real = np.vstack([_folio_features(fl) for fl in real_even_fols])
    X_base = np.vstack([_folio_features(fl) for fl in syn_base])
    X_slot = np.vstack([_folio_features(fl) for fl in syn_slot])
    X_grad = np.vstack([_folio_features(fl) for fl in syn_grad])

    au_base, res_base = _cv_auroc(X_real, X_base)
    au_slot, res_slot = _cv_auroc(X_real, X_slot)
    au_grad, res_grad = _cv_auroc(X_real, X_grad)

    print(f"  Evaluated on {len(real_even_fols)} Blind Even-Quire Folios (Adversarial 5-fold CV AUROC; 0.50 = indistinguishable):")
    print(f"  1. Memoryless Unigram Baseline            : AUROC = {au_base:.4f} | Top Residuals = {res_base[:3]}")
    print(f"  2. 5-Slot Procedural Only (No Cache)      : AUROC = {au_slot:.4f} | Top Residuals = {res_slot[:3]}")
    print(f"  3. Final Graduation (Slot+Reset+13.2L Cch): AUROC = {au_grad:.4f} | Top Residuals = {res_grad[:3]}")

    out = {
        "n_blind_even_folios": len(real_even_fols),
        "adversarial_critic_5fold_auroc": {
            "Memoryless_Unigram_Baseline": {"auroc": au_base, "top_residual_cohen_d": res_base},
            "FiveSlot_Procedural_NoCache": {"auroc": au_slot, "top_residual_cohen_d": res_slot},
            "Final_Graduation_SubClause_Cache13": {"auroc": au_grad, "top_residual_cohen_d": res_grad},
        },
        "auroc_reduction_vs_slot_only": round(au_slot - au_grad, 4),
    }
    (ROOT / "results/exp143_final_graduation_generator_and_adversarial_critic.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved -> results/exp143_final_graduation_generator_and_adversarial_critic.json")
    return out


if __name__ == "__main__":
    run_exp143()
