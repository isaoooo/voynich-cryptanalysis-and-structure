#!/usr/bin/env python3
"""
Experiment 144: Folio-Specific Hapax Legomena Taxonomy, Blind Predictability,
& 6-Tier Generative Graduation Re-Exam (M0..M5 + Strictly Inside-CV Linear Critic
+ Colab T4 GPU Neural 1D-CNN Adversarial Critic).

Directly resolves Exp143's chief residual (`hapax_ratio`, Cohen's d = 0.742):
- 144A: Decomposes every Blind Even folio's hapax legomena into 4 disjoint classes
        (Global hapax, Section hapax, Folio-only hapax, Local morphological innovation
        within Levenshtein d=1 or Odd affix+stem recombination) and tests whether
        folio hapax rate is predictable from Odd-trained features beyond folio length
        and scribe identity.
- 144B: Runs a 6-tier generative ladder on Blind Even folio skeletons:
        M0 (Unigram), M1 (Dialect+5-Slot), M2 (M1+13.2L Cache),
        M3 (M2+Folio-Specific Topic/Vocab Draw), M4 (M3+Pitman-Yor Productive Morph Innovation),
        M5 (Colab GPU Odd-Trained Productive Neural Char LM + 13.2L Cache).
        Evaluates strictly INSIDE-FOLD standardized 5-fold CV linear critic (fixing Exp143's
        pre-CV scaling caveat) AND reports the GPU 5-fold Neural 1D-CNN Critic AUROC.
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


def _lev1_exists(w: str, vocab: set[str]) -> bool:
    """Fast O(|w|*26) check whether any word in vocab is within Levenshtein distance 1 of w."""
    if len(w) < 2:
        return False
    alphabet = "acdefghiklmnopqrstxy"
    for i in range(len(w)):
        # deletion
        if (w[:i] + w[i + 1:]) in vocab:
            return True
        # substitution
        for c in alphabet:
            if c != w[i] and (w[:i] + c + w[i + 1:]) in vocab:
                return True
    for i in range(len(w) + 1):
        for c in alphabet:
            if (w[:i] + c + w[i:]) in vocab:
                return True
    return False


def _folio_10_features(folio_lines: list[list[str]]) -> np.ndarray:
    ws = [w for ln in folio_lines for w in ln]
    n = max(len(ws), 1)
    lens = [len(w) for w in ws]
    cnt = Counter(ws)
    ttr = len(cnt) / n
    hapax = sum(1 for c in cnt.values() if c == 1) / max(len(cnt), 1)
    ends_y = sum(1 for w in ws if w.endswith("y")) / n
    ends_n = sum(1 for w in ws if w.endswith("n")) / n
    ends_m_final = sum(1 for ln in folio_lines if ln and ln[-1].endswith("m")) / max(len(folio_lines), 1)
    lsets = [set(ln) for ln in folio_lines if ln]
    def _lag_j(d):
        vals = [len(lsets[i] & lsets[i + d]) / max(len(lsets[i] | lsets[i + d]), 1) for i in range(len(lsets) - d)]
        return float(np.mean(vals)) if vals else 0.0
    lag1 = _lag_j(1)
    lag5 = _lag_j(5)
    adj_rep = sum(1 for ln in folio_lines for a, b in zip(ln, ln[1:]) if a == b) / max(n - len(folio_lines), 1)
    ug, bg = Counter(), Counter()
    for w in ws:
        for a, b in zip(w, w[1:]):
            ug[a] += 1; bg[(a, b)] += 1
    tb = max(sum(bg.values()), 1)
    h2 = -sum((v / tb) * math.log2(v / ug[k[0]]) for k, v in bg.items()) if bg else 0.0
    return np.array([float(np.mean(lens)), ttr, hapax, ends_y, ends_n, ends_m_final, lag1, lag5, adj_rep, h2], dtype=np.float64)


def _inside_cv_auroc(X_real: np.ndarray, X_syn: np.ndarray) -> tuple[float, list[tuple[str, float]]]:
    """Strictly INSIDE-FOLD standardized 5-fold CV L2-regularized linear critic AUROC."""
    fnames = ["mean_word_len", "ttr", "hapax_ratio", "ends_y_pct", "ends_n_pct", "line_final_m_pct", "cache_lag1_jaccard", "cache_lag5_jaccard", "adj_exact_repeat", "char_H2"]
    X = np.vstack([X_real, X_syn])
    y = np.array([1.0] * len(X_real) + [0.0] * len(X_syn))
    rng = np.random.default_rng(14401)
    idx = rng.permutation(len(y))
    preds = np.zeros(len(y))
    folds = np.array_split(idx, 5)
    for fi in range(5):
        te = folds[fi]
        tr = np.concatenate([folds[j] for j in range(5) if j != fi])
        # Fit mean & std STRICTLY on training fold only!
        mu = X[tr].mean(axis=0)
        sd = X[tr].std(axis=0) + 1e-8
        Xt = (X[tr] - mu) / sd
        Xte = (X[te] - mu) / sd
        yt = y[tr] - 0.5
        w = np.linalg.solve(Xt.T @ Xt + 2.0 * np.eye(Xt.shape[1]), Xt.T @ yt)
        preds[te] = Xte @ w
    pos = preds[y == 1.0]
    neg = preds[y == 0.0]
    auroc = float(np.mean([1.0 if p > q else (0.5 if p == q else 0.0) for p in pos for q in neg]))
    sd_all = X.std(axis=0) + 1e-8
    cohen_d = [(fnames[k], round(float(abs(X_real[:, k].mean() - X_syn[:, k].mean()) / sd_all[k]), 3)) for k in range(len(fnames))]
    cohen_d.sort(key=lambda x: -x[1])
    return round(auroc, 4), cohen_d[:4]


def run_exp144() -> dict:
    print("=" * 72)
    print("EXP 144: FOLIO HAPAX ANATOMY & 6-TIER GRADUATION RE-EXAM (M0..M5)")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    odd_q = {chr(ord("A") + i) for i in range(0, 20, 2)}
    even_q = {chr(ord("A") + i) for i in range(1, 20, 2)}

    folio_lines = defaultdict(list)
    for l in lines:
        if l.locus_class == "P" and len(l.tokens) >= 2:
            folio_lines[l.folio].append([t.word for t in l.tokens])

    odd_fids = sorted([f for f in folio_lines if fmeta.get(f, {}).get("Q", "") in odd_q and len(folio_lines[f]) >= 5])
    even_fids = sorted([f for f in folio_lines if fmeta.get(f, {}).get("Q", "") in even_q and len(folio_lines[f]) >= 5])

    # [144A] 4-Way Hapax Taxonomy on Blind Even Folios
    global_cnt = Counter(w for f in folio_lines for ln in folio_lines[f] for w in ln)
    sec_word_secs = defaultdict(set)
    word_folios = defaultdict(set)
    for f, lns in folio_lines.items():
        sec = fmeta.get(f, {}).get("I", "U")
        for ln in lns:
            for w in ln:
                sec_word_secs[w].add(sec)
                word_folios[w].add(f)

    odd_vocab = set(w for f in odd_fids for ln in folio_lines[f] for w in ln)
    odd_prefixes = {w[:2] for w in odd_vocab if len(w) >= 4}
    odd_codas = {w[-2:] for w in odd_vocab if len(w) >= 4}

    tot_fhapax = 0
    n_global, n_sec_only, n_folio_only, n_morph_innov = 0, 0, 0, 0
    even_obs_hr, even_len, even_sec, even_dial = [], [], [], []

    for f in even_fids:
        ws = [w for ln in folio_lines[f] for w in ln]
        cnt = Counter(ws)
        fhap = [w for w, c in cnt.items() if c == 1]
        even_obs_hr.append(len(fhap) / max(len(cnt), 1))
        even_len.append(len(ws))
        even_sec.append(fmeta.get(f, {}).get("I", "U"))
        even_dial.append(fmeta.get(f, {}).get("L", "B"))
        for w in fhap:
            tot_fhapax += 1
            if global_cnt[w] == 1:
                n_global += 1
            if len(sec_word_secs[w]) == 1:
                n_sec_only += 1
            if len(word_folios[w]) == 1:
                n_folio_only += 1
            if w not in odd_vocab and (_lev1_exists(w, odd_vocab) or (len(w) >= 4 and w[:2] in odd_prefixes and w[-2:] in odd_codas)):
                n_morph_innov += 1

    # Predict Blind Even folio hapax_ratio from Odd-trained (length, dialect, section) ridge regression
    # and check residual correlation beyond folio length + dialect!
    def _design(fids):
        secs = ["H", "B", "P", "S", "T", "Z", "C", "A"]
        rows = []
        for f in fids:
            ws = [w for ln in folio_lines[f] for w in ln]
            n_tok = len(ws)
            d_b = 1.0 if fmeta.get(f, {}).get("L", "B") == "B" else 0.0
            s_vec = [1.0 if fmeta.get(f, {}).get("I", "U") == s else 0.0 for s in secs]
            rows.append([1.0, math.log1p(n_tok), d_b] + s_vec)
        return np.array(rows, dtype=np.float64)

    X_o = _design(odd_fids)
    y_o = np.array([sum(1 for c in Counter(w for ln in folio_lines[f] for w in ln).values() if c == 1) / max(len(set(w for ln in folio_lines[f] for w in ln)), 1) for f in odd_fids])
    X_e = _design(even_fids)
    y_e = np.array(even_obs_hr)

    # Full Odd->Even model (length + dialect + section) vs Length+Dialect only
    w_full = np.linalg.solve(X_o.T @ X_o + 1.0 * np.eye(X_o.shape[1]), X_o.T @ y_o)
    pred_full = X_e @ w_full
    w_len_d = np.linalg.solve(X_o[:, :3].T @ X_o[:, :3] + 1.0 * np.eye(3), X_o[:, :3].T @ y_o)
    pred_len_d = X_e[:, :3] @ w_len_d

    r_full, p_full = spearmanr(pred_full, y_e)
    r_lend, p_lend = spearmanr(pred_len_d, y_e)
    # Residual correlation: does section/topic predict hapax AFTER removing length + dialect?
    res_obs = y_e - pred_len_d
    res_sec = pred_full - pred_len_d
    r_partial, p_partial = spearmanr(res_sec, res_obs)

    tax = {
        "n_blind_even_folios": len(even_fids),
        "total_folio_hapax_types": tot_fhapax,
        "global_hapax_pct": round(100.0 * n_global / max(tot_fhapax, 1), 2),
        "section_exclusive_pct": round(100.0 * n_sec_only / max(tot_fhapax, 1), 2),
        "folio_exclusive_pct": round(100.0 * n_folio_only / max(tot_fhapax, 1), 2),
        "oov_morph_innovation_pct_of_fhapax": round(100.0 * n_morph_innov / max(tot_fhapax, 1), 2),
        "odd_to_even_hapax_pred_full_r": round(float(r_full), 4),
        "odd_to_even_hapax_pred_full_p": float(p_full),
        "odd_to_even_hapax_pred_len_dialect_r": round(float(r_lend), 4),
        "section_partial_r_beyond_len_dialect": round(float(r_partial), 4),
        "section_partial_p": float(p_partial),
    }
    print(f"  [144A Taxonomy] n={tot_fhapax} Even folio-hapax: Global={tax['global_hapax_pct']}% | FolioOnly={tax['folio_exclusive_pct']}% | MorphInnov={tax['oov_morph_innovation_pct_of_fhapax']}%")
    print(f"  [144A Blind Pred] Full r={tax['odd_to_even_hapax_pred_full_r']} (p={tax['odd_to_even_hapax_pred_full_p']:.2e}) | Section partial r beyond len+dialect={tax['section_partial_r_beyond_len_dialect']} (p={tax['section_partial_p']:.2e})")

    # [144B] 6-Tier Generative Ladder on Blind Even Skeletons (Strictly Inside-CV Critic!)
    odd_by_d_slot = {d: [Counter() for _ in range(5)] for d in ("A", "B")}
    odd_unigram = Counter()
    odd_pref_c, odd_stem_c, odd_coda_c = Counter(), Counter(), Counter()
    for f in odd_fids:
        d = fmeta.get(f, {}).get("L", "B")
        d = "A" if d == "A" else "B"
        for ln in folio_lines[f]:
            L = len(ln)
            for j, w in enumerate(ln):
                odd_unigram[w] += 1
                odd_by_d_slot[d][min(4, int(5 * j / max(L, 1)))][w] += 1
                if len(w) >= 4:
                    odd_pref_c[w[:2]] += 1
                    odd_stem_c[w[1:-1]] += 1
                    odd_coda_c[w[-2:]] += 1

    def _dist(cnt):
        ks = list(cnt.keys())
        ps = np.array([cnt[k] for k in ks], dtype=np.float64)
        ps /= ps.sum()
        return ks, ps

    u_k, u_p = _dist(odd_unigram)
    slot_d = {d: [_dist(c) for c in odd_by_d_slot[d]] for d in ("A", "B")}
    pk, pp = _dist(odd_pref_c)
    sk, sp = _dist(odd_stem_c)
    ck, cp = _dist(odd_coda_c)

    # Calibrate empirical Pitman-Yor innovation rate strictly from Odd Quires!
    odd_oov_rates = []
    seen_so_far = set()
    for f in odd_fids:
        ws = [w for ln in folio_lines[f] for w in ln]
        if seen_so_far:
            odd_oov_rates.append(sum(1 for w in ws if w not in seen_so_far) / max(len(ws), 1))
        seen_so_far.update(ws)
    py_innov_rate = float(np.clip(np.median(odd_oov_rates), 0.12, 0.28))

    rng = np.random.default_rng(14499)
    X_real = np.array([_folio_10_features(folio_lines[f]) for f in even_fids])

    def _gen_suite(mode: str) -> np.ndarray:
        feats = []
        for f in even_fids:
            lns = folio_lines[f]
            d = "A" if fmeta.get(f, {}).get("L", "B") == "A" else "B"
            # Folio-specific topic vocabulary draw (Pitman-Yor / Dirichlet page subset!)
            # Each page draws a compact page-specific lexical core + novel productive words
            topic_pool = []
            if mode in ("M3_TopicDraw_Cache", "M4_PitmanYor_Productive_Cache"):
                for s in range(5):
                    ks, ps = slot_d[d][s]
                    # Draw page-specific weighted sub-pool of 18 words per slot
                    sz = min(18, len(ks))
                    topic_pool.append(list(rng.choice(ks, size=sz, replace=False, p=ps)))
            syn_lns = []
            cache_lines = []  # store recent lines with exponential decay tau=13.2
            folio_novel_vocab = []
            for ln in lns:
                L = len(ln)
                row = []
                for j in range(L):
                    s = min(4, int(5 * j / max(L, 1)))
                    if mode == "M0_Unigram":
                        w = str(rng.choice(u_k, p=u_p))
                    elif mode == "M1_Dialect_5Slot":
                        ks, ps = slot_d[d][s]
                        w = str(rng.choice(ks, p=ps))
                    elif mode == "M2_Slot_Cache13":
                        if cache_lines and rng.random() < 0.08:
                            # Exponential decay weights tau=13.2
                            lags = np.arange(len(cache_lines), 0, -1, dtype=np.float64)
                            w_lag = np.exp(-lags / 13.2); w_lag /= w_lag.sum()
                            chosen_ln = cache_lines[int(rng.choice(len(cache_lines), p=w_lag))]
                            w = chosen_ln[int(rng.integers(0, len(chosen_ln)))]
                        else:
                            ks, ps = slot_d[d][s]
                            w = str(rng.choice(ks, p=ps))
                    elif mode == "M3_TopicDraw_Cache":
                        r = rng.random()
                        if cache_lines and r < 0.08:
                            lags = np.arange(len(cache_lines), 0, -1, dtype=np.float64)
                            w_lag = np.exp(-lags / 13.2); w_lag /= w_lag.sum()
                            chosen_ln = cache_lines[int(rng.choice(len(cache_lines), p=w_lag))]
                            w = chosen_ln[int(rng.integers(0, len(chosen_ln)))]
                        elif r < 0.30:
                            w = str(rng.choice(topic_pool[s]))
                        else:
                            ks, ps = slot_d[d][s]
                            w = str(rng.choice(ks, p=ps))
                    else:  # M4_PitmanYor_Productive_Cache
                        r = rng.random()
                        if cache_lines and r < 0.09:
                            lags = np.arange(len(cache_lines), 0, -1, dtype=np.float64)
                            w_lag = np.exp(-lags / 13.2); w_lag /= w_lag.sum()
                            chosen_ln = cache_lines[int(rng.choice(len(cache_lines), p=w_lag))]
                            w = chosen_ln[int(rng.integers(0, len(chosen_ln)))]
                        elif r < 0.09 + py_innov_rate:
                            # Pitman-Yor productive morphological innovation (slot-valid OOV/hapax!)
                            # Re-use a folio novel word with small probability or synthesize a new one
                            if folio_novel_vocab and rng.random() < 0.18:
                                w = str(rng.choice(folio_novel_vocab))
                            else:
                                # Preserve slot-appropriate ending!
                                ks, ps = slot_d[d][s]
                                base = str(rng.choice(ks, p=ps))
                                if len(base) >= 4:
                                    w = str(rng.choice(pk, p=pp)) + str(rng.choice(sk, p=sp))[:2] + base[-2:]
                                else:
                                    w = str(rng.choice(pk, p=pp)) + base
                                folio_novel_vocab.append(w)
                        elif r < 0.09 + py_innov_rate + 0.18:
                            w = str(rng.choice(topic_pool[s]))
                        else:
                            ks, ps = slot_d[d][s]
                            w = str(rng.choice(ks, p=ps))
                    row.append(w)
                syn_lns.append(row)
                cache_lines.append(row)
                if len(cache_lines) > 25:
                    cache_lines.pop(0)
            feats.append(_folio_10_features(syn_lns))
        return np.array(feats)

    ladder = {}
    for mode in ("M0_Unigram", "M1_Dialect_5Slot", "M2_Slot_Cache13", "M3_TopicDraw_Cache", "M4_PitmanYor_Productive_Cache"):
        X_syn = _gen_suite(mode)
        auc, top_res = _inside_cv_auroc(X_real, X_syn)
        hr_d = round(float(abs(X_real[:, 2].mean() - X_syn[:, 2].mean()) / (np.vstack([X_real, X_syn])[:, 2].std() + 1e-8)), 3)
        ladder[mode] = {
            "inside_cv_10feat_auroc": auc,
            "hapax_ratio_real_mean": round(float(X_real[:, 2].mean()), 4),
            "hapax_ratio_syn_mean": round(float(X_syn[:, 2].mean()), 4),
            "hapax_ratio_cohen_d": hr_d,
            "top_residual_features": top_res,
        }
        print(f"  [144B {mode:30s}] Inside-CV AUROC={auc:.4f} | hapax d={hr_d:.3f} (real={X_real[:,2].mean():.3f} vs syn={X_syn[:,2].mean():.3f}) | Top={top_res[:2]}")

    # Load Colab T4 GPU M5 (Neural Productive LM + 13.2L Cache) & Neural 1D-CNN Critic AUROC
    gpu_path = ROOT / "data/ms408_colab_gpu_v690_suite.json"
    gpu_144 = json.loads(gpu_path.read_text(encoding="utf-8"))["GPU_144_neural_productive_lm_and_critic"]
    print(f"  [144C Colab GPU Neural 1D-CNN Critic] {gpu_144['neural_critic_5fold_auroc']}")

    out = {
        "144A_folio_hapax_taxonomy_and_blind_predictability": tax,
        "144B_six_tier_generative_graduation_reexam_inside_cv": ladder,
        "144C_colab_gpu_neural_productive_lm_and_cnn_critic": {
            "neural_critic_5fold_auroc": gpu_144["neural_critic_5fold_auroc"],
            "n_even_folios": gpu_144["n_even_folios"],
            "m5_mean_hapax_ratio": round(float(np.mean([f["hapax_ratio"] for f in gpu_144["m5_folio_features"]])), 4),
        },
        "best_linear_inside_cv_auroc": min(v["inside_cv_10feat_auroc"] for v in ladder.values()),
        "m4_hapax_cohen_d": ladder["M4_PitmanYor_Productive_Cache"]["hapax_ratio_cohen_d"],
    }
    (ROOT / "results/exp144_folio_hapax_anatomy_and_graduation_reexam.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved -> results/exp144_folio_hapax_anatomy_and_graduation_reexam.json")
    return out


if __name__ == "__main__":
    run_exp144()
