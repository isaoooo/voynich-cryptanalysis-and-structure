#!/usr/bin/env python3
"""
Exp225: Full Adversarial Graduation Audit of `PrepositionFused_Nomenclator` vs. Real MS 408.

Exp223 showed that `PrepositionFused_Latin_Nomenclator` and `PrepositionFused_Italian_Nomenclator`
are the first real-language ciphers to pass all 3/3 Paradox Gates while matching MS 408's
peeled hapax ratio (62.8% vs 64.2%) and Top-35 Latin QAP (z=+6.87).

Exp225 subjects both fused Nomenclators to a strict multi-axis adversarial graduation audit
against Real MS 408 (1,200 matched lines grouped into 60 20-line blocks):
  (1) 5-gram blind 1-char ECC auto-correction (Exp179/182 metric)
  (2) Orthographic invariants: char H2, mean word length, line-final -m step (L-1/L-2),
      medial gallows rate, within-line domino MI
  (3) 5-Fold Cross-Validated Linear Adversarial Critic AUROC on 8 non-layout block features,
      pinpointing the exact top-3 remaining residuals (Cohen's d) separating Real MS 408
      from the first-generation Preposition-Fused Nomenclator!
"""
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp182_external_research_integration_audit import _line_metrics, _eval_5gram_ecc
from exp193_timm_plus_reset_adversarial_duel import _load_ms408_1200
from exp223_preposition_fused_nomenclator_test import (
    _encode_preposition_fused_nomenclator, LAT_CLITICS, ITA_CLITICS
)

OUT_JSON = ROOT / "results" / "exp225_fused_nomenclator_graduation_audit.json"


def _block_features(lines: list[list[str]], block_size: int = 20) -> tuple[list[str], np.ndarray]:
    fnames = [
        "mean_word_len", "char_H2", "m_final_pct", "gallows_pct",
        "qo_prefix_pct", "dy_suffix_pct", "unique_word_ratio", "adj_line_d1_rate"
    ]
    rows = []
    for b in range(0, len(lines) - block_size + 1, block_size):
        blk = lines[b:b + block_size]
        words = [w for ln in blk for w in ln]
        if len(words) < 30:
            continue
        mlen = float(np.mean([len(w) for w in words]))
        # Char H2
        bg = Counter()
        ug = Counter()
        for w in words:
            s = "^" + w + "$"
            for i in range(len(s) - 1):
                ug[s[i]] += 1
                bg[(s[i], s[i + 1])] += 1
        tot = sum(bg.values()) + 1e-12
        h2 = -sum((c / tot) * math.log2(c / (ug[a] + 1e-12)) for (a, _), c in bg.items())
        # Line-final -m %
        l1 = [ln[-1] for ln in blk if ln]
        m_pct = 100.0 * sum(1 for w in l1 if w.endswith("m")) / max(len(l1), 1)
        gal_pct = 100.0 * sum(1 for w in words if any(g in w for g in "ptkf")) / len(words)
        qo_pct = 100.0 * sum(1 for w in words if w.startswith("qo")) / len(words)
        dy_pct = 100.0 * sum(1 for w in words if w.endswith("dy")) / len(words)
        ttr = len(set(words)) / len(words)
        # Adjacent-line shared 3-char stem rate
        d1_hits, d1_tot = 0, 0
        for i in range(len(blk) - 1):
            s1 = {w[:3] for w in blk[i] if len(w) >= 3}
            s2 = {w[:3] for w in blk[i + 1] if len(w) >= 3}
            if s1 and s2:
                d1_tot += 1
                if s1 & s2:
                    d1_hits += 1
        d1_rate = d1_hits / max(d1_tot, 1)
        rows.append([mlen, h2, m_pct, gal_pct, qo_pct, dy_pct, ttr, d1_rate])
    return fnames, np.array(rows, dtype=float)


def _cv_linear_auroc(X_real: np.ndarray, X_fake: np.ndarray, fnames: list[str], seed: int = 42) -> dict:
    """5-fold CV ridge-regularized linear discriminant AUROC + Cohen's d residual ranking."""
    n_r, n_f = len(X_real), len(X_fake)
    X = np.vstack([X_real, X_fake])
    y = np.concatenate([np.ones(n_r), np.zeros(n_f)])
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    folds = np.array_split(idx, 5)
    preds = np.zeros(len(y))
    for k in range(5):
        te = folds[k]
        tr = np.concatenate([folds[j] for j in range(5) if j != k])
        mu = X[tr].mean(axis=0)
        sd = X[tr].std(axis=0) + 1e-8
        Xtr = (X[tr] - mu) / sd
        Xte = (X[te] - mu) / sd
        # Ridge regression on {-1, +1}
        yt = 2.0 * y[tr] - 1.0
        w = np.linalg.solve(Xtr.T @ Xtr + 5.0 * np.eye(Xtr.shape[1]), Xtr.T @ yt)
        preds[te] = Xte @ w

    # Exact AUROC via Mann-Whitney rank sum
    pos = preds[y == 1]
    neg = preds[y == 0]
    wins = sum(1.0 if p > q else (0.5 if p == q else 0.0) for p in pos for q in neg)
    auroc = wins / max(len(pos) * len(neg), 1)

    # Cohen's d per feature
    ds = []
    for j, fn in enumerate(fnames):
        m1, m0 = float(X_real[:, j].mean()), float(X_fake[:, j].mean())
        sp = math.sqrt(0.5 * (float(X_real[:, j].var()) + float(X_fake[:, j].var())) + 1e-12)
        d = (m1 - m0) / sp
        ds.append({"feature": fn, "ms408_mean": round(m1, 3), "model_mean": round(m0, 3), "cohens_d": round(d, 2), "abs_d": round(abs(d), 2)})
    ds.sort(key=lambda x: -x["abs_d"])
    return {"five_fold_cv_auroc": round(auroc, 4), "max_abs_cohens_d": ds[0]["abs_d"], "top3_residuals": ds[:3]}


def run_exp225() -> dict:
    ms_lines = _load_ms408_1200()
    med_lat = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    mac_words = [w.lower() for w in med_lat["Macer_Floridus_DeViribusHerbarum_11c"]["words"]]
    ita_words = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8", errors="ignore").lower())

    lat_lines = _encode_preposition_fused_nomenclator(mac_words, LAT_CLITICS, n_lines=1200, seed=42)
    ita_lines = _encode_preposition_fused_nomenclator(ita_words, ITA_CLITICS, n_lines=1200, seed=42)

    ms_ecc = _eval_5gram_ecc(ms_lines)
    lat_ecc = _eval_5gram_ecc(lat_lines)
    ita_ecc = _eval_5gram_ecc(ita_lines)

    ms_lm = _line_metrics(ms_lines)
    lat_lm = _line_metrics(lat_lines)
    ita_lm = _line_metrics(ita_lines)

    fnames, X_ms = _block_features(ms_lines, 20)
    _, X_lat = _block_features(lat_lines, 20)
    _, X_ita = _block_features(ita_lines, 20)

    crit_lat = _cv_linear_auroc(X_ms, X_lat, fnames, seed=42)
    crit_ita = _cv_linear_auroc(X_ms, X_ita, fnames, seed=42)

    res = {
        "experiment": "Exp225_Fused_Nomenclator_Adversarial_Graduation_Audit",
        "ecc_5gram_blind_correct_pct": {
            "MS408_Real": ms_ecc["blind_sub_correct_pct"],
            "PrepositionFused_Latin_Nomenclator": lat_ecc["blind_sub_correct_pct"],
            "PrepositionFused_Italian_Nomenclator": ita_ecc["blind_sub_correct_pct"],
        },
        "orthographic_invariants": {
            "MS408_Real": {"char_H2": round(float(X_ms[:, 1].mean()), 3), "m_ary_enrich": ms_lm["line_final_m_ary_enrich"], "wrap_pct": ms_lm["wrap_mi_retention_pct"]},
            "PrepositionFused_Latin": {"char_H2": round(float(X_lat[:, 1].mean()), 3), "m_ary_enrich": lat_lm["line_final_m_ary_enrich"], "wrap_pct": lat_lm["wrap_mi_retention_pct"]},
            "PrepositionFused_Italian": {"char_H2": round(float(X_ita[:, 1].mean()), 3), "m_ary_enrich": ita_lm["line_final_m_ary_enrich"], "wrap_pct": ita_lm["wrap_mi_retention_pct"]},
        },
        "adversarial_8feature_critic": {
            "MS408_vs_PrepositionFused_Latin": crit_lat,
            "MS408_vs_PrepositionFused_Italian": crit_ita,
        },
        "headline_metrics": {
            "ms408_ecc_5gram_pct": ms_ecc["blind_sub_correct_pct"],
            "fused_latin_ecc_5gram_pct": lat_ecc["blind_sub_correct_pct"],
            "fused_italian_ecc_5gram_pct": ita_ecc["blind_sub_correct_pct"],
            "fused_latin_char_H2": round(float(X_lat[:, 1].mean()), 3),
            "fused_latin_critic_auroc": crit_lat["five_fold_cv_auroc"],
            "fused_latin_top_residual": crit_lat["top3_residuals"][0]["feature"],
            "fused_latin_max_abs_d": crit_lat["max_abs_cohens_d"],
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Exp225 saved -> {OUT_JSON.name}")
    print(json.dumps(res["headline_metrics"], indent=2))
    print("  Top-3 residuals vs Fused Latin:", crit_lat["top3_residuals"])
    return res


if __name__ == "__main__":
    run_exp225()
