#!/usr/bin/env python3
"""
Exp678 (堅実2・W3/W4): Feature-by-Feature Dissection of Balneo's 85.0% Non-`-in_n` LOFO (`Exp676`)
& Diagram Label (`@L`) Mode-Echo Test
==================================================================================================
Exp676 showed Balneo's 10 Low-`aiin` vs 10 High-`aiin` folios have identical layout and `@L` label
counts (0/9 significant), yet 13 non-`-in_n` morphological features predict folio mode blind at
85.0% (AUROC=0.840, p=0.0057).

Here we dissect:
  1. Exact Feature-by-Feature Importance across all 13 non-`-in_n` features (Cohen's d, MW p,
     Spearman r vs `aiin%`).
  2. Ablation LOFO:
     - `Only_edy_ar` (2 features: `-edy` & `-ar`)
     - `Drop_edy_ar` (remaining 11 non-`-in_n` features — does signal survive WITHOUT `-edy/-ar`?)
  3. Diagram Label (`@L`) Echo Test: Pool all `@L` nymph/tube labels on Low-`aiin` vs High-`aiin`
     Balneo folios and test whether the `@L` labels themselves echo the prose mode (`aiin%`, `-l%`,
     `V:a%`, `-edy%`, `-y_bare%`)!
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff

FEAT_NAMES = ["edy", "ey", "dy_oth", "al", "ol", "ar", "or", "y_bare", "p_qo", "p_ch", "p_sh", "p_o", "p_d"]


def folio_num(fol: str) -> int:
    m = re.match(r"f(\d+)", fol)
    return int(m.group(1)) if m else 0


def is_ybare(w: str) -> bool:
    return w.endswith("y") and not w.endswith(("edy", "eedy", "ey", "eey", "dy"))


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(np.dot(a, b) / (na * nb)) if (na > 0 and nb > 0) else 0.0


def auroc(y_true: list[int], scores: list[float]) -> float:
    pos = [s for y, s in zip(y_true, scores) if y == 1]
    neg = [s for y, s in zip(y_true, scores) if y == 0]
    return sum(1.0 if p > n else (0.5 if p == n else 0.0) for p in pos for n in neg) / max(1, len(pos) * len(neg))


def run_lofo(X: np.ndarray, y_bin: list[int]) -> dict:
    scores, hits = [], 0
    for i in range(len(y_bin)):
        X_tr = np.delete(X, i, axis=0)
        y_tr = [y_bin[j] for j in range(len(y_bin)) if j != i]
        mu = X_tr.mean(axis=0)
        sd = np.where(X_tr.std(axis=0) > 1e-9, X_tr.std(axis=0), 1.0)
        Z_tr = (X_tr - mu) / sd
        z_te = (X[i] - mu) / sd
        c1 = Z_tr[[j for j, y in enumerate(y_tr) if y == 1]].mean(axis=0)
        c0 = Z_tr[[j for j, y in enumerate(y_tr) if y == 0]].mean(axis=0)
        sc = cos_sim(z_te, c1) - cos_sim(z_te, c0)
        scores.append(sc)
        if (sc >= 0 and y_bin[i] == 1) or (sc < 0 and y_bin[i] == 0):
            hits += 1
    auc = auroc(y_bin, scores)
    _, p = mannwhitneyu([s for s, y in zip(scores, y_bin) if y == 1], [s for s, y in zip(scores, y_bin) if y == 0], alternative="greater")
    return {"hits": hits, "n": len(y_bin), "acc_pct": round(100.0 * hits / len(y_bin), 2), "auroc": round(float(auc), 4), "mw_p": float(f"{p:.4g}")}


def run_exp678() -> dict:
    print("=" * 72)
    print("EXP 678: BALNEO 85% LOFO FEATURE ABLATION & DIAGRAM LABEL (@L) ECHO")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    fol_ws = defaultdict(list)
    fol_lbl = defaultdict(list)
    for ln in lines:
        fol = ln.folio
        fm = fmeta.get(fol, {})
        if fm.get("H") != "2" or not (75 <= folio_num(fol) <= 84):
            continue
        ws = [t.word for t in ln.tokens]
        fol_ws[fol].extend(ws)
        if ln.locus_class == "L":
            fol_lbl[fol].extend(ws)

    fols = sorted(fol_ws.keys(), key=lambda f: (folio_num(f), 0 if f.endswith("r") else 1))
    rows = []
    for f in fols:
        ws = fol_ws[f]
        aiin = sum(1 for w in ws if w.endswith("aiin"))
        ain = sum(1 for w in ws if w.endswith("ain") and not w.endswith("aiin"))
        aiin_pct = 100.0 * aiin / max(1, aiin + ain)
        wn = [w for w in ws if not w.endswith(("in", "n"))]
        nn = max(1, len(wn))
        vec = [
            100.0 * sum(1 for w in wn if w.endswith(("edy", "eedy"))) / nn,
            100.0 * sum(1 for w in wn if w.endswith(("ey", "eey")) and not w.endswith(("edy", "eedy"))) / nn,
            100.0 * sum(1 for w in wn if w.endswith("dy") and not w.endswith(("edy", "eedy"))) / nn,
            100.0 * sum(1 for w in wn if w.endswith("al")) / nn,
            100.0 * sum(1 for w in wn if w.endswith("ol")) / nn,
            100.0 * sum(1 for w in wn if w.endswith("ar")) / nn,
            100.0 * sum(1 for w in wn if w.endswith("or")) / nn,
            100.0 * sum(1 for w in wn if is_ybare(w)) / nn,
            100.0 * sum(1 for w in wn if w.startswith("qo")) / nn,
            100.0 * sum(1 for w in wn if w.startswith("ch")) / nn,
            100.0 * sum(1 for w in wn if w.startswith("sh")) / nn,
            100.0 * sum(1 for w in wn if w.startswith("o")) / nn,
            100.0 * sum(1 for w in wn if w.startswith("d")) / nn,
        ]
        rows.append({"folio": f, "aiin_pct": aiin_pct, "vec": vec})

    med = float(np.median([r["aiin_pct"] for r in rows]))
    y_bin = [1 if r["aiin_pct"] >= med else 0 for r in rows]
    y_cont = [r["aiin_pct"] for r in rows]
    X = np.array([r["vec"] for r in rows], dtype=np.float64)

    # 1. Feature-by-feature importance
    feat_out = {}
    print("  [1] Feature-by-Feature Ranking (13 Non-`-in_n` Features, High-aiin vs Low-aiin):")
    for idx, fn in enumerate(FEAT_NAMES):
        vh = X[[i for i, y in enumerate(y_bin) if y == 1], idx]
        vl = X[[i for i, y in enumerate(y_bin) if y == 0], idx]
        pooled_sd = float(np.sqrt(0.5 * (vh.var(ddof=1) + vl.var(ddof=1))))
        d_val = float((vh.mean() - vl.mean()) / max(1e-9, pooled_sd))
        _, pmw = mannwhitneyu(vh, vl, alternative="two-sided")
        rc, pc = spearmanr(X[:, idx], y_cont)
        feat_out[fn] = {
            "low_mean": round(float(vl.mean()), 2), "high_mean": round(float(vh.mean()), 2),
            "cohens_d": round(d_val, 3), "mw_p": float(f"{pmw:.4g}"),
            "spearman_r": round(float(rc), 4), "spearman_p": float(f"{pc:.4g}"),
        }
    for fn, d in sorted(feat_out.items(), key=lambda kv: -abs(kv[1]["cohens_d"])):
        print(f"      {fn:8s}: Low={d['low_mean']:5.2f}% vs High={d['high_mean']:5.2f}% | d={d['cohens_d']:+6.3f} (MW p={d['mw_p']:.3e}) | r={d['spearman_r']:+.3f}")

    # 2. Ablation LOFO
    idx_ea = [FEAT_NAMES.index("edy"), FEAT_NAMES.index("ar")]
    idx_no_ea = [i for i in range(len(FEAT_NAMES)) if i not in idx_ea]
    ablation = {
        "All_13_NonIn": run_lofo(X, y_bin),
        "Only_2_edy_ar": run_lofo(X[:, idx_ea], y_bin),
        "Drop_edy_ar_11": run_lofo(X[:, idx_no_ea], y_bin),
    }
    print("\n  [2] Ablation LOFO:")
    for nm, d in ablation.items():
        print(f"      {nm:16s}: {d['hits']}/{d['n']} ({d['acc_pct']:.1f}%) | AUROC={d['auroc']:.4f} (MW p={d['mw_p']:.4g})")

    # 3. Diagram Label (@L) Mode-Echo Test
    lbl_low = [w for r, y in zip(rows, y_bin) if y == 0 for w in fol_lbl[r["folio"]]]
    lbl_high = [w for r, y in zip(rows, y_bin) if y == 1 for w in fol_lbl[r["folio"]]]

    def lbl_test(fn_pred):
        h1 = sum(1 for w in lbl_high if fn_pred(w))
        h0 = sum(1 for w in lbl_low if fn_pred(w))
        or_v, p_v = fisher_exact([[h1, len(lbl_high) - h1], [h0, len(lbl_low) - h0]])
        return {
            "low_pct": round(100.0 * h0 / max(1, len(lbl_low)), 2),
            "high_pct": round(100.0 * h1 / max(1, len(lbl_high)), 2),
            "or": round(float(or_v), 3), "p": float(f"{p_v:.4g}"),
        }

    lbl_echo = {
        "n_low_labels": len(lbl_low), "n_high_labels": len(lbl_high),
        "edy": lbl_test(lambda w: w.endswith(("edy", "eedy"))),
        "ar_or": lbl_test(lambda w: w.endswith(("ar", "or"))),
        "al_ol": lbl_test(lambda w: w.endswith(("al", "ol"))),
        "y_bare": lbl_test(is_ybare),
        "starts_o": lbl_test(lambda w: w.startswith("o")),
    }
    print(f"\n  [3] Diagram Label (@L) Echo Test (Low-aiin n={len(lbl_low)} vs High-aiin n={len(lbl_high)} labels):")
    for k in ("edy", "ar_or", "al_ol", "y_bare", "starts_o"):
        d = lbl_echo[k]
        print(f"      @L {k:8s}: Low={d['low_pct']:5.2f}% vs High={d['high_pct']:5.2f}% | OR={d['or']:.3f} (p={d['p']:.3e})")

    out = {
        "experiment": "Exp678: Balneo 85% Non-in_n LOFO Feature Ablation & Diagram Label (@L) Echo Test",
        "feature_ranking": feat_out,
        "ablation_lofo": ablation,
        "label_echo": lbl_echo,
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp678_balneo_lofo_feature_ablation_and_label_echo.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp678()
