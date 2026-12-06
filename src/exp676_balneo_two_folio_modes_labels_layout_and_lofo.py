#!/usr/bin/env python3
"""
Exp676 (勝負手・W3): Deep Structural, Label & Non-`aiin` LOFO Anatomy of Balneo's Two Whole-Folio
Modes (10 Low-`aiin` / `-ain`-Rich Folios vs 10 High-`aiin` Folios)
================================================================================================
Exp668/671/672 proved that strictly inside Hand-2 Balneo (20 folios f75r-f84v), `aiin%` swings
from 8.3% to 81.4% strictly at the WHOLE-FOLIO scale (Line p=0.93 NULL, Para p=0.55 NULL),
tracking `-edy%` (r=+0.68) vs `-ar%` (r=-0.64).

Here we compare the TWO whole-folio Balneo modes (10 Low-`aiin` folios vs 10 High-`aiin` folios,
median split) AND test continuous Spearman r across all 20 folios on:
  1. Diagram Label Density (`@L` label token count & `@L / total` ratio)
  2. Layout & Paragraph Structure (`n_tokens`, `n_lines`, `n_paras`, `lines_per_para`, `words_per_line`,
     `Line-0 p/f%`, `W_last -m%`, `W_last pure -y_bare%`)
  3. Zero-Circularity LOFO Prediction: Using ONLY non-`aiin/ain` morphological features (8 non-`-in_n`
     suffixes + `qo-/ch-/sh-/o-/d-`), can a strict Leave-One-Folio-Out centroid classifier separate
     High-`aiin` vs Low-`aiin` Balneo folios blind (`AUROC` + Mann-Whitney `p`)?
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff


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
    if not pos or not neg:
        return 0.5
    return sum(1.0 if p > n else (0.5 if p == n else 0.0) for p in pos for n in neg) / (len(pos) * len(neg))


def run_exp676() -> dict:
    print("=" * 72)
    print("EXP 676 (勝負手): BALNEO TWO WHOLE-FOLIO MODES — LABELS, LAYOUT & BLIND LOFO")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    fol_all_ws = defaultdict(list)
    fol_lbl_ws = defaultdict(list)
    fol_plines = defaultdict(list)

    for ln in lines:
        fol = ln.folio
        fm = fmeta.get(fol, {})
        if fm.get("H") != "2" or not (75 <= folio_num(fol) <= 84):
            continue
        ws = [t.word for t in ln.tokens]
        fol_all_ws[fol].extend(ws)
        if ln.locus_class == "L":
            fol_lbl_ws[fol].extend(ws)
        elif ln.locus_class == "P" and ws:
            fol_plines[fol].append(ln)

    fols = sorted(fol_all_ws.keys(), key=lambda f: (folio_num(f), 0 if f.endswith("r") else 1))
    rows = []
    for f in fols:
        ws = fol_all_ws[f]
        nt = len(ws)
        plns = fol_plines[f]
        aiin = sum(1 for w in ws if w.endswith("aiin"))
        ain = sum(1 for w in ws if w.endswith("ain") and not w.endswith("aiin"))
        aiin_pct = 100.0 * aiin / max(1, aiin + ain)

        n_lbl = len(fol_lbl_ws[f])
        lbl_pct = 100.0 * n_lbl / max(1, nt)
        n_para = max(1, sum(1 for ln in plns if ln.is_para_start_line))
        lpp = len(plns) / n_para
        wpl = float(np.mean([len(ln.tokens) for ln in plns])) if plns else 0.0
        l0_ws = [t.word for ln in plns if ln.is_para_start_line for t in ln.tokens]
        l0_pf = 100.0 * sum(1 for w in l0_ws if ("p" in w or "f" in w)) / max(1, len(l0_ws))
        wl_m = 100.0 * sum(1 for ln in plns if ln.tokens[-1].word.endswith("m")) / max(1, len(plns))
        wl_yb = 100.0 * sum(1 for ln in plns if is_ybare(ln.tokens[-1].word)) / max(1, len(plns))

        # Non-aiin/ain morphological vector (strictly excluding -in/-n tokens so ZERO circularity!)
        ws_noin = [w for w in ws if not w.endswith(("in", "n"))]
        nn = max(1, len(ws_noin))
        mvec = [
            sum(1 for w in ws_noin if w.endswith(("edy", "eedy"))) / nn,
            sum(1 for w in ws_noin if w.endswith(("ey", "eey")) and not w.endswith(("edy", "eedy"))) / nn,
            sum(1 for w in ws_noin if w.endswith("dy") and not w.endswith(("edy", "eedy"))) / nn,
            sum(1 for w in ws_noin if w.endswith("al")) / nn,
            sum(1 for w in ws_noin if w.endswith("ol")) / nn,
            sum(1 for w in ws_noin if w.endswith("ar")) / nn,
            sum(1 for w in ws_noin if w.endswith("or")) / nn,
            sum(1 for w in ws_noin if is_ybare(w)) / nn,
            sum(1 for w in ws_noin if w.startswith("qo")) / nn,
            sum(1 for w in ws_noin if w.startswith("ch")) / nn,
            sum(1 for w in ws_noin if w.startswith("sh")) / nn,
            sum(1 for w in ws_noin if w.startswith("o")) / nn,
            sum(1 for w in ws_noin if w.startswith("d")) / nn,
        ]
        rows.append({
            "folio": f, "aiin_pct": round(aiin_pct, 2),
            "n_tokens": nt, "n_lbl": n_lbl, "lbl_pct": round(lbl_pct, 2),
            "n_lines": len(plns), "n_paras": n_para, "lines_per_para": round(lpp, 2),
            "words_per_line": round(wpl, 2), "l0_pf_pct": round(l0_pf, 2),
            "wl_m_pct": round(wl_m, 2), "wl_yb_pct": round(wl_yb, 2),
            "mvec": mvec,
        })

    # Split into 10 Low-aiin vs 10 High-aiin (exact median split)
    med = float(np.median([r["aiin_pct"] for r in rows]))
    low_g = [r for r in rows if r["aiin_pct"] < med]
    high_g = [r for r in rows if r["aiin_pct"] >= med]
    y_bin = [1 if r["aiin_pct"] >= med else 0 for r in rows]
    y_cont = [r["aiin_pct"] for r in rows]

    print(f"  Median Balneo aiin% = {med:.2f}% | Low-aiin (n={len(low_g)}): {[r['folio'] for r in low_g]}")
    print(f"                                   | High-aiin (n={len(high_g)}): {[r['folio'] for r in high_g]}")

    # 1 & 2. Labels & Layout Comparisons
    struct_keys = ["n_tokens", "n_lbl", "lbl_pct", "n_paras", "lines_per_para", "words_per_line", "l0_pf_pct", "wl_m_pct", "wl_yb_pct"]
    struct_out = {}
    print("\n  [1-2] Label & Layout Audit (Low-aiin vs High-aiin + Continuous Spearman r):")
    for k in struct_keys:
        vl = [r[k] for r in low_g]
        vh = [r[k] for r in high_g]
        _, pmw = mannwhitneyu(vh, vl, alternative="two-sided")
        rc, pc = spearmanr([r[k] for r in rows], y_cont)
        struct_out[k] = {
            "low_mean": round(float(np.mean(vl)), 2),
            "high_mean": round(float(np.mean(vh)), 2),
            "mw_p": float(f"{pmw:.4g}"),
            "spearman_r": round(float(rc), 4), "spearman_p": float(f"{pc:.4g}"),
        }
        print(f"    {k:15s}: Low={np.mean(vl):6.2f} vs High={np.mean(vh):6.2f} (MW p={pmw:.3e}) | r={rc:+.3f} (p={pc:.3e})")

    # 3. Zero-Circularity LOFO Prediction using ONLY non-`-in_n` morphological features
    X = np.array([r["mvec"] for r in rows], dtype=np.float64)
    scores_lofo = []
    hits = 0
    for i in range(len(rows)):
        X_tr = np.delete(X, i, axis=0)
        y_tr = [y_bin[j] for j in range(len(rows)) if j != i]
        mu = X_tr.mean(axis=0)
        sd = np.where(X_tr.std(axis=0) > 1e-9, X_tr.std(axis=0), 1.0)
        Z_tr = (X_tr - mu) / sd
        z_te = (X[i] - mu) / sd
        c1 = Z_tr[[j for j, y in enumerate(y_tr) if y == 1]].mean(axis=0)
        c0 = Z_tr[[j for j, y in enumerate(y_tr) if y == 0]].mean(axis=0)
        sc = cos_sim(z_te, c1) - cos_sim(z_te, c0)
        scores_lofo.append(sc)
        if (sc >= 0 and y_bin[i] == 1) or (sc < 0 and y_bin[i] == 0):
            hits += 1

    auc_lofo = auroc(y_bin, scores_lofo)
    pos_sc = [s for s, y in zip(scores_lofo, y_bin) if y == 1]
    neg_sc = [s for s, y in zip(scores_lofo, y_bin) if y == 0]
    _, p_lofo = mannwhitneyu(pos_sc, neg_sc, alternative="greater")
    r_lofo_cont, p_lofo_cont = spearmanr(scores_lofo, y_cont)

    print(f"\n  [3] Zero-Circularity Non-`-in_n` LOFO Prediction of Balneo Folio Mode (n=20):")
    print(f"      LOFO Accuracy = {hits}/20 ({100*hits/20:.1f}%) | AUROC = {auc_lofo:.4f} (MW p={p_lofo:.4g})")
    print(f"      Continuous LOFO Score vs Actual aiin% : Spearman r={r_lofo_cont:+.4f} (p={p_lofo_cont:.4g})")

    out = {
        "experiment": "Exp676 (勝負手): Balneo Two Whole-Folio Modes — Labels, Layout & Zero-Circularity Non-in_n LOFO",
        "median_aiin_pct": round(med, 2),
        "low_aiin_folios": [r["folio"] for r in low_g],
        "high_aiin_folios": [r["folio"] for r in high_g],
        "structural_and_label_audit": struct_out,
        "zero_circularity_lofo": {
            "n_features": len(rows[0]["mvec"]),
            "accuracy_pct": round(100.0 * hits / len(rows), 2),
            "hits": hits, "n": len(rows),
            "auroc": round(float(auc_lofo), 4),
            "mw_p": float(f"{p_lofo:.4g}"),
            "continuous_r": round(float(r_lofo_cont), 4),
            "continuous_p": float(f"{p_lofo_cont:.4g}"),
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp676_balneo_two_folio_modes_labels_layout_and_lofo.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp676()
