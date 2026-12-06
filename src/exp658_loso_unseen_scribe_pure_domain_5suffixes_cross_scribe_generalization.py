#!/usr/bin/env python3
"""
Exp658 (勝負手・W4): Leave-One-Scribe-Out (LOSO) Cross-Scribe Domain Generalization & Complete Double Dissociation
=================================================================================================================
Exp653 separated MS 408's 10 suffixes inside Currier-B into:
  - `PureDomain_5Suf`: {-dy_other, -ol, -edy, -ey, -y_bare} (5/5 PURE_DOMAIN, Scribe NULL)
  - `PureScribe_1Suf`: {-in_n} (SOLE PURE_SCRIBE, Section NULL)

Here we execute the ultimate zero-scribe-leakage test:
  [Test A] Unseen-Scribe Transfer (Train on Scribe 2 ONLY -> Test Blind on Scribe 3 + Scribe 5):
           Can Scribe 2's 5-suffix Herbal-B vs Balneo boundary recognize Scribe 3's Herbal-B vs Q20
           and Scribe 5's Herbal-B folios with ZERO training examples from Scribe 3 or Scribe 5?
  [Test B] Reverse Unseen-Scribe Transfer (Train on Scribe 3 ONLY -> Test Blind on Scribe 2):
           Can Scribe 3's 5-suffix Herbal-B vs Q20 boundary separate Scribe 2's Herbal-B from Balneo?
  [Test C] Complete Double Dissociation Benchmark (`PureDomain_5Suf` vs `All_10Suf` vs `PureScribe_in_n`):
           - Task 1: Unseen-Folio LOFO 5-Section Classification (n = 187 folios)
           - Task 2: Strictly Within-Herbal-B Scribe Classification (`H2 vs H3`, n = 25 folios, ZERO section confound!)
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff

SUF10 = ["al", "ol", "ar", "or", "edy", "ey", "dy_other", "y_bare", "in_n", "OTHER_cons"]
PURE_DOM5 = ["dy_other", "ol", "edy", "ey", "y_bare"]


def classify_suf10(w: str) -> str:
    if w.endswith("edy") or w.endswith("eedy"):
        return "edy"
    if w.endswith("ey") or w.endswith("eey"):
        return "ey"
    if w.endswith("dy"):
        return "dy_other"
    if w.endswith("al"):
        return "al"
    if w.endswith("ol"):
        return "ol"
    if w.endswith("ar"):
        return "ar"
    if w.endswith("or"):
        return "or"
    if w.endswith("in") or w.endswith("n"):
        return "in_n"
    if w.endswith("y"):
        return "y_bare"
    return "OTHER_cons"


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(np.dot(a, b) / (na * nb)) if (na > 0 and nb > 0) else 0.0


def auroc(y_true: list[int], scores: list[float]) -> float:
    pos = [s for y, s in zip(y_true, scores) if y == 1]
    neg = [s for y, s in zip(y_true, scores) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = sum(1.0 if p > n else (0.5 if p == n else 0.0) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def lofo_multiclass(items: list[tuple[str, np.ndarray]]) -> float:
    cats = sorted({c for c, _ in items})
    n = len(items)
    hits = 0
    for i, (true_c, v) in enumerate(items):
        cents = {}
        for c in cats:
            tr = [items[j][1] for j in range(n) if j != i and items[j][0] == c]
            cents[c] = np.mean(tr, axis=0)
        pred = max(cats, key=lambda c: cos_sim(v, cents[c]))
        if pred == true_c:
            hits += 1
    return 100.0 * hits / n


def lofo_binary_auroc(items: list[tuple[int, np.ndarray]]) -> tuple[float, float]:
    n = len(items)
    ys, scores = [], []
    for i, (y, v) in enumerate(items):
        p_tr = np.mean([items[j][1] for j in range(n) if j != i and items[j][0] == 1], axis=0)
        n_tr = np.mean([items[j][1] for j in range(n) if j != i and items[j][0] == 0], axis=0)
        if len(v) == 1:
            # 1D scalar direction from training fold
            sign = 1.0 if float(p_tr[0]) >= float(n_tr[0]) else -1.0
            sc = sign * float(v[0])
        else:
            sc = cos_sim(v, p_tr) - cos_sim(v, n_tr)
        ys.append(y)
        scores.append(sc)
    auc = auroc(ys, scores)
    pos = [s for y, s in zip(ys, scores) if y == 1]
    neg = [s for y, s in zip(ys, scores) if y == 0]
    _, p_mw = mannwhitneyu(pos, neg, alternative="two-sided")
    return auc, float(p_mw)


def run_exp658() -> dict:
    print("=" * 72)
    print("EXP 658 (勝負手): LOSO UNSEEN-SCRIBE DOMAIN TRANSFER & DOUBLE DISSOCIATION")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    fol_cnt = defaultdict(Counter)
    fol_info = {}
    for ln in lines:
        if ln.locus_class != "P":
            continue
        fol = ln.folio
        fm = fmeta.get(fol, {})
        hand = fm.get("H", "")
        sec = fm.get("I", "")
        dial = fm.get("L", "")
        sec_key = f"H_{dial}" if sec == "H" else sec
        fol_info[fol] = (f"H{hand}", sec_key, dial)
        for t in ln.tokens:
            fol_cnt[fol][classify_suf10(t.word)] += 1

    # Feature extractors (strictly normalized rates over total folio tokens)
    def vec_10(fol: str) -> np.ndarray:
        c = fol_cnt[fol]
        nt = sum(c.values())
        return np.array([c[s] / nt for s in SUF10], dtype=np.float64)

    def vec_dom5(fol: str) -> np.ndarray:
        c = fol_cnt[fol]
        nt = sum(c.values())
        return np.array([c[s] / nt for s in PURE_DOM5], dtype=np.float64)

    def vec_in1(fol: str) -> np.ndarray:
        c = fol_cnt[fol]
        nt = sum(c.values())
        return np.array([c["in_n"] / nt], dtype=np.float64)

    # =========================================================================
    # TEST A: Train on Scribe 2 ONLY (H2 Herbal-B vs H2 Balneo) -> Test BLIND on Scribe 3 (H3 Herbal-B vs H3 Q20)
    # =========================================================================
    h2_hb = [f for f, (h, s, _) in sorted(fol_info.items()) if h == "H2" and s == "H_B" and sum(fol_cnt[f].values()) >= 25]
    h2_b = [f for f, (h, s, _) in sorted(fol_info.items()) if h == "H2" and s == "B" and sum(fol_cnt[f].values()) >= 25]
    h3_hb = [f for f, (h, s, _) in sorted(fol_info.items()) if h == "H3" and s == "H_B" and sum(fol_cnt[f].values()) >= 25]
    h3_s = [f for f, (h, s, _) in sorted(fol_info.items()) if h == "H3" and s == "S" and sum(fol_cnt[f].values()) >= 25]
    h5_hb = [f for f, (h, s, _) in sorted(fol_info.items()) if h == "H5" and s == "H_B" and sum(fol_cnt[f].values()) >= 25]

    c_h2_hb = np.mean([vec_dom5(f) for f in h2_hb], axis=0)
    c_h2_b = np.mean([vec_dom5(f) for f in h2_b], axis=0)
    # Score unseen H3 folios: Herbal-B (y=1) vs Q20 (y=0) using ONLY Scribe-2 centroids!
    y_a = [1] * len(h3_hb) + [0] * len(h3_s)
    sc_a = [cos_sim(vec_dom5(f), c_h2_hb) - cos_sim(vec_dom5(f), c_h2_b) for f in (h3_hb + h3_s)]
    auc_a = auroc(y_a, sc_a)
    _, p_a = mannwhitneyu(sc_a[:len(h3_hb)], sc_a[len(h3_hb):], alternative="greater")
    # Also check how many unseen H5 Herbal-B folios prefer H2_HB over H2_B
    h5_hits = sum(1 for f in h5_hb if cos_sim(vec_dom5(f), c_h2_hb) > cos_sim(vec_dom5(f), c_h2_b))

    # =========================================================================
    # TEST B: Reverse Transfer — Train on Scribe 3 ONLY (H3 Herbal-B vs H3 Q20) -> Test BLIND on Scribe 2 (H2 Herbal-B vs H2 Balneo)
    # =========================================================================
    c_h3_hb = np.mean([vec_dom5(f) for f in h3_hb], axis=0)
    c_h3_s = np.mean([vec_dom5(f) for f in h3_s], axis=0)
    y_b = [1] * len(h2_hb) + [0] * len(h2_b)
    sc_b = [cos_sim(vec_dom5(f), c_h3_hb) - cos_sim(vec_dom5(f), c_h3_s) for f in (h2_hb + h2_b)]
    auc_b = auroc(y_b, sc_b)
    _, p_b = mannwhitneyu(sc_b[:len(h2_hb)], sc_b[len(h2_hb):], alternative="greater")

    # =========================================================================
    # TEST C: Complete Double Dissociation (Task 1: 5-Section LOFO vs Task 2: Within-Herbal-B Scribe H2 vs H3)
    # =========================================================================
    major_secs = ("H_A", "P", "H_B", "B", "S")
    sec_fols = [f for f, (_, s, _) in sorted(fol_info.items()) if s in major_secs and sum(fol_cnt[f].values()) >= 25]
    curB_fols = [f for f in sec_fols if fol_info[f][1] in ("H_B", "B", "S")]

    acc_5sec_all10 = lofo_multiclass([(fol_info[f][1], vec_10(f)) for f in sec_fols])
    acc_5sec_dom5 = lofo_multiclass([(fol_info[f][1], vec_dom5(f)) for f in sec_fols])
    acc_5sec_in1 = lofo_multiclass([(fol_info[f][1], vec_in1(f)) for f in sec_fols])

    acc_curB_all10 = lofo_multiclass([(fol_info[f][1], vec_10(f)) for f in curB_fols])
    acc_curB_dom5 = lofo_multiclass([(fol_info[f][1], vec_dom5(f)) for f in curB_fols])
    acc_curB_in1 = lofo_multiclass([(fol_info[f][1], vec_in1(f)) for f in curB_fols])

    # Task 2: Within-Herbal-B ONLY (ZERO section confound!) Scribe H2 (n=19) vs H3 (n=6)
    hb_items_10 = [(1 if fol_info[f][0] == "H3" else 0, vec_10(f)) for f in (h2_hb + h3_hb)]
    hb_items_dom5 = [(1 if fol_info[f][0] == "H3" else 0, vec_dom5(f)) for f in (h2_hb + h3_hb)]
    hb_items_in1 = [(1 if fol_info[f][0] == "H3" else 0, vec_in1(f)) for f in (h2_hb + h3_hb)]

    auc_scr_all10, p_scr_all10 = lofo_binary_auroc(hb_items_10)
    auc_scr_dom5, p_scr_dom5 = lofo_binary_auroc(hb_items_dom5)
    auc_scr_in1, p_scr_in1 = lofo_binary_auroc(hb_items_in1)

    print(f"  [TEST A — Unseen Scribe Transfer H2 -> H3 (PureDomain_5Suf)]:")
    print(f"    Train H2 (HB:{len(h2_hb)} vs B:{len(h2_b)}) -> Test H3 (HB:{len(h3_hb)} vs Q20:{len(h3_s)}): AUROC = {auc_a:.4f} (MW p = {p_a:.4g})")
    print(f"    Unseen H5 Herbal-B preference for H2_HB over H2_B: {h5_hits}/{len(h5_hb)}")
    print(f"  [TEST B — Reverse Unseen Scribe Transfer H3 -> H2 (PureDomain_5Suf)]:")
    print(f"    Train H3 (HB:{len(h3_hb)} vs Q20:{len(h3_s)}) -> Test H2 (HB:{len(h2_hb)} vs B:{len(h2_b)}): AUROC = {auc_b:.4f} (MW p = {p_b:.4g})")
    print(f"\n  [TEST C — Complete Double Dissociation (Section vs Within-Herbal-B Scribe)]:")
    print(f"    Feature Set      | 5-Sec LOFO | CurB 3-Sec | Same-Sec Herbal-B Scribe H2 vs H3 AUROC")
    print(f"    All_10Suf        |   {acc_5sec_all10:5.1f}%   |   {acc_curB_all10:5.1f}%   |  {auc_scr_all10:.4f} (p={p_scr_all10:.4g})")
    print(f"    PureDomain_5Suf  |   {acc_5sec_dom5:5.1f}%   |   {acc_curB_dom5:5.1f}%   |  {auc_scr_dom5:.4f} (p={p_scr_dom5:.4g})")
    print(f"    PureScribe_in_n  |   {acc_5sec_in1:5.1f}%   |   {acc_curB_in1:5.1f}%   |  {auc_scr_in1:.4f} (p={p_scr_in1:.4g})")

    out = {
        "experiment": "Exp658 (勝負手): LOSO Unseen-Scribe Domain Transfer & Complete PureDomain-vs-PureScribe Double Dissociation",
        "test_A_H2_to_H3_unseen_scribe": {
            "n_train_H2_HB": len(h2_hb), "n_train_H2_B": len(h2_b),
            "n_test_H3_HB": len(h3_hb), "n_test_H3_Q20": len(h3_s),
            "auroc": round(float(auc_a), 4),
            "mw_p_one_sided": float(f"{p_a:.4g}"),
            "unseen_H5_HB_hits": h5_hits, "unseen_H5_HB_total": len(h5_hb),
        },
        "test_B_H3_to_H2_unseen_scribe": {
            "n_train_H3_HB": len(h3_hb), "n_train_H3_Q20": len(h3_s),
            "n_test_H2_HB": len(h2_hb), "n_test_H2_B": len(h2_b),
            "auroc": round(float(auc_b), 4),
            "mw_p_one_sided": float(f"{p_b:.4g}"),
        },
        "test_C_double_dissociation": {
            "All_10Suf": {
                "5sec_lofo_pct": round(acc_5sec_all10, 2),
                "curB_3sec_lofo_pct": round(acc_curB_all10, 2),
                "herbalB_H2_vs_H3_scribe_auroc": round(float(auc_scr_all10), 4),
                "herbalB_H2_vs_H3_scribe_p": float(f"{p_scr_all10:.4g}"),
            },
            "PureDomain_5Suf": {
                "5sec_lofo_pct": round(acc_5sec_dom5, 2),
                "curB_3sec_lofo_pct": round(acc_curB_dom5, 2),
                "herbalB_H2_vs_H3_scribe_auroc": round(float(auc_scr_dom5), 4),
                "herbalB_H2_vs_H3_scribe_p": float(f"{p_scr_dom5:.4g}"),
            },
            "PureScribe_in_n": {
                "5sec_lofo_pct": round(acc_5sec_in1, 2),
                "curB_3sec_lofo_pct": round(acc_curB_in1, 2),
                "herbalB_H2_vs_H3_scribe_auroc": round(float(auc_scr_in1), 4),
                "herbalB_H2_vs_H3_scribe_p": float(f"{p_scr_in1:.4g}"),
            },
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp658_loso_unseen_scribe_pure_domain_5suffixes_cross_scribe_generalization.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp658()
