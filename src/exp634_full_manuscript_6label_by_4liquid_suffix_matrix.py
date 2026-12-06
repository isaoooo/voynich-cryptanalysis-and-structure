#!/usr/bin/env python3
"""
Exp634 (Physical-Anchor Decipherment Confrontation / 勝負手):
Full-Manuscript `6 Physical Label Classes × 4 Liquid Nominal Suffixes (-al, -ol, -ar, -or)`
Contingency, Enrichment & Dialect-Controlled Matrix!

Prior-check context (src/check_prior_experiments.py):
  - Directly extends Exp631's Balneo discovery (`Lt` Water-Tubes surge 3.74x specifically on
    `-al`, p=5.77e-4, while `-ol` is NULL p=0.521) across ALL 6 illustrated physical-object
    label classes in Yale Beinecke MS 408:
      * Lc (Pharma Jars/Containers)
      * Lf (Pharma Plant Parts/Roots/Leaves)
      * Lz (Zodiac Nymphs)
      * Ln (Balneo Nymphs)
      * Lt (Balneo Water-Tubes/Pipes)
      * Ls (Cosmo/Astro Stars)
  - Tests whether the 4 liquid nominal suffixes (`-al`, `-ol`, `-ar`, `-or`) act as systematic
    physical-object classifiers across the entire manuscript, with:
      1. Exact 6x4 (within liquid-suffix labels) and 6x5 (all labels) chi-square + 1000x
         permutation test (Cramer's V).
      2. All 24 per-cell Fisher exact enrichment tests with BH-FDR correction.
      3. Strict same-dialect controls:
         - Currier-A physical labels (`Lc` Jars vs `Lf` Plants vs `A` prose)
         - Currier-B physical labels (`Lt` Tubes vs `Ln` Nymphs vs `B` prose)
         - Astro/Cosmo physical labels (`Lz` Zodiac vs `Ls` Stars vs `A/B` prose)
      4. Cross-class minimal-pair stem table: exact stems `X` appearing with DIFFERENT liquid
         suffixes (`-al/-ol/-ar/-or`) on different physical object classes!
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import chi2_contingency, fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff

OUT_JSON = ROOT / "results" / "exp634_full_manuscript_6label_by_4liquid_suffix_matrix.json"
CLASSES = ["Lc", "Lf", "Lz", "Ln", "Lt", "Ls"]
LIQUIDS = ["al", "ol", "ar", "or"]


def _liq_suf(w: str) -> str:
    for s in LIQUIDS:
        if w.endswith(s) and len(w) > 2:
            return s
    return "OTHER"


def _bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    qvals = np.empty(m, dtype=float)
    prev = 1.0
    for rank_rev, idx in enumerate(order[::-1]):
        rank = m - rank_rev
        val = min(prev, pvals[idx] * m / rank)
        qvals[idx] = val
        prev = val
    return [float(f"{q:.3e}") for q in qvals]


def run_exp634() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    cls_words = {c: [] for c in CLASSES}
    prose_a, prose_b = [], []

    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        matched = False
        if "L" in lt:
            for c in CLASSES:
                if lt.endswith(c):
                    cls_words[c].extend(ws)
                    matched = True
                    break
        if not matched and "P" in lt:
            if str(ln.language) == "A":
                prose_a.extend(ws)
            elif str(ln.language) == "B":
                prose_b.extend(ws)

    # Build 6x5 (all labels) and 6x4 (liquid-only labels) contingency tables
    mat_6x5 = []
    mat_6x4 = []
    class_summary = {}
    for c in CLASSES:
        ws = cls_words[c]
        cnt = Counter(_liq_suf(w) for w in ws)
        row4 = [cnt[s] for s in LIQUIDS]
        row5 = row4 + [cnt["OTHER"]]
        mat_6x4.append(row4)
        mat_6x5.append(row5)
        n_tot = len(ws)
        n_liq = sum(row4)
        class_summary[c] = {
            "n_tokens": n_tot,
            "n_liquid": n_liq,
            "liquid_total_pct": round(100.0 * n_liq / max(n_tot, 1), 2),
            "counts": {s: cnt[s] for s in LIQUIDS + ["OTHER"]},
            "pct_of_all": {s: round(100.0 * cnt[s] / max(n_tot, 1), 2) for s in LIQUIDS},
            "pct_within_liquid": {s: round(100.0 * cnt[s] / max(n_liq, 1), 2) for s in LIQUIDS},
        }

    arr_6x4 = np.array(mat_6x4, dtype=int)
    arr_6x5 = np.array(mat_6x5, dtype=int)
    chi2_4, p_4, dof_4, _ = chi2_contingency(arr_6x4)
    chi2_5, p_5, dof_5, _ = chi2_contingency(arr_6x5)
    n4 = int(arr_6x4.sum())
    n5 = int(arr_6x5.sum())
    v_4 = float(np.sqrt(chi2_4 / (n4 * (min(arr_6x4.shape) - 1))))
    v_5 = float(np.sqrt(chi2_5 / (n5 * (min(arr_6x5.shape) - 1))))

    # 1000x permutation test for 6x4 chi-square (exact label-class shuffle among liquid-ending tokens)
    rng = random.Random(42)
    liq_labels, liq_sufs = [], []
    for c in CLASSES:
        for w in cls_words[c]:
            s = _liq_suf(w)
            if s != "OTHER":
                liq_labels.append(c)
                liq_sufs.append(s)
    c_idx = {c: i for i, c in enumerate(CLASSES)}
    s_idx = {s: i for i, s in enumerate(LIQUIDS)}
    perm_ge = 0
    for _ in range(1000):
        shuf_s = list(liq_sufs)
        rng.shuffle(shuf_s)
        m_perm = np.zeros((6, 4), dtype=int)
        for c, s in zip(liq_labels, shuf_s):
            m_perm[c_idx[c], s_idx[s]] += 1
        c2p, _, _, _ = chi2_contingency(m_perm)
        if c2p >= chi2_4 - 1e-12:
            perm_ge += 1
    perm_p_6x4 = (perm_ge + 1) / 1001.0

    # Per-cell 24 Fisher exact tests (within liquid-suffix labels AND vs all labels) + BH-FDR
    cells_all = []
    cells_liq = []
    for i, c in enumerate(CLASSES):
        for j, s in enumerate(LIQUIDS):
            # Within all labels
            a = int(arr_6x5[i, j])
            b = int(arr_6x5[i].sum() - a)
            cc = int(arr_6x5[:, j].sum() - a)
            d = int(n5 - a - b - cc)
            or_a, p_a = fisher_exact([[a, b], [cc, d]])
            cells_all.append({
                "class": c, "suffix": f"-{s}", "count": a,
                "class_pct": round(100.0 * a / max(a + b, 1), 2),
                "other_classes_pct": round(100.0 * cc / max(cc + d, 1), 2),
                "fisher_or": round(float(or_a), 3),
                "fisher_p": float(f"{p_a:.3e}"),
            })
            # Within liquid-only labels
            a4 = int(arr_6x4[i, j])
            b4 = int(arr_6x4[i].sum() - a4)
            c4 = int(arr_6x4[:, j].sum() - a4)
            d4 = int(n4 - a4 - b4 - c4)
            or_l, p_l = fisher_exact([[a4, b4], [c4, d4]])
            cells_liq.append({
                "class": c, "suffix": f"-{s}", "count": a4,
                "class_liq_pct": round(100.0 * a4 / max(a4 + b4, 1), 2),
                "other_classes_liq_pct": round(100.0 * c4 / max(c4 + d4, 1), 2),
                "fisher_or": round(float(or_l), 3),
                "fisher_p": float(f"{p_l:.3e}"),
            })

    qa = _bh_fdr([x["fisher_p"] for x in cells_all])
    ql = _bh_fdr([x["fisher_p"] for x in cells_liq])
    for x, q in zip(cells_all, qa):
        x["bh_fdr_q"] = q
    for x, q in zip(cells_liq, ql):
        x["bh_fdr_q"] = q

    # Same-dialect controls
    def _pair_4suf(w1: list[str], w2: list[str]) -> dict:
        c1 = Counter(_liq_suf(w) for w in w1)
        c2 = Counter(_liq_suf(w) for w in w2)
        m2x4 = np.array([[c1[s] for s in LIQUIDS], [c2[s] for s in LIQUIDS]], dtype=int)
        valid_cols = m2x4.sum(axis=0) > 0
        if valid_cols.sum() >= 2 and m2x4.sum(axis=1).min() > 0:
            chi2_v, pv, _, _ = chi2_contingency(m2x4[:, valid_cols])
        else:
            chi2_v, pv = 0.0, 1.0
        per_s = {}
        for s in LIQUIDS:
            a, b = c1[s], len(w1) - c1[s]
            cc, d = c2[s], len(w2) - c2[s]
            orv, fp = fisher_exact([[a, b], [cc, d]])
            per_s[f"-{s}"] = {
                "pct1": round(100.0 * a / max(len(w1), 1), 2),
                "pct2": round(100.0 * cc / max(len(w2), 1), 2),
                "fisher_or": round(float(orv), 3),
                "fisher_p": float(f"{fp:.3e}"),
            }
        return {
            "n1": len(w1), "n2": len(w2),
            "chi2_4liq": round(float(chi2_v), 3),
            "chi2_4liq_p": float(f"{pv:.3e}"),
            "per_suffix_all_tokens": per_s,
        }

    dialect_controls = {
        "CurrierA_Lc_Jars_vs_Lf_Plants": _pair_4suf(cls_words["Lc"], cls_words["Lf"]),
        "CurrierA_Lc_Jars_vs_ProseA": _pair_4suf(cls_words["Lc"], prose_a),
        "CurrierA_Lf_Plants_vs_ProseA": _pair_4suf(cls_words["Lf"], prose_a),
        "CurrierB_Lt_Tubes_vs_Ln_Nymphs": _pair_4suf(cls_words["Lt"], cls_words["Ln"]),
        "CurrierB_Lt_Tubes_vs_ProseB": _pair_4suf(cls_words["Lt"], prose_b),
        "Astro_Lz_Zodiac_vs_Ls_Stars": _pair_4suf(cls_words["Lz"], cls_words["Ls"]),
        "AllLabels_vs_ProseB": _pair_4suf([w for c in CLASSES for w in cls_words[c]], prose_b),
    }

    # Cross-class minimal pairs: same stem X taking DIFFERENT liquid suffixes across different physical classes
    stem_hits = defaultdict(list)
    for c in CLASSES:
        for w in cls_words[c]:
            s = _liq_suf(w)
            if s != "OTHER":
                st = w[:-2]
                if len(st) >= 2:
                    stem_hits[st].append((c, s, w))

    cross_pairs = []
    for st, hits in sorted(stem_hits.items()):
        sufs = sorted({s for _, s, _ in hits})
        clss = sorted({c for c, _, _ in hits})
        if len(sufs) >= 2 and len(clss) >= 2:
            by_cls = defaultdict(Counter)
            for c, s, w in hits:
                by_cls[c][f"-{s} ({w})"] += 1
            cross_pairs.append({
                "stem": st,
                "n_hits": len(hits),
                "n_classes": len(clss),
                "n_suffixes": len(sufs),
                "by_class": {c: dict(cnt) for c, cnt in sorted(by_cls.items())},
            })
    cross_pairs.sort(key=lambda x: (x["n_classes"], x["n_hits"]), reverse=True)

    # Summary of prose baselines for -al, -ol, -ar, -or
    def _prose_pcts(ws: list[str]) -> dict:
        cnt = Counter(_liq_suf(w) for w in ws)
        n = len(ws)
        nl = sum(cnt[s] for s in LIQUIDS)
        return {
            "n_tokens": n,
            "liquid_total_pct": round(100.0 * nl / max(n, 1), 2),
            "pct_of_all": {s: round(100.0 * cnt[s] / max(n, 1), 2) for s in LIQUIDS},
            "pct_within_liquid": {s: round(100.0 * cnt[s] / max(nl, 1), 2) for s in LIQUIDS},
        }

    out = {
        "experiment": "Exp634 (勝負手): Full-Manuscript 6 Physical Label Classes × 4 Liquid Nominal Suffixes (-al, -ol, -ar, -or) Matrix",
        "global_contingency": {
            "n_all_labels": n5,
            "n_liquid_labels": n4,
            "chi2_6x5_all": round(float(chi2_5), 3),
            "dof_6x5": int(dof_5),
            "p_6x5_all": float(f"{p_5:.3e}"),
            "cramers_v_6x5": round(v_5, 4),
            "chi2_6x4_liquid_only": round(float(chi2_4), 3),
            "dof_6x4": int(dof_4),
            "p_6x4_liquid_only": float(f"{p_4:.3e}"),
            "cramers_v_6x4": round(v_4, 4),
            "perm1000_p_6x4": round(float(perm_p_6x4), 4),
        },
        "class_profiles": class_summary,
        "prose_baselines": {
            "Currier_A_prose": _prose_pcts(prose_a),
            "Currier_B_prose": _prose_pcts(prose_b),
        },
        "significant_cells_all_labels_fdr_lt_0_10": sorted(
            [x for x in cells_all if x["bh_fdr_q"] < 0.10], key=lambda x: x["fisher_p"]
        ),
        "significant_cells_liquid_only_fdr_lt_0_10": sorted(
            [x for x in cells_liq if x["bh_fdr_q"] < 0.10], key=lambda x: x["fisher_p"]
        ),
        "all_24_cells_all_labels": cells_all,
        "all_24_cells_liquid_only": cells_liq,
        "dialect_controls": dialect_controls,
        "n_cross_class_minimal_pair_stems": len(cross_pairs),
        "top_cross_class_minimal_pairs": cross_pairs[:20],
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp634()
