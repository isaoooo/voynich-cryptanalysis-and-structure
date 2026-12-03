#!/usr/bin/env python3
"""
Exp305: Full-Manuscript Physical-Object Label 5-Slot Taxonomy (Lc, Lf, Ln, Lt, Ls, Lz).

Across Yale Beinecke MS 408, IVTFF encodes 6 objective, illustrated physical-object label classes:
  - Lc (Pharma): Apothecary Jars / Containers
  - Lf (Pharma): Botanical Plant Parts (roots, leaves, twigs)
  - Ln (Balneo, Currier B, Scribe 2): Human Figures / Nymphs
  - Lt (Balneo, Currier B, Scribe 2): Tubes / Pipes / Water Conduits
  - Ls (Astro): Celestial Stars
  - Lz (Zodiac): Zodiac Ring Star-Nymph Labels

Tests:
  1. Global 6-Class Strict Leave-One-Folio-Out (LOFO) 5-Slot Zero-Shot (OOV) Classification:
     Macro-AUROC, Overall Accuracy, and Per-Class One-vs-Rest AUROC (throwing away word identity!).
  2. Within-Section, Within-Scribe Controlled Physical Contrasts (eliminating Currier A/B & scribe confounds):
     - Balneo Currier-B Scribe-2: Ln (Human Nymphs) vs. Lt (Water Tubes/Pipes) on the exact same folios!
     - Pharma Currier-A: Lc (Jars) vs. Lf (Plant Parts) (re-verified alongside Ln vs Lt).
     - Celestial: Ls (Astro Stars) vs. Lz (Zodiac Labels).
  3. Complete 5-Slot <-> Physical-Object Enrichment Atlas (Fisher's exact + BH-FDR < 0.05):
     Maps which exact Prefixes, Gallows, Vowels, Root-Finals, and Suffixes code each physical domain.
"""
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import (
    _auroc,
    _extract_5slots,
    _fit_nb_logodds,
)

OUT_JSON = ROOT / "results" / "exp305_all_label_types_5slot_physical_taxonomy.json"

CLASS_NAMES = {
    "Lc": "Pharma Jars/Containers",
    "Lf": "Pharma Plant Parts",
    "Ln": "Balneo Nymphs/Figures",
    "Lt": "Balneo Tubes/Conduits",
    "Ls": "Astro Stars",
    "Lz": "Zodiac Star-Nymphs",
}


def _bh_fdr(ps: list[float]) -> list[float]:
    m = len(ps)
    if m == 0:
        return []
    order = np.argsort(ps)
    qs = np.empty(m, dtype=float)
    prev = 1.0
    for rank_rev, idx in enumerate(order[::-1]):
        rank = m - rank_rev
        q = min(prev, ps[idx] * m / rank)
        qs[idx] = q
        prev = q
    return [float(x) for x in qs]


def _classify_label_class(section: str, locus_type: str) -> str | None:
    lt = str(locus_type or "")
    if "L" not in lt:
        return None
    low = lt.lower()
    if section == "P" and "c" in low:
        return "Lc"
    if section == "P" and "f" in low:
        return "Lf"
    if section == "B" and "n" in low:
        return "Ln"
    if section == "B" and "t" in low:
        return "Lt"
    if section == "A" and "s" in low:
        return "Ls"
    if section == "Z" and "z" in low:
        return "Lz"
    return None


def _lofo_binary_5slot(items: list[tuple[str, str, list[str], int]], n_perm: int = 2000, seed: int = 305) -> dict:
    """Strict Leave-One-Folio-Out 5-slot Naive Bayes classification + OOV zero-shot + permutation test."""
    folios = sorted(set(x[0] for x in items))
    all_scores, all_y = [], []
    oov_scores, oov_y = [], []

    for f_hold in folios:
        train = [(feats, y) for f, _, feats, y in items if f != f_hold]
        if len(set(y for _, y in train)) < 2:
            continue
        train_vocab = set(w for f, w, _, _ in items if f != f_hold)
        wts = _fit_nb_logodds(train)
        for f, w, feats, y in items:
            if f == f_hold:
                sc = sum(wts.get(ft, 0.0) for ft in feats)
                all_scores.append(sc)
                all_y.append(y)
                if w not in train_vocab:
                    oov_scores.append(sc)
                    oov_y.append(y)

    auroc_all = _auroc(all_scores, all_y)
    auroc_oov = _auroc(oov_scores, oov_y) if len(set(oov_y)) == 2 else 0.5

    rng = random.Random(seed)
    nulls = []
    y_copy = list(all_y)
    for _ in range(n_perm):
        rng.shuffle(y_copy)
        nulls.append(_auroc(all_scores, y_copy))
    mu = float(np.mean(nulls))
    sd = float(np.std(nulls)) + 1e-12
    z = (auroc_all - mu) / sd
    p = (sum(1 for v in nulls if v >= auroc_all) + 1) / (n_perm + 1)

    return {
        "n_tokens": len(all_y),
        "n_pos": int(sum(all_y)),
        "n_neg": int(len(all_y) - sum(all_y)),
        "n_folios": len(folios),
        "lofo_auroc": round(float(auroc_all), 4),
        "oov_n_tokens": len(oov_y),
        "oov_auroc": round(float(auroc_oov), 4),
        "perm_z": round(float(z), 2),
        "perm_p": float(p),
    }


def _lofo_multiclass_5slot(items: list[tuple[str, str, list[str], str]], classes: list[str], n_perm: int = 1000, seed: int = 3051) -> dict:
    """Strict Leave-One-Folio-Out 6-class Naive Bayes using ONLY 5 compositional slots."""
    folios = sorted(set(x[0] for x in items))
    preds_all, true_all = [], []
    preds_oov, true_oov = [], []
    # Store per-class log-posterior scores for OvR AUROC
    class_scores = {c: [] for c in classes}
    class_true = {c: [] for c in classes}

    for f_hold in folios:
        train = [(feats, c) for f, _, feats, c in items if f != f_hold]
        train_vocab = set(w for f, w, _, _ in items if f != f_hold)
        # Fit multinomial NB with uniform class prior (so frequent classes don't dominate)
        cls_ft_cnt = {c: Counter() for c in classes}
        cls_tot = Counter()
        vocab_ft = set()
        for feats, c in train:
            cls_tot[c] += 1
            for ft in feats:
                cls_ft_cnt[c][ft] += 1
                vocab_ft.add(ft)
        V = max(1, len(vocab_ft))

        for f, w, feats, c_true in items:
            if f != f_hold:
                continue
            sc_map = {}
            for c in classes:
                denom = sum(cls_ft_cnt[c].values()) + 1.0 * V
                # log-likelihood under uniform prior
                ll = 0.0
                for ft in feats:
                    ll += math.log((cls_ft_cnt[c][ft] + 1.0) / denom)
                sc_map[c] = ll
            pred = max(classes, key=lambda c: sc_map[c])
            preds_all.append(pred)
            true_all.append(c_true)
            if w not in train_vocab:
                preds_oov.append(pred)
                true_oov.append(c_true)
            for c in classes:
                # margin vs mean of others
                other_mean = sum(sc_map[oc] for oc in classes if oc != c) / (len(classes) - 1)
                class_scores[c].append(sc_map[c] - other_mean)
                class_true[c].append(1 if c_true == c else 0)

    acc_all = sum(1 for p, t in zip(preds_all, true_all) if p == t) / max(1, len(true_all))
    acc_oov = sum(1 for p, t in zip(preds_oov, true_oov) if p == t) / max(1, len(true_oov))
    # Macro-averaged recall (balanced accuracy)
    bal_recalls = {}
    ovr_aurocs = {}
    for c in classes:
        idx = [i for i, t in enumerate(true_all) if t == c]
        bal_recalls[c] = round(sum(1 for i in idx if preds_all[i] == c) / max(1, len(idx)), 4)
        ovr_aurocs[c] = round(float(_auroc(class_scores[c], class_true[c])), 4)
    macro_recall = float(np.mean(list(bal_recalls.values())))
    macro_auroc = float(np.mean(list(ovr_aurocs.values())))

    # Permutation null on balanced accuracy
    rng = random.Random(seed)
    null_bal = []
    t_copy = list(true_all)
    for _ in range(n_perm):
        rng.shuffle(t_copy)
        recs = []
        for c in classes:
            idx = [i for i, t in enumerate(t_copy) if t == c]
            recs.append(sum(1 for i in idx if preds_all[i] == c) / max(1, len(idx)))
        null_bal.append(float(np.mean(recs)))
    mu = float(np.mean(null_bal))
    sd = float(np.std(null_bal)) + 1e-12
    z = (macro_recall - mu) / sd
    p = (sum(1 for v in null_bal if v >= macro_recall) + 1) / (n_perm + 1)

    return {
        "n_tokens": len(true_all),
        "n_oov_tokens": len(true_oov),
        "n_classes": len(classes),
        "chance_balanced_acc": round(1.0 / len(classes), 4),
        "lofo_overall_acc": round(float(acc_all), 4),
        "oov_overall_acc": round(float(acc_oov), 4),
        "lofo_balanced_acc": round(float(macro_recall), 4),
        "macro_ovr_auroc": round(float(macro_auroc), 4),
        "per_class_recall": bal_recalls,
        "per_class_ovr_auroc": ovr_aurocs,
        "perm_z": round(float(z), 2),
        "perm_p": float(p),
    }


def run_exp305() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    items = []  # (folio, word, feats, cls)
    cls_folios = defaultdict(set)
    for ln in lines_obj:
        cls = _classify_label_class(ln.section, ln.locus_type)
        if cls is None:
            continue
        cls_folios[cls].add(ln.folio)
        for t in ln.tokens:
            feats = _extract_5slots(t.word, sub_map)
            items.append((ln.folio, t.word, feats, cls))

    classes = ["Lc", "Lf", "Ln", "Lt", "Ls", "Lz"]
    class_counts = {c: sum(1 for x in items if x[3] == c) for c in classes}
    class_folio_counts = {c: len(cls_folios[c]) for c in classes}

    # 1. Global 6-class LOFO zero-shot 5-slot taxonomy
    multiclass_res = _lofo_multiclass_5slot(items, classes)

    # 2. Controlled within-section / within-scribe pairwise physical contrasts
    # Contrast A: Balneo Scribe-2 Currier-B Ln (Nymphs) vs Lt (Tubes)
    ln_lt = [(f, w, ft, 1 if c == "Ln" else 0) for f, w, ft, c in items if c in ("Ln", "Lt")]
    res_ln_lt = _lofo_binary_5slot(ln_lt, seed=3052)

    # Contrast B: Pharma Currier-A Lc (Jars) vs Lf (Plant Parts)
    lc_lf = [(f, w, ft, 1 if c == "Lc" else 0) for f, w, ft, c in items if c in ("Lc", "Lf")]
    res_lc_lf = _lofo_binary_5slot(lc_lf, seed=3053)

    # Contrast C: Celestial Ls (Astro Stars) vs Lz (Zodiac Star-Nymphs)
    ls_lz = [(f, w, ft, 1 if c == "Ls" else 0) for f, w, ft, c in items if c in ("Ls", "Lz")]
    res_ls_lz = _lofo_binary_5slot(ls_lz, seed=3054)

    # 3. Complete 5-Slot <-> Physical-Object Enrichment Atlas (Fisher's exact + BH-FDR)
    ft_global = Counter()
    for _, _, feats, _ in items:
        for ft in feats:
            ft_global[ft] += 1
    cand_fts = sorted(ft for ft, cnt in ft_global.items() if cnt >= 15)

    N_tot = len(items)
    atlas_tests = []
    for c in classes:
        n_c = class_counts[c]
        n_other = N_tot - n_c
        for ft in cand_fts:
            a = sum(1 for _, _, feats, cl in items if cl == c and ft in feats)
            b = n_c - a
            c_cnt = sum(1 for _, _, feats, cl in items if cl != c and ft in feats)
            d = n_other - c_cnt
            _, p_val = fisher_exact([[a, b], [c_cnt, d]])
            rate_c = a / max(1, n_c)
            rate_o = c_cnt / max(1, n_other)
            log2_or = math.log2(((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c_cnt + 0.5)))
            atlas_tests.append({
                "class": c,
                "class_name": CLASS_NAMES[c],
                "slot_feature": ft,
                "count_in_class": a,
                "n_class": n_c,
                "rate_in_class": round(rate_c, 4),
                "rate_in_others": round(rate_o, 4),
                "log2_or": round(log2_or, 3),
                "p": float(p_val),
            })
    qs = _bh_fdr([t["p"] for t in atlas_tests])
    for t, q in zip(atlas_tests, qs):
        t["q_bh"] = float(q)
    atlas_tests.sort(key=lambda x: x["p"])
    sig_atlas = [t for t in atlas_tests if t["q_bh"] < 0.05]

    # Top positive & negative markers per physical class
    class_signature_table = {}
    for c in classes:
        c_rows = [t for t in sig_atlas if t["class"] == c]
        pos = sorted([t for t in c_rows if t["log2_or"] > 0], key=lambda x: -x["log2_or"])[:4]
        neg = sorted([t for t in c_rows if t["log2_or"] < 0], key=lambda x: x["log2_or"])[:3]
        class_signature_table[c] = {
            "name": CLASS_NAMES[c],
            "n_tokens": class_counts[c],
            "n_folios": class_folio_counts[c],
            "n_sig_fdr": len(c_rows),
            "top_enriched": [f"{r['slot_feature']} ({r['rate_in_class']*100:.1f}% vs {r['rate_in_others']*100:.1f}%, log2OR={r['log2_or']:+.2f})" for r in pos],
            "top_depleted": [f"{r['slot_feature']} ({r['rate_in_class']*100:.1f}% vs {r['rate_in_others']*100:.1f}%, log2OR={r['log2_or']:+.2f})" for r in neg],
        }

    # Also inspect top slot differences for within-Balneo Ln (Nymphs) vs Lt (Tubes)
    ln_lt_markers = []
    n_ln = sum(1 for x in ln_lt if x[3] == 1)
    n_lt = sum(1 for x in ln_lt if x[3] == 0)
    for ft in cand_fts:
        a = sum(1 for _, _, feats, y in ln_lt if y == 1 and ft in feats)
        b = n_ln - a
        cc = sum(1 for _, _, feats, y in ln_lt if y == 0 and ft in feats)
        dd = n_lt - cc
        if a + cc < 5:
            continue
        _, pv = fisher_exact([[a, b], [cc, dd]])
        ln_lt_markers.append({
            "slot_feature": ft,
            "ln_rate": round(a / max(1, n_ln), 4),
            "lt_rate": round(cc / max(1, n_lt), 4),
            "ln_cnt": a,
            "lt_cnt": cc,
            "p": float(pv),
        })
    ln_lt_markers.sort(key=lambda x: x["p"])

    out = {
        "experiment": "Exp305_All_Label_Types_5Slot_Physical_Taxonomy",
        "class_counts": class_counts,
        "class_folio_counts": class_folio_counts,
        "global_6class_lofo": multiclass_res,
        "within_section_contrasts": {
            "Balneo_Ln_Nymphs_vs_Lt_Tubes_Scribe2_CurrierB": res_ln_lt,
            "Pharma_Lc_Jars_vs_Lf_PlantParts_CurrierA": res_lc_lf,
            "Celestial_Ls_Stars_vs_Lz_Zodiac": res_ls_lz,
        },
        "atlas_summary": {
            "n_tests": len(atlas_tests),
            "n_sig_bh_fdr_005": len(sig_atlas),
            "top_15_global_associations": atlas_tests[:15],
        },
        "physical_class_5slot_map": class_signature_table,
        "within_balneo_ln_vs_lt_top_markers": ln_lt_markers[:8],
    }

    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Exp305 DONE -> {OUT_JSON.name}")
    print(f"  Global 6-Class LOFO: balanced_acc={multiclass_res['lofo_balanced_acc']*100:.2f}% (chance=16.67%, z={multiclass_res['perm_z']:+.2f}, p={multiclass_res['perm_p']:.4f}), macro_OvR_AUROC={multiclass_res['macro_ovr_auroc']:.4f}, OOV_acc={multiclass_res['oov_overall_acc']*100:.2f}%")
    print(f"  Per-Class OvR AUROC: {multiclass_res['per_class_ovr_auroc']}")
    print(f"  Within-Balneo Ln(Nymphs, n={n_ln}) vs Lt(Tubes, n={n_lt}) [Scribe 2]: LOFO AUROC={res_ln_lt['lofo_auroc']:.4f}, OOV={res_ln_lt['oov_auroc']:.4f}, z={res_ln_lt['perm_z']:+.2f}, p={res_ln_lt['perm_p']:.4f}")
    print(f"  Within-Pharma Lc(Jars) vs Lf(Plants): LOFO AUROC={res_lc_lf['lofo_auroc']:.4f}, OOV={res_lc_lf['oov_auroc']:.4f}, z={res_lc_lf['perm_z']:+.2f}, p={res_lc_lf['perm_p']:.4f}")
    print(f"  Celestial Ls(Stars) vs Lz(Zodiac): LOFO AUROC={res_ls_lz['lofo_auroc']:.4f}, OOV={res_ls_lz['oov_auroc']:.4f}, z={res_ls_lz['perm_z']:+.2f}, p={res_ls_lz['perm_p']:.4f}")
    print(f"  5-Slot Physical Atlas: {len(sig_atlas)}/{len(atlas_tests)} associations survive BH-FDR < 0.05")
    for c in classes:
        s = class_signature_table[c]
        print(f"    {c} ({s['name']}, n={s['n_tokens']}): + {s['top_enriched'][:2]}")
    return out


if __name__ == "__main__":
    run_exp305()
