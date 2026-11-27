#!/usr/bin/env python3
"""
Experiment 7: Zero-Handpicking Nested Feature-Selection CV, Sign-Flip Permutation Tests,
and Leave-One-Quire-Out (LOQO) Unknown Page Classification (Proposals 3 & 10).

Addresses two critical methodological questions:
  7A. Does out-of-sample within-folio register/diagram prediction survive when ZERO features
      are handpicked by the researcher — i.e., ranking an agnostic bank of 81 raw 1–3 char
      prefixes/suffixes (+ len>=6) strictly INSIDE each N-1 training fold, selecting Top-8,
      and testing accuracy via two-sided paired sign-flip permutation of the ENTIRE nested pipeline?
  7B. Can plain words alone (all locus/diagram tags stripped) predict a folio's thematic section
      or Currier dialect under Nested Leave-One-Folio-Out (LOFO) vs. Leave-One-Quire-Out (LOQO),
      separating genuine multi-quire structural generalization from single-quire confounding?
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
import re


def build_unlabeled_affix_bank(word_lists, n_pre=40, n_suf=40):
    """
    Extracts top-40 1-3 char prefixes and top-40 1-3 char suffixes from UNLABELED word lists,
    plus `len>=6` (81 raw features total). Because this depends only on the pooled unlabeled
    tokens, it is 100% invariant to label permutations / sign flips.
    """
    pre_c, suf_c = Counter(), Counter()
    for ws in word_lists:
        for w in ws:
            for k in (1, 2, 3):
                if len(w) >= k:
                    pre_c[w[:k]] += 1
                    suf_c[w[-k:]] += 1
    pres = [p for p, _ in sorted(pre_c.items(), key=lambda kv: (-kv[1], kv[0]))[:n_pre]]
    sufs = [s for s, _ in sorted(suf_c.items(), key=lambda kv: (-kv[1], kv[0]))[:n_suf]]
    return pres, sufs


def featurize_words(ws, pres, sufs):
    n = max(len(ws), 1)
    v = np.empty(len(pres) + len(sufs) + 1, dtype=np.float64)
    for i, p in enumerate(pres):
        v[i] = sum(w.startswith(p) for w in ws) / n
    off = len(pres)
    for j, s in enumerate(sufs):
        v[off + j] = sum(w.endswith(s) for w in ws) / n
    v[-1] = sum(len(w) >= 6 for w in ws) / n
    return v


def nested_paired_lofo_and_perm(paired_items, top_k=8, n_perm=5000, seed=42):
    """
    Runs strict Nested LOFO on paired (A_i, B_i) word lists across N folios:
      - In each fold i, builds the 81-affix bank from unlabeled words on the OTHER N-1 folios,
        ranks all 81 features strictly on the N-1 training folios by standardized mean diff,
        selects Top-K, and predicts folio i.
      - Evaluates statistical significance via two-sided sign-flip permutation (exact 2^N if
        N <= 12, else 5,000 Monte Carlo flips) of the ENTIRE nested selection + prediction loop.
    """
    N = len(paired_items)
    # For each fold i, precompute diff matrix D_fold (N, 81) using ONLY unlabeled N-1 folios for bank!
    fold_diffs = []
    fold_top_feats = []
    obs_correct = 0
    for i in range(N):
        unlabeled_train = [ws for j, (_, a, b) in enumerate(paired_items) if j != i for ws in (a, b)]
        pres, sufs = build_unlabeled_affix_bank(unlabeled_train)
        names = [f"{p}-" for p in pres] + [f"-{s}" for s in sufs] + ["len>=6"]
        D = np.array([featurize_words(a, pres, sufs) - featurize_words(b, pres, sufs) for _, a, b in paired_items])
        fold_diffs.append(D)

        tr_mask = np.ones(N, dtype=bool)
        tr_mask[i] = False
        D_tr = D[tr_mask]
        mu = D_tr.mean(axis=0)
        sd = D_tr.std(axis=0) + 1e-6
        t_stat = mu / sd
        top_idx = np.argsort(np.abs(t_stat))[-top_k:]
        w = np.zeros_like(t_stat)
        w[top_idx] = t_stat[top_idx]
        if float(np.dot(w, D[i])) > 0.0:
            obs_correct += 1
        if i == 0:
            fold_top_feats = [names[idx] for idx in top_idx[::-1]]

    obs_dev = abs(obs_correct - 0.5 * N)

    # Exact 2^N sign-flip permutation when N <= 12, else 5,000 random sign-flips
    if N <= 12:
        signs = np.array([[1.0 if (m >> b) & 1 else -1.0 for b in range(N)] for m in range(1 << N)])
    else:
        rng = np.random.default_rng(seed)
        signs = rng.choice([-1.0, 1.0], size=(n_perm, N))

    M = signs.shape[0]
    perm_correct = np.zeros(M, dtype=np.int32)
    for i in range(N):
        D = fold_diffs[i]  # (N, 81)
        tr_idx = [j for j in range(N) if j != i]
        # S_tr: (M, N-1), D_tr: (N-1, 81)
        S_tr = signs[:, tr_idx]
        D_tr = D[tr_idx]
        # Signed mean per permutation: (M, 81)
        mu = (S_tr @ D_tr) / (N - 1)
        # Signed variance per permutation: mean(d^2) - mu^2 (since s_j^2 == 1!)
        mean_sq = (D_tr ** 2).mean(axis=0)[None, :]
        sd = np.sqrt(np.maximum(mean_sq - mu ** 2, 0.0)) + 1e-6
        t_stat = mu / sd  # (M, 81)
        # Top-k indices per permutation row
        part = np.argpartition(np.abs(t_stat), -top_k, axis=1)[:, -top_k:]
        w = np.zeros_like(t_stat)
        rows = np.arange(M)[:, None]
        w[rows, part] = t_stat[rows, part]
        # Test score on held-out i with flipped sign signs[:, i] * D[i]
        d_test = signs[:, i:i + 1] * D[i:i + 1, :]  # (M, 81)
        scores = np.sum(w * d_test, axis=1)
        perm_correct += (scores > 0.0).astype(np.int32)

    if N <= 12:
        p_perm = float(np.mean(np.abs(perm_correct - 0.5 * N) >= obs_dev - 1e-9))
    else:
        p_perm = float((1 + np.sum(np.abs(perm_correct - 0.5 * N) >= obs_dev - 1e-9)) / (M + 1))

    return {
        "correct": int(obs_correct),
        "total_folios": int(N),
        "accuracy_pct": round(100.0 * obs_correct / N, 1),
        "two_sided_sign_flip_perm_p": round(p_perm, 5),
        "perm_mode": f"exact_{1 << N}_flips" if N <= 12 else f"mc_{n_perm}_flips",
        "fold0_selected_top8_features": fold_top_feats,
    }


def evaluate_folio_vs_quire_classification(items, top_k=12):
    """
    Evaluates multi-class / binary folio classification from plain words only (zero locus tags)
    comparing Nested Leave-One-Folio-Out (LOFO) vs. Nested Leave-One-Quire-Out (LOQO).
    items: list of (folio, quire, label, words)
    """
    classes = sorted({lbl for _, _, lbl, _ in items})
    quires = sorted({q for _, q, _, _ in items})
    majority_pct = round(100.0 * max(Counter(lbl for _, _, lbl, _ in items).values()) / len(items), 1)

    # Precompute 1-3 char prefix/suffix Counters per folio once (mathematically identical, 40x faster!)
    item_stats = []
    tot_pre, tot_suf = Counter(), Counter()
    for _, _, _, ws in items:
        pc, sc = Counter(), Counter()
        for w in ws:
            for k in (1, 2, 3):
                if len(w) >= k:
                    pc[w[:k]] += 1
                    sc[w[-k:]] += 1
        l6 = sum(len(w) >= 6 for w in ws) / max(len(ws), 1)
        item_stats.append((pc, sc, l6, max(len(ws), 1)))
        tot_pre.update(pc); tot_suf.update(sc)

    def fast_vec(st, pres, sufs):
        pc, sc, l6, n = st
        return np.array([pc[p] / n for p in pres] + [sc[s] / n for s in sufs] + [l6], dtype=np.float64)

    def run_grouped_cv(group_mode):
        correct = 0
        per_class_hit = Counter()
        per_class_tot = Counter()
        for idx, (fol, q, lbl, ws) in enumerate(items):
            if group_mode == "LOFO":
                tr_indices = [j for j in range(len(items)) if j != idx]
                sub_pre = tot_pre - item_stats[idx][0]
                sub_suf = tot_suf - item_stats[idx][1]
            else:
                tr_indices = [j for j, it in enumerate(items) if it[1] != q]
                sub_pre = Counter(tot_pre)
                sub_suf = Counter(tot_suf)
                for j, it in enumerate(items):
                    if it[1] == q:
                        sub_pre.subtract(item_stats[j][0])
                        sub_suf.subtract(item_stats[j][1])
            pres = [p for p, _ in sorted(sub_pre.items(), key=lambda kv: (-kv[1], kv[0]))[:40]]
            sufs = [s for s, _ in sorted(sub_suf.items(), key=lambda kv: (-kv[1], kv[0]))[:40]]
            X_tr = np.array([fast_vec(item_stats[j], pres, sufs) for j in tr_indices])
            y_tr = [items[j][2] for j in tr_indices]
            x_te = fast_vec(item_stats[idx], pres, sufs)

            # Nested feature selection on training set via between-class / within-class F-ratio
            grand_mean = X_tr.mean(axis=0)
            ss_b = np.zeros(X_tr.shape[1])
            ss_w = np.zeros(X_tr.shape[1]) + 1e-6
            present_classes = [c for c in classes if c in y_tr]
            centroids = {}
            priors = {}
            for c in present_classes:
                Xc = X_tr[[k for k, yk in enumerate(y_tr) if yk == c]]
                mc = Xc.mean(axis=0)
                centroids[c] = mc
                priors[c] = len(Xc) / len(X_tr)
                ss_b += len(Xc) * (mc - grand_mean) ** 2
                ss_w += np.sum((Xc - mc) ** 2, axis=0)
            f_ratio = ss_b / ss_w
            sel = np.argsort(f_ratio)[-top_k:]
            var_pool = ss_w[sel] / max(len(X_tr) - len(present_classes), 1) + 1e-5

            # Balanced Diagonal Linear Discriminant score on selected features (uniform class prior)
            best_c, best_sc = None, -1e18
            for c in present_classes:
                mc = centroids[c][sel]
                sc = -0.5 * float(np.sum(((x_te[sel] - mc) ** 2) / var_pool))
                if sc > best_sc:
                    best_sc = sc
                    best_c = c
            per_class_tot[lbl] += 1
            if best_c == lbl:
                correct += 1
                per_class_hit[lbl] += 1

        bal_acc = float(np.mean([per_class_hit[c] / max(per_class_tot[c], 1) for c in classes]))
        return {
            "correct": int(correct),
            "total": len(items),
            "accuracy_pct": round(100.0 * correct / len(items), 1),
            "balanced_accuracy_pct": round(100.0 * bal_acc, 1),
            "per_class_acc": {c: f"{per_class_hit[c]}/{per_class_tot[c]} ({100.0*per_class_hit[c]/max(per_class_tot[c],1):.1f}%)" for c in classes},
        }

    return {
        "n_folios": len(items),
        "n_quires": len(quires),
        "majority_baseline_pct": majority_pct,
        "nested_LOFO": run_grouped_cv("LOFO"),
        "nested_LOQO_leave_one_quire_out": run_grouped_cv("LOQO"),
    }


def run_exp7():
    print("\n=== EXP 7: ZERO-HANDPICKING NESTED CV, SIGN-FLIP PERMUTATION & LEAVE-ONE-QUIRE-OUT ===")
    lines, tokens, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # ---------- 7A: Strict Zero-Handpicking Nested LOFO + Two-Sided Sign-Flip Permutation ----------
    # Task 1: @L (Diagram Labels >=3w) vs @P (Paragraphs >=10w)
    lp_items = []
    for fol in sorted(fmeta):
        lw = [t.word for t in tokens if t.folio == fol and t.locus_class == "L"]
        pw = [t.word for t in tokens if t.folio == fol and t.locus_class == "P"]
        if len(lw) >= 3 and len(pw) >= 10:
            lp_items.append((fol, lw, pw))

    # Task 2: Balneological Upper Inflow vs Lower Pool (excl. paragraph-initial lines)
    bal_items = []
    for fol in sorted({l.folio for l in lines if l.section == "B" and l.locus_class == "P"}):
        fl = [l for l in lines if l.folio == fol and l.locus_class == "P"]
        if len(fl) < 10:
            continue
        mid = len(fl) // 2
        tw = [t.word for l in fl[:mid] if not l.is_para_start_line for t in l.tokens]
        bw = [t.word for l in fl[mid:] if not l.is_para_start_line for t in l.tokens]
        if len(tw) >= 5 and len(bw) >= 5:
            bal_items.append((fol, tw, bw))

    # Task 3: Pharmaceutical Container (@Lc) vs Cut-Herb (@Lf) on same folio
    lc_fols = sorted({t.folio for t in tokens if re.sub(r"^[@+*=~&]+", "", t.locus_type) == "Lc"})
    ph_items = []
    for fol in lc_fols:
        cw = [t.word for t in tokens if t.folio == fol and re.sub(r"^[@+*=~&]+", "", t.locus_type) == "Lc"]
        fw = [t.word for t in tokens if t.folio == fol and re.sub(r"^[@+*=~&]+", "", t.locus_type) == "Lf"]
        ph_items.append((fol, cw, fw))

    res_7a = {
        "Label_vs_Paragraph_81feat_NestedLOFO": nested_paired_lofo_and_perm(lp_items, top_k=8),
        "Balneo_Top_vs_Bot_81feat_NestedLOFO": nested_paired_lofo_and_perm(bal_items, top_k=8),
        "Pharma_Lc_vs_Lf_81feat_NestedLOFO": nested_paired_lofo_and_perm(ph_items, top_k=8),
    }
    for k, v in res_7a.items():
        print(f"  [7A] {k:38s}: {v['correct']:2d}/{v['total_folios']:2d} ({v['accuracy_pct']:5.1f}%, two-sided perm p={v['two_sided_sign_flip_perm_p']:.4f}, {v['perm_mode']})")

    # ---------- 7B: Unknown Page Genre & Dialect Prediction: Nested LOFO vs. Leave-One-Quire-Out (LOQO) ----------
    fol_words = defaultdict(list)
    for t in tokens:
        fol_words[t.folio].append(t.word)

    def map_sec(s):
        if s == "H": return "Herbal_H"
        if s in ("A", "C", "Z"): return "Celestial_ACZ"
        if s == "B": return "Balneo_B"
        if s == "P": return "Pharma_P"
        if s == "S": return "Recipes_S"
        return None

    sec_items = []
    ab_items = []
    for fol in sorted(fmeta):
        ws = fol_words[fol]
        q = fmeta[fol].get("Q", "?")
        if len(ws) < 20 or q == "?":
            continue
        ms = map_sec(fmeta[fol].get("I", "?"))
        if ms:
            sec_items.append((fol, q, ms, ws))
        lang = fmeta[fol].get("L", "?")
        if lang in ("A", "B"):
            ab_items.append((fol, q, f"Currier_{lang}", ws))

    res_7b = {
        "MultiQuire_Currier_A_vs_B": evaluate_folio_vs_quire_classification(ab_items),
        "MultiQuire_Herbal_vs_Celestial": evaluate_folio_vs_quire_classification([x for x in sec_items if x[2] in ("Herbal_H", "Celestial_ACZ")]),
        "MultiQuire_Herbal_vs_Pharma": evaluate_folio_vs_quire_classification([x for x in sec_items if x[2] in ("Herbal_H", "Pharma_P")]),
        "SingleQuireConfounded_Balneo_vs_Recipes": evaluate_folio_vs_quire_classification([x for x in sec_items if x[2] in ("Balneo_B", "Recipes_S")]),
        "All_5Way_Thematic_Sections": evaluate_folio_vs_quire_classification(sec_items),
    }
    for k, v in res_7b.items():
        print(
            f"  [7B] {k:40s} (n={v['n_folios']:3d}, {v['n_quires']:2d} quires, maj={v['majority_baseline_pct']:4.1f}%): "
            f"LOFO={v['nested_LOFO']['accuracy_pct']:5.1f}% (bal {v['nested_LOFO']['balanced_accuracy_pct']:5.1f}%) vs "
            f"LOQO={v['nested_LOQO_leave_one_quire_out']['accuracy_pct']:5.1f}% (bal {v['nested_LOQO_leave_one_quire_out']['balanced_accuracy_pct']:5.1f}%)"
        )

    out = {"7A_nested_lofo_and_sign_flip_permutation": res_7a, "7B_folio_vs_quire_page_classification": res_7b}
    (ROOT / "results/exp7_nested_cv_and_quire_generalization.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp7()
