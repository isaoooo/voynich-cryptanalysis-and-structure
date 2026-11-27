#!/usr/bin/env python3
"""
Experiment 11: Scribe/Hand Confounding Audit (Leave-One-Hand-Out & Within-Hand-3 Natural
Experiment), Progressive `-edy/-dy/qo-` Deletion Ablation, Within-Dialect Scribe Separation,
and Multi-Transcriber Currier A/B Replication.

Directly tests whether the 98.5% Leave-One-Quire-Out (LOQO) Currier A/B separation is merely
an artifact of personal scribe habits ($H=1..5) or single-affix (`-edy`) dominance:
  11A. Leave-One-Hand-Out (LOHO) & Hand-3 Natural Experiment:
       Trains strictly on Hand 1 (112 Currier-A folios) vs. Hand 2 (46 Currier-B folios) — zero
       exposure to Hand 3 or Hand 5 — and evaluates blind on all 30 folios of Hand 3 (2 Currier-A
       starred-prose folios `f58r, f58v` + 28 Currier-B folios) and all 7 folios of Hand 5.
       Also compares `f58r/f58v` ($H=3, $I=S, $L=A) directly against Hand 3's own $I=S Currier-B
       folios, holding BOTH scribe ($H=3) and starred-paragraph genre ($I=S) constant!
  11B. Single-Affix Dominance Audit (`-edy` / `-dy` / `qo-` Complete Word Deletion) & Within-B
       Scribe Classification:
       Tests LOQO and LOHO Currier A/B classification after deleting ALL words containing `edy`,
       and after deleting ALL words containing `dy` OR `qo`. Also measures LOQO classification of
       Hand 2 vs. Hand 3 strictly WITHIN Currier B ($L=B) to compare scribe-habit separability vs.
       Currier A/B dialect separability.
  11C. Multi-Transcriber Currier A/B LOQO & LOHO Replication across all 4 independent transcriptions
       (ZL, Takahashi IT, Friedman/FSG FG, Currier CD).
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp3_domino_reduplication_and_strokes import word_ending_class, word_onset_class
from exp5_transcriber_robustness import ALPHABET_SPECS, parse_generic_ivtff_p_lines
from exp7_nested_cv_and_quire_generalization import build_unlabeled_affix_bank, featurize_words


def fit_and_predict_dlda(train_items, test_items, top_k=8):
    """
    train_items / test_items: list of (folio, quire, label, words)
    Learns 81-affix bank strictly on unlabeled train_items, selects top_k by training F-stat,
    and predicts test_items via balanced Diagonal LDA.
    """
    pres, sufs = build_unlabeled_affix_bank([it[3] for it in train_items], n_pre=40, n_suf=40)
    names = [f"{p}-" for p in pres] + [f"-{s}" for s in sufs] + ["len>=6"]
    X_tr = np.array([featurize_words(it[3], pres, sufs) for it in train_items])
    y_tr = [it[2] for it in train_items]
    classes = sorted(set(y_tr))
    c0, c1 = classes[0], classes[1]
    X0 = X_tr[[i for i, y in enumerate(y_tr) if y == c0]]
    X1 = X_tr[[i for i, y in enumerate(y_tr) if y == c1]]
    m0, m1 = X0.mean(0), X1.mean(0)
    var_pool = (np.sum((X0 - m0) ** 2, 0) + np.sum((X1 - m1) ** 2, 0)) / max(len(X_tr) - 2, 1) + 1e-6
    f_stat = ((m0 - m1) ** 2) / var_pool
    sel = np.argsort(f_stat)[-top_k:][::-1]
    top_feats = [names[idx] for idx in sel]

    preds = []
    for fol, q, lbl, ws in test_items:
        xt = featurize_words(ws, pres, sufs)
        d0 = float(np.sum(((xt[sel] - m0[sel]) ** 2) / var_pool[sel]))
        d1 = float(np.sum(((xt[sel] - m1[sel]) ** 2) / var_pool[sel]))
        pred = c0 if d0 < d1 else c1
        preds.append((fol, lbl, pred, round(d1 - d0, 2)))
    return preds, top_feats


def run_loqo_binary(items, top_k=8):
    quires = sorted({it[1] for it in items})
    all_preds = []
    feat_counts = Counter()
    for q in quires:
        tr = [it for it in items if it[1] != q]
        te = [it for it in items if it[1] == q]
        y_tr_set = {it[2] for it in tr}
        if len(y_tr_set) < 2:
            continue
        preds, tfs = fit_and_predict_dlda(tr, te, top_k=top_k)
        all_preds.extend(preds)
        for f in tfs:
            feat_counts[f] += 1
    classes = sorted({lbl for _, lbl, _, _ in all_preds})
    correct = sum(lbl == pr for _, lbl, pr, _ in all_preds)
    recalls = [
        sum(lbl == c and pr == c for _, lbl, pr, _ in all_preds) / max(sum(lbl == c for _, lbl, _, _ in all_preds), 1)
        for c in classes
    ]
    return {
        "correct": int(correct),
        "total": len(all_preds),
        "loqo_accuracy_pct": round(100.0 * correct / max(len(all_preds), 1), 1),
        "loqo_balanced_accuracy_pct": round(100.0 * float(np.mean(recalls)), 1),
        "top_features": [f"{nm} ({c}/{len(quires)})" for nm, c in sorted(feat_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:6]],
    }


def run_exp11():
    print("\n=== EXP 11: SCRIBE CONFOUNDING AUDIT (LOHO & HAND 3), AFFIX DELETION & 4-TRANSCRIBER A/B ===")
    lines, tokens, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    fol_words = defaultdict(list)
    fol_p_lines = defaultdict(list)
    for t in tokens:
        fol_words[t.folio].append(t.word)
    for ln in lines:
        if ln.locus_class == "P":
            fol_p_lines[ln.folio].append([t.word for t in ln.tokens])

    # ---------- 11A: Leave-One-Hand-Out (LOHO) & Within-Hand-3 Natural Experiment ----------
    # Train ONLY on Hand 1 (Currier A) + Hand 2 (Currier B); test blind on unseen Hand 3 & Hand 5!
    h12_train, h3_test, h5_test = [], [], []
    for fol in sorted(fmeta):
        ws = fol_words[fol]
        m = fmeta[fol]
        h, lg, q = m.get("H", "?"), m.get("L", "?"), m.get("Q", "?")
        if len(ws) < 20 or lg not in ("A", "B") or q == "?":
            continue
        item = (fol, q, lg, ws)
        if h in ("1", "2"):
            h12_train.append(item)
        elif h == "3":
            h3_test.append(item)
        elif h == "5":
            h5_test.append(item)

    h3_preds, h12_feats = fit_and_predict_dlda(h12_train, h3_test, top_k=8)
    h5_preds, _ = fit_and_predict_dlda(h12_train, h5_test, top_k=8)

    h3_a_hits = sum(lbl == "A" and pr == "A" for _, lbl, pr, _ in h3_preds)
    h3_a_tot = sum(lbl == "A" for _, lbl, _, _ in h3_preds)
    h3_b_hits = sum(lbl == "B" and pr == "B" for _, lbl, pr, _ in h3_preds)
    h3_b_tot = sum(lbl == "B" for _, lbl, _, _ in h3_preds)
    h5_b_hits = sum(lbl == "B" and pr == "B" for _, lbl, pr, _ in h5_preds)

    # Controlled Natural Experiment WITHIN Hand 3 AND Starred-Paragraph Genre ($H=3, $I=S):
    # f58r & f58v ($H=3, $I=S, $L=A) vs. Quire-20 Starred Recipes ($H=3, $I=S, $L=B)!
    h3_secS_A_words, h3_secS_B_words = [], []
    h3_secS_A_lines, h3_secS_B_lines = [], []
    for fol in sorted(fmeta):
        m = fmeta[fol]
        if m.get("H") == "3" and m.get("I") == "S":
            if m.get("L") == "A":
                h3_secS_A_words.extend(fol_words[fol])
                h3_secS_A_lines.extend(fol_p_lines[fol])
            elif m.get("L") == "B":
                h3_secS_B_words.extend(fol_words[fol])
                h3_secS_B_lines.extend(fol_p_lines[fol])

    def profile_stream(ws, p_lns):
        n = max(len(ws), 1)
        edy = round(100.0 * sum(w.endswith("edy") for w in ws) / n, 2)
        qo = round(100.0 * sum(w.startswith("qo") for w in ws) / n, 2)
        ol_or = round(100.0 * sum(w.endswith(("ol", "or", "al", "ar")) for w in ws) / n, 2)
        # Cross-word (-r vs -l) -> a- inside this single scribe!
        ra, nr, la, nl = 0, 0, 0, 0
        for lws in p_lns:
            for i in range(len(lws) - 1):
                ia = 1 if lws[i + 1].startswith("a") else 0
                if lws[i].endswith("r"): ra += ia; nr += 1
                elif lws[i].endswith("l"): la += ia; nl += 1
        return {
            "n_words": len(ws),
            "edy_pct": edy,
            "qo_pct": qo,
            "ol_or_al_ar_pct": ol_or,
            "r_to_a_pct": round(100.0 * ra / max(nr, 1), 2),
            "l_to_a_pct": round(100.0 * la / max(nl, 1), 2),
        }

    prof_h3_A = profile_stream(h3_secS_A_words, h3_secS_A_lines)
    prof_h3_B = profile_stream(h3_secS_B_words, h3_secS_B_lines)

    res_11a = {
        "n_train_hand1_hand2_folios": len(h12_train),
        "blind_test_unseen_hand3": {
            "total_folios": len(h3_preds),
            "correct": int(h3_a_hits + h3_b_hits),
            "accuracy_pct": round(100.0 * (h3_a_hits + h3_b_hits) / len(h3_preds), 1),
            "currier_A_folios_in_hand3": f"{h3_a_hits}/{h3_a_tot} (f58r, f58v)",
            "currier_B_folios_in_hand3": f"{h3_b_hits}/{h3_b_tot}",
            "f58r_f58v_predictions": [p for p in h3_preds if p[0] in ("f58r", "f58v")],
        },
        "blind_test_unseen_hand5": {
            "total_folios": len(h5_preds),
            "correct": int(h5_b_hits),
            "accuracy_pct": round(100.0 * h5_b_hits / max(len(h5_preds), 1), 1),
        },
        "within_hand3_same_genre_secS_natural_experiment": {
            "Hand3_SecS_CurrierA_f58r_f58v": prof_h3_A,
            "Hand3_SecS_CurrierB_Quire20": prof_h3_B,
        },
    }
    print(
        f"  [11A] Leave-One-Hand-Out (Train Hand 1+2 only -> Test Unseen Hand 3 & Hand 5): "
        f"Hand 3={h3_a_hits + h3_b_hits}/{len(h3_preds)} ({res_11a['blind_test_unseen_hand3']['accuracy_pct']}%; "
        f"Hand-3 Currier-A f58r/f58v={h3_a_hits}/{h3_a_tot}, Hand-3 Currier-B={h3_b_hits}/{h3_b_tot}) | "
        f"Hand 5={h5_b_hits}/{len(h5_preds)} ({res_11a['blind_test_unseen_hand5']['accuracy_pct']}%)"
    )
    print(
        f"  [11A] Within-Hand-3 Controlled Genre ($H=3, $I=S): "
        f"f58r/v(A): -edy={prof_h3_A['edy_pct']}%, qo-={prof_h3_A['qo_pct']}% vs "
        f"Quire20(B): -edy={prof_h3_B['edy_pct']}%, qo-={prof_h3_B['qo_pct']}%"
    )

    # ---------- 11B: Progressive `-edy` / `-dy` / `qo-` Deletion Ablation & Within-B Scribe Test ----------
    all_ab = []
    for fol in sorted(fmeta):
        ws = fol_words[fol]
        m = fmeta[fol]
        if len(ws) >= 20 and m.get("L") in ("A", "B") and m.get("Q", "?") != "?":
            all_ab.append((fol, m["Q"], m["L"], ws, m.get("H", "?"), m.get("I", "?")))

    deletion_results = {}
    for cond_name, pred_fn in (
        ("Full_Vocabulary", lambda w: True),
        ("No_edy_Words_Deleted", lambda w: "edy" not in w),
        ("No_dy_And_No_qo_Words_Deleted", lambda w: ("dy" not in w) and ("qo" not in w)),
        ("No_dy_No_qo_No_ol_No_or_Deleted", lambda w: all(sub not in w for sub in ("dy", "qo", "ol", "or"))),
    ):
        filtered = [(f, q, lg, [w for w in ws if pred_fn(w)]) for f, q, lg, ws, _, _ in all_ab]
        filtered = [it for it in filtered if len(it[3]) >= 10]
        loqo_r = run_loqo_binary(filtered, top_k=8)
        # Also test LOHO on Hand 3 under this exact word-deletion filter!
        tr_f = [(f, q, lg, [w for w in ws if pred_fn(w)]) for f, q, lg, ws, h, _ in all_ab if h in ("1", "2")]
        te_f = [(f, q, lg, [w for w in ws if pred_fn(w)]) for f, q, lg, ws, h, _ in all_ab if h == "3"]
        tr_f = [it for it in tr_f if len(it[3]) >= 10]
        te_f = [it for it in te_f if len(it[3]) >= 10]
        h3_p, _ = fit_and_predict_dlda(tr_f, te_f, top_k=8)
        h3_acc = round(100.0 * sum(l == p for _, l, p, _ in h3_p) / len(h3_p), 1)
        h3_a_ok = sum(l == "A" and p == "A" for _, l, p, _ in h3_p)
        deletion_results[cond_name] = {
            "n_folios": len(filtered),
            "loqo_accuracy_pct": loqo_r["loqo_accuracy_pct"],
            "loqo_balanced_accuracy_pct": loqo_r["loqo_balanced_accuracy_pct"],
            "loho_hand3_accuracy_pct": h3_acc,
            "loho_hand3_currierA_f58_hits": f"{h3_a_ok}/2",
            "top_surviving_features": loqo_r["top_features"][:4],
        }
        print(
            f"  [11B] Deletion Audit ({cond_name:33s}): "
            f"LOQO={loqo_r['loqo_accuracy_pct']:5.1f}% (bal={loqo_r['loqo_balanced_accuracy_pct']:5.1f}%) | "
            f"Unseen Hand-3={h3_acc:5.1f}% (f58r/v={h3_a_ok}/2)"
        )

    # Within-Currier-B Scribe Classification: Hand 2 vs. Hand 3 (holding $L=B strictly constant!)
    within_b_h23 = [(f, q, f"Hand_{h}", ws) for f, q, lg, ws, h, _ in all_ab if lg == "B" and h in ("2", "3")]
    within_b_herbal_h23 = [(f, q, f"Hand_{h}", ws) for f, q, lg, ws, h, sec in all_ab if lg == "B" and sec == "H" and h in ("2", "3")]
    scribe_within_b = {
        "All_CurrierB_Hand2_vs_Hand3_LOQO": run_loqo_binary(within_b_h23, top_k=8),
        "HerbalOnly_CurrierB_Hand2_vs_Hand3_LOQO": run_loqo_binary(within_b_herbal_h23, top_k=8),
    }
    print(
        f"  [11B] Within-Currier-B Scribe LOQO (Hand 2 vs Hand 3, $L=B fixed): "
        f"All-B={scribe_within_b['All_CurrierB_Hand2_vs_Hand3_LOQO']['loqo_accuracy_pct']}% (bal={scribe_within_b['All_CurrierB_Hand2_vs_Hand3_LOQO']['loqo_balanced_accuracy_pct']}%) | "
        f"Herbal-B Only={scribe_within_b['HerbalOnly_CurrierB_Hand2_vs_Hand3_LOQO']['loqo_accuracy_pct']}% (bal={scribe_within_b['HerbalOnly_CurrierB_Hand2_vs_Hand3_LOQO']['loqo_balanced_accuracy_pct']}%)"
    )

    # ---------- 11C: Multi-Transcriber Currier A/B LOQO & Hand-3 LOHO Replication (ZL, IT, FG, CD) ----------
    trans_ab = {}
    for tname, spec in ALPHABET_SPECS.items():
        raw_p = parse_generic_ivtff_p_lines(ROOT / spec["file"])
        fw = defaultdict(list)
        for fol, ws in raw_p:
            fw[fol].extend([w.lower() if spec["case"] == "lower" else w.upper() for w in ws])
        t_items = []
        t_h12, t_h3 = [], []
        for fol, ws in sorted(fw.items()):
            m = fmeta.get(fol, {})
            lg, q, h = m.get("L", "?"), m.get("Q", "?"), m.get("H", "?")
            if len(ws) >= 20 and lg in ("A", "B") and q != "?":
                it = (fol, q, lg, ws)
                t_items.append(it)
                if h in ("1", "2"): t_h12.append(it)
                elif h == "3": t_h3.append(it)
        loqo_t = run_loqo_binary(t_items, top_k=8)
        if len(t_h3) >= 5 and len({x[2] for x in t_h12}) == 2:
            p3, _ = fit_and_predict_dlda(t_h12, t_h3, top_k=8)
            h3_acc = round(100.0 * sum(l == p for _, l, p, _ in p3) / len(p3), 1)
        else:
            h3_acc = None
        trans_ab[tname] = {
            "n_folios": len(t_items),
            "loqo_accuracy_pct": loqo_t["loqo_accuracy_pct"],
            "loqo_balanced_accuracy_pct": loqo_t["loqo_balanced_accuracy_pct"],
            "loho_hand3_accuracy_pct": h3_acc,
            "top_native_features": loqo_t["top_features"][:5],
        }
        print(
            f"  [11C] {tname:18s} (n={len(t_items):3d}): Currier A/B LOQO={loqo_t['loqo_accuracy_pct']:5.1f}% "
            f"(bal={loqo_t['loqo_balanced_accuracy_pct']:5.1f}%, Hand-3 LOHO={h3_acc}%) | Top={loqo_t['top_features'][:3]}"
        )

    out = {
        "11A_leave_one_hand_out_and_hand3_experiment": res_11a,
        "11B_progressive_affix_deletion_audit": deletion_results,
        "11B_within_currier_b_scribe_classification": scribe_within_b,
        "11C_four_transcriber_currier_ab_replication": trans_ab,
    }
    (ROOT / "results/exp11_scribe_confounding_and_ab_robustness.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp11()
