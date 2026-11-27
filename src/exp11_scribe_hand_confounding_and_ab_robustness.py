#!/usr/bin/env python3
"""
Experiment 11: Scribe/Hand Confounding Audit (Leave-One-Hand-Out & Within-Hand-3 `@P`
Comparison), Progressive `-edy/-dy/qo-` Deletion Ablation, Within-Dialect Scribe Separation,
and Multi-Transcriber Currier A/B Replication.

Note on Paleographic Attribution Scope:
  `$H` hand labels in `ZL3b-n.txt` reflect scholarly paleographic attributions (Currier / D'Imperio;
  cf. Davis 2020) rather than ground-truth authorship, and `Hand 3`'s Currier-A sample consists of
  only 2 folios (`f58r`, `f58v`). Results are therefore reported both at the individual-folio level
  (`f58r`, `f58v`) and against the full per-folio distribution (median, IQR, min–max) of `Hand 3`'s
  Quire-20 `@P` folios, using `@P` paragraph tokens uniformly across all metrics.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp5_transcriber_robustness import ALPHABET_SPECS, parse_generic_ivtff_p_lines
from exp7_nested_cv_and_quire_generalization import build_unlabeled_affix_bank, featurize_words


def fit_and_predict_dlda(train_items, test_items, top_k=8):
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
        if len({it[2] for it in tr}) < 2:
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


def profile_p_lines(p_lns):
    """Computes ALL lexical and transition metrics strictly on the exact same `@P` paragraph lines."""
    ws = [w for lws in p_lns for w in lws]
    n = max(len(ws), 1)
    ra, nr, la, nl = 0, 0, 0, 0
    for lws in p_lns:
        for i in range(len(lws) - 1):
            ia = 1 if lws[i + 1].startswith("a") else 0
            if lws[i].endswith("r"): ra += ia; nr += 1
            elif lws[i].endswith("l"): la += ia; nl += 1
    return {
        "n_p_words": len(ws),
        "edy_pct": round(100.0 * sum(w.endswith("edy") for w in ws) / n, 2),
        "qo_pct": round(100.0 * sum(w.startswith("qo") for w in ws) / n, 2),
        "ol_or_al_ar_pct": round(100.0 * sum(w.endswith(("ol", "or", "al", "ar")) for w in ws) / n, 2),
        "r_to_a_pct": round(100.0 * ra / max(nr, 1), 2),
        "l_to_a_pct": round(100.0 * la / max(nl, 1), 2),
    }


def summarize_folio_distribution(profiles):
    out = {}
    for key in ("edy_pct", "qo_pct", "ol_or_al_ar_pct", "r_to_a_pct", "l_to_a_pct"):
        arr = np.array([p[key] for p in profiles], dtype=np.float64)
        out[key] = {
            "median": round(float(np.median(arr)), 2),
            "iqr_25_75": [round(float(np.percentile(arr, 25)), 2), round(float(np.percentile(arr, 75)), 2)],
            "min_max": [round(float(arr.min()), 2), round(float(arr.max()), 2)],
        }
    return out


def run_exp11():
    print("\n=== EXP 11: SCRIBE CONFOUNDING AUDIT (LOHO & @P-ALIGNED HAND 3), AFFIX DELETION & 4-TRANSCRIBER A/B ===")
    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Strictly use `@P` paragraph lines/tokens across all Exp 11 analyses for uniform alignment!
    fol_p_lines = defaultdict(list)
    fol_p_words = defaultdict(list)
    for ln in lines:
        if ln.locus_class == "P":
            lws = [t.word for t in ln.tokens]
            fol_p_lines[ln.folio].append(lws)
            fol_p_words[ln.folio].extend(lws)

    # ---------- 11A: Leave-One-Hand-Out (LOHO) & `@P`-Aligned Within-Hand-3 Comparison ----------
    h12_train, h3_test, h5_test = [], [], []
    for fol in sorted(fmeta):
        ws = fol_p_words[fol]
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

    h3_preds, _ = fit_and_predict_dlda(h12_train, h3_test, top_k=8)
    h5_preds, _ = fit_and_predict_dlda(h12_train, h5_test, top_k=8)

    h3_a_hits = sum(lbl == "A" and pr == "A" for _, lbl, pr, _ in h3_preds)
    h3_a_tot = sum(lbl == "A" for _, lbl, _, _ in h3_preds)
    h3_b_hits = sum(lbl == "B" and pr == "B" for _, lbl, pr, _ in h3_preds)
    h3_b_tot = sum(lbl == "B" for _, lbl, _, _ in h3_preds)
    h5_b_hits = sum(lbl == "B" and pr == "B" for _, lbl, pr, _ in h5_preds)

    # Uniform `@P`-only comparison within Hand 3 & Starred-Paragraph Genre ($H=3, $I=S):
    # Individual profiles for f58r and f58v vs. per-folio distribution across all Quire-20 $H=3,$I=S,$L=B folios!
    h3_secS_A_by_fol = {}
    h3_secS_B_fol_profiles = []
    h3_secS_A_all_lines, h3_secS_B_all_lines = [], []
    for fol in sorted(fmeta):
        m = fmeta[fol]
        if m.get("H") == "3" and m.get("I") == "S" and len(fol_p_words[fol]) >= 20:
            prof = profile_p_lines(fol_p_lines[fol])
            if m.get("L") == "A":
                h3_secS_A_by_fol[fol] = prof
                h3_secS_A_all_lines.extend(fol_p_lines[fol])
            elif m.get("L") == "B":
                h3_secS_B_fol_profiles.append(prof)
                h3_secS_B_all_lines.extend(fol_p_lines[fol])

    prof_h3_A_pooled = profile_p_lines(h3_secS_A_all_lines)
    prof_h3_B_pooled = profile_p_lines(h3_secS_B_all_lines)
    prof_h3_B_fol_dist = summarize_folio_distribution(h3_secS_B_fol_profiles)

    res_11a = {
        "token_scope": "Strictly `@P` paragraph tokens across all metrics",
        "paleographic_caveat": "`$H` labels reflect Currier/D'Imperio scholarly hand attributions; Hand-3 Currier-A comprises n=2 folios (f58r, f58v).",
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
        "within_hand3_same_genre_secS_p_only_comparison": {
            "Hand3_SecS_CurrierA_individual_folios": h3_secS_A_by_fol,
            "Hand3_SecS_CurrierA_pooled": prof_h3_A_pooled,
            "Hand3_SecS_CurrierB_n_folios": len(h3_secS_B_fol_profiles),
            "Hand3_SecS_CurrierB_per_folio_distribution": prof_h3_B_fol_dist,
            "Hand3_SecS_CurrierB_pooled": prof_h3_B_pooled,
        },
    }
    print(
        f"  [11A] Leave-One-Hand-Out (@P-only, Train Hand 1+2 -> Test Hand 3 & 5): "
        f"Hand 3={h3_a_hits + h3_b_hits}/{len(h3_preds)} ({res_11a['blind_test_unseen_hand3']['accuracy_pct']}%; "
        f"f58r/v={h3_a_hits}/{h3_a_tot}, B={h3_b_hits}/{h3_b_tot}) | Hand 5={h5_b_hits}/{len(h5_preds)} ({res_11a['blind_test_unseen_hand5']['accuracy_pct']}%)"
    )
    print(
        f"  [11A] Within-Hand-3 @P-Only ($H=3, $I=S): "
        f"f58r -edy={h3_secS_A_by_fol['f58r']['edy_pct']}%, f58v -edy={h3_secS_A_by_fol['f58v']['edy_pct']}% vs "
        f"Quire20 B ({len(h3_secS_B_fol_profiles)} fols) median={prof_h3_B_fol_dist['edy_pct']['median']}% "
        f"(min-max {prof_h3_B_fol_dist['edy_pct']['min_max']})"
    )

    # ---------- 11B: Progressive `-edy` / `-dy` / `qo-` Deletion Ablation & Within-B Scribe Test ----------
    all_ab = []
    for fol in sorted(fmeta):
        ws = fol_p_words[fol]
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

    within_b_h23 = [(f, q, f"Hand_{h}", ws) for f, q, lg, ws, h, _ in all_ab if lg == "B" and h in ("2", "3")]
    within_b_herbal_h23 = [(f, q, f"Hand_{h}", ws) for f, q, lg, ws, h, sec in all_ab if lg == "B" and sec == "H" and h in ("2", "3")]
    scribe_within_b = {
        "All_CurrierB_Hand2_vs_Hand3_LOQO": run_loqo_binary(within_b_h23, top_k=8),
        "HerbalOnly_CurrierB_Hand2_vs_Hand3_LOQO": run_loqo_binary(within_b_herbal_h23, top_k=8),
    }

    # ---------- 11C: Multi-Transcriber Currier A/B LOQO & Hand-3 LOHO Replication (ZL, IT, FG, CD) ----------
    trans_ab = {}
    for tname, spec in ALPHABET_SPECS.items():
        raw_p = parse_generic_ivtff_p_lines(ROOT / spec["file"])
        fw = defaultdict(list)
        for fol, ws in raw_p:
            fw[fol].extend([w.lower() if spec["case"] == "lower" else w.upper() for w in ws])
        t_items, t_h12, t_h3 = [], [], []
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
