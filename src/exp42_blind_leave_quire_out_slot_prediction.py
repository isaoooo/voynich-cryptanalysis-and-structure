#!/usr/bin/env python3
"""
Experiment 42: Strict Out-of-Sample Leave-One-Quire-Out (LOQO) Blind Structural
Prediction & Four-Transcriber (`ZL, IT, FG, CD`) Generalization Audit.

Directly addresses Reviewer AI1's #1 methodological priority:
  - Fitting a 13-gate generative model on MS 408 proves constructive sufficiency, but true
    predictive power requires holding out **entire unseen quires (`$Q`)** during all parameter
    and vocabulary learning, then predicting the internal structure of unseen folios (and
    recording both successes and failures transparently!).

Evaluates four strictly out-of-sample Leave-One-Quire-Out (`LOQO`) blind prediction tasks:
  42A. **Unseen-Quire 5-Slot Root-Class Distribution & Token Slot Log-Loss Gain**:
       Learns unsupervised `(root, suffix)` splits, `k = 5` root-paradigm classes, and the
       `P(Slot | RootClass, Dialect)` slot model STRICTLY on `N - 1` training quires; predicts
       the 5-slot enrichment matrix and per-token slot log-likelihood on the held-out quire
       (reporting exact successes AND any quires where prediction fails!).
  42B. **Unseen-Quire Boundary Marker Localization (`p/f` Paragraph-Start & `-m` Line-Final)**:
       Out-of-sample AUROC and log-likelihood gain (bits/token) for predicting *which token
       positions* carry initial `p/f` gallows and terminal `-m` on unseen quires.
  42C. **Unseen-Quire Supra-Domino 2-Word Idiom Generalization**:
       Identifies top recurring non-identical 2-word collocations ONLY on training quires and
       tests whether those exact phrases recur intact within lines (vs. across mid-paragraph
       line wraps) on unseen held-out quires!
  42D. **Four-Transcriber Out-of-Sample Replication (`ZL`, Takahashi `IT`, Friedman `FG`, Currier `CD`)**:
       Re-runs the exact Leave-One-Quire-Out 5-slot morphological prediction test across all
       four independent transcriptions (including non-EVA FSG and Currier alphabets!).
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp35_root_classes_syntax_and_directional_arrow import split_roots_and_cluster_paradigms


def compute_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Fast tie-aware AUROC via rank sum."""
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Vectorized Mann-Whitney U via sorted searchsorted
    neg_sorted = np.sort(neg)
    gt = np.searchsorted(neg_sorted, pos, side="left")
    ge = np.searchsorted(neg_sorted, pos, side="right")
    wins = float(np.sum(gt) + 0.5 * np.sum(ge - gt))
    return wins / (len(pos) * len(neg))


def parse_transcription_with_zl_quires(rel_path: str, zl_fmeta: dict) -> list[tuple[str, str, str, bool, list[str]]]:
    """
    Parses `@P` lines from any IVTFF transcription (`ZL, IT, FG, CD`), attaching archival
    quire `$Q` and Currier `$L` metadata by folio ID so LOQO splits are identical!
    Returns list of `(folio, quire, dialect, is_para_start_line, words)`.
    """
    line_re = re.compile(r"^<(f\d+[rv]\d?)\.([^,>]+),([^>]+)>\s*(.*)$")
    out = []
    for raw in (ROOT / rel_path).read_text(encoding="utf-8", errors="replace").splitlines():
        if not raw or raw.startswith("#"):
            continue
        m = line_re.match(raw)
        if not m:
            continue
        fol, _, ltag, body = m.groups()
        core = re.sub(r"^[@+*=~&]+", "", ltag)
        if not core.startswith("P"):
            continue
        is_pstart = ltag.startswith("@") or ltag.startswith("*") or ("<%>" in body)
        s = re.sub(r"<!.*?>", "", body)
        s = re.sub(r"<[^>]*>", " ", s)
        s = re.sub(r"@\d+;", "?", s)
        s = re.sub(r"\[([^\]]+)\]", lambda x: x.group(1).split(":")[0], s)
        s = s.replace("{", "").replace("}", "").replace("'", "")
        toks = []
        for p in re.split(r"[.,\s]+", s.strip()):
            cleaned = re.sub(r"[^A-Za-z0-9?]", "", p)
            if cleaned and "?" not in cleaned:
                toks.append(cleaned)
        if len(toks) >= 6:
            m_f = zl_fmeta.get(fol, {})
            q = m_f.get("Q", "?")
            lg = m_f.get("L", "?")
            if q != "?":
                out.append((fol, q, lg, is_pstart, toks))
    return out


def evaluate_loqo_slot_prediction(parsed_lines: list[tuple[str, str, str, bool, list[str]]], seed=42) -> dict:
    """
    Strict Leave-One-Quire-Out (`LOQO`) blind 5-slot morphological prediction:
      - Holds out every quire `Q` with `>= 40` lines (`len >= 6`).
      - Fits `(root, suffix)` splitter, `k = 5` root classes, and `(5 slots x 6 classes)` conditional
        probabilities `P(Class | Slot)` ONLY on training quires!
      - Evaluates on held-out quire `Q`:
          1. Per-token log-likelihood gain `log2 P_train(Class | Slot) - log2 P_train(Class)` (bits/token)
          2. Pearson `r` between training 5x5 slot-enrichment matrix and held-out quire's 5x5 matrix!
    """
    by_q = defaultdict(list)
    for item in parsed_lines:
        by_q[item[1]].append(item)
    eval_quires = sorted([q for q, items in by_q.items() if len(items) >= 40])

    quire_reports = []
    all_gains = []
    all_corrs = []

    for qi, q_hold in enumerate(eval_quires):
        train_lns = [(fol, ws) for q, items in by_q.items() if q != q_hold for fol, _, _, _, ws in items]
        test_lns = by_q[q_hold]

        word_to_rs, root_to_cls, _ = split_roots_and_cluster_paradigms(train_lns, k_classes=5, seed=seed + qi)
        Kc = 6

        def map_cls_train_only(w: str) -> int:
            if w in word_to_rs:
                rt = word_to_rs[w][0]
                return root_to_cls.get(rt, 5)
            # For unseen words on held-out quire: try longest suffix known in `word_to_rs` whose root is in `root_to_cls`!
            for k in (3, 2, 1):
                if len(w) >= k + 2 and w[:-k] in root_to_cls:
                    return root_to_cls[w[:-k]]
            return root_to_cls.get(w, 5)

        def slot_idx(pos: int, L: int) -> int:
            if pos == 0:
                return 0
            if pos == L - 1:
                return 4
            j = pos - 1
            Li = L - 2
            return 1 if j < Li / 3.0 else (2 if j < 2.0 * Li / 3.0 else 3)

        M_tr = np.zeros((5, Kc), dtype=np.float64)
        for _, ws in train_lns:
            L = len(ws)
            for pos, w in enumerate(ws):
                M_tr[slot_idx(pos, L), map_cls_train_only(w)] += 1.0

        p_cls_given_slot = (M_tr + 1.0) / (M_tr.sum(axis=1, keepdims=True) + Kc)
        p_cls_marg = (M_tr.sum(axis=0) + 1.0) / (M_tr.sum() + Kc)

        # Evaluate on unseen held-out quire `q_hold`!
        M_te = np.zeros((5, Kc), dtype=np.float64)
        ll_gain_sum = 0.0
        n_te_toks = 0
        for _, _, _, _, ws in test_lns:
            L = len(ws)
            for pos, w in enumerate(ws):
                sl = slot_idx(pos, L)
                cl = map_cls_train_only(w)
                M_te[sl, cl] += 1.0
                ll_gain_sum += math.log2(p_cls_given_slot[sl, cl] / p_cls_marg[cl])
                n_te_toks += 1

        gain_bpt = ll_gain_sum / max(n_te_toks, 1)

        # 5x5 slot log-enrichment correlation (excluding unassigned bin 5)
        def enrich_5x5(M56):
            sub = M56[:, :5] + 0.5
            rp = sub / sub.sum(axis=1, keepdims=True)
            cp = sub.sum(axis=0, keepdims=True) / sub.sum()
            return np.log2(rp / np.maximum(cp, 1e-9))

        r_mat = float(np.corrcoef(enrich_5x5(M_tr).ravel(), enrich_5x5(M_te).ravel())[0, 1])
        all_gains.append(gain_bpt)
        all_corrs.append(r_mat)
        quire_reports.append({
            "heldout_quire": q_hold,
            "n_lines": len(test_lns),
            "n_tokens": n_te_toks,
            "out_of_sample_slot_ll_gain_bits_per_tok": round(gain_bpt, 5),
            "predicted_vs_observed_5x5_template_r": round(r_mat, 4),
            "prediction_succeeded": bool(gain_bpt > 0 and r_mat > 0.25),
        })

    n_succ = sum(1 for d in quire_reports if d["prediction_succeeded"])
    _, p_wilc = wilcoxon(all_gains) if len(all_gains) >= 6 else (0.0, 1.0)
    return {
        "n_evaluated_quires": len(quire_reports),
        "n_quires_succeeded": n_succ,
        "mean_oos_ll_gain_bits_per_tok": round(float(np.mean(all_gains)), 5),
        "wilcoxon_p_ll_gain_gt_0": float(p_wilc),
        "mean_predicted_vs_obs_template_r": round(float(np.mean(all_corrs)), 4),
        "per_quire_breakdown": quire_reports,
    }


def run_exp42():
    print("\n=== EXP 42: LEAVE-ONE-QUIRE-OUT (LOQO) BLIND PREDICTION & 4-TRANSCRIBER GENERALIZATION ===")
    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    p_lines = [ln for ln in lines if ln.locus_class == "P" and len(ln.tokens) >= 1 and ln.quire != "?"]

    # ---------- 42A & 42D: 4-Transcriber LOQO Blind 5-Slot Prediction ----------
    trans_files = {
        "ZL_Zandbergen_EVA": "data/ZL3b-n.txt",
        "IT_Takahashi_EVA": "data/transcriptions/IT2a-n.txt",
        "FG_Friedman_FSG": "data/transcriptions/FG2a-n.txt",
        "CD_Currier_1970s": "data/transcriptions/CD2a-n.txt",
    }
    trans_loqo = {}
    for idx, (tname, relp) in enumerate(trans_files.items()):
        plns = parse_transcription_with_zl_quires(relp, fmeta)
        res = evaluate_loqo_slot_prediction(plns, seed=420 + idx * 20)
        trans_loqo[tname] = res
        print(
            f"  [42A/D] {tname:20s} | LOQO Quires Succeeded: {res['n_quires_succeeded']}/{res['n_evaluated_quires']} | "
            f"Mean Template r = +{res['mean_predicted_vs_obs_template_r']:.3f} | "
            f"OOS Gain = +{res['mean_oos_ll_gain_bits_per_tok']:.5f} b/tok (Wilcoxon p={res['wilcoxon_p_ll_gain_gt_0']:.4e})"
        )

    # Highlight honest failures / weakest quires in ZL!
    zl_sorted_q = sorted(trans_loqo["ZL_Zandbergen_EVA"]["per_quire_breakdown"], key=lambda d: d["predicted_vs_observed_5x5_template_r"])
    print(f"          Weakest/Failed Quires in ZL: {zl_sorted_q[:3]}")

    # ---------- 42B: LOQO Boundary Marker Localization (`p/f` & `-m`) ----------
    by_q_all = defaultdict(list)
    for ln in p_lines:
        by_q_all[ln.quire].append(ln)

    y_pf, s_pf = [], []
    y_m, s_m = [], []
    ll_pf_gain = ll_m_gain = 0.0
    n_tot_b = 0

    for q_hold, test_lns in sorted(by_q_all.items()):
        train_lns = [ln for q, lns in by_q_all.items() if q != q_hold for ln in lns]
        # 4 positional buckets: 0 = (Line 1, pos 0), 1 = (Line 2+, pos 0), 2 = Interior, 3 = Line-Final (pos == L-1, L>=2)
        pf_cnt = np.zeros(4, dtype=np.float64)
        m_cnt = np.zeros(4, dtype=np.float64)
        tot_cnt = np.zeros(4, dtype=np.float64)
        for ln in train_lns:
            ws = [t.word for t in ln.tokens]
            L = len(ws)
            for idx, w in enumerate(ws):
                b = 0 if (ln.is_para_start_line and idx == 0) else (1 if idx == 0 else (3 if idx == L - 1 else 2))
                tot_cnt[b] += 1.0
                if w[0] in ("p", "f"):
                    pf_cnt[b] += 1.0
                if w.endswith("m"):
                    m_cnt[b] += 1.0
        p_pf_slot = (pf_cnt + 1.0) / (tot_cnt + 2.0)
        p_pf_base = (pf_cnt.sum() + 1.0) / (tot_cnt.sum() + 2.0)
        p_m_slot = (m_cnt + 1.0) / (tot_cnt + 2.0)
        p_m_base = (m_cnt.sum() + 1.0) / (tot_cnt.sum() + 2.0)

        for ln in test_lns:
            ws = [t.word for t in ln.tokens]
            L = len(ws)
            for idx, w in enumerate(ws):
                b = 0 if (ln.is_para_start_line and idx == 0) else (1 if idx == 0 else (3 if idx == L - 1 else 2))
                ispf = 1 if w[0] in ("p", "f") else 0
                ism = 1 if w.endswith("m") else 0
                y_pf.append(ispf); s_pf.append(p_pf_slot[b])
                y_m.append(ism); s_m.append(p_m_slot[b])
                ps_pf, pb_pf = (p_pf_slot[b] if ispf else 1.0 - p_pf_slot[b]), (p_pf_base if ispf else 1.0 - p_pf_base)
                ps_m, pb_m = (p_m_slot[b] if ism else 1.0 - p_m_slot[b]), (p_m_base if ism else 1.0 - p_m_base)
                ll_pf_gain += math.log2(ps_pf / pb_pf)
                ll_m_gain += math.log2(ps_m / pb_m)
                n_tot_b += 1

    auroc_pf = compute_auroc(np.array(y_pf), np.array(s_pf))
    auroc_m = compute_auroc(np.array(y_m), np.array(s_m))
    print(
        f"  [42B] LOQO Boundary Marker Prediction (n={n_tot_b} unseen tokens): "
        f"Initial p/f AUROC={auroc_pf:.4f} (+{ll_pf_gain/n_tot_b:.4f} b/tok) | "
        f"Line-Final -m AUROC={auroc_m:.4f} (+{ll_m_gain/n_tot_b:.4f} b/tok)"
    )

    # ---------- 42C: LOQO Unseen-Quire 2-Word Idiom Generalization & Line-Wrap Avoidance ----------
    oos_in_hits = oos_in_tot = 0
    oos_wr_hits = oos_wr_tot = 0
    for q_hold, test_lns in sorted(by_q_all.items()):
        train_lns = [ln for q, lns in by_q_all.items() if q != q_hold for ln in lns]
        tr_bg = Counter()
        for ln in train_lns:
            ws = [t.word for t in ln.tokens]
            for j in range(len(ws) - 1):
                if ws[j] != ws[j + 1]:
                    tr_bg[(ws[j], ws[j + 1])] += 1
        known_idioms = {bg for bg, c in tr_bg.items() if c >= 4}

        for i, ln in enumerate(test_lns):
            ws = [t.word for t in ln.tokens]
            for j in range(len(ws) - 1):
                if ws[j] != ws[j + 1]:
                    oos_in_tot += 1
                    if (ws[j], ws[j + 1]) in known_idioms:
                        oos_in_hits += 1
            if i + 1 < len(test_lns):
                nxt = test_lns[i + 1]
                if nxt.folio == ln.folio and not ln.is_para_end_line and not nxt.is_para_start_line:
                    if ws[-1] != nxt.tokens[0].word:
                        oos_wr_tot += 1
                        if (ws[-1], nxt.tokens[0].word) in known_idioms:
                            oos_wr_hits += 1

    _, p_oos_idiom = fisher_exact([[oos_in_hits, oos_in_tot - oos_in_hits], [oos_wr_hits, oos_wr_tot - oos_wr_hits]])
    print(
        f"  [42C] LOQO Unseen-Quire Idiom Generalization: Train-Learned >=4x Collocations appear "
        f"{100*oos_in_hits/oos_in_tot:.2f}% within unseen lines vs {100*oos_wr_hits/oos_wr_tot:.2f}% across wraps (Fisher p={p_oos_idiom:.4e})"
    )

    out = {
        "42A_and_42D_four_transcriber_loqo_slot_prediction": trans_loqo,
        "42B_loqo_boundary_marker_prediction": {
            "n_tokens": n_tot_b,
            "initial_pf_gallows_auroc": round(auroc_pf, 4),
            "initial_pf_ll_gain_bits_per_tok": round(ll_pf_gain / max(n_tot_b, 1), 5),
            "terminal_m_auroc": round(auroc_m, 4),
            "terminal_m_ll_gain_bits_per_tok": round(ll_m_gain / max(n_tot_b, 1), 5),
        },
        "42C_loqo_unseen_quire_idiom_generalization": {
            "within_line_oos_hit_pct": round(100.0 * oos_in_hits / max(oos_in_tot, 1), 3),
            "line_wrap_oos_hit_pct": round(100.0 * oos_wr_hits / max(oos_wr_tot, 1), 3),
            "within_line_hits": oos_in_hits,
            "line_wrap_hits": oos_wr_hits,
            "fisher_p": float(p_oos_idiom),
        },
    }
    (ROOT / "results/exp42_loqo_blind_prediction.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp42()
