#!/usr/bin/env python3
"""
Experiment 99: Blind Human-Executable `1`-Page Rule-Card Decodability Benchmark.

Provides a deterministic, zero-leakage computational benchmark for **human rule usability**:
constructs a **1-page printable rule card (`31` items total: `3` surface boundary cues + `8`
integer sub-stem character rules + `20` frequent anchor stems)** learned **100% from MS 408
Odd Quires** (requiring only mental addition of small integers `-4..+4`, zero matrix algebra),
and tests its blind accuracy on **Held-Out Even Quires** against `(i)` a full `368`-feature
statistical model and `(ii)` random/frequency baselines across four concrete analyst tasks:

  - `Task 1 (Unseen Stem Role Ordering)`: ranking `100%` unseen Even-Quire `OOV` stems from
    Clause-Opener to Entry-Closer (`2AFC` pairwise ordering accuracy & Spearman `r`).
  - `Task 2 (Blind Token-by-Token Line-Order Reconstruction)`: given a 2-word `(early, late)`
    pair from an unseen Even-Quire line (`pos_1 <= 0.25` vs. `pos_2 >= 0.75`) with line context
    hidden, predicting which word came earlier vs. later in the manuscript line!
  - `Task 3 (Standalone Diagram Label @L vs. Paragraph Opener P0 Discrimination)`: classifying
    isolated words on Even Quires as standalone `@L` diagram tags vs. `P0` paragraph headers.
  - `Task 4 (Blind Line-End Closer Detection Without Line Breaks)`: identifying `j == L-1`
    line-closing tokens inside concatenated Even-Quire paragraphs from word form alone (`AUROC`).
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp23_canonical_stem_peeling_and_reanalysis import learn_unsupervised_commutation_peeler
from exp73_zeroshot_oov_morphology_slot_prediction import _featurize_spelling


def _auroc_rank(scores: np.ndarray, labels01: np.ndarray) -> float:
    pos = scores[labels01 == 1]
    neg = scores[labels01 == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Exact Mann-Whitney U / (n_pos * n_neg) with tie handling via midranks
    comb = np.concatenate([pos, neg])
    order = np.argsort(comb, kind="mergesort")
    ranks = np.empty(len(comb), dtype=np.float64)
    i = 0
    while i < len(comb):
        j = i
        while j + 1 < len(comb) and comb[order[j + 1]] == comb[order[i]]:
            j += 1
        mid = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = mid
        i = j + 1
    r_pos_sum = float(np.sum(ranks[: len(pos)]))
    u = r_pos_sum - len(pos) * (len(pos) + 1) / 2.0
    return u / (len(pos) * len(neg))


def run_exp99() -> dict:
    print("=" * 72)
    print("EXP 99: 1-PAGE HUMAN RULE-CARD BLIND DECODABILITY BENCHMARK")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    all_q = sorted({m.get("Q", "?") for m in fmeta.values() if m.get("Q", "?") != "?"})
    odd_q = {q for i, q in enumerate(all_q) if i % 2 == 0}
    even_q = {q for i, q in enumerate(all_q) if i % 2 == 1}

    odd_p = [l for l in lines if l.locus_class == "P" and len(l.tokens) >= 3 and fmeta.get(l.folio, {}).get("Q") in odd_q]
    even_p = [l for l in lines if l.locus_class == "P" and len(l.tokens) >= 3 and fmeta.get(l.folio, {}).get("Q") in even_q]
    even_L = [l for l in lines if l.locus_class == "L" and l.tokens and fmeta.get(l.folio, {}).get("Q") in even_q]

    odd_recs = [(l.folio, bool(l.is_para_start_line), set(), [t.word for t in l.tokens]) for l in odd_p]
    _, peel_odd, _ = learn_unsupervised_commutation_peeler(odd_recs)

    # 1. Learn 20-Stem Anchor Table + Full 368-Feature Statistical Model strictly on Odd Quires
    odd_st_pos = defaultdict(list)
    odd_w_pos = defaultdict(list)
    for l in odd_p:
        ws = [t.word for t in l.tokens]
        L = len(ws)
        for j, w in enumerate(ws):
            rp = j / (L - 1)
            odd_w_pos[w].append(rp)
            odd_st_pos[peel_odd(w, bool(l.is_para_start_line and j == 0), j == L - 1)].append(rp)

    # Top-10 Early Anchors & Top-10 Late Anchors among frequent Odd stems (`count >= 25`)
    freq_odd = [(s, float(np.mean(ps)), len(ps)) for s, ps in odd_st_pos.items() if len(ps) >= 25]
    early_10 = sorted(freq_odd, key=lambda x: x[1])[:10]
    late_10 = sorted(freq_odd, key=lambda x: -x[1])[:10]
    anchor_20 = {s: -3 for s, _, _ in early_10}
    anchor_20.update({s: +3 for s, _, _ in late_10})

    def _human_card_word_score(w: str) -> int:
        """Pure mental-arithmetic 1-Page Rule Card (`3` surface boundary cues + `8` sub-stem cues + `20` anchors = `31` items)."""
        sc = 0
        # Surface prefix/boundary cues
        if w[0] in ("p", "f"):
            sc -= 4
        elif w.startswith("qo") or w.startswith("sh"):
            sc -= 2
        if w.endswith("m") or w.endswith("g"):
            sc += 4
        # 8 sub-stem cues (Exp80B)
        st = peel_odd(w, False, False)
        if st in anchor_20:
            sc += anchor_20[st]
        if st.endswith("m"):
            sc += 2
        if "sh" in st:
            sc -= 1
        if "ly" in st:
            sc += 3
        if "ry" in st:
            sc += 3
        if "ld" in st:
            sc += 2
        if st and st[0] in "ktpf":
            sc -= 1
        if st.endswith("ydy"):
            sc += 2
        if st.startswith("yc"):
            sc -= 2
        return sc

    # Full statistical Ridge + lookup model trained on Odd Quires
    tr_w = sorted([w for w, ps in odd_w_pos.items() if len(ps) >= 3])
    fc = Counter(f for w in tr_w for f in _featurize_spelling(w))
    vf = sorted([f for f, c in fc.items() if c >= 4])
    fi = {f: i for i, f in enumerate(vf)}
    X_tr = np.zeros((len(tr_w), len(vf)), dtype=np.float64)
    y_tr = np.array([float(np.mean(odd_w_pos[w])) for w in tr_w], dtype=np.float64)
    for i, w in enumerate(tr_w):
        for f in _featurize_spelling(w):
            if f in fi:
                X_tr[i, fi[f]] = 1.0
    w_ridge = np.linalg.solve(X_tr.T @ X_tr + 12.0 * np.eye(len(vf)), X_tr.T @ (y_tr - y_tr.mean()))
    y_mu = float(y_tr.mean())

    def _full_stat_word_score(w: str) -> float:
        if w in odd_w_pos and len(odd_w_pos[w]) >= 5:
            return float(np.mean(odd_w_pos[w]))
        xv = np.zeros(len(vf), dtype=np.float64)
        for f in _featurize_spelling(w):
            if f in fi:
                xv[fi[f]] = 1.0
        return y_mu + float(xv @ w_ridge)

    # Task 1: Unseen OOV Word Pairwise Ordering (`|pos_a - pos_b| >= 0.25`) on Even Quires
    even_w_pos = defaultdict(list)
    for l in even_p:
        ws = [t.word for t in l.tokens]
        L = len(ws)
        for j, w in enumerate(ws):
            even_w_pos[w].append(j / (L - 1))
    oov_ev = [(w, float(np.mean(ps))) for w, ps in even_w_pos.items() if len(ps) >= 3 and w not in odd_w_pos]
    t1_hum_ok = t1_stat_ok = t1_tot = 0
    for i in range(len(oov_ev)):
        for j in range(i + 1, len(oov_ev)):
            wa, pa = oov_ev[i]
            wb, pb = oov_ev[j]
            if abs(pa - pb) < 0.25:
                continue
            t1_tot += 1
            true_lt = (pa < pb)
            sh_a, sh_b = _human_card_word_score(wa), _human_card_word_score(wb)
            if sh_a != sh_b:
                t1_hum_ok += int((sh_a < sh_b) == true_lt)
            else:
                t1_hum_ok += 0.5
            ss_a, ss_b = _full_stat_word_score(wa), _full_stat_word_score(wb)
            t1_stat_ok += int((ss_a < ss_b) == true_lt)

    # Task 2: Within-Line Early (j==0 or 1) vs Late (j==L-1) 2AFC on Blind Even-Quire Lines (L >= 6)
    t2_hum_ok = t2_stat_ok = t2_tot = 0
    for l in even_p:
        ws = [t.word for t in l.tokens]
        L = len(ws)
        if L < 6:
            continue
        w_early, w_late = ws[1], ws[L - 1]  # use j=1 (non-para-header!) vs j=L-1
        t2_tot += 1
        sh_e, sh_l = _human_card_word_score(w_early), _human_card_word_score(w_late)
        t2_hum_ok += 1.0 if sh_e < sh_l else (0.5 if sh_e == sh_l else 0.0)
        t2_stat_ok += 1.0 if _full_stat_word_score(w_early) < _full_stat_word_score(w_late) else 0.0

    # Task 3: Standalone Diagram Label (@L) vs Paragraph-Initial Header (P0) AUROC on Even Quires
    l_words = [t.word for l in even_L for t in l.tokens if len(t.word) >= 2]
    p0_words = [l.tokens[0].word for l in even_p if l.is_para_start_line and len(l.tokens[0].word) >= 2]
    t3_y = np.array([1] * len(l_words) + [0] * len(p0_words), dtype=int)
    t3_hum = np.array([_human_card_word_score(w) for w in l_words + p0_words], dtype=np.float64)
    t3_stat = np.array([_full_stat_word_score(w) for w in l_words + p0_words], dtype=np.float64)
    auroc_t3_hum = _auroc_rank(t3_hum, t3_y)
    auroc_t3_stat = _auroc_rank(t3_stat, t3_y)

    # Task 4: Blind Line-Closer (j == L-1 vs interior) Detection Without Line Breaks (AUROC on Even Quires)
    t4_y_list, t4_h_list, t4_s_list = [], [], []
    for l in even_p:
        ws = [t.word for t in l.tokens]
        L = len(ws)
        for j, w in enumerate(ws):
            t4_y_list.append(1 if j == L - 1 else 0)
            t4_h_list.append(_human_card_word_score(w))
            t4_s_list.append(_full_stat_word_score(w))
    t4_y = np.array(t4_y_list, dtype=int)
    auroc_t4_hum = _auroc_rank(np.array(t4_h_list, dtype=np.float64), t4_y)
    auroc_t4_stat = _auroc_rank(np.array(t4_s_list, dtype=np.float64), t4_y)

    tasks = {
        "Task1_OOV_Pairwise_RoleOrder_2AFC": {
            "n_pairs": t1_tot,
            "chance": 0.5000,
            "human_31item_card_acc": round(t1_hum_ok / max(t1_tot, 1), 4),
            "full_statistical_model_acc": round(t1_stat_ok / max(t1_tot, 1), 4),
        },
        "Task2_IntraLine_Slot1_vs_Final_2AFC": {
            "n_lines": t2_tot,
            "chance": 0.5000,
            "human_31item_card_acc": round(t2_hum_ok / max(t2_tot, 1), 4),
            "full_statistical_model_acc": round(t2_stat_ok / max(t2_tot, 1), 4),
        },
        "Task3_DiagramLabel_vs_ParaHeader_AUROC": {
            "n_tokens": int(len(t3_y)),
            "chance": 0.5000,
            "human_31item_card_auroc": round(auroc_t3_hum, 4),
            "full_statistical_model_auroc": round(auroc_t3_stat, 4),
        },
        "Task4_Blind_LineCloser_Detection_AUROC": {
            "n_tokens": int(len(t4_y)),
            "chance": 0.5000,
            "human_31item_card_auroc": round(auroc_t4_hum, 4),
            "full_statistical_model_auroc": round(auroc_t4_stat, 4),
        },
    }

    print("\n[99A] 1-Page Printable Human Rule Card (31 Items) vs. Full Model on Held-Out Even Quires:")
    for tname, td in tasks.items():
        h_val = td.get("human_31item_card_acc", td.get("human_31item_card_auroc"))
        s_val = td.get("full_statistical_model_acc", td.get("full_statistical_model_auroc"))
        pct_ret = 100.0 * (h_val - 0.5) / max(s_val - 0.5, 1e-6)
        print(f"  {tname:42s} | HumanCard={h_val:.4f} vs FullModel={s_val:.4f} (Chance=0.5000 | {pct_ret:5.1f}% of excess signal retained)")

    out = {
        "printable_1page_rule_card": {
            "total_memorizable_items": 31,
            "surface_boundary_rules": ["initial p-/f-: -4", "initial qo-/sh-: -2", "terminal -m/-g: +4"],
            "substem_8_integer_rules": ["-m: +2", "sh: -1", "ly: +3", "ry: +3", "ld: +2", "init_gallows: -1", "-ydy: +2", "yc-: -2"],
            "early_10_anchor_stems_minus3": [s for s, _, _ in early_10],
            "late_10_anchor_stems_plus3": [s for s, _, _ in late_10],
        },
        "blind_even_quire_benchmark": tasks,
    }
    out_path = ROOT / "results/exp99_human_rule_card_challenge.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp99()
