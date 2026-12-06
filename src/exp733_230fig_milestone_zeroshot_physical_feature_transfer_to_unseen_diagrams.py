#!/usr/bin/env python3
"""
Exp733 (Core Bet — 230-Figure Milestone): Zero-Shot Transfer of Frozen Physical-Diagram
Grammar to Unseen Diagram Domains (Astro/Cosmo Rings, Rosettes & Q20 Star Headers)
=======================================================================================
Exp730 proved 4/4 high-resistance physical-diagram locks hold in Pharma, Balneo, Zodiac,
and Herbal-A. Here we freeze a 100% zero-tuning structural model trained ONLY on those
source sections (Pharma @Lf/@Lc + Balneo @Ln/@Lt + Zodiac @Lz vs source Prose) using
purely morphological suffix/prefix log-odds (ZERO target tokens ever seen!), and test
STRICT ZERO-SHOT TRANSFER onto 3 completely held-out physical diagram domains:
  1. Held-out Astro/Cosmo: Standalone Star Labels (@Ls) vs Continuous Circular Rings (@RC/@CC)
  2. Held-out Rosettes (<fRos>): Point Labels (@L*) vs Circular Rings (@C*)
  3. Held-out Q20 Recipes (Stars): Starred Paragraph-Initial Headers (P0_w0) vs Body Prose
Zero historical plaintext words are claimed.
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp689_4channel_affix_length_coupling_and_top_drivers import split_morph


def feat_vec(w: str) -> list[str]:
    pr, st, sf = split_morph(w)
    fs = [
        f"PR:{pr if pr else 'BARE'}",
        f"SF:{sf if sf else 'BARE'}",
        f"END2:{w[-2:] if len(w) >= 2 else w}",
        f"INIT1:{w[0] if w else ''}",
        f"LEN:{min(len(w), 8)}",
    ]
    return fs


def auroc_and_p(pos_scores: list[float], neg_scores: list[float]) -> tuple[float, float]:
    if not pos_scores or not neg_scores:
        return 0.5, 1.0
    u, p = mannwhitneyu(pos_scores, neg_scores, alternative="greater")
    auc = float(u / (len(pos_scores) * len(neg_scores)))
    return round(auc, 4), float(p)


def run_exp733() -> dict:
    print("=== Exp733 (230-Fig Milestone): Zero-Shot Transfer of Frozen Physical-Label Grammar ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    # Train strictly on SOURCE sections ONLY: Pharma (P), Balneo (B), Zodiac (Z), Herbal (H)
    # Positive = Physical Point Labels (@Lf, @Lc, @Ln, @Lt, @Lz); Negative = Source Prose (@P)
    src_lab_cnt = Counter()
    src_prs_cnt = Counter()
    n_lab_tok = n_prs_tok = 0
    for r in lines:
        if r.section in ("P", "B", "Z") and any(r.locus_type.endswith(s) for s in ("Lf", "Lc", "Ln", "Lt", "Lz")):
            for t in r.tokens:
                src_lab_cnt.update(feat_vec(t.word))
                n_lab_tok += 1
        elif r.section in ("H", "P", "B") and r.locus_class == "P":
            for t in r.tokens:
                src_prs_cnt.update(feat_vec(t.word))
                n_prs_tok += 1

    # Frozen Naive-Bayes log-odds weights (Laplace alpha=1.0)
    all_f = set(src_lab_cnt.keys()) | set(src_prs_cnt.keys())
    V = len(all_f)
    weights = {}
    for f in all_f:
        p_l = (src_lab_cnt[f] + 1.0) / (n_lab_tok * 5.0 + V)
        p_p = (src_prs_cnt[f] + 1.0) / (n_prs_tok * 5.0 + V)
        weights[f] = math.log2(p_l / p_p)

    def score_word(w: str) -> float:
        return sum(weights.get(f, 0.0) for f in feat_vec(w))

    # Target 1 (HELD-OUT): Astro/Cosmo Standalone Stars (@Ls) vs Circular Rings (@R*/@C*)
    t1_pos = [score_word(t.word) for r in lines if r.section in ("A", "C") and r.locus_type.endswith("Ls") for t in r.tokens]
    t1_neg = [score_word(t.word) for r in lines if r.section in ("A", "C") and r.locus_class in ("R", "C") for t in r.tokens]
    auc1, p1 = auroc_and_p(t1_pos, t1_neg)

    # Target 2 (HELD-OUT): Rosettes (<fRos> = f85v2/f86r.. in section C, folio starts with f85/f86/fRos) Labels (@L*) vs Rings/Prose
    t2_pos = [score_word(t.word) for r in lines if r.section == "C" and r.locus_class == "L" for t in r.tokens]
    t2_neg = [score_word(t.word) for r in lines if r.section == "C" and r.locus_class == "P" for t in r.tokens]
    auc2, p2 = auroc_and_p(t2_pos, t2_neg)

    # Target 3 (HELD-OUT): Q20 Stars (section S) Starred Paragraph-Initial W_0 (@P0 first token) vs Q20 Body Prose
    t3_pos, t3_neg = [], []
    for r in lines:
        if r.section == "S" and r.locus_class == "P" and r.tokens:
            if r.locus_type.startswith("P0") or r.is_para_start_line:
                t3_pos.append(score_word(r.tokens[0].word))
                for t in r.tokens[1:]:
                    t3_neg.append(score_word(t.word))
            else:
                for t in r.tokens:
                    t3_neg.append(score_word(t.word))
    auc3, p3 = auroc_and_p(t3_pos, t3_neg)

    # Target 4 (HELD-OUT): Q20 Stars (section S) W_last vs Interior Words (does frozen label grammar predict prose W_last?)
    t4_pos, t4_neg = [], []
    for r in lines:
        if r.section == "S" and r.locus_class == "P" and len(r.tokens) >= 4:
            t4_pos.append(score_word(r.tokens[-1].word))
            for t in r.tokens[1:-1]:
                t4_neg.append(score_word(t.word))
    auc4, p4 = auroc_and_p(t4_pos, t4_neg)

    # Negative Control: Random shuffled weights on Target 1
    rng = np.random.default_rng(733)
    sh_vals = list(weights.values())
    rng.shuffle(sh_vals)
    sh_w = dict(zip(weights.keys(), sh_vals))
    neg_pos = [sum(sh_w.get(f, 0.0) for f in feat_vec(t.word)) for r in lines if r.section in ("A", "C") and r.locus_type.endswith("Ls") for t in r.tokens]
    neg_neg = [sum(sh_w.get(f, 0.0) for f in feat_vec(t.word)) for r in lines if r.section in ("A", "C") and r.locus_class in ("R", "C") for t in r.tokens]
    auc_ctrl, p_ctrl = auroc_and_p(neg_pos, neg_neg)

    targets = [
        {"target": "T1_AstroCosmo_Stars_vs_Rings", "n_pos": len(t1_pos), "n_neg": len(t1_neg), "auroc": auc1, "p": p1},
        {"target": "T2_CosmoRosettes_Labels_vs_Prose", "n_pos": len(t2_pos), "n_neg": len(t2_neg), "auroc": auc2, "p": p2},
        {"target": "T3_Q20_P0w0_vs_BodyProse", "n_pos": len(t3_pos), "n_neg": len(t3_neg), "auroc": auc3, "p": p3},
        {"target": "T4_Q20_Wlast_vs_Interior", "n_pos": len(t4_pos), "n_neg": len(t4_neg), "auroc": auc4, "p": p4},
        {"target": "NegCtrl_ShuffledWeights_T1", "n_pos": len(neg_pos), "n_neg": len(neg_neg), "auroc": auc_ctrl, "p": p_ctrl},
    ]
    for tr in targets:
        print(f"  {tr['target']:34s} (n={tr['n_pos']:4d} vs {tr['n_neg']:5d}): AUROC={tr['auroc']:.4f} (MW p={tr['p']:.2e})")

    out = {
        "experiment": "Exp733_230Fig_Milestone_ZeroShot_Physical_Feature_Transfer",
        "milestone": "230-Figure Milestone",
        "n_train_label_tokens": n_lab_tok,
        "n_train_prose_tokens": n_prs_tok,
        "targets": targets,
        "summary": {
            "t1_astro_stars_vs_rings_auroc": auc1,
            "t1_astro_stars_vs_rings_p": p1,
            "t2_cosmo_labels_vs_prose_auroc": auc2,
            "t2_cosmo_labels_vs_prose_p": p2,
            "t3_q20_p0w0_auroc": auc3,
            "t3_q20_p0w0_p": p3,
            "t4_q20_wlast_auroc": auc4,
            "t4_q20_wlast_p": p4,
            "negctrl_auroc": auc_ctrl,
        },
        "historical_plaintext_words_claimed": 0,
    }
    (ROOT / "results/exp733_230fig_milestone_zeroshot_physical_feature_transfer_to_unseen_diagrams.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp733()
