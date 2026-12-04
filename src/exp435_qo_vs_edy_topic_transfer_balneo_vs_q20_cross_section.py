#!/usr/bin/env python3
"""
Exp435: Topic Sensitivity Showdown Across Balneo (Water/Baths) vs. Q20 (Recipes) —
Which Channel (PROC_QO, PROC_EDY, PROC_EY, MAT) Carries the Section Topic?

In natural languages, comparing two different topics (Baths vs. Recipes):
  - Content NOUNS shift massively (high JSD, high blind Balneo-vs-Q20 folio classification AUROC)
  - Closed-class PREPOSITIONS/LINKERS barely shift (low JSD, lower classification accuracy)

Tests each of the 4 channels independently (controlling for sample size at N=400 tokens per section
via 200x bootstrap JSD, plus Leave-One-Folio-Out Naive Bayes Balneo-vs-Q20 classification AUROC)!
"""
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp435_qo_vs_edy_topic_transfer_balneo_vs_q20_cross_section.json"
MS_NAMES = ["PROC_QO", "PROC_EDY", "PROC_EY", "MAT"]


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _jsd_bits(c1: Counter, c2: Counter) -> float:
    n1, n2 = sum(c1.values()), sum(c2.values())
    if n1 == 0 or n2 == 0:
        return 0.0
    vocab = set(c1.keys()) | set(c2.keys())
    jsd = 0.0
    for w in vocab:
        p = c1[w] / n1
        q = c2[w] / n2
        m = 0.5 * (p + q)
        if p > 0:
            jsd += 0.5 * p * math.log2(p / m)
        if q > 0:
            jsd += 0.5 * q * math.log2(q / m)
    return float(jsd)


def _auroc(scores: list[float], labels: list[int]) -> float:
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = sum((1.0 if p > n else (0.5 if p == n else 0.0)) for p in pos for n in neg)
    return float(wins / (len(pos) * len(neg)))


def run_exp435() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    lf_set = set()
    # folio -> channel -> list[word]
    bal_f = defaultdict(lambda: defaultdict(list))
    q20_f = defaultdict(lambda: defaultdict(list))

    for ln in lines_obj:
        fn = _fnum(ln.folio)
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        if 88 <= fn <= 102 and "Lf" in lt:
            lf_set.update(ws)
        elif "P" in lt:
            target = None
            if 75 <= fn <= 84:
                target = bal_f
            elif 103 <= fn <= 116:
                target = q20_f
            if target is None:
                continue
            for w in ws:
                p, g, v, rf, s = _extract_5slots(w, sub_map)
                if p == "P:qo":
                    ch = 0
                elif s == "S:edy":
                    ch = 1
                elif s == "S:ey":
                    ch = 2
                elif (w in lf_set) or s in ("S:ar", "S:al"):
                    ch = 3
                else:
                    continue
                target[ln.folio][ch].append(w)

    all_folios = [(f, 1, bal_f[f]) for f in sorted(bal_f)] + [(f, 0, q20_f[f]) for f in sorted(q20_f)]

    ch_results = {}
    boot_jsds = {}
    for ch_idx, name in enumerate(MS_NAMES):
        bw = [w for f in bal_f for w in bal_f[f][ch_idx]]
        qw = [w for f in q20_f for w in q20_f[f][ch_idx]]

        # 1. Sample-size-matched JSD (N=400 per section, 200x bootstrap)
        rng = random.Random(4350 + ch_idx)
        k = min(400, len(bw), len(qw))
        jsds = []
        for _ in range(200):
            sb = Counter(bw[rng.randrange(len(bw))] for _ in range(k))
            sq = Counter(qw[rng.randrange(len(qw))] for _ in range(k))
            jsds.append(_jsd_bits(sb, sq))
        boot_jsds[name] = jsds

        # 2. Blind LOFO Naive Bayes Balneo (1) vs Q20 (0) using ONLY words from this channel
        # Normalize per-token log-likelihood ratio so folio length doesn't bias!
        scores, labels = [], []
        for i, (f_id, y, f_dict) in enumerate(all_folios):
            ws_test = f_dict[ch_idx]
            if len(ws_test) < 5:
                continue
            c_bal = Counter()
            c_q20 = Counter()
            for j, (_, y2, d2) in enumerate(all_folios):
                if j == i:
                    continue
                if y2 == 1:
                    c_bal.update(d2[ch_idx])
                else:
                    c_q20.update(d2[ch_idx])
            v_sz = len(set(c_bal.keys()) | set(c_q20.keys())) + 1
            nb, nq = sum(c_bal.values()), sum(c_q20.values())
            ll_diff = 0.0
            for w in ws_test:
                pb = (c_bal[w] + 0.5) / (nb + 0.5 * v_sz)
                pq = (c_q20[w] + 0.5) / (nq + 0.5 * v_sz)
                ll_diff += math.log2(pb / pq)
            scores.append(ll_diff / len(ws_test))
            labels.append(y)

        auc = _auroc(scores, labels)
        pos_s = [s for s, y in zip(scores, labels) if y == 1]
        neg_s = [s for s, y in zip(scores, labels) if y == 0]
        _, mw_p = mannwhitneyu(pos_s, neg_s, alternative="two-sided")
        acc = sum((s > 0) == (y == 1) for s, y in zip(scores, labels)) / max(len(labels), 1) * 100.0

        # Top Balneo-enriched and Q20-enriched words in this channel
        cb_all, cq_all = Counter(bw), Counter(qw)
        top_bal = sorted(cb_all.keys(), key=lambda w: (cb_all[w] + 0.5) / (len(bw) + 1) / ((cq_all[w] + 0.5) / (len(qw) + 1)), reverse=True)[:4]
        top_q20 = sorted(cq_all.keys(), key=lambda w: (cq_all[w] + 0.5) / (len(qw) + 1) / ((cb_all[w] + 0.5) / (len(bw) + 1)), reverse=True)[:4]

        ch_results[name] = {
            "n_balneo_tokens": len(bw),
            "n_q20_tokens": len(qw),
            "matched_jsd_400_bits_mean": round(float(np.mean(jsds)), 4),
            "matched_jsd_400_bits_sd": round(float(np.std(jsds)), 4),
            "lofo_n_folios": len(labels),
            "lofo_balneo_vs_q20_auroc": round(auc, 4),
            "lofo_balneo_vs_q20_acc_pct": round(acc, 1),
            "lofo_mw_p": float(f"{mw_p:.3e}"),
            "top4_balneo_words": top_bal,
            "top4_q20_words": top_q20,
        }

    ranked = sorted(MS_NAMES, key=lambda n: ch_results[n]["matched_jsd_400_bits_mean"], reverse=True)
    _, p_jsd_top_vs_bot = mannwhitneyu(boot_jsds[ranked[0]], boot_jsds[ranked[-1]], alternative="two-sided")

    result = {
        "experiment": "Exp435",
        "topic_sensitivity_ranking_by_matched_jsd": ranked,
        "top_vs_bottom_jsd_mw_p": float(f"{p_jsd_top_vs_bot:.3e}"),
        "channels": ch_results,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp435 (Balneo vs Q20 Topic Sensitivity by Channel) saved to {OUT_JSON}")
    for n in ranked:
        r = ch_results[n]
        print(f"  {n:10s}: JSD@400={r['matched_jsd_400_bits_mean']:.4f}b | LOFO AUROC={r['lofo_balneo_vs_q20_auroc']:.4f} (acc={r['lofo_balneo_vs_q20_acc_pct']}%, p={r['lofo_mw_p']:.2e}) | Bal={r['top4_balneo_words'][:3]} | Q20={r['top4_q20_words'][:3]}")
    return result


if __name__ == "__main__":
    run_exp435()
