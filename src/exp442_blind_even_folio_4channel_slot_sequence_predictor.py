#!/usr/bin/env python3
"""
Exp442: Blind Even-Folio 5-Channel Line-Grammar Predictor (Q20 + Balneo Currier B) —
Quantifying the Predictive Power of Markov-1, Period-2 (Markov-2), and Line-Position!

Trains strictly on ODD folios of Q20 Recipes + Balneo (f75r-f84v, f103r-f116r) and evaluates
strictly BLIND on EVEN folios for predicting the next token's grammatical channel among:
  0=PROC_QO, 1=PROC_EDY, 2=PROC_EY, 3=MAT, 4=OTHER.

Compares 4 nested models on blind Even folios (per-folio Wilcoxon signed-rank test on CE gain):
  - M0_Unigram      : Marginal channel probabilities
  - M1_Markov1      : P(c_t | c_{t-1})
  - M2_Markov2_P2   : P(c_t | c_{t-1}, c_{t-2})  [captures the Exp436 period-2 cadence!]
  - M3_M2_Plus_Pos  : P(c_t | c_{t-1}, c_{t-2}, line_zone) [Start / Medial / End]
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp442_blind_even_folio_4channel_slot_sequence_predictor.json"
N_CH = 5


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _zone(i: int, L: int) -> int:
    if i == 0:
        return 0
    if i == L - 1:
        return 2
    return 1


def run_exp442() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    lf_set = set()
    odd_lines = []
    even_by_folio = defaultdict(list)

    for ln in lines_obj:
        fn = _fnum(ln.folio)
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        if 88 <= fn <= 102 and "Lf" in lt:
            lf_set.update(ws)
        elif "P" in lt and ((75 <= fn <= 84) or (103 <= fn <= 116)):
            if fn % 2 == 1:
                odd_lines.append(ws)
            else:
                even_by_folio[ln.folio].append(ws)

    def _ch(w: str) -> int:
        p, g, v, rf, s = _extract_5slots(w, sub_map)
        if p == "P:qo":
            return 0
        if s == "S:edy":
            return 1
        if s == "S:ey":
            return 2
        if (w in lf_set) or s in ("S:ar", "S:al"):
            return 3
        return 4

    # Train counts strictly on ODD folios
    c0 = Counter()
    c1 = defaultdict(Counter)
    c2 = defaultdict(Counter)
    c3 = defaultdict(Counter)
    for ws in odd_lines:
        seq = [_ch(w) for w in ws]
        L = len(seq)
        for i, y in enumerate(seq):
            c0[y] += 1
            p1 = seq[i - 1] if i >= 1 else -1
            p2 = seq[i - 2] if i >= 2 else -1
            z = _zone(i, L)
            c1[p1][y] += 1
            c2[(p2, p1)][y] += 1
            c3[(p2, p1, z)][y] += 1

    tot0 = sum(c0.values())

    def _prob(counter: Counter, y: int, alpha: float = 1.0) -> float:
        return (counter[y] + alpha) / (sum(counter.values()) + alpha * N_CH)

    def _eval_folio(wlines: list[list[str]]) -> dict:
        ce = {m: 0.0 for m in ("M0", "M1", "M2", "M3")}
        top1 = {m: 0 for m in ("M0", "M1", "M2", "M3")}
        top2 = {m: 0 for m in ("M0", "M1", "M2", "M3")}
        n_tok = 0
        # Also specifically track post-EDY top-1 accuracy
        post_edy_n = 0
        post_edy_m1_hit = 0
        for ws in wlines:
            seq = [_ch(w) for w in ws]
            L = len(seq)
            for i, y in enumerate(seq):
                p1 = seq[i - 1] if i >= 1 else -1
                p2 = seq[i - 2] if i >= 2 else -1
                z = _zone(i, L)
                probs = {
                    "M0": [(c0[k] + 1.0) / (tot0 + N_CH) for k in range(N_CH)],
                    "M1": [_prob(c1[p1], k, 1.0) for k in range(N_CH)],
                    "M2": [0.75 * _prob(c2[(p2, p1)], k, 1.5) + 0.25 * _prob(c1[p1], k, 1.0) for k in range(N_CH)],
                    "M3": [0.65 * _prob(c3[(p2, p1, z)], k, 2.0) + 0.25 * _prob(c2[(p2, p1)], k, 1.5) + 0.10 * _prob(c1[p1], k, 1.0) for k in range(N_CH)],
                }
                for m, ps in probs.items():
                    ce[m] += -math.log2(max(ps[y], 1e-12))
                    order = np.argsort(ps)[::-1]
                    if order[0] == y:
                        top1[m] += 1
                    if y in order[:2]:
                        top2[m] += 1
                if p1 == 1:  # preceded by S:edy
                    post_edy_n += 1
                    if int(np.argmax(probs["M1"])) == y:
                        post_edy_m1_hit += 1
                n_tok += 1
        return {
            "n_tok": n_tok,
            "ce": {m: ce[m] / max(n_tok, 1) for m in ce},
            "top1": {m: top1[m] / max(n_tok, 1) * 100.0 for m in top1},
            "top2": {m: top2[m] / max(n_tok, 1) * 100.0 for m in top2},
            "post_edy_n": post_edy_n,
            "post_edy_hit": post_edy_m1_hit,
        }

    folio_res = [(_f, _eval_folio(lns)) for _f, lns in sorted(even_by_folio.items()) if sum(len(x) for x in lns) >= 30]
    n_f = len(folio_res)

    def _agg(m: str) -> dict:
        tot = sum(r["n_tok"] for _, r in folio_res)
        ce_w = sum(r["ce"][m] * r["n_tok"] for _, r in folio_res) / tot
        t1_w = sum(r["top1"][m] * r["n_tok"] for _, r in folio_res) / tot
        t2_w = sum(r["top2"][m] * r["n_tok"] for _, r in folio_res) / tot
        return {"blind_even_ce_bits": round(ce_w, 4), "top1_acc_pct": round(t1_w, 2), "top2_acc_pct": round(t2_w, 2)}

    g_m1_vs_m0 = [r["ce"]["M0"] - r["ce"]["M1"] for _, r in folio_res]
    g_m2_vs_m1 = [r["ce"]["M1"] - r["ce"]["M2"] for _, r in folio_res]
    g_m3_vs_m2 = [r["ce"]["M2"] - r["ce"]["M3"] for _, r in folio_res]
    g_m3_vs_m0 = [r["ce"]["M0"] - r["ce"]["M3"] for _, r in folio_res]

    _, p_m1_m0 = wilcoxon(g_m1_vs_m0, alternative="greater")
    _, p_m2_m1 = wilcoxon(g_m2_vs_m1, alternative="greater")
    _, p_m3_m2 = wilcoxon(g_m3_vs_m2, alternative="greater")
    _, p_m3_m0 = wilcoxon(g_m3_vs_m0, alternative="greater")

    pe_n = sum(r["post_edy_n"] for _, r in folio_res)
    pe_h = sum(r["post_edy_hit"] for _, r in folio_res)

    result = {
        "experiment": "Exp442",
        "n_blind_even_folios": n_f,
        "n_blind_even_tokens": sum(r["n_tok"] for _, r in folio_res),
        "models_blind_even": {m: _agg(m) for m in ("M0", "M1", "M2", "M3")},
        "nested_ce_gains_bits_per_token": {
            "M1_over_M0": {"mean_gain": round(float(np.mean(g_m1_vs_m0)), 4), "folios_won": f"{sum(x>0 for x in g_m1_vs_m0)}/{n_f}", "wilcoxon_p": float(f"{p_m1_m0:.3e}")},
            "M2_period2_over_M1": {"mean_gain": round(float(np.mean(g_m2_vs_m1)), 4), "folios_won": f"{sum(x>0 for x in g_m2_vs_m1)}/{n_f}", "wilcoxon_p": float(f"{p_m2_m1:.3e}")},
            "M3_pos_over_M2": {"mean_gain": round(float(np.mean(g_m3_vs_m2)), 4), "folios_won": f"{sum(x>0 for x in g_m3_vs_m2)}/{n_f}", "wilcoxon_p": float(f"{p_m3_m2:.3e}")},
            "M3_total_over_M0": {"mean_gain": round(float(np.mean(g_m3_vs_m0)), 4), "folios_won": f"{sum(x>0 for x in g_m3_vs_m0)}/{n_f}", "wilcoxon_p": float(f"{p_m3_m0:.3e}")},
        },
        "post_edy_blind_even_top1_acc_pct": round(pe_h / max(pe_n, 1) * 100.0, 2),
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp442 (Blind Even-Folio 5-Channel Slot Sequence Predictor) saved to {OUT_JSON}")
    for m in ("M0", "M1", "M2", "M3"):
        d = result["models_blind_even"][m]
        print(f"  {m}: CE={d['blind_even_ce_bits']:.4f}b | Top-1={d['top1_acc_pct']:.2f}% | Top-2={d['top2_acc_pct']:.2f}%")
    ng = result["nested_ce_gains_bits_per_token"]
    print(f"  Gains: M1>M0 {ng['M1_over_M0']['mean_gain']:+.4f}b ({ng['M1_over_M0']['folios_won']}, p={ng['M1_over_M0']['wilcoxon_p']:.2e}) | M2(P2)>M1 {ng['M2_period2_over_M1']['mean_gain']:+.4f}b ({ng['M2_period2_over_M1']['folios_won']}, p={ng['M2_period2_over_M1']['wilcoxon_p']:.2e}) | M3>M2 {ng['M3_pos_over_M2']['mean_gain']:+.4f}b ({ng['M3_pos_over_M2']['folios_won']}, p={ng['M3_pos_over_M2']['wilcoxon_p']:.2e})")
    return result


if __name__ == "__main__":
    run_exp442()
