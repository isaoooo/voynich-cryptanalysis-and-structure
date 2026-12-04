#!/usr/bin/env python3
"""
Exp455: Dissecting Balneo's (Scribe 2) Lag-2 Vertical Alternation (1.34x, p=0.003) —
Which Exact Prefix Pairs Drive the 2-Line A->B->A Oscillation?

Tests on Balneo (Scribe 2, f75r-f84v, body lines):
  1. Per-prefix lag-2 rebound rate (P:qo, P:o, P:ch, P:sh, P:d, OTHER) vs 1000x within-folio shuffle.
  2. All unordered 2-prefix alternating triples A->B->A (A != B) vs 1000x within-folio shuffle.
  3. Pure Lag-1-avoidance Markov control (if you only forbid A->A, how much lag-2 rebound do you get for free vs observed?).
  4. Blind Odd->Even replication of Balneo's off-diagonal vertical 5x5 prefix transition matrix.
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp455_balneo_lag2_alternating_pairs_and_period2_driver_dissection.json"
CORE5 = ["P:qo", "P:o", "P:ch", "P:sh", "P:d"]
CORE5_SET = set(CORE5)


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _bin_p(p: str) -> str:
    return p if p in CORE5_SET else "OTHER"


def run_exp455() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    bal_f = defaultdict(list)
    for ln in lines_obj:
        fn = _fnum(ln.folio)
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if "P" not in lt or len(ws) < 4 or ln.is_para_start_line:
            continue
        if 75 <= fn <= 84 and str(ln.hand) == "2":
            bal_f[ln.folio].append(_bin_p(_extract_5slots(ws[0], sub_map)[0]))

    grps = [g for f, g in sorted(bal_f.items()) if len(g) >= 5]
    cats = CORE5 + ["OTHER"]

    # 1. Per-prefix lag-2 rebound
    def _per_pref_lag2(gs):
        res = {}
        for c in cats:
            tot = hit = 0
            for g in gs:
                for i in range(len(g) - 2):
                    if g[i] == c:
                        tot += 1
                        if g[i + 2] == c:
                            hit += 1
            res[c] = (hit / max(tot, 1), tot)
        return res

    # 2. Unordered A->B->A alternating triples (Core5 only, A != B)
    def _aba_counts(gs):
        cnt = Counter()
        tot_triples = 0
        for g in gs:
            for i in range(len(g) - 2):
                a, b, c = g[i], g[i + 1], g[i + 2]
                if a in CORE5_SET and b in CORE5_SET and c in CORE5_SET:
                    tot_triples += 1
                    if a == c and a != b:
                        pair = tuple(sorted((a, b)))
                        cnt[pair] += 1
        return cnt, tot_triples

    obs_p2 = _per_pref_lag2(grps)
    obs_aba, obs_tot_triples = _aba_counts(grps)

    rng = random.Random(4550)
    null_p2 = {c: [] for c in cats}
    all_pairs = [(CORE5[i], CORE5[j]) for i in range(len(CORE5)) for j in range(i + 1, len(CORE5))]
    null_aba = {tuple(sorted(p)): [] for p in all_pairs}
    null_aba_total = []

    for _ in range(1000):
        g_sh = []
        for g in grps:
            g2 = list(g)
            rng.shuffle(g2)
            g_sh.append(g2)
        np2 = _per_pref_lag2(g_sh)
        for c in cats:
            null_p2[c].append(np2[c][0])
        naba, ntot = _aba_counts(g_sh)
        for p in null_aba:
            null_aba[p].append(naba[p] / max(ntot, 1))
        null_aba_total.append(sum(naba.values()) / max(ntot, 1))

    per_prefix_lag2 = {}
    for c in cats:
        obs_v, n_tok = obs_p2[c]
        arr = np.array(null_p2[c])
        nm = float(np.mean(arr))
        p_gt = (1 + sum(x >= obs_v - 1e-12 for x in arr)) / 1001.0
        per_prefix_lag2[c] = {
            "n_lag2_opportunities": n_tok,
            "obs_pct": round(obs_v * 100.0, 2),
            "null_pct": round(nm * 100.0, 2),
            "ratio": round(obs_v / max(nm, 1e-9), 3),
            "perm_p_gt": round(float(p_gt), 4),
        }

    aba_pairs_out = []
    for p in null_aba:
        obs_r = obs_aba[p] / max(obs_tot_triples, 1)
        arr = np.array(null_aba[p])
        nm = float(np.mean(arr))
        p_gt = (1 + sum(x >= obs_r - 1e-12 for x in arr)) / 1001.0
        aba_pairs_out.append({
            "pair": f"{p[0]}<->{p[1]}",
            "obs_count": int(obs_aba[p]),
            "obs_pct_of_core5_triples": round(obs_r * 100.0, 2),
            "null_pct": round(nm * 100.0, 2),
            "ratio": round(obs_r / max(nm, 1e-9), 3),
            "perm_p_gt": round(float(p_gt), 4),
        })
    aba_pairs_out.sort(key=lambda d: (-d["obs_count"], d["perm_p_gt"]))

    obs_aba_tot_r = sum(obs_aba.values()) / max(obs_tot_triples, 1)
    arr_tot = np.array(null_aba_total)
    aba_tot_nm = float(np.mean(arr_tot))
    aba_tot_p_gt = (1 + sum(x >= obs_aba_tot_r - 1e-12 for x in arr_tot)) / 1001.0

    # 3. Pure Lag-1-avoidance Markov control (zero-diagonal transition matrix matching empirical marginals)
    # Within each folio, sample sequences of same length where P(next=j | cur=i) proportional to marginal(j) for j!=i, 0 for j==i
    rng_m = random.Random(4551)
    markov_lag2_rates = []
    markov_aba_rates = []
    for _ in range(1000):
        g_mk = []
        for g in grps:
            counts = Counter(g)
            pool = list(counts.keys())
            probs = np.array([counts[x] for x in pool], dtype=float)
            probs /= probs.sum()
            seq = [rng_m.choices(pool, weights=probs, k=1)[0]]
            for _step in range(len(g) - 1):
                prev = seq[-1]
                if prev in CORE5_SET:
                    w = [counts[x] if x != prev else 0.0 for x in pool]
                else:
                    w = [counts[x] for x in pool]
                if sum(w) <= 0:
                    w = [counts[x] for x in pool]
                seq.append(rng_m.choices(pool, weights=w, k=1)[0])
            g_mk.append(seq)
        # Overall core5 lag-2 rate
        tot2 = hit2 = 0
        for g in g_mk:
            for i in range(len(g) - 2):
                if g[i] in CORE5_SET:
                    tot2 += 1
                    if g[i] == g[i + 2]:
                        hit2 += 1
        markov_lag2_rates.append(hit2 / max(tot2, 1))
        maba, mtot = _aba_counts(g_mk)
        markov_aba_rates.append(sum(maba.values()) / max(mtot, 1))

    # Observed overall core5 lag-2 rate
    tot2_obs = hit2_obs = 0
    for g in grps:
        for i in range(len(g) - 2):
            if g[i] in CORE5_SET:
                tot2_obs += 1
                if g[i] == g[i + 2]:
                    hit2_obs += 1
    obs_lag2_core5 = hit2_obs / max(tot2_obs, 1)
    mk_l2 = np.array(markov_lag2_rates)
    mk_aba = np.array(markov_aba_rates)

    # 4. Blind Odd vs Even 5x5 off-diagonal vertical transition matrix in Balneo
    odd_mat = Counter()
    even_mat = Counter()
    for f, g in sorted(bal_f.items()):
        target = odd_mat if (_fnum(f) % 2 == 1) else even_mat
        for i in range(len(g) - 1):
            if g[i] in CORE5_SET and g[i + 1] in CORE5_SET and g[i] != g[i + 1]:
                target[(g[i], g[i + 1])] += 1
    off_keys = [(a, b) for a in CORE5 for b in CORE5 if a != b]
    v_odd = [odd_mat[k] for k in off_keys]
    v_even = [even_mat[k] for k in off_keys]
    oe_r, oe_p = spearmanr(v_odd, v_even)

    result = {
        "experiment": "Exp455",
        "n_balneo_folios": len(grps),
        "n_core5_triples": obs_tot_triples,
        "overall_core5_lag2_vs_markov_lag1_avoid_ctrl": {
            "obs_lag2_pct": round(obs_lag2_core5 * 100.0, 2),
            "markov_lag1_avoid_expected_lag2_pct": round(float(np.mean(mk_l2)) * 100.0, 2),
            "ratio_obs_over_markov_ctrl": round(obs_lag2_core5 / max(float(np.mean(mk_l2)), 1e-9), 3),
            "perm_p_gt_markov_ctrl": round(float((1 + sum(x >= obs_lag2_core5 - 1e-12 for x in mk_l2)) / 1001.0), 4),
        },
        "overall_ABA_alternation": {
            "obs_pct": round(obs_aba_tot_r * 100.0, 2),
            "shuffle_null_pct": round(aba_tot_nm * 100.0, 2),
            "ratio_vs_shuffle": round(obs_aba_tot_r / max(aba_tot_nm, 1e-9), 3),
            "perm_p_gt_shuffle": round(float(aba_tot_p_gt), 4),
            "markov_lag1_avoid_ABA_pct": round(float(np.mean(mk_aba)) * 100.0, 2),
            "perm_p_gt_markov_ctrl": round(float((1 + sum(x >= obs_aba_tot_r - 1e-12 for x in mk_aba)) / 1001.0), 4),
        },
        "per_prefix_lag2_rebound": per_prefix_lag2,
        "top_ABA_alternating_pairs": aba_pairs_out,
        "blind_odd_even_offdiag_20cells": {
            "spearman_r": round(float(oe_r), 4),
            "p_value": float(oe_p),
        },
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp455 (Balneo Lag-2 Alternation Dissection) saved to {OUT_JSON}")
    print(f"  Overall Lag-2: obs={result['overall_core5_lag2_vs_markov_lag1_avoid_ctrl']['obs_lag2_pct']}% vs Pure-Lag1-Avoid-Markov={result['overall_core5_lag2_vs_markov_lag1_avoid_ctrl']['markov_lag1_avoid_expected_lag2_pct']}% (p_gt={result['overall_core5_lag2_vs_markov_lag1_avoid_ctrl']['perm_p_gt_markov_ctrl']})")
    print(f"  Overall A->B->A: obs={result['overall_ABA_alternation']['obs_pct']}% vs shuffle={result['overall_ABA_alternation']['shuffle_null_pct']}% ({result['overall_ABA_alternation']['ratio_vs_shuffle']}x, p={result['overall_ABA_alternation']['perm_p_gt_shuffle']}) | vs Markov={result['overall_ABA_alternation']['markov_lag1_avoid_ABA_pct']}% (p={result['overall_ABA_alternation']['perm_p_gt_markov_ctrl']})")
    print("  Per-prefix Lag-2:")
    for c in CORE5:
        d = per_prefix_lag2[c]
        print(f"    {c:4s}: {d['obs_pct']:5.2f}% vs {d['null_pct']:5.2f}% ({d['ratio']:.2f}x, p_gt={d['perm_p_gt']:.4f}, n={d['n_lag2_opportunities']})")
    print("  Top-5 A<->B pairs:")
    for d in aba_pairs_out[:5]:
        print(f"    {d['pair']:11s}: n={d['obs_count']:3d} ({d['obs_pct_of_core5_triples']:5.2f}% vs {d['null_pct']:5.2f}%, {d['ratio']:.2f}x, p={d['perm_p_gt']:.4f})")
    print(f"  Balneo Odd->Even 20-cell off-diag: r={oe_r:+.4f}, p={oe_p:.3e}")
    return result


if __name__ == "__main__":
    run_exp455()
