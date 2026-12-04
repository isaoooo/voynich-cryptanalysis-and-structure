#!/usr/bin/env python3
"""
Exp456: Dissecting Herbal-A's (Scribe 1) Lag-3 Rebound (1.39x, p=0.001) —
Directed Cyclic Order (Volvelle / Fixed Checklist) vs. Undirected Avoidance!

Tests on Herbal-A (Scribe 1, body lines, folios >= 5 body lines):
  1. Per-prefix lag-3 rebound rate (P:o, P:ch, P:sh, P:d, P:qo).
  2. Pure Lag-1-avoidance Markov control: does forbidding lag-1 repeats alone produce
     a 1.39x lag-3 rebound, OR does Herbal-A's lag-3 rebound EXCEED even the lag-1-avoiding Markov null?
  3. Exact Time-Reversibility / Directional Asymmetry Test:
     Does Herbal-A have a directed prefix order (A->B > B->A, or 3-cycle A->B->C > C->B->A)
     significantly above both 1000x within-folio shuffle AND 1000x folio-reversal coin-flips?
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp456_herbalA_lag3_cycle_directionality_and_volvelle_order_test.json"
CORE5 = ["P:o", "P:ch", "P:sh", "P:d", "P:qo"]
CORE5_SET = set(CORE5)


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _bin_p(p: str) -> str:
    return p if p in CORE5_SET else "OTHER"


def _asym_stat(gs: list[list[str]]) -> tuple[float, Counter]:
    trans = Counter()
    for g in gs:
        for i in range(len(g) - 1):
            a, b = g[i], g[i + 1]
            if a in CORE5_SET and b in CORE5_SET and a != b:
                trans[(a, b)] += 1
    chi2 = 0.0
    for i in range(len(CORE5)):
        for j in range(i + 1, len(CORE5)):
            a, b = CORE5[i], CORE5[j]
            ab, ba = trans[(a, b)], trans[(b, a)]
            if ab + ba > 0:
                chi2 += ((ab - ba) ** 2) / (ab + ba)
    return float(chi2), trans


def _cycle3_stat(gs: list[list[str]]) -> tuple[float, dict]:
    tri = Counter()
    for g in gs:
        for i in range(len(g) - 2):
            a, b, c = g[i], g[i + 1], g[i + 2]
            if a in CORE5_SET and b in CORE5_SET and c in CORE5_SET and len({a, b, c}) == 3:
                tri[(a, b, c)] += 1
    # For each unordered triple {x, y, z}, compare CW (x->y->z + y->z->x + z->x->y) vs CCW (x->z->y + z->y->x + y->x->z)
    chi2 = 0.0
    details = []
    for i in range(len(CORE5)):
        for j in range(i + 1, len(CORE5)):
            for k in range(j + 1, len(CORE5)):
                x, y, z = CORE5[i], CORE5[j], CORE5[k]
                cw = tri[(x, y, z)] + tri[(y, z, x)] + tri[(z, x, y)]
                ccw = tri[(x, z, y)] + tri[(z, y, x)] + tri[(y, x, z)]
                if cw + ccw > 0:
                    chi2 += ((cw - ccw) ** 2) / (cw + ccw)
                details.append({"triple": f"{x}->{y}->{z}", "cw": int(cw), "ccw": int(ccw), "diff": int(cw - ccw)})
    details.sort(key=lambda d: -abs(d["diff"]))
    return float(chi2), details


def run_exp456() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    ha_f = defaultdict(list)
    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if "P" not in lt or len(ws) < 4 or ln.is_para_start_line:
            continue
        if ln.section == "H" and str(ln.language) == "A" and str(ln.hand) == "1":
            ha_f[ln.folio].append(_bin_p(_extract_5slots(ws[0], sub_map)[0]))

    grps = [g for f, g in sorted(ha_f.items()) if len(g) >= 5]

    # 1. Per-prefix lag-3 rebound
    def _per_pref_lag3(gs):
        res = {}
        for c in CORE5:
            tot = hit = 0
            for g in gs:
                for i in range(len(g) - 3):
                    if g[i] == c:
                        tot += 1
                        if g[i + 3] == c:
                            hit += 1
            res[c] = (hit / max(tot, 1), tot)
        return res

    obs_p3 = _per_pref_lag3(grps)
    tot3_obs = sum(v[1] for v in obs_p3.values())
    hit3_obs = sum(round(v[0] * v[1]) for v in obs_p3.values())
    obs_lag3_all = hit3_obs / max(tot3_obs, 1)

    rng = random.Random(4560)
    null_p3 = {c: [] for c in CORE5}
    for _ in range(1000):
        g_sh = []
        for g in grps:
            g2 = list(g)
            rng.shuffle(g2)
            g_sh.append(g2)
        np3 = _per_pref_lag3(g_sh)
        for c in CORE5:
            null_p3[c].append(np3[c][0])

    per_prefix_lag3 = {}
    for c in CORE5:
        ov, nt = obs_p3[c]
        arr = np.array(null_p3[c])
        nm = float(np.mean(arr))
        p_gt = (1 + sum(x >= ov - 1e-12 for x in arr)) / 1001.0
        per_prefix_lag3[c] = {
            "n_lag3_opportunities": nt,
            "obs_pct": round(ov * 100.0, 2),
            "null_pct": round(nm * 100.0, 2),
            "ratio": round(ov / max(nm, 1e-9), 3),
            "perm_p_gt": round(float(p_gt), 4),
        }

    # 2. Pure Lag-1-avoidance Markov control for lag-2 and lag-3
    rng_m = random.Random(4561)
    mk_lag2, mk_lag3 = [], []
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
                w = [counts[x] if (x != prev or prev not in CORE5_SET) else 0.0 for x in pool]
                if sum(w) <= 0:
                    w = [counts[x] for x in pool]
                seq.append(rng_m.choices(pool, weights=w, k=1)[0])
            g_mk.append(seq)
        for lag, bucket in ((2, mk_lag2), (3, mk_lag3)):
            tot = hit = 0
            for g in g_mk:
                for i in range(len(g) - lag):
                    if g[i] in CORE5_SET:
                        tot += 1
                        if g[i] == g[i + lag]:
                            hit += 1
            bucket.append(hit / max(tot, 1))

    # Observed lag-2
    t2 = h2 = 0
    for g in grps:
        for i in range(len(g) - 2):
            if g[i] in CORE5_SET:
                t2 += 1
                if g[i] == g[i + 2]:
                    h2 += 1
    obs_lag2_all = h2 / max(t2, 1)
    mk_l2_arr = np.array(mk_lag2)
    mk_l3_arr = np.array(mk_lag3)

    # 3. Exact Time-Reversibility / Directed Order Test (2-step & 3-cycle)
    obs_pair_chi2, obs_trans = _asym_stat(grps)
    obs_cyc3_chi2, obs_cyc3_details = _cycle3_stat(grps)

    rng_rev = random.Random(4562)
    rev_pair_null, rev_cyc3_null = [], []
    for _ in range(1000):
        g_rev = [list(reversed(g)) if rng_rev.random() < 0.5 else list(g) for g in grps]
        rev_pair_null.append(_asym_stat(g_rev)[0])
        rev_cyc3_null.append(_cycle3_stat(g_rev)[0])

    p_pair_rev = (1 + sum(x >= obs_pair_chi2 - 1e-12 for x in rev_pair_null)) / 1001.0
    p_cyc3_rev = (1 + sum(x >= obs_cyc3_chi2 - 1e-12 for x in rev_cyc3_null)) / 1001.0

    pair_asym_list = []
    for i in range(len(CORE5)):
        for j in range(i + 1, len(CORE5)):
            a, b = CORE5[i], CORE5[j]
            ab, ba = obs_trans[(a, b)], obs_trans[(b, a)]
            pair_asym_list.append({"pair": f"{a}->{b}", "fwd": int(ab), "rev": int(ba), "diff": int(ab - ba)})
    pair_asym_list.sort(key=lambda d: -abs(d["diff"]))

    result = {
        "experiment": "Exp456",
        "n_herbalA_folios": len(grps),
        "lag2_vs_markov_lag1_avoid_ctrl": {
            "obs_lag2_pct": round(obs_lag2_all * 100.0, 2),
            "markov_lag1_avoid_expected_lag2_pct": round(float(np.mean(mk_l2_arr)) * 100.0, 2),
            "perm_p_lt_markov_ctrl": round(float((1 + sum(x <= obs_lag2_all + 1e-12 for x in mk_l2_arr)) / 1001.0), 4),
        },
        "lag3_vs_markov_lag1_avoid_ctrl": {
            "obs_lag3_pct": round(obs_lag3_all * 100.0, 2),
            "markov_lag1_avoid_expected_lag3_pct": round(float(np.mean(mk_l3_arr)) * 100.0, 2),
            "ratio_obs_over_markov_ctrl": round(obs_lag3_all / max(float(np.mean(mk_l3_arr)), 1e-9), 3),
            "perm_p_gt_markov_ctrl": round(float((1 + sum(x >= obs_lag3_all - 1e-12 for x in mk_l3_arr)) / 1001.0), 4),
        },
        "per_prefix_lag3_rebound": per_prefix_lag3,
        "directed_order_time_reversibility_test": {
            "pairwise_asym_chi2": round(obs_pair_chi2, 3),
            "null_folio_flip_mean_chi2": round(float(np.mean(rev_pair_null)), 3),
            "perm_p_directed_pair_order": round(float(p_pair_rev), 4),
            "cycle3_circulation_chi2": round(obs_cyc3_chi2, 3),
            "null_folio_flip_mean_cyc3_chi2": round(float(np.mean(rev_cyc3_null)), 3),
            "perm_p_directed_3cycle": round(float(p_cyc3_rev), 4),
            "top5_pair_asymmetries": pair_asym_list[:5],
            "top5_3cycle_asymmetries": obs_cyc3_details[:5],
        },
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp456 (Herbal-A Lag-3 Cycle & Directionality Test) saved to {OUT_JSON}")
    print(f"  Lag-2 vs Pure-Lag1-Avoid-Markov: obs={result['lag2_vs_markov_lag1_avoid_ctrl']['obs_lag2_pct']}% vs Markov={result['lag2_vs_markov_lag1_avoid_ctrl']['markov_lag1_avoid_expected_lag2_pct']}% (p_lt={result['lag2_vs_markov_lag1_avoid_ctrl']['perm_p_lt_markov_ctrl']})")
    print(f"  Lag-3 vs Pure-Lag1-Avoid-Markov: obs={result['lag3_vs_markov_lag1_avoid_ctrl']['obs_lag3_pct']}% vs Markov={result['lag3_vs_markov_lag1_avoid_ctrl']['markov_lag1_avoid_expected_lag3_pct']}% ({result['lag3_vs_markov_lag1_avoid_ctrl']['ratio_obs_over_markov_ctrl']}x, p_gt={result['lag3_vs_markov_lag1_avoid_ctrl']['perm_p_gt_markov_ctrl']})")
    print("  Per-prefix Lag-3:")
    for c in CORE5:
        d = per_prefix_lag3[c]
        print(f"    {c:4s}: {d['obs_pct']:5.2f}% vs {d['null_pct']:5.2f}% ({d['ratio']:.2f}x, p_gt={d['perm_p_gt']:.4f})")
    print(f"  Time-Reversibility Pairwise Asym: chi2={obs_pair_chi2:.2f} vs null={np.mean(rev_pair_null):.2f} (p={p_pair_rev:.4f})")
    print(f"  Time-Reversibility 3-Cycle Circ:  chi2={obs_cyc3_chi2:.2f} vs null={np.mean(rev_cyc3_null):.2f} (p={p_cyc3_rev:.4f})")
    return result


if __name__ == "__main__":
    run_exp456()
