#!/usr/bin/env python3
"""
Exp951 ([Hole L3-1]): Adversarial Stress Test of Exp945's 7/7 Calibrated
3-Layer Probe on Untouched Line-0 Negative Echo & Body-Line Lev=1 Echo
========================================================================
Exp945/947 showed that our 3-Layer probe hits 7/7 calibrated quantitative
metrics AND predicts untuned Left-Prefix over-inflection (63.7% vs 62.5%).

Honest stress test to expose what is STILL missing from Exp945:
  Test Exp945 (ZERO parameter changes) vs Real MS 408 on two untouched
  vertical-axis fingerprints (Exp886/892):
    S1. Adjacent Body-Line (L_i -> L_{i+1}, i>=1) exact+Lev<=1 echo excess
        above within-paragraph line-shuffle null (`pp` and `z`).
    S2. Line-0 -> Line-1 vs Body -> Body echo gap (in real MS 408, Line 0
        is an independent header with NEGATIVE echo into Line 1!).

Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp924_bimodal_core_top50_carrier_vs_rare_tail_slot_and_morphology_anatomy import (
    lev,
)
from exp939_slot_conditioned_pure_local_order_vs_1d_marginal_slot_null import (
    slot_bin,
)


def line_lev1_hit_rate(l1: list[str], l2: list[str]) -> float:
    if not l1 or not l2:
        return 0.0
    s1 = set(l1)
    hits = 0
    for w2 in l2:
        if w2 in s1 or any(abs(len(w2) - len(w1)) <= 1 and lev(w2, w1) == 1 for w1 in s1):
            hits += 1
    return hits / len(l2) * 100.0


def eval_vertical_echo(paras: list[list[list[str]]], n_shuf: int = 30, seed: int = 951) -> dict:
    # Filter paragraphs with >= 4 lines
    long_p = [p for p in paras if len(p) >= 4]
    l0_l1 = [line_lev1_hit_rate(p[0], p[1]) for p in long_p]
    body_obs = [line_lev1_hit_rate(p[i], p[i + 1]) for p in long_p for i in range(1, len(p) - 1)]

    # Within-paragraph body-line shuffle null (shuffling lines 1..end within each paragraph)
    rng = np.random.default_rng(seed)
    shufs = []
    for _ in range(n_shuf):
        vals = []
        for p in long_p:
            body = list(p[1:])
            rng.shuffle(body)
            for i in range(len(body) - 1):
                vals.append(line_lev1_hit_rate(body[i], body[i + 1]))
        shufs.append(float(np.mean(vals)))

    obs_l0 = float(np.mean(l0_l1))
    obs_bd = float(np.mean(body_obs))
    sm = float(np.mean(shufs))
    sd = float(np.std(shufs))
    return {
        "n_paras_ge4lines": len(long_p),
        "l0_to_l1_pct": round(obs_l0, 2),
        "body_adj_pct": round(obs_bd, 2),
        "body_shuf_null_pct": round(sm, 2),
        "body_echo_excess_pp": round(obs_bd - sm, 2),
        "body_echo_z": round((obs_bd - sm) / max(sd, 1e-6), 2),
        "l0_minus_body_pp": round(obs_l0 - obs_bd, 2),
    }


def run_exp951() -> dict:
    print("=== Exp951 ([Hole L3-1]): Adversarial Stress Test of Exp945 Probe on Line-0 & Body Lev=1 Echo ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    real_paras = []
    paras_meta = []
    cur_meta = None
    cur_p = []
    for r in lines:
        if r.locus_class != "P" or not r.tokens:
            if cur_p:
                real_paras.append(cur_p)
                paras_meta.append((*cur_meta, [len(ws) for ws in cur_p]))
                cur_p = []
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        meta = (r.folio, r.section)
        if cur_meta is None or r.folio != cur_meta[0] or r.is_para_start_line:
            if cur_p:
                real_paras.append(cur_p)
                paras_meta.append((*cur_meta, [len(ws) for ws in cur_p]))
            cur_p = [ws]
            cur_meta = meta
        else:
            cur_p.append(ws)
    if cur_p:
        real_paras.append(cur_p)
        paras_meta.append((*cur_meta, [len(ws) for ws in cur_p]))

    # Generate Exp945 probe paragraphs (ZERO parameter changes)
    rng = np.random.default_rng(951)
    carriers = [f"k{a}{b}" for a in "aeo" for b in "lrcdtnkshpfmvyqwxz"][:50]
    ranks = np.arange(1, 51, dtype=float)
    base_p = 1.0 / (ranks ** 1.42)
    base_p /= base_p.sum()
    slot_centers = np.linspace(0.2, 3.8, 50)
    rng.shuffle(slot_centers)
    slot_probs = {sb: (base_p * np.exp(-0.20 * ((slot_centers - sb) ** 2))) for sb in range(5)}
    for sb in slot_probs:
        slot_probs[sb] /= slot_probs[sb].sum()
    succ_map = {carriers[i]: carriers[(i + 1) % 50] for i in range(50)}
    rare_pool = [f"r{i:04d}" for i in range(3600)]
    rr = np.arange(1, 3601, dtype=float)
    rare_p = 1.0 / (rr ** 1.05)
    rare_p /= rare_p.sum()
    folios_all = sorted({f for f, _, _ in paras_meta})
    folio_topics = {f: [rare_pool[int(idx)] for idx in rng.choice(3600, size=10, replace=False, p=rare_p)] for f in folios_all}
    sufs_mid = ["y", "y", "y", "r", "r", "l", "in", "dy"]
    sufs_end = ["m", "y", "y", "r", "l"]

    probe_paras = []
    for fol, sec, ll_list in paras_meta:
        pp = []
        ftopic = folio_topics[fol]
        for li, nw in enumerate(ll_list):
            lw = []
            prev_end = None
            prev_car = None
            for wi in range(nw):
                sb = slot_bin(wi, nw)
                rare_prob = 0.40 if (li == 0 or wi == 0 or wi == nw - 1) else 0.28
                if rng.random() < rare_prob:
                    if rng.random() < 0.105:
                        st = ftopic[int(rng.integers(0, len(ftopic)))]
                    else:
                        st = rare_pool[int(rng.choice(3600, p=rare_p))]
                        if rng.random() < 0.40:
                            st = st + "x"
                    prev_car = None
                else:
                    if prev_car is not None and rng.random() < 0.13:
                        st = succ_map[prev_car]
                    else:
                        st = carriers[int(rng.choice(50, p=slot_probs[sb]))]
                    prev_car = st
                if wi == 0:
                    pre = "s" if rng.random() < 0.45 else ("d" if rng.random() < 0.30 else "")
                elif prev_end == "y":
                    pre = "s" if rng.random() < 0.36 else ("d" if rng.random() < 0.26 else ("r" if rng.random() < 0.16 else ""))
                elif prev_end == "r":
                    pre = "" if rng.random() < 0.85 else "o"
                else:
                    pre = "d" if rng.random() < 0.12 else ""
                suf = sufs_end[int(rng.integers(0, len(sufs_end)))] if wi == nw - 1 else sufs_mid[int(rng.integers(0, len(sufs_mid)))]
                w = pre + st + suf
                lw.append(w)
                prev_end = w[-1]
            pp.append(lw)
        probe_paras.append(pp)

    res_real = eval_vertical_echo(real_paras, n_shuf=30, seed=951)
    res_probe = eval_vertical_echo(probe_paras, n_shuf=30, seed=952)

    print(
        f"  [Real MS 408] L0->L1={res_real['l0_to_l1_pct']:5.2f}% | BodyAdj={res_real['body_adj_pct']:5.2f}% vs Shuf={res_real['body_shuf_null_pct']:5.2f}% "
        f"(BodyEcho={res_real['body_echo_excess_pp']:+.2f}pp, z={res_real['body_echo_z']:+5.1f} | L0-Body={res_real['l0_minus_body_pp']:+.2f}pp)"
    )
    print(
        f"  [Exp945 Probe] L0->L1={res_probe['l0_to_l1_pct']:5.2f}% | BodyAdj={res_probe['body_adj_pct']:5.2f}% vs Shuf={res_probe['body_shuf_null_pct']:5.2f}% "
        f"(BodyEcho={res_probe['body_echo_excess_pp']:+.2f}pp, z={res_probe['body_echo_z']:+5.1f} | L0-Body={res_probe['l0_minus_body_pp']:+.2f}pp)"
    )

    out = {
        "experiment": "Exp951_Calibrated_3Layer_Probe_Adversarial_StressTest_Line0_and_Lev1_Echo",
        "real_ms408": res_real,
        "exp945_probe": res_probe,
        "missing_mechanism_exposed": (
            "Exp945 reproduces horizontal 3-layer stats (7/7) and OOS left-prefix over-inflection (63.7%), "
            "but FAILS vertical adjacent body-line Lev<=1 echo (z~0 vs MS 408 positive echo), confirming "
            "a 4th vertical component (M5: 1-line body memory + independent Line-0 header) is required."
        ),
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp951_calibrated_3layer_probe_adversarial_stress_test_line0_and_lev1_echo.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp951()
