#!/usr/bin/env python3
"""
Exp1018 (325-Figure Milestone — Layer-4 Pivot Synthesis):
Two-Dial Factorized Combinatorial Code (Llull-Ledger Hybrid) 8D Structural Closure Showdown.

Research Question:
  Across Exp1007-Exp1017 we dissected MS 408's actual information carrier (73%-94% of Topic MI)
  and uncovered 3 new structural invariants beyond Exp1009's 5D plane:
    D6. High 30x25 Stem x Wrapper Matrix Fill (MS 408 23.5% vs Latin 7.1%)
    D7. High Free Wrapper Entropy Inside Identical 3-Stem Frames (MS 408 2.04b vs Latin 0.095b)
    D8. Balanced Two-Dial Mode Factorization Wrap/Stem JSD ratio (MS 408 ~0.81-1.13x vs Latin 0.33-0.49x)

  Here we build a transparent, zero-MS408-word synthetic Two-Dial Factorized Combinatorial Code
  (`Model_2Dial_Factorized_Code`: 6 positional guilds + 30x25 Moist/Dry polarity-filtered matrix
  + independent Stem & Wrapper bifolium modes + free within-frame wrapper choice) and confront it
  against MS 408 and all 5 historical baselines from Exp1009 across the full 8D space!
  Zero historical plaintext words are claimed.
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings
from exp1009_non_prose_closed_code_historical_record_systems_structural_showdown import (
    eval_paradigm_5d,
    gen_galenic_4x4,
    gen_llullian_ars,
    gen_formulaic_ledger,
)


def shannon_h(c: Counter) -> float:
    tot = sum(c.values())
    if tot <= 0:
        return 0.0
    return float(-sum((v / tot) * math.log2(v / tot) for v in c.values() if v > 0))


def jsd_bits(p: np.ndarray, q: np.ndarray) -> float:
    p = p / max(float(p.sum()), 1e-12)
    q = q / max(float(q.sum()), 1e-12)
    m = 0.5 * (p + q)
    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / np.maximum(b[mask], 1e-15))))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def eval_extra_3d(line_stems: list[list[str]], line_wraps: list[list[str]]) -> dict:
    # D6: Top-30 Stem x Top-25 Wrapper Fill %
    sc = Counter(s for l in line_stems for s in l)
    wc = Counter(w for l in line_wraps for w in l)
    top30_s = [s for s, _ in sc.most_common(30)]
    top25_w = [w for w, _ in wc.most_common(25)]
    s_idx = {s: i for i, s in enumerate(top30_s)}
    w_idx = {w: j for j, w in enumerate(top25_w)}

    mat = np.zeros((30, 25), dtype=int)
    by_frame = defaultdict(list)
    for ls, lw in zip(line_stems, line_wraps):
        for s, w in zip(ls, lw):
            if s in s_idx and w in w_idx:
                mat[s_idx[s], w_idx[w]] += 1
        for i in range(1, len(ls) - 1):
            by_frame[(ls[i - 1], ls[i], ls[i + 1])].append(lw[i])

    fill_pct = 100.0 * int(np.sum(mat > 0)) / 750.0

    # D7: H_base(Wrap | Identical 3-Stem Frame, count >= 3)
    valid_f = [vs for vs in by_frame.values() if len(vs) >= 3]
    if valid_f:
        nt = sum(len(vs) for vs in valid_f)
        h_frame = sum(len(vs) * shannon_h(Counter(vs)) for vs in valid_f) / nt
    else:
        h_frame = 0.0

    # D8: Ward K=2 across 40 equal chunks -> Wrap/Stem JSD ratio
    n_l = len(line_stems)
    n_ch = min(40, max(6, n_l // 40))
    step = max(1, n_l // n_ch)
    chunks = []
    for ci in range(n_ch):
        sub_s = [s for l in line_stems[ci * step : (ci + 1) * step] for s in l]
        sub_w = [w for l in line_wraps[ci * step : (ci + 1) * step] for w in l]
        if sub_s:
            chunks.append(list(zip(sub_s, sub_w)))
    feats = top30_s + top25_w
    f_idx = {k: i for i, k in enumerate(feats)}
    X = np.zeros((len(chunks), len(feats)), dtype=float)
    for r_i, ch in enumerate(chunks):
        n = len(ch)
        for st, wr in ch:
            if st in f_idx:
                X[r_i, f_idx[st]] += 1.0 / n
            if wr in f_idx:
                X[r_i, f_idx[wr]] += 1.0 / n
    mu = X.mean(axis=0)
    sd = np.where(X.std(axis=0) > 1e-9, X.std(axis=0), 1.0)
    labs = fcluster(linkage((X - mu) / sd, method="ward"), t=2, criterion="maxclust")
    m1 = np.zeros((30, 25), dtype=float)
    m2 = np.zeros((30, 25), dtype=float)
    for ch, lb in zip(chunks, labs):
        tgt = m1 if lb == 1 else m2
        for st, wr in ch:
            if st in s_idx and wr in w_idx:
                tgt[s_idx[st], w_idx[wr]] += 1.0
    jsd_s = jsd_bits(m1.sum(axis=1), m2.sum(axis=1))
    jsd_w = jsd_bits(m1.sum(axis=0), m2.sum(axis=0))
    ws_ratio = min(3.0, jsd_w / max(jsd_s, 1e-6))

    return {
        "D6_matrix_fill_pct": round(fill_pct, 1),
        "D7_frame_wrapper_h_bits": round(h_frame, 3),
        "D8_mode_wrap_over_stem": round(ws_ratio, 3),
    }


def gen_2dial_factorized_code(n_lines: int = 2000, seed: int = 1018) -> tuple[list[list[str]], list[list[str]]]:
    """Zero-MS408-word Two-Dial Factorized Combinatorial Code (6 guilds + 2 independent bifolium dials + polarity exclusion)."""
    rng = np.random.default_rng(seed)
    c1 = [f"o{i}" for i in range(6)]            # W0 openers
    c4 = [f"m{i:02d}" for i in range(13)]       # Moist core (13)
    c5 = [f"d{i:02d}" for i in range(17)]       # Dry core (17)
    c6 = ["z0", "z1"]                           # Wlast closers
    mid_ext = [f"e{i:02d}" for i in range(24)]  # Lev<=1 compound-like tier
    rare = [f"r{i:04d}x" for i in range(400)]

    # 25 wrappers split into Moist (10) vs Dry (10) vs Neutral (5), with ~70% sparse/polarity mask -> ~25% fill!
    w_moist = [f"mp{i}|ms{j}" for i in range(2) for j in range(5)]
    w_dry = [f"dp{i}|ds{j}" for i in range(2) for j in range(5)]
    w_neut = [f"np0|ns{j}" for j in range(5)]
    wraps = w_moist + w_dry + w_neut

    # Build sparse polarity-compatible allowed wrapper sets per stem (~5-7 allowed wrappers per stem -> ~24% fill)
    allowed_w = {}
    for st in c4:
        pool = list(rng.choice(w_moist, size=4, replace=False)) + list(rng.choice(w_neut, size=2, replace=False)) + list(rng.choice(w_dry, size=1, replace=False))
        allowed_w[st] = pool
    for st in c5:
        pool = list(rng.choice(w_dry, size=4, replace=False)) + list(rng.choice(w_neut, size=2, replace=False)) + list(rng.choice(w_moist, size=1, replace=False))
        allowed_w[st] = pool

    # 4 latent bifolium-sheet modes rotating Stem dial & Wrapper dial independently!
    l_st, l_wr = [], []
    for li in range(n_lines):
        # Bifolium sheet = 80 lines; 2 binary dials (s_mode in {0,1}, w_mode in {0,1}, correlated 75%)
        sheet_id = li // 80
        rng_s = np.random.default_rng(seed + 500 + sheet_id)
        s_mode = sheet_id % 2
        w_mode = s_mode if rng_s.random() < 0.75 else (1 - s_mode)
        nw = int(rng.integers(7, 11))
        ls, lw = [], []
        # Mild run persistence between C4 & C5
        cur_guild = "C4" if (s_mode == 0 and rng.random() < 0.65) or (s_mode == 1 and rng.random() < 0.35) else "C5"
        for wi in range(nw):
            if wi == 0 and rng.random() < 0.30:
                st = c1[int(rng.integers(0, len(c1)))]
                wr = wraps[int(rng.integers(0, len(wraps)))]
            elif wi == nw - 1 and rng.random() < 0.25:
                st = c6[int(rng.integers(0, len(c6)))]
                wr = wraps[int(rng.integers(0, len(wraps)))]
            elif rng.random() < 0.05:
                st = rare[int(rng.integers(0, len(rare)))]
                wr = wraps[int(rng.integers(0, len(wraps)))]
            elif rng.random() < 0.12:
                st = mid_ext[int(rng.integers(0, len(mid_ext)))]
                wr = wraps[int(rng.integers(0, len(wraps)))]
            else:
                if rng.random() < 0.35:
                    cur_guild = "C4" if (s_mode == 0 and rng.random() < 0.62) or (s_mode == 1 and rng.random() < 0.38) else "C5"
                pool_s = c4 if cur_guild == "C4" else c5
                # Zipf-ish stem selection
                ps = np.exp(-0.18 * np.arange(len(pool_s)))
                ps /= ps.sum()
                st = pool_s[int(rng.choice(len(pool_s), p=ps))]
                # Independent free wrapper choice from stem's allowed set, tilted by w_mode!
                wpool = allowed_w[st]
                pw = np.ones(len(wpool), dtype=float)
                for k_i, wv in enumerate(wpool):
                    if w_mode == 0 and wv.startswith("mp"):
                        pw[k_i] *= 2.4
                    elif w_mode == 1 and wv.startswith("dp"):
                        pw[k_i] *= 2.4
                pw /= pw.sum()
                wr = wpool[int(rng.choice(len(wpool), p=pw))]
            ls.append(st)
            lw.append(wr)
        l_st.append(ls)
        l_wr.append(lw)
    return l_st, l_wr


def run_exp1018() -> dict:
    print("=== Exp1018 (325-Fig Milestone — Layer-4 Pivot): Two-Dial Factorized Code 8D Closure Showdown ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    ms_ls, ms_lw = [], []
    for r in lines:
        if r.locus_class == "P" and r.language == "B":
            ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
            if len(ws) >= 3:
                s_row, w_row = [], []
                for w in ws:
                    p, rem, s = strip_with_rings(w, r1_s, r3_s)
                    s_row.append(rem if rem else w)
                    w_row.append(f"{p}|{s}")
                ms_ls.append(s_row)
                ms_lw.append(w_row)

    celsus = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").lower())[:18000]
    cel_ls = [celsus[i : i + 9] for i in range(0, len(celsus) - 9, 9)]
    cel_lw = [[f"{w[:1]}|{w[-2:]}" for w in l] for l in cel_ls]
    cap_ls = [[w[:3] for w in l] for l in cel_ls]
    cap_lw = [[f"|{w[-1]}" for w in l] for l in cel_ls]

    gal_ls, gal_lw = gen_galenic_4x4()
    llu_ls, llu_lw = gen_llullian_ars()
    led_ls, led_lw = gen_formulaic_ledger()
    td_ls, td_lw = gen_2dial_factorized_code()

    raw_specs = [
        ("MS408_CurrierB_Real", ms_ls, ms_lw, 10180),
        ("Model_2Dial_Factorized_Code", td_ls, td_lw, 10181),
        ("Sys2_Llullian_Combinatorial", llu_ls, llu_lw, 10182),
        ("Sys3_Formulaic_Recipe_Ledger", led_ls, led_lw, 10183),
        ("Sys4_Cappelli_Abbrev_Latin", cap_ls, cap_lw, 10184),
        ("Base_Celsus_Narrative_Prose", cel_ls, cel_lw, 10185),
        ("Sys1_Galenic_Humoral_4x4", gal_ls, gal_lw, 10186),
    ]

    systems = []
    for name, ls, lw, sd in raw_specs:
        d5 = eval_paradigm_5d(name, ls, lw, seed=sd)
        d3 = eval_extra_3d(ls, lw)
        d5.update(d3)
        systems.append(d5)

    ms = systems[0]
    keys = [
        "D1_exclusivity_delta_pmi", "D2_slot_mi_bits", "D3_top50_topic_share_pct",
        "D4_svd_pr_60", "D5_top50_asym_pct",
        "D6_matrix_fill_pct", "D7_frame_wrapper_h_bits", "D8_mode_wrap_over_stem",
    ]
    stds = [max(float(np.std([s[k] for s in systems])), 1e-6) for k in keys]
    for s in systems:
        s["d_8d"] = round(float(np.sqrt(np.mean([((s[k] - ms[k]) / sd) ** 2 for k, sd in zip(keys, stds)]))), 3)
    systems.sort(key=lambda x: x["d_8d"])

    print("  --- 8D Two-Dial Factorized Code vs Historical Systems Showdown ---")
    for s in systems:
        print(
            f"    {s['name']:28s}: d8D={s['d_8d']:.3f} | "
            f"Fill={s['D6_matrix_fill_pct']:4.1f}% | FrameH={s['D7_frame_wrapper_h_bits']:.2f}b | "
            f"W/S={s['D8_mode_wrap_over_stem']:.2f}x | Top50={s['D3_top50_topic_share_pct']:4.1f}% | Asym={s['D5_top50_asym_pct']:4.1f}%"
        )

    out = {
        "experiment": "Exp1018_325Fig_Milestone_Two_Dial_Factorized_Combinatorial_Code_8D_Closure",
        "ranked_systems_8d": systems,
        "plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp1018_325fig_milestone_two_dial_factorized_combinatorial_code_8d_closure.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    return out


if __name__ == "__main__":
    run_exp1018()
