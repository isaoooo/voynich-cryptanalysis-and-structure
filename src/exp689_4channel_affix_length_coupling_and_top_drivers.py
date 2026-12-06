#!/usr/bin/env python3
"""
Exp689 (Breakthrough 1): 4-Channel Morphological Decomposition & Causal Ablation of MS 408's
Lag-1 Adjacent Word-Length Coupling (z = +19.97, Affix Len r = +0.189)
============================================================================================
Exp686 proved MS 408's positive adj_len_r (+0.1703, p=2.0e-198) is strictly local lag-1
within-line (z=+19.97, lag-2 z=-1.50 NULL, wrap p=0.52 NULL) and driven 2.65x more by
stripped affix length (+0.189) than peeled stem length (+0.071).

This experiment decomposes that lag-1 coupling into the 4 exact cross-word affix channels:
  1. Seam:      Suf_len(i)  -> Pref_len(i+1)
  2. Pref-Pref: Pref_len(i) -> Pref_len(i+1)
  3. Suf-Suf:   Suf_len(i)  -> Suf_len(i+1)
  4. Outer:     Pref_len(i) -> Suf_len(i+1)
  5. Stem-Stem: Stem_len(i) -> Stem_len(i+1)
each tested against 200x within-line word-order shuffles (controlling finite-line bias) across
Full MS 408, Currier A, Currier B, Odd, and Even folios!

We also run targeted mechanism ablations (removing len<=2 short particles, removing qo-,
removing -edy, removing -aiin/-ain) and rank the exact top (W_i, W_{i+1}) length-covariance drivers!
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

PREFIXES = ("qok", "qot", "qo", "ch", "sh", "ok", "ot", "o", "d", "y")
SUFFIXES = ("aiin", "ain", "edy", "ody", "dy", "ey", "hy", "ky", "ly", "ry", "in", "ol", "or", "al", "ar", "am", "om", "m", "y")


def split_morph(w: str) -> tuple[str, str, str]:
    pref = ""
    s = w
    for p in PREFIXES:
        if s.startswith(p) and len(s) - len(p) >= 2:
            pref = p
            s = s[len(p):]
            break
    suf = ""
    for sf in SUFFIXES:
        if s.endswith(sf) and len(s) - len(sf) >= 1:
            suf = sf
            s = s[:-len(sf)]
            break
    return pref, s, suf


def safe_spearman(x, y):
    if len(x) < 20:
        return 0.0, 1.0
    r, p = spearmanr(x, y)
    return (0.0, 1.0) if np.isnan(r) else (float(r), float(p))


def eval_channels(lines_morph: list[list[tuple[int, int, int, int]]], n_shuf: int = 200, seed: int = 689) -> dict:
    # Each token is (wlen, plen, slen, flen)
    ch_specs = [
        ("Total_WLen", 0, 0),
        ("Seam_Suf_to_NextPref", 3, 1),
        ("Pref_to_NextPref", 1, 1),
        ("Suf_to_NextSuf", 3, 3),
        ("Outer_Pref_to_NextSuf", 1, 3),
        ("Stem_to_NextStem", 2, 2),
        ("Affix_to_NextAffix", -1, -1),
    ]

    def extract(lns):
        data = {nm: ([], []) for nm, _, _ in ch_specs}
        for ln in lns:
            for j in range(len(ln) - 1):
                a, b = ln[j], ln[j + 1]
                for nm, ia, ib in ch_specs:
                    va = (a[1] + a[3]) if ia == -1 else a[ia]
                    vb = (b[1] + b[3]) if ib == -1 else b[ib]
                    data[nm][0].append(va)
                    data[nm][1].append(vb)
        return data

    obs_d = extract(lines_morph)
    obs_res = {}
    for nm, _, _ in ch_specs:
        r, p = safe_spearman(obs_d[nm][0], obs_d[nm][1])
        obs_res[nm] = {"obs_r": r, "obs_p": p, "n": len(obs_d[nm][0])}

    rng = np.random.default_rng(seed)
    shuf_rs = {nm: [] for nm, _, _ in ch_specs}
    for _ in range(n_shuf):
        shuf_lns = []
        for ln in lines_morph:
            perm = ln.copy()
            rng.shuffle(perm)
            shuf_lns.append(perm)
        sd = extract(shuf_lns)
        for nm, _, _ in ch_specs:
            r, _ = safe_spearman(sd[nm][0], sd[nm][1])
            shuf_rs[nm].append(r)

    out = {}
    for nm, _, _ in ch_specs:
        obs_r = obs_res[nm]["obs_r"]
        mu = float(np.mean(shuf_rs[nm]))
        sd = float(np.std(shuf_rs[nm]))
        z = (obs_r - mu) / sd if sd > 1e-9 else 0.0
        p_emp = float((1 + sum(abs(v - mu) >= abs(obs_r - mu) for v in shuf_rs[nm])) / (n_shuf + 1))
        out[nm] = {
            "n": obs_res[nm]["n"],
            "obs_r": round(obs_r, 4),
            "obs_p": float(f"{obs_res[nm]['obs_p']:.3e}"),
            "shuf_mean_r": round(mu, 4),
            "excess_r": round(obs_r - mu, 4),
            "perm_z": round(float(z), 2),
            "perm_p": round(p_emp, 4),
        }
    return out


def run_exp689() -> dict:
    lines, _, folio_meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    p_lines = [ln for ln in lines if ln.locus_class == "P" and len(ln.tokens) >= 2]

    folio_order = sorted({ln.folio for ln in p_lines})
    folio_idx = {f: i for i, f in enumerate(folio_order)}

    all_m, curA_m, curB_m, odd_m, even_m = [], [], [], [], []
    all_ws_lines = []
    for ln in p_lines:
        ws = [t.word for t in ln.tokens]
        all_ws_lines.append(ws)
        ml = []
        for w in ws:
            p, s, f = split_morph(w)
            ml.append((len(w), len(p), len(s), len(f)))
        all_m.append(ml)
        dial = folio_meta.get(ln.folio, {}).get("L", "?")
        if dial == "A":
            curA_m.append(ml)
        elif dial == "B":
            curB_m.append(ml)
        if folio_idx[ln.folio] % 2 == 0:
            odd_m.append(ml)
        else:
            even_m.append(ml)

    ch_all = eval_channels(all_m, n_shuf=200, seed=689)
    ch_A = eval_channels(curA_m, n_shuf=100, seed=690)
    ch_B = eval_channels(curB_m, n_shuf=100, seed=691)
    ch_Odd = eval_channels(odd_m, n_shuf=100, seed=692)
    ch_Even = eval_channels(even_m, n_shuf=100, seed=693)

    # Targeted Ablations on within-line lag-1 Total_WLen (with 100x within-line shuffle)
    def run_ablation(filter_fn):
        a_lns = []
        for ws in all_ws_lines:
            kept = [w for w in ws if filter_fn(w)]
            if len(kept) >= 2:
                a_lns.append([(len(w), 0, 0, 0) for w in kept])
        # Compute Total_WLen vs 100x within-line shuffle
        xa, xb = [], []
        for ln in a_lns:
            for j in range(len(ln) - 1):
                xa.append(ln[j][0]); xb.append(ln[j + 1][0])
        obs_r, obs_p = safe_spearman(xa, xb)
        rng = np.random.default_rng(6891)
        sh = []
        for _ in range(100):
            sa, sb = [], []
            for ln in a_lns:
                perm = [x[0] for x in ln]
                rng.shuffle(perm)
                for j in range(len(perm) - 1):
                    sa.append(perm[j]); sb.append(perm[j + 1])
            sr, _ = safe_spearman(sa, sb)
            sh.append(sr)
        mu, sd = float(np.mean(sh)), float(np.std(sh))
        z = (obs_r - mu) / sd if sd > 1e-9 else 0.0
        return {"n_pairs": len(xa), "obs_r": round(obs_r, 4), "obs_p": float(f"{obs_p:.3e}"), "shuf_r": round(mu, 4), "excess_r": round(obs_r - mu, 4), "perm_z": round(float(z), 2)}

    ablations = {
        "Baseline_All_Words": run_ablation(lambda w: True),
        "Drop_Short_len_le2": run_ablation(lambda w: len(w) >= 3),
        "Drop_Short_len_le3": run_ablation(lambda w: len(w) >= 4),
        "Drop_qo_Words": run_ablation(lambda w: not w.startswith("qo")),
        "Drop_edy_Words": run_ablation(lambda w: not w.endswith("edy")),
        "Drop_aiin_ain_Words": run_ablation(lambda w: not (w.endswith("aiin") or w.endswith("ain"))),
        "Drop_qo_AND_edy": run_ablation(lambda w: (not w.startswith("qo")) and (not w.endswith("edy"))),
    }

    # Covariance contribution by (Suf_i, Pref_{i+1}) category
    all_lens = [len(w) for ws in all_ws_lines for w in ws]
    mu_len = float(np.mean(all_lens))
    cov_by_pair = defaultdict(float)
    cnt_by_pair = Counter()
    tot_cov = 0.0
    for ws in all_ws_lines:
        for j in range(len(ws) - 1):
            w1, w2 = ws[j], ws[j + 1]
            c = (len(w1) - mu_len) * (len(w2) - mu_len)
            tot_cov += c
            _, _, sf1 = split_morph(w1)
            pr2, _, _ = split_morph(w2)
            key = f"{sf1 or 'BARE'}->{pr2 or 'BARE'}"
            cov_by_pair[key] += c
            cnt_by_pair[key] += 1

    top_pos_drivers = sorted(cov_by_pair.items(), key=lambda kv: kv[1], reverse=True)[:10]
    top_drivers_list = [
        {"seam_pair": k, "n": cnt_by_pair[k], "cov_share_pct": round(100.0 * v / tot_cov, 2)}
        for k, v in top_pos_drivers
    ]

    # Identify #1 channel by |perm_z|
    four_ch = ["Seam_Suf_to_NextPref", "Pref_to_NextPref", "Suf_to_NextSuf", "Outer_Pref_to_NextSuf"]
    ranked_4 = sorted(four_ch, key=lambda k: ch_all[k]["excess_r"], reverse=True)

    out = {
        "experiment": "Exp689 (Breakthrough 1): 4-Channel Morphological Decomposition & Causal Ablation of Lag-1 Adj-Len Coupling",
        "channels_full_ms408": ch_all,
        "channels_currier_A": ch_A,
        "channels_currier_B": ch_B,
        "channels_odd_folios": ch_Odd,
        "channels_even_folios": ch_Even,
        "ablations": ablations,
        "top10_seam_covariance_drivers": top_drivers_list,
        "summary": {
            "rank1_affix_channel": ranked_4[0],
            "rank1_excess_r": ch_all[ranked_4[0]]["excess_r"],
            "rank1_perm_z": ch_all[ranked_4[0]]["perm_z"],
            "seam_excess_r": ch_all["Seam_Suf_to_NextPref"]["excess_r"],
            "seam_perm_z": ch_all["Seam_Suf_to_NextPref"]["perm_z"],
            "pref_pref_excess_r": ch_all["Pref_to_NextPref"]["excess_r"],
            "pref_pref_perm_z": ch_all["Pref_to_NextPref"]["perm_z"],
            "suf_suf_excess_r": ch_all["Suf_to_NextSuf"]["excess_r"],
            "suf_suf_perm_z": ch_all["Suf_to_NextSuf"]["perm_z"],
            "stem_stem_excess_r": ch_all["Stem_to_NextStem"]["excess_r"],
            "stem_stem_perm_z": ch_all["Stem_to_NextStem"]["perm_z"],
            "drop_len_le2_excess_r": ablations["Drop_Short_len_le2"]["excess_r"],
            "drop_qo_edy_excess_r": ablations["Drop_qo_AND_edy"]["excess_r"],
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp689_4channel_affix_length_coupling_and_top_drivers.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=" * 94)
    print("EXP689 — 4-CHANNEL AFFIX-LENGTH COUPLING & CAUSAL ABLATIONS")
    print("=" * 94)
    for nm, d in ch_all.items():
        print(f"  {nm:24s} | obs={d['obs_r']:+.4f} | shuf={d['shuf_mean_r']:+.4f} | excess={d['excess_r']:+.4f} | z={d['perm_z']:+6.2f} (p={d['perm_p']:.4f})")
    print("\nCurrier A vs B (excess_r / perm_z):")
    for nm in four_ch + ["Stem_to_NextStem"]:
        print(f"  {nm:24s} | CurA={ch_A[nm]['excess_r']:+.4f} (z={ch_A[nm]['perm_z']:+5.2f}) | CurB={ch_B[nm]['excess_r']:+.4f} (z={ch_B[nm]['perm_z']:+5.2f})")
    print("\nTargeted Ablations:")
    for nm, d in ablations.items():
        print(f"  {nm:24s} | obs={d['obs_r']:+.4f} | excess={d['excess_r']:+.4f} | z={d['perm_z']:+6.2f} (n={d['n_pairs']})")
    print("\nTop-5 Seam Covariance Drivers:")
    for d in top_drivers_list[:5]:
        print(f"  {d['seam_pair']:18s} | share={d['cov_share_pct']:5.2f}% (n={d['n']})")
    return out


if __name__ == "__main__":
    run_exp689()
