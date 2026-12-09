#!/usr/bin/env python3
"""
Exp1204 — Pinpointing the Source of the Residual Same-Line k->t Coupling (+1.64 pp, z=+4.11):
Folio/Paragraph-Stratified Slot Shuffles (Simpson's Paradox Control) & R1 Prefix-Pair Decomposition.

Directly dissects Exp1199's residual same-line k->t ordering excess (+1.64 pp, z=+4.11 on Full Prose;
+2.93 pp, z=+4.96 on ZL==IT Unanimous) after global (L, i) marginal-position control, with ZERO
synthetic model expansion:
  1. Part 1 (Hierarchical Stratified Shuffles — Eliminating Simpson's Paradox):
     - Compares 5 progressively tighter marginal-position-preserving null models (400x each):
       (a) Global_(L, i): exact (L, i) across all lines in corpus (Exp1199 baseline)
       (b) Section_(Sec, L, i): exact (L, i) strictly within each (Currier, Section)
       (c) Folio_Exact_(Folio, L, i): exact (L, i) strictly within each folio
       (d) Folio_RelPosBin_(Folio, 5-bin rel_pos): preserves folio lexical composition AND 5-bin
           interior relative position while maintaining high permutation mobility (avoiding frozen strata!)
       (e) Paragraph_RelPosBin_(Para, 3-bin rel_pos): preserves paragraph lexical composition AND
           Early/Mid/Late interior slot while maintaining high mobility.
     - Reports exact token-mobility fraction for every stratification level.
     - Tested on Full Prose, Currier B, Currier A, and ZL==IT Unanimous.
  2. Part 2 (R1 Prefix-Pair & Specific Lexical-Pair Decomposition + Leave-One-Out Test):
     - Decomposes all same-line interior (k-only, t-only) pairs by their (R1_k, R1_t) prefix pair.
     - Compares observed k_before_t vs Global_(L, i) null and Folio_RelPosBin null for every major
       (R1_k, R1_t) pair, computing residual excess pairs and share of the total +1.64 pp excess.
     - Runs Leave-One-Out (removing top-1, top-2, top-3 R1 pairs) to test localization vs diffusion.

Zero historical plaintext words are claimed.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp1157_clean31_prose_independent_labels_volvelle_dfa_and_reuse_audit import strip_with_rings
from exp1165_full_codex_zl_it_consensus_vocab_hapax_zipf_and_lev1_audit import parse_ivtff_loci_map
from exp1168_zl_it_unanimous_lines_lag1_delta_ring1_and_k108_coverage_audit import parse_zl_prose_lines_ordered
from exp1202_stars_q20_h3_folio_y_qot_ot_drop_recto_verso_and_cross_section import classify_section_full
from ivtff_parser import parse_ivtff

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
IT_PATH = ROOT / "data" / "transcriptions" / "IT2a-n.txt"
OUT_JSON = ROOT / "results" / "exp1204_kt_residual_coupling_simpson_stratified_shuffle_and_r1_pair_decomposition.json"


def count_kt_from_lines_enc(lines_enc: list[np.ndarray]) -> tuple[int, int, int, int, int, int]:
    kt_all = tk_all = kt_l1 = tk_l1 = kt_l2 = tk_l2 = 0
    for enc in lines_enc:
        ks = np.where(enc == 1)[0]
        if ks.size == 0:
            continue
        ts = np.where(enc == 2)[0]
        if ts.size == 0:
            continue
        diff = ts[:, None] - ks[None, :]
        kt_all += int(np.sum(diff > 0))
        tk_all += int(np.sum(diff < 0))
        kt_l1 += int(np.sum(diff == 1))
        tk_l1 += int(np.sum(diff == -1))
        kt_l2 += int(np.sum(diff >= 2))
        tk_l2 += int(np.sum(diff <= -2))
    return kt_all, tk_all, kt_l1, tk_l1, kt_l2, tk_l2


def stratified_token_shuffle(
    records: list[dict],
    key_fn,
    n_shuf: int = 400,
    seed: int = 1204,
) -> dict:
    """
    Records: list of dicts with 'enc' (1D int8 array of interior tokens: 1=k, 2=t, 0=other),
    'L', 'section', 'folio', 'para_id'.
    key_fn(rec, idx_in_seg, seg_len) -> stratum key.
    Shuffles token labels strictly within each stratum, preserving exact stratum counts & positions.
    """
    rng = np.random.default_rng(seed)
    n_lines = len(records)
    seg_lens = [len(r["enc"]) for r in records]
    offsets = np.zeros(n_lines + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(seg_lens)
    total_toks = int(offsets[-1])

    flat_orig = np.concatenate([r["enc"] for r in records]) if records else np.empty(0, dtype=np.int8)
    strata: dict[tuple, list[int]] = defaultdict(list)
    for li, r in enumerate(records):
        sl = seg_lens[li]
        base = int(offsets[li])
        for i in range(sl):
            strata[key_fn(r, i, sl)].append(base + i)

    # Convert strata to numpy index arrays; compute mobility fraction (strata with size >= 2)
    strata_arrs = [np.array(idxs, dtype=np.int64) for idxs in strata.values() if len(idxs) >= 2]
    movable_toks = sum(a.size for a in strata_arrs)
    mobility_pct = round(100.0 * movable_toks / max(1, total_toks), 2)

    obs_kt, obs_tk, obs_l1_kt, obs_l1_tk, obs_l2_kt, obs_l2_tk = count_kt_from_lines_enc([r["enc"] for r in records])
    obs_all_pct = 100.0 * obs_kt / max(1, obs_kt + obs_tk)
    obs_l1_pct = 100.0 * obs_l1_kt / max(1, obs_l1_kt + obs_l1_tk)
    obs_l2_pct = 100.0 * obs_l2_kt / max(1, obs_l2_kt + obs_l2_tk)

    null_all = np.empty(n_shuf, dtype=np.float64)
    null_l1 = np.empty(n_shuf, dtype=np.float64)
    null_l2 = np.empty(n_shuf, dtype=np.float64)

    for s in range(n_shuf):
        flat = flat_orig.copy()
        for idxs in strata_arrs:
            flat[idxs] = flat[idxs[rng.permutation(idxs.size)]]
        shuf_lines = [flat[offsets[li]:offsets[li + 1]] for li in range(n_lines)]
        kt, tk, l1k, l1t, l2k, l2t = count_kt_from_lines_enc(shuf_lines)
        null_all[s] = 100.0 * kt / max(1, kt + tk)
        null_l1[s] = 100.0 * l1k / max(1, l1k + l1t)
        null_l2[s] = 100.0 * l2k / max(1, l2k + l2t)

    def pack(op: float, kt: int, tk: int, arr: np.ndarray) -> dict:
        mu = float(arr.mean())
        sd = float(arr.std(ddof=1))
        z = (op - mu) / max(1e-9, sd)
        p_ge = float((np.sum(arr >= op) + 1) / (n_shuf + 1))
        p_le = float((np.sum(arr <= op) + 1) / (n_shuf + 1))
        return {
            "obs_k_before_t": kt,
            "obs_t_before_k": tk,
            "obs_pct": round(op, 2),
            "null_mean_pct": round(mu, 2),
            "null_sd_pct": round(sd, 3),
            "residual_pp": round(op - mu, 2),
            "residual_z": round(float(z), 2),
            "p_two_sided": round(min(1.0, 2.0 * min(p_ge, p_le)), 5),
        }

    return {
        "n_lines": n_lines,
        "mobility_pct": mobility_pct,
        "all_lags": pack(obs_all_pct, obs_kt, obs_tk, null_all),
        "lag1": pack(obs_l1_pct, obs_l1_kt, obs_l1_tk, null_l1),
        "lag2plus": pack(obs_l2_pct, obs_l2_kt, obs_l2_tk, null_l2),
    }


def run_exp1204() -> dict:
    if OUT_JSON.is_file() and not ZL_PATH.is_file():
        return json.loads(OUT_JSON.read_text(encoding="utf-8"))

    _, _, meta = parse_ivtff(str(ZL_PATH), exclude_uncertain=True)
    zl_ordered = parse_zl_prose_lines_ordered(ZL_PATH)
    it_map = parse_ivtff_loci_map(IT_PATH)
    all_toks = [w for ln in zl_ordered for w in ln["tokens"] if w]
    r1_raw, _, r3_raw, _ = extract_volvelle_108(all_toks, 18, 72, 18)
    r1_bank = sorted([x for x in r1_raw if x], key=len, reverse=True)
    r3_bank = sorted([x for x in r3_raw if x], key=len, reverse=True)

    def get_r1(w: str) -> str:
        r1, _, _ = strip_with_rings(w, r1_bank, r3_bank)
        return r1 if r1 else "NONE"

    recs_full = []
    recs_A = []
    recs_B = []
    recs_unan = []

    for ln in zl_ordered:
        ws = [w for w in ln["tokens"] if w]
        L = len(ws)
        if L < 5:
            continue
        fol = ln["folio"]
        cur = meta.get(fol, {}).get("L", "?")
        sec = classify_section_full(cur, meta.get(fol, {}).get("I", "?"))
        seg = ws[1:-1]
        enc = np.array(
            [1 if ("k" in w and "t" not in w) else (2 if ("t" in w and "k" not in w) else 0) for w in seg],
            dtype=np.int8,
        )
        r1s = [get_r1(w) for w in seg]
        rec = {
            "folio": fol,
            "currier": cur,
            "section": sec,
            "para_id": ln["para_id"],
            "L": L,
            "seg": seg,
            "r1s": r1s,
            "enc": enc,
        }
        recs_full.append(rec)
        if cur == "A":
            recs_A.append(rec)
        elif cur == "B":
            recs_B.append(rec)
        key = (fol, ln["lid"])
        if key in it_map and it_map[key]["tokens"] == ws:
            recs_unan.append(rec)

    # Part 1: Hierarchical Stratified Shuffles (Simpson's Paradox Control)
    def rel_bin(i: int, sl: int, n_bins: int) -> int:
        if sl <= 1:
            return 0
        rel = i / (sl - 1)
        return min(n_bins - 1, int(rel * n_bins))

    strat_fns = {
        "Global_Li": lambda r, i, sl: (r["L"], i),
        "Section_Li": lambda r, i, sl: (r["section"], r["L"], i),
        "Folio_Exact_Li": lambda r, i, sl: (r["folio"], r["L"], i),
        "Folio_RelPos5Bin": lambda r, i, sl: (r["folio"], rel_bin(i, sl, 5)),
        "Para_RelPos3Bin": lambda r, i, sl: (r["para_id"], rel_bin(i, sl, 3)),
    }

    part1_simpson = {}
    for cname, crecs, base_seed in [
        ("Full_Prose", recs_full, 120410),
        ("Currier_B", recs_B, 120420),
        ("Currier_A", recs_A, 120430),
        ("ZL_IT_Unanimous", recs_unan, 120440),
    ]:
        part1_simpson[cname] = {}
        for idx, (sname, fn) in enumerate(strat_fns.items()):
            part1_simpson[cname][sname] = stratified_token_shuffle(crecs, fn, n_shuf=400, seed=base_seed + idx)

    # Part 2: R1 Prefix-Pair Decomposition & Leave-One-Out on Full Prose
    # Map each unique (type, R1) to an integer code so we can track exact (R1_k, R1_t) pairs under both obs and null!
    r1_list = sorted({r1 for r in recs_full for r1 in r["r1s"]})
    r1_to_id = {r1: idx for idx, r1 in enumerate(r1_list)}

    # Encode interior tokens as: 0 = non-k/t; +(r1_id + 1) = k-only with R1; -(r1_id + 1) = t-only with R1
    seg_lens = [len(r["enc"]) for r in recs_full]
    offsets = np.zeros(len(recs_full) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(seg_lens)
    flat_r1_enc = np.zeros(int(offsets[-1]), dtype=np.int16)
    for li, r in enumerate(recs_full):
        base = int(offsets[li])
        for i, (e, r1) in enumerate(zip(r["enc"], r["r1s"])):
            if e == 1:
                flat_r1_enc[base + i] = r1_to_id[r1] + 1
            elif e == 2:
                flat_r1_enc[base + i] = -(r1_to_id[r1] + 1)

    def count_r1_pairs(flat_arr: np.ndarray) -> tuple[Counter, Counter]:
        c_kt = Counter()
        c_tk = Counter()
        for li in range(len(recs_full)):
            seg = flat_arr[offsets[li]:offsets[li + 1]]
            ks = np.where(seg > 0)[0]
            if ks.size == 0:
                continue
            ts = np.where(seg < 0)[0]
            if ts.size == 0:
                continue
            for ki in ks:
                rk = int(seg[ki]) - 1
                for ti in ts:
                    rt = int(-seg[ti]) - 1
                    if ti > ki:
                        c_kt[(rk, rt)] += 1
                    elif ti < ki:
                        c_tk[(rk, rt)] += 1
        return c_kt, c_tk

    obs_r1_kt, obs_r1_tk = count_r1_pairs(flat_r1_enc)

    # Run 200x Global_(L, i) shuffle AND 200x Folio_RelPos5Bin shuffle keeping R1 labels attached to k/t tokens
    def r1_pair_null(key_fn, n_shuf: int = 200, seed: int = 120499) -> tuple[dict, dict]:
        rng = np.random.default_rng(seed)
        strata: dict[tuple, list[int]] = defaultdict(list)
        for li, r in enumerate(recs_full):
            sl = seg_lens[li]
            base = int(offsets[li])
            for i in range(sl):
                strata[key_fn(r, i, sl)].append(base + i)
        strata_arrs = [np.array(idxs, dtype=np.int64) for idxs in strata.values() if len(idxs) >= 2]
        sum_kt: dict[tuple[int, int], float] = defaultdict(float)
        sum_tk: dict[tuple[int, int], float] = defaultdict(float)
        for _ in range(n_shuf):
            fl = flat_r1_enc.copy()
            for idxs in strata_arrs:
                fl[idxs] = fl[idxs[rng.permutation(idxs.size)]]
            ck, ct = count_r1_pairs(fl)
            for p, v in ck.items():
                sum_kt[p] += v
            for p, v in ct.items():
                sum_tk[p] += v
        mean_kt = {p: v / n_shuf for p, v in sum_kt.items()}
        mean_tk = {p: v / n_shuf for p, v in sum_tk.items()}
        return mean_kt, mean_tk

    glob_kt_null, glob_tk_null = r1_pair_null(strat_fns["Global_Li"], n_shuf=200, seed=120481)
    fol5_kt_null, fol5_tk_null = r1_pair_null(strat_fns["Folio_RelPos5Bin"], n_shuf=200, seed=120482)

    all_pair_keys = sorted(set(obs_r1_kt.keys()) | set(obs_r1_tk.keys()))
    total_obs_kt = sum(obs_r1_kt.values())
    total_obs_tk = sum(obs_r1_tk.values())
    total_obs = total_obs_kt + total_obs_tk
    total_glob_kt = sum(glob_kt_null.values())
    total_glob_tk = sum(glob_tk_null.values())
    total_excess_kt_net = (total_obs_kt - total_obs_tk) - (total_glob_kt - total_glob_tk)

    r1_pair_rows = []
    for (rk, rt) in all_pair_keys:
        okt = obs_r1_kt[(rk, rt)]
        otk = obs_r1_tk[(rk, rt)]
        tot = okt + otk
        if tot < 30:
            continue
        gkt = glob_kt_null.get((rk, rt), 0.0)
        gtk = glob_tk_null.get((rk, rt), 0.0)
        fkt = fol5_kt_null.get((rk, rt), 0.0)
        ftk = fol5_tk_null.get((rk, rt), 0.0)
        obs_pct = 100.0 * okt / tot
        g_pct = 100.0 * gkt / max(1e-9, gkt + gtk)
        f_pct = 100.0 * fkt / max(1e-9, fkt + ftk)
        # Excess k-before-t counts above Global null (holding pair total fixed at tot)
        exp_kt_g = tot * (g_pct / 100.0)
        exp_kt_f = tot * (f_pct / 100.0)
        excess_kt_g = okt - exp_kt_g
        excess_kt_f = okt - exp_kt_f
        r1_pair_rows.append({
            "r1_k": r1_list[rk],
            "r1_t": r1_list[rt],
            "total": tot,
            "obs_kt": okt,
            "obs_tk": otk,
            "obs_pct": round(obs_pct, 2),
            "global_null_pct": round(g_pct, 2),
            "folio5_null_pct": round(f_pct, 2),
            "res_vs_global_pp": round(obs_pct - g_pct, 2),
            "res_vs_folio5_pp": round(obs_pct - f_pct, 2),
            "excess_kt_pairs_vs_global": round(float(excess_kt_g), 1),
            "excess_kt_pairs_vs_folio5": round(float(excess_kt_f), 1),
        })

    top_by_excess_global = sorted(r1_pair_rows, key=lambda x: -x["excess_kt_pairs_vs_global"])[:12]
    top_by_volume = sorted(r1_pair_rows, key=lambda x: -x["total"])[:12]

    # Leave-One-Out check: exclude top-1, top-3, top-5 excess R1 pairs and recompute overall Global & Folio5 residual
    loo_results = {}
    for k_drop in (1, 3, 5):
        drop_set = {(r1_to_id[x["r1_k"]], r1_to_id[x["r1_t"]]) for x in top_by_excess_global[:k_drop]}
        rem_okt = sum(v for p, v in obs_r1_kt.items() if p not in drop_set)
        rem_otk = sum(v for p, v in obs_r1_tk.items() if p not in drop_set)
        rem_gkt = sum(v for p, v in glob_kt_null.items() if p not in drop_set)
        rem_gtk = sum(v for p, v in glob_tk_null.items() if p not in drop_set)
        rem_fkt = sum(v for p, v in fol5_kt_null.items() if p not in drop_set)
        rem_ftk = sum(v for p, v in fol5_tk_null.items() if p not in drop_set)
        obs_p = 100.0 * rem_okt / max(1, rem_okt + rem_otk)
        g_p = 100.0 * rem_gkt / max(1e-9, rem_gkt + rem_gtk)
        f_p = 100.0 * rem_fkt / max(1e-9, rem_fkt + rem_ftk)
        loo_results[f"drop_top{k_drop}_r1_pairs"] = {
            "dropped_pairs": [f"{x['r1_k']}->{x['r1_t']}" for x in top_by_excess_global[:k_drop]],
            "remaining_total_pairs": rem_okt + rem_otk,
            "obs_pct": round(obs_p, 2),
            "global_null_pct": round(g_p, 2),
            "res_vs_global_pp": round(obs_p - g_p, 2),
            "folio5_null_pct": round(f_p, 2),
            "res_vs_folio5_pp": round(obs_p - f_p, 2),
        }

    fp = part1_simpson["Full_Prose"]
    un = part1_simpson["ZL_IT_Unanimous"]

    result = {
        "experiment": "Exp1204",
        "title": "Source of Residual Same-Line k->t Coupling: Folio/Paragraph Stratified Shuffles (Simpson Control) & R1 Pair Decomposition",
        "part1_hierarchical_simpson_control": part1_simpson,
        "part2_r1_pair_decomposition": {
            "total_obs_pairs": total_obs,
            "total_excess_kt_net_vs_global": round(float(total_excess_kt_net), 1),
            "top12_by_excess_vs_global": top_by_excess_global,
            "top12_by_volume": top_by_volume,
            "leave_one_out_sensitivity": loo_results,
        },
        "summary": {
            "full_prose_simpson_ladder_res_pp_z": {
                k: [
                    fp[k]["all_lags"]["obs_pct"],
                    fp[k]["all_lags"]["null_mean_pct"],
                    fp[k]["all_lags"]["residual_pp"],
                    fp[k]["all_lags"]["residual_z"],
                    fp[k]["mobility_pct"],
                ]
                for k in strat_fns
            },
            "zl_it_unanimous_simpson_ladder_res_pp_z": {
                k: [
                    un[k]["all_lags"]["obs_pct"],
                    un[k]["all_lags"]["null_mean_pct"],
                    un[k]["all_lags"]["residual_pp"],
                    un[k]["all_lags"]["residual_z"],
                    un[k]["mobility_pct"],
                ]
                for k in strat_fns
            },
            "top5_excess_r1_pairs": [
                (f"{x['r1_k']}->{x['r1_t']}", x["total"], x["res_vs_global_pp"], x["res_vs_folio5_pp"], x["excess_kt_pairs_vs_global"])
                for x in top_by_excess_global[:5]
            ],
            "loo_drop_top3_res_global_vs_folio5": [
                loo_results["drop_top3_r1_pairs"]["res_vs_global_pp"],
                loo_results["drop_top3_r1_pairs"]["res_vs_folio5_pp"],
            ],
            "verdict": "KT_RESIDUAL_SIMPSON_AND_R1_PAIR_DISSECTED",
        },
        "historical_plaintext_words_claimed": 0,
    }

    OUT_JSON.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    res = run_exp1204()
    print(json.dumps(res["summary"], indent=2))
