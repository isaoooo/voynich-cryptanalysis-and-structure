#!/usr/bin/env python3
"""
Exp1207 — Closing the k<->t Series: Same-R2-Stem Control, Strict Line-Interior (Excl. W0/Wlast)
Simpson-Controlled Shuffle & lag=1 vs lag>=2 Driver Decomposition in Currier B.

Prior-Experiment Content Verification Gate (Delta vs Exp453/457/467/471/544/672/1193/1196/1199/1204):
  - Exp453/457/467/471 analyzed W0 left-margin anti-repetition and peeled stems; Exp1193/1196/1199/1204
    established the 1-char k<->t rightward shift (75.2%), resolved 150-dpi ink as an x-position artifact,
    and proved Currier B same-line k->t survives Folio/Paragraph stratified shuffles (+1.51/+1.90 pp).
  - Exp1207 tests the final 3 unresolved mechanisms to formally close the k<->t investigation line:
    1. Part 1 (Same-R2-Stem vs Different-R2-Stem Same-Line k->t): tests whether k->t ordering holds
       within same-stem pairs (same R2 root, e.g., qok+R2 ... ot+R2) vs cross-stem pairs, with
       Para_RelPos3Bin stratified shuffles (400x).
    2. Part 2 (Strict Line-Interior [W1..W_{L-2}] vs Boundary-Involving [W0/Wlast]): tests whether the
       Currier B residual coupling survives after stripping W0 and Wlast completely (400x shuffles
       with mobility% reported for Global_Li, Folio_RelPos5Bin, and Para_RelPos3Bin).
    3. Part 3 (lag=1 Adjacent vs lag>=2 Non-Adjacent Driver Separation in Currier B): decomposes
       residual excess across (R1_k, R1_t) and (R3_k, R3_t) pairs separately for lag=1 and lag>=2,
       measuring rank correlation of excess drivers between adjacent and non-adjacent pairs.

Zero historical plaintext words are claimed.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp1157_clean31_prose_independent_labels_volvelle_dfa_and_reuse_audit import strip_with_rings
from exp1165_full_codex_zl_it_consensus_vocab_hapax_zipf_and_lev1_audit import parse_ivtff_loci_map
from exp1168_zl_it_unanimous_lines_lag1_delta_ring1_and_k108_coverage_audit import parse_zl_prose_lines_ordered
from exp1204_kt_residual_coupling_simpson_stratified_shuffle_and_r1_pair_decomposition import count_kt_from_lines_enc, stratified_token_shuffle
from ivtff_parser import parse_ivtff

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
IT_PATH = ROOT / "data" / "transcriptions" / "IT2a-n.txt"
OUT_JSON = ROOT / "results" / "exp1207_currierB_kt_coupling_r2_stem_control_strict_interior_and_lag_decomposition.json"


def run_exp1207() -> dict:
    _, _, zl_meta = parse_ivtff(str(ZL_PATH), exclude_uncertain=True)
    it_loci = parse_ivtff_loci_map(IT_PATH)
    prose = parse_zl_prose_lines_ordered(ZL_PATH)
    all_toks = [w for r in prose for w in r['tokens']]
    r1_raw, _, r3_raw, _ = extract_volvelle_108(all_toks, 18, 72, 18)
    ring1_list = sorted(r1_raw, key=len, reverse=True)
    ring3_list = sorted(r3_raw, key=len, reverse=True)

    # Build enriched line records (same format as Exp1204)
    all_records = []
    para_id = 0
    prev_folio = None
    for rec in prose:
        fid = rec["folio"]
        if fid != prev_folio or (rec["tag"] == "@P0"):
            para_id += 1
            prev_folio = fid
        ws = rec["tokens"]
        L = len(ws)
        if L < 4:
            continue
        meta = zl_meta.get(fid, {})
        currier = meta.get("L", "?")
        sec_code = meta.get("I", "?")
        is_unan = ((it_loci.get((rec["folio"], rec["lid"]), {}).get("tokens") == ws))

        enc = np.zeros(L, dtype=np.int8)
        r1s, r2s, r3s = [], [], []
        for idx, w in enumerate(ws):
            hk = "k" in w
            ht = "t" in w
            if hk and not ht:
                enc[idx] = 1
            elif ht and not hk:
                enc[idx] = 2
            r1, r2, r3 = strip_with_rings(w, ring1_list, ring3_list)
            r1s.append(r1 if r1 else "NONE")
            r2s.append(r2 if r2 else "")
            r3s.append(r3 if r3 else "NONE")

        all_records.append({
            "folio": fid,
            "para_id": para_id,
            "currier": currier,
            "sec": sec_code,
            "is_unan": is_unan,
            "L": L,
            "words": ws,
            "enc": enc,
            "r1s": r1s,
            "r2s": r2s,
            "r3s": r3s,
        })

    curB_recs = [r for r in all_records if r["currier"] == "B"]
    unan_recs = [r for r in all_records if r["is_unan"]]

    # Part 1: Same-R2-Stem vs Different-R2-Stem same-line k->t (Currier B, Full Prose, ZL==IT)
    def same_vs_diff_r2_audit(recs: list[dict], seed: int = 12071) -> dict:
        same_kt = same_tk = diff_kt = diff_tk = 0
        same_l1_kt = same_l1_tk = same_l2_kt = same_l2_tk = 0
        for r in recs:
            enc = r["enc"]
            r2s = r["r2s"]
            L = r["L"]
            for i in range(L):
                if enc[i] not in (1, 2):
                    continue
                for j in range(i + 1, L):
                    if enc[j] not in (1, 2) or enc[i] == enc[j]:
                        continue
                    is_kt = (enc[i] == 1 and enc[j] == 2)
                    same_r2 = (r2s[i] != "" and r2s[i] == r2s[j])
                    if same_r2:
                        if is_kt:
                            same_kt += 1
                            if j - i == 1:
                                same_l1_kt += 1
                            else:
                                same_l2_kt += 1
                        else:
                            same_tk += 1
                            if j - i == 1:
                                same_l1_tk += 1
                            else:
                                same_l2_tk += 1
                    else:
                        if is_kt:
                            diff_kt += 1
                        else:
                            diff_tk += 1

        # Stratified Para_RelPos3Bin shuffle for same-R2 null
        rng = np.random.default_rng(seed)
        buckets = defaultdict(list)
        for li, r in enumerate(recs):
            L = r["L"]
            for wi in range(L):
                rp = wi / max(1, L - 1)
                b3 = 0 if rp < 1/3 else (1 if rp < 2/3 else 2)
                buckets[(r["para_id"], b3)].append((li, wi, int(r["enc"][wi]), r["r2s"][wi]))

        null_same_pcts = []
        null_diff_pcts = []
        n_shuf = 400
        for _ in range(n_shuf):
            sh_enc = [r["enc"].copy() for r in recs]
            sh_r2 = [list(r["r2s"]) for r in recs]
            for items in buckets.values():
                if len(items) < 2:
                    continue
                perm = rng.permutation(len(items))
                for dst_idx, src_idx in enumerate(perm):
                    li, wi, _, _ = items[dst_idx]
                    sh_enc[li][wi] = items[src_idx][2]
                    sh_r2[li][wi] = items[src_idx][3]
            skt = stk = dkt = dtk = 0
            for li, r in enumerate(recs):
                enc = sh_enc[li]
                r2s = sh_r2[li]
                L = r["L"]
                ks = np.where(enc == 1)[0]
                ts = np.where(enc == 2)[0]
                if ks.size == 0 or ts.size == 0:
                    continue
                for ki in ks:
                    r2k = r2s[ki]
                    for ti in ts:
                        is_same = (r2k != "" and r2k == r2s[ti])
                        if ti > ki:
                            if is_same:
                                skt += 1
                            else:
                                dkt += 1
                        else:
                            if is_same:
                                stk += 1
                            else:
                                dtk += 1
            if skt + stk > 0:
                null_same_pcts.append(100.0 * skt / (skt + stk))
            if dkt + dtk > 0:
                null_diff_pcts.append(100.0 * dkt / (dkt + dtk))

        obs_same_pct = 100.0 * same_kt / max(1, same_kt + same_tk)
        obs_diff_pct = 100.0 * diff_kt / max(1, diff_kt + diff_tk)
        ns_m, ns_sd = float(np.mean(null_same_pcts)), float(np.std(null_same_pcts))
        nd_m, nd_sd = float(np.mean(null_diff_pcts)), float(np.std(null_diff_pcts))
        return {
            "same_R2": {
                "kt": same_kt, "tk": same_tk, "total": same_kt + same_tk,
                "obs_pct": round(obs_same_pct, 2),
                "binom_p_vs_50": float(binomtest(same_kt, max(1, same_kt + same_tk), 0.5).pvalue),
                "para3_null_mean_pct": round(ns_m, 2),
                "residual_pp": round(obs_same_pct - ns_m, 2),
                "residual_z": round((obs_same_pct - ns_m) / max(1e-6, ns_sd), 2),
                "lag1_kt_tk": [same_l1_kt, same_l1_tk],
                "lag2plus_kt_tk": [same_l2_kt, same_l2_tk],
            },
            "diff_R2": {
                "kt": diff_kt, "tk": diff_tk, "total": diff_kt + diff_tk,
                "obs_pct": round(obs_diff_pct, 2),
                "para3_null_mean_pct": round(nd_m, 2),
                "residual_pp": round(obs_diff_pct - nd_m, 2),
                "residual_z": round((obs_diff_pct - nd_m) / max(1e-6, nd_sd), 2),
            },
        }

    part1_r2 = {
        "Currier_B": same_vs_diff_r2_audit(curB_recs, seed=12071),
        "Full_Prose": same_vs_diff_r2_audit(all_records, seed=12072),
        "ZL_IT_Unanimous": same_vs_diff_r2_audit(unan_recs, seed=12073),
    }

    # Part 2: Strict Line-Interior (W1..W_{L-2}, L>=5) vs Boundary-Involving (W0 or Wlast)
    def make_strict_interior(recs: list[dict]) -> list[dict]:
        out = []
        for r in recs:
            if r["L"] < 5:
                continue
            out.append({
                "folio": r["folio"],
                "para_id": r["para_id"],
                "currier": r["currier"],
                "sec": r["sec"],
                "L": r["L"] - 2,
                "enc": r["enc"][1:-1].copy(),
            })
        return out

    def boundary_only_counts(recs: list[dict]) -> dict:
        b_kt = b_tk = i_kt = i_tk = 0
        for r in recs:
            enc = r["enc"]
            L = r["L"]
            for a in range(L):
                if enc[a] not in (1, 2):
                    continue
                for b in range(a + 1, L):
                    if enc[b] not in (1, 2) or enc[a] == enc[b]:
                        continue
                    is_bd = (a == 0 or b == L - 1)
                    is_kt = (enc[a] == 1 and enc[b] == 2)
                    if is_bd:
                        if is_kt: b_kt += 1
                        else: b_tk += 1
                    else:
                        if is_kt: i_kt += 1
                        else: i_tk += 1
        return {
            "boundary_involving_kt_tk_pct": [b_kt, b_tk, round(100.0 * b_kt / max(1, b_kt + b_tk), 2)],
            "strict_interior_kt_tk_pct": [i_kt, i_tk, round(100.0 * i_kt / max(1, i_kt + i_tk), 2)],
        }

    key_global = lambda r, wi, sl: (sl, wi)
    key_folio5 = lambda r, wi, sl: (r["folio"], min(4, int(5 * wi / max(1, sl))))
    key_para3 = lambda r, wi, sl: (r["para_id"], min(2, int(3 * wi / max(1, sl))))

    part2_interior = {}
    for sname, srec, base_seed in [
        ("Currier_B", curB_recs, 12080),
        ("Full_Prose", all_records, 12090),
        ("ZL_IT_Unanimous", unan_recs, 12100),
    ]:
        int_recs = make_strict_interior(srec)
        part2_interior[sname] = {
            "raw_boundary_vs_interior": boundary_only_counts(srec),
            "strict_interior_shuffles": {
                "Global_Li": stratified_token_shuffle(int_recs, key_global, n_shuf=400, seed=base_seed + 1),
                "Folio_RelPos5Bin": stratified_token_shuffle(int_recs, key_folio5, n_shuf=400, seed=base_seed + 2),
                "Para_RelPos3Bin": stratified_token_shuffle(int_recs, key_para3, n_shuf=400, seed=base_seed + 3),
            },
        }

    # Part 3: lag=1 vs lag>=2 Driver Decomposition in Currier B (R1 prefix pairs & R3 suffix pairs)
    # Compare observed excess over Para_RelPos3Bin null (200x) separately for lag=1 and lag>=2
    obs_r1_l1 = Counter()
    obs_r1_l2 = Counter()
    obs_r1_tot_l1 = Counter()
    obs_r1_tot_l2 = Counter()
    obs_r3_l1 = Counter()
    obs_r3_l2 = Counter()
    obs_r3_tot_l1 = Counter()
    obs_r3_tot_l2 = Counter()

    for r in curB_recs:
        enc, r1s, r3s, L = r["enc"], r["r1s"], r["r3s"], r["L"]
        for i in range(L):
            if enc[i] not in (1, 2):
                continue
            for j in range(i + 1, L):
                if enc[j] not in (1, 2) or enc[i] == enc[j]:
                    continue
                is_kt = (enc[i] == 1 and enc[j] == 2)
                rk = r1s[i] if is_kt else r1s[j]
                rt = r1s[j] if is_kt else r1s[i]
                sk = r3s[i] if is_kt else r3s[j]
                st = r3s[j] if is_kt else r3s[i]
                pk1 = f"{rk}->{rt}"
                pk3 = f"{sk}->{st}"
                if j - i == 1:
                    obs_r1_tot_l1[pk1] += 1
                    obs_r3_tot_l1[pk3] += 1
                    if is_kt:
                        obs_r1_l1[pk1] += 1
                        obs_r3_l1[pk3] += 1
                else:
                    obs_r1_tot_l2[pk1] += 1
                    obs_r3_tot_l2[pk3] += 1
                    if is_kt:
                        obs_r1_l2[pk1] += 1
                        obs_r3_l2[pk3] += 1

    # 200x Para_RelPos3Bin shuffle to compute null expected kt for every R1/R3 pair at lag=1 and lag>=2
    rng = np.random.default_rng(12111)
    buckets = defaultdict(list)
    for li, r in enumerate(curB_recs):
        L = r["L"]
        for wi in range(L):
            b3 = min(2, int(3 * wi / max(1, L)))
            buckets[(r["para_id"], b3)].append((li, wi, int(r["enc"][wi]), r["r1s"][wi], r["r3s"][wi]))

    null_r1_l1 = Counter()
    null_r1_tot_l1 = Counter()
    null_r1_l2 = Counter()
    null_r1_tot_l2 = Counter()
    n_shuf_p3 = 200
    for _ in range(n_shuf_p3):
        sh_enc = [r["enc"].copy() for r in curB_recs]
        sh_r1 = [list(r["r1s"]) for r in curB_recs]
        for items in buckets.values():
            if len(items) < 2:
                continue
            perm = rng.permutation(len(items))
            for dst_idx, src_idx in enumerate(perm):
                li, wi, _, _, _ = items[dst_idx]
                sh_enc[li][wi] = items[src_idx][2]
                sh_r1[li][wi] = items[src_idx][3]
        for li, r in enumerate(curB_recs):
            enc = sh_enc[li]
            r1s = sh_r1[li]
            ks = np.where(enc == 1)[0]
            ts = np.where(enc == 2)[0]
            if ks.size == 0 or ts.size == 0:
                continue
            for ki in ks:
                rk = r1s[ki]
                for ti in ts:
                    pk = f"{rk}->{r1s[ti]}"
                    d = abs(int(ti) - int(ki))
                    if d == 1:
                        null_r1_tot_l1[pk] += 1
                        if ti > ki:
                            null_r1_l1[pk] += 1
                    else:
                        null_r1_tot_l2[pk] += 1
                        if ti > ki:
                            null_r1_l2[pk] += 1

    # Compare excess_pairs (obs_kt - obs_tot * null_pct) for lag=1 vs lag>=2 on shared R1 pairs
    common_r1_pairs = [p for p in set(obs_r1_tot_l1) | set(obs_r1_tot_l2) if obs_r1_tot_l1[p] >= 10 and obs_r1_tot_l2[p] >= 20]
    lag1_rows, lag2_rows = [], []
    ex_l1_vec, ex_l2_vec = [], []
    for p in common_r1_pairs:
        n1_pct = null_r1_l1[p] / max(1, null_r1_tot_l1[p])
        n2_pct = null_r1_l2[p] / max(1, null_r1_tot_l2[p])
        o1_pct = obs_r1_l1[p] / obs_r1_tot_l1[p]
        o2_pct = obs_r1_l2[p] / obs_r1_tot_l2[p]
        ex1 = obs_r1_l1[p] - obs_r1_tot_l1[p] * n1_pct
        ex2 = obs_r1_l2[p] - obs_r1_tot_l2[p] * n2_pct
        ex_l1_vec.append(100.0 * (o1_pct - n1_pct))
        ex_l2_vec.append(100.0 * (o2_pct - n2_pct))
        lag1_rows.append({"pair": p, "n": obs_r1_tot_l1[p], "obs_pct": round(100*o1_pct, 2), "null_pct": round(100*n1_pct, 2), "res_pp": round(100*(o1_pct-n1_pct), 2), "excess_pairs": round(ex1, 1)})
        lag2_rows.append({"pair": p, "n": obs_r1_tot_l2[p], "obs_pct": round(100*o2_pct, 2), "null_pct": round(100*n2_pct, 2), "res_pp": round(100*(o2_pct-n2_pct), 2), "excess_pairs": round(ex2, 1)})

    lag1_rows.sort(key=lambda x: x["excess_pairs"], reverse=True)
    lag2_rows.sort(key=lambda x: x["excess_pairs"], reverse=True)
    sr_lag = spearmanr(ex_l1_vec, ex_l2_vec) if len(ex_l1_vec) >= 5 else None

    res = {
        "experiment": "Exp1207",
        "title": "Closing the k<->t Series: Same-R2-Stem Control, Strict Line-Interior Simpson Shuffle & lag=1 vs lag>=2 Driver Separation in Currier B",
        "delta_vs_prior_exp453_471_1193_1204": (
            "Exp453/457/467/471 studied W0 margin stems and Exp1193/1196/1199/1204 proved Currier B same-line k->t "
            "survives Folio/Paragraph shuffles; Exp1207 newly separates same-R2 vs diff-R2 pairs, strips W0/Wlast "
            "completely for strict line-interior Simpson shuffles, and compares lag=1 vs lag>=2 R1 drivers."
        ),
        "part1_same_vs_diff_r2_stem_control": part1_r2,
        "part2_strict_interior_vs_boundary_simpson_control": part2_interior,
        "part3_currierB_lag1_vs_lag2plus_driver_separation": {
            "n_common_r1_pairs": len(common_r1_pairs),
            "lag1_vs_lag2plus_res_pp_spearman_r_p": [
                round(float(sr_lag.statistic), 4), float(sr_lag.pvalue)
            ] if sr_lag is not None else None,
            "top8_lag1_excess_r1_pairs": lag1_rows[:8],
            "top8_lag2plus_excess_r1_pairs": lag2_rows[:8],
        },
        "summary": {
            "curB_same_R2_obs_null_res_z": [
                part1_r2["Currier_B"]["same_R2"]["obs_pct"],
                part1_r2["Currier_B"]["same_R2"]["para3_null_mean_pct"],
                part1_r2["Currier_B"]["same_R2"]["residual_pp"],
                part1_r2["Currier_B"]["same_R2"]["residual_z"],
            ],
            "curB_diff_R2_obs_null_res_z": [
                part1_r2["Currier_B"]["diff_R2"]["obs_pct"],
                part1_r2["Currier_B"]["diff_R2"]["para3_null_mean_pct"],
                part1_r2["Currier_B"]["diff_R2"]["residual_pp"],
                part1_r2["Currier_B"]["diff_R2"]["residual_z"],
            ],
            "curB_strict_interior_para3_all_l1_l2_res_z": {
                k: [
                    part2_interior["Currier_B"]["strict_interior_shuffles"]["Para_RelPos3Bin"][k]["residual_pp"],
                    part2_interior["Currier_B"]["strict_interior_shuffles"]["Para_RelPos3Bin"][k]["residual_z"],
                ]
                for k in ["all_lags", "lag1", "lag2plus"]
            },
            "full_strict_interior_para3_all_res_z": [
                part2_interior["Full_Prose"]["strict_interior_shuffles"]["Para_RelPos3Bin"]["all_lags"]["residual_pp"],
                part2_interior["Full_Prose"]["strict_interior_shuffles"]["Para_RelPos3Bin"]["all_lags"]["residual_z"],
            ],
            "lag1_vs_lag2plus_r1_driver_spearman_r_p": [
                round(float(sr_lag.statistic), 4), float(sr_lag.pvalue)
            ] if sr_lag is not None else None,
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return res


if __name__ == "__main__":
    out = run_exp1207()
    print(json.dumps(out["summary"], ensure_ascii=False, indent=2))
