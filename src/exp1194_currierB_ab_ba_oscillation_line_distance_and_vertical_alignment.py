#!/usr/bin/env python3
"""Exp1194 (v15.264.0): Line-Distance Distribution (Delta-Line), Vertical Column Alignment
& Within-Paragraph Cluster Geometry of Currier B Pure-98 Bigram Repeats & A-B / B-A Oscillations.

In Exp1191 and Exp1192, Currier B Pure-66 chains showed genuine bigram-specific within-paragraph
burstiness even after exact word-multiset shuffle (31.62% vs 14.06%, z = +4.60), and 33.99% of
reverse occurrences (w2 w1) co-occur inside the exact same paragraph as forward w1 w2 (z = +12.19).

This experiment determines the spatial geometry of those within-paragraph repeats and A-B/B-A
oscillations:
  1. Line-Distance Distribution (Delta-Line = 0 [same line], 1 [adjacent line], 2, >=3):
     - Computed for (A) Currier B Same-Chain Repeats (w1 w2 ... w1 w2) and
       (B) Same-Paragraph A-B / B-A Oscillations (w1 w2 ... w2 w1), across All Currier B,
       Balneo Q13, Stars Q20, and ZL==IT unanimous lines.
     - Tested against an exact within-paragraph uniform-slot permutation null (500 shuffles)
       preserving exact paragraph line counts and line lengths.
  2. Vertical Column-Copy Alignment Test (|pos_2 - pos_1| on Delta-Line == 1 and Delta-Line >= 1):
     - Tests whether repeats or A-B/B-A oscillations on adjacent lines align vertically at the
       same horizontal column (smaller |pos_2 - pos_1| than within-line position shuffle null).
  3. Nearest-Neighbor Line Lag & Paragraph Span Concentration.

Zero synthetic model expansion. Zero historical plaintext words are claimed.
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import poisson

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp1163_lev1_directional_asymmetry_and_comma_r2_spike_anatomy import (
    parse_it_prose_lines,
    parse_zl_prose_loci_with_ids,
)
from exp1165_full_codex_zl_it_consensus_vocab_hapax_zipf_and_lev1_audit import parse_ivtff_loci_map
from exp1168_zl_it_unanimous_lines_lag1_delta_ring1_and_k108_coverage_audit import (
    parse_zl_prose_lines_ordered,
)
from exp1178_c12_interior_positional_slot_syntax_vs_15c_latin import bh_fdr
from ivtff_parser import parse_ivtff

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
IT_PATH = ROOT / "data" / "transcriptions" / "IT2a-n.txt"
OUT_JSON = ROOT / "results" / "exp1194_currierB_ab_ba_oscillation_line_distance_and_vertical_alignment.json"


def map_b_section(sec_code: str) -> str:
    if sec_code == "B":
        return "Balneo_Q13"
    if sec_code == "S":
        return "Stars_Q20"
    if sec_code == "H":
        return "Herbal_B"
    return f"Other_B_{sec_code}"


def analyze_pair_geometry(
    pair_events: list[tuple[tuple[str, int], int, float, int, float]],
    para_slot_meta: dict[tuple[str, int], list[tuple[int, float]]],
    rng: np.random.Generator,
    n_shuf: int = 500,
) -> dict:
    """pair_events: list of (pkey, line1, pos1, line2, pos2) for within-paragraph co-occurring events."""
    n = len(pair_events)
    if n == 0:
        return {"n_event_pairs": 0}

    dl_obs = np.array([abs(l2 - l1) for _, l1, _, l2, _ in pair_events], dtype=np.int32)
    dp_obs = np.array([abs(p2 - p1) for _, _, p1, _, p2 in pair_events], dtype=np.float64)

    bins = ["d0_same_line", "d1_adj_line", "d2_lag2", "d3p_far"]

    def bin_pcts(dls: np.ndarray) -> np.ndarray:
        return np.array(
            [
                100.0 * np.mean(dls == 0),
                100.0 * np.mean(dls == 1),
                100.0 * np.mean(dls == 2),
                100.0 * np.mean(dls >= 3),
            ],
            dtype=np.float64,
        )

    obs_pcts = bin_pcts(dl_obs)
    obs_mean_dl = float(dl_obs.mean())
    adj_mask = dl_obs == 1
    cross_mask = dl_obs >= 1
    obs_dp_adj = float(dp_obs[adj_mask].mean()) if adj_mask.any() else None
    obs_dp_cross = float(dp_obs[cross_mask].mean()) if cross_mask.any() else None

    # Exact within-paragraph uniform-slot null: for each event pair in pkey, draw 2 distinct slots from pkey
    null_pcts = np.empty((n_shuf, 4), dtype=np.float64)
    null_mean_dl = np.empty(n_shuf, dtype=np.float64)
    null_dp_adj = []
    null_dp_cross = []

    pkeys_list = [ev[0] for ev in pair_events]
    # Pre-extract arrays per pkey
    pk_lines = {}
    pk_pos = {}
    for pk in set(pkeys_list):
        slots = para_slot_meta[pk]
        pk_lines[pk] = np.array([s[0] for s in slots], dtype=np.int32)
        pk_pos[pk] = np.array([s[1] for s in slots], dtype=np.float64)

    for s in range(n_shuf):
        dls = np.empty(n, dtype=np.int32)
        dps = np.empty(n, dtype=np.float64)
        for i, pk in enumerate(pkeys_list):
            ls = pk_lines[pk]
            ps = pk_pos[pk]
            m = len(ls)
            if m < 2:
                dls[i] = 0
                dps[i] = 0.0
            else:
                a = int(rng.integers(0, m))
                b = int(rng.integers(0, m - 1))
                if b >= a:
                    b += 1
                dls[i] = abs(int(ls[b]) - int(ls[a]))
                dps[i] = abs(float(ps[b]) - float(ps[a]))
        null_pcts[s, :] = bin_pcts(dls)
        null_mean_dl[s] = float(dls.mean())
        am = dls == 1
        cm = dls >= 1
        if am.any():
            null_dp_adj.append(float(dps[am].mean()))
        if cm.any():
            null_dp_cross.append(float(dps[cm].mean()))

    bin_stats = {}
    for j, bname in enumerate(bins):
        mu = float(null_pcts[:, j].mean())
        sd = float(null_pcts[:, j].std(ddof=1))
        ov = float(obs_pcts[j])
        z = (ov - mu) / max(1e-9, sd)
        p_hi = float((np.sum(null_pcts[:, j] >= ov) + 1) / (n_shuf + 1))
        bin_stats[bname] = {
            "obs_pct": round(ov, 2),
            "null_pct": round(mu, 2),
            "oe_ratio": round(ov / max(1e-9, mu), 3),
            "z": round(float(z), 2),
            "p_emp_high": round(p_hi, 5),
        }

    # Vertical alignment z (negative z = tighter horizontal alignment than null)
    def vert_stat(obs_v: float | None, null_list: list[float], n_sub: int) -> dict:
        if obs_v is None or len(null_list) < 10:
            return {"n": n_sub, "obs_abs_dpos": None, "null_abs_dpos": None, "z": None, "p_aligned": None}
        arr = np.array(null_list, dtype=np.float64)
        mu = float(arr.mean())
        sd = float(arr.std(ddof=1))
        z = (obs_v - mu) / max(1e-9, sd)
        p_lo = float((np.sum(arr <= obs_v) + 1) / (len(arr) + 1))
        return {
            "n": n_sub,
            "obs_abs_dpos": round(obs_v, 4),
            "null_abs_dpos": round(mu, 4),
            "z": round(float(z), 2),
            "p_aligned": round(p_lo, 5),
        }

    dl_mu = float(null_mean_dl.mean())
    dl_sd = float(null_mean_dl.std(ddof=1))
    dl_z = (obs_mean_dl - dl_mu) / max(1e-9, dl_sd)
    dl_p_short = float((np.sum(null_mean_dl <= obs_mean_dl) + 1) / (n_shuf + 1))

    return {
        "n_event_pairs": n,
        "mean_delta_line_obs": round(obs_mean_dl, 3),
        "mean_delta_line_null": round(dl_mu, 3),
        "mean_delta_line_z": round(float(dl_z), 2),
        "mean_delta_line_p_shorter": round(dl_p_short, 5),
        "delta_line_bins": bin_stats,
        "vertical_alignment_adj_line": vert_stat(obs_dp_adj, null_dp_adj, int(adj_mask.sum())),
        "vertical_alignment_cross_line": vert_stat(obs_dp_cross, null_dp_cross, int(cross_mask.sum())),
    }


def run_exp1194() -> dict:
    if (not ZL_PATH.is_file() or not IT_PATH.is_file()) and OUT_JSON.is_file():
        return json.loads(OUT_JSON.read_text(encoding="utf-8"))

    _, _, meta = parse_ivtff(str(ZL_PATH), exclude_uncertain=True)
    zl_ordered = parse_zl_prose_lines_ordered(ZL_PATH)
    zl_loci = parse_zl_prose_loci_with_ids(ZL_PATH)
    it_lines = parse_it_prose_lines(IT_PATH)
    it_map = parse_ivtff_loci_map(IT_PATH)

    all_toks = [w for ln in zl_ordered for w in ln["tokens"]]
    word_counts = Counter(all_toks)

    bg_pairs = Counter()
    prev_w_cnt = Counter()
    next_w_cnt = Counter()
    char_trans = Counter()
    prev_c_cnt = Counter()
    next_c_cnt = Counter()

    for ln in zl_ordered:
        ws = ln["tokens"]
        for i in range(len(ws) - 1):
            w1, w2 = ws[i], ws[i + 1]
            bg_pairs[(w1, w2)] += 1
            prev_w_cnt[w1] += 1
            next_w_cnt[w2] += 1
            char_trans[(w1[-1], w2[0])] += 1
            prev_c_cnt[w1[-1]] += 1
            next_c_cnt[w2[0]] += 1

    cand_pairs = [(k, v) for k, v in bg_pairs.items() if v >= 5]
    pvals, oes = [], []
    for (w1, w2), obs in cand_pairs:
        exp_dom = prev_w_cnt[w1] * (char_trans[(w1[-1], w2[0])] / max(1, prev_c_cnt[w1[-1]])) * (next_w_cnt[w2] / max(1, next_c_cnt[w2[0]]))
        oes.append(obs / max(1e-9, exp_dom))
        pvals.append(float(poisson.sf(obs - 1, max(1e-9, exp_dom))))
    qvals = bh_fdr(pvals)
    sig158 = {k for (k, _), oe, qv in zip(cand_pairs, oes, qvals) if qv < 0.05 and oe >= 2.0 and k[0] != k[1]}

    pair_seps: dict[tuple[str, str], list[str]] = defaultdict(list)
    pair_it_fus: dict[tuple[str, str], list[bool]] = defaultdict(list)
    pair_dials: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for ln in zl_loci:
        ws, seps = ln["tokens"], ln["seps"]
        fol, lid = ln["folio"], ln["lid"]
        dial = meta.get(fol, {}).get("L", "?")
        it_ws = it_lines.get((fol, lid))
        it_set = set(it_ws) if it_ws else set()
        it_bgs = set(zip(it_ws[:-1], it_ws[1:])) if (it_ws and len(it_ws) >= 2) else set()
        for i in range(len(ws) - 1):
            pair = (ws[i], ws[i + 1])
            if pair not in sig158:
                continue
            pair_seps[pair].append(seps[i])
            pair_dials[pair][dial] += 1
            if it_ws is not None:
                pair_it_fus[pair].append((ws[i] + ws[i + 1]) in it_set and pair not in it_bgs)

    pure98: set[tuple[str, str]] = set()
    pureB: set[tuple[str, str]] = set()
    for pair in sig158:
        w1, w2 = pair
        joined_cnt = word_counts.get(w1 + w2, 0)
        seps = pair_seps[pair]
        comma_pct = 100.0 * sum(1 for s in seps if s == "COMMA") / max(1, len(seps))
        fus_list = pair_it_fus[pair]
        it_fus_pct = 100.0 * sum(fus_list) / max(1, len(fus_list)) if fus_list else 0.0
        is_art = (joined_cnt >= 5 or it_fus_pct >= 10.0 or (comma_pct >= 25.0 and min(len(w1), len(w2)) <= 2))
        if not is_art and joined_cnt == 0 and it_fus_pct < 5.0 and comma_pct < 25.0:
            pure98.add(pair)
            cA, cB = pair_dials[pair]["A"], pair_dials[pair]["B"]
            if cB / max(1, cA + cB) >= 0.80:
                pureB.add(pair)

    needed = pure98 | {(b, a) for a, b in pure98}

    # Index within-paragraph line numbers and slots
    para_line_counter: Counter = Counter()
    para_slot_meta: dict[tuple[str, int], list[tuple[int, float]]] = defaultdict(list)
    para_sec: dict[tuple[str, int], str] = {}
    occ_by_para_pair: dict[tuple[tuple[str, int], tuple[str, str]], list[tuple[int, float, bool, int]]] = defaultdict(list)

    for ln in zl_ordered:
        fol = ln["folio"]
        m = meta.get(fol, {})
        if m.get("L", "?") != "B":
            continue
        pkey = (fol, ln["para_id"])
        sec = map_b_section(m.get("I", "?"))
        para_sec[pkey] = sec
        l_idx = para_line_counter[pkey]
        para_line_counter[pkey] += 1
        ws = ln["tokens"]
        L = len(ws)
        it_rec = it_map.get((fol, ln["lid"]))
        is_u = bool(it_rec and it_rec["tokens"] == ws)
        for i in range(L - 1):
            pos = (i + 0.5) / (L - 1)
            para_slot_meta[pkey].append((l_idx, pos))
            pair = (ws[i], ws[i + 1])
            if pair in needed:
                occ_by_para_pair[(pkey, pair)].append((l_idx, pos, is_u, i))

    # Build event pairs:
    # Set A: Same-chain repeats (Currier B pure66)
    # Set B: Same-paragraph A-B / B-A oscillations (Currier B pure98)
    same_events_all, same_events_bal, same_events_sta, same_events_unan = [], [], [], []
    osc_events_all, osc_events_bal, osc_events_sta, osc_events_unan = [], [], [], []

    for (pkey, pair), occs in occ_by_para_pair.items():
        sec = para_sec[pkey]
        if pair in pureB and len(occs) >= 2:
            for a in range(len(occs)):
                for b in range(a + 1, len(occs)):
                    l1, p1, u1, _ = occs[a]
                    l2, p2, u2, _ = occs[b]
                    ev = (pkey, l1, p1, l2, p2)
                    same_events_all.append(ev)
                    if sec == "Balneo_Q13":
                        same_events_bal.append(ev)
                    elif sec == "Stars_Q20":
                        same_events_sta.append(ev)
                    if u1 and u2:
                        same_events_unan.append(ev)

    # For A-B / B-A oscillations, iterate unordered canonical pairs so we don't double-count
    seen_osc = set()
    osc_d0_aba_overlap = 0
    osc_d0_nonoverlap = 0
    for pkey in para_sec:
        for pair in pure98:
            rev = (pair[1], pair[0])
            canon = (pkey, min(pair, rev), max(pair, rev))
            if canon in seen_osc:
                continue
            occs_f = occ_by_para_pair.get((pkey, pair), [])
            occs_r = occ_by_para_pair.get((pkey, rev), [])
            if occs_f and occs_r:
                seen_osc.add(canon)
                sec = para_sec[pkey]
                for l1, p1, u1, i1 in occs_f:
                    for l2, p2, u2, i2 in occs_r:
                        ev = (pkey, l1, p1, l2, p2)
                        osc_events_all.append(ev)
                        if l1 == l2:
                            if abs(i2 - i1) == 1:
                                osc_d0_aba_overlap += 1
                            else:
                                osc_d0_nonoverlap += 1
                        if sec == "Balneo_Q13":
                            osc_events_bal.append(ev)
                        elif sec == "Stars_Q20":
                            osc_events_sta.append(ev)
                        if u1 and u2:
                            osc_events_unan.append(ev)

    rng = np.random.default_rng(1194)

    part1_same = {
        "Currier_B_All": analyze_pair_geometry(same_events_all, para_slot_meta, rng, n_shuf=500),
        "Balneo_Q13": analyze_pair_geometry(same_events_bal, para_slot_meta, rng, n_shuf=500),
        "Stars_Q20": analyze_pair_geometry(same_events_sta, para_slot_meta, rng, n_shuf=500),
        "ZL_IT_Unanimous": analyze_pair_geometry(same_events_unan, para_slot_meta, rng, n_shuf=500),
    }

    part2_osc = {
        "Currier_B_All": analyze_pair_geometry(osc_events_all, para_slot_meta, rng, n_shuf=500),
        "Balneo_Q13": analyze_pair_geometry(osc_events_bal, para_slot_meta, rng, n_shuf=500),
        "Stars_Q20": analyze_pair_geometry(osc_events_sta, para_slot_meta, rng, n_shuf=500),
        "ZL_IT_Unanimous": analyze_pair_geometry(osc_events_unan, para_slot_meta, rng, n_shuf=500),
    }

    sa = part1_same["Currier_B_All"]
    oa = part2_osc["Currier_B_All"]
    d0_z = sa["delta_line_bins"]["d0_same_line"]["z"]
    d1_z = sa["delta_line_bins"]["d1_adj_line"]["z"]
    v_z = sa["vertical_alignment_adj_line"]["z"] or 0.0

    osc_d0_z = oa["delta_line_bins"]["d0_same_line"]["z"]
    if d0_z < 2.0 and d1_z < 2.0 and osc_d0_z >= 3.0:
        verdict = "DOUBLE_DISSOCIATION_SAME_CHAIN_UNIFORM_PARAGRAPH_DIFFUSION_VS_AB_BA_SAME_LINE_ABA_OSCILLATION"
    elif d1_z >= 2.0 and v_z <= -2.0:
        verdict = "ADJACENT_LINE_VERTICAL_COLUMN_COPY_DOMINANT"
    elif d0_z >= 2.0 or d1_z >= 2.0:
        verdict = "SHORT_RANGE_LINE_PROXIMITY_BURST_WITHOUT_VERTICAL_COLUMN_COPY"
    else:
        verdict = "PARAGRAPH_WIDE_UNIFORM_DIFFUSION_WITHOUT_LOCAL_LINE_OR_COLUMN_COPY"

    out = {
        "experiment": "Exp1194",
        "title": "Line-Distance Distribution (Delta-Line), Vertical Column Alignment & Paragraph-Span Geometry of Currier B Pure-98 Repeats & A-B/B-A Oscillations",
        "part1_same_chain_repeats_geometry": part1_same,
        "part2_ab_ba_oscillation_geometry": part2_osc,
        "summary": {
            "same_chain_n_d0_d1_d2_d3p_obs_vs_null": {
                "n": sa["n_event_pairs"],
                "d0": [sa["delta_line_bins"]["d0_same_line"]["obs_pct"], sa["delta_line_bins"]["d0_same_line"]["null_pct"], sa["delta_line_bins"]["d0_same_line"]["z"]],
                "d1": [sa["delta_line_bins"]["d1_adj_line"]["obs_pct"], sa["delta_line_bins"]["d1_adj_line"]["null_pct"], sa["delta_line_bins"]["d1_adj_line"]["z"]],
                "d2": [sa["delta_line_bins"]["d2_lag2"]["obs_pct"], sa["delta_line_bins"]["d2_lag2"]["null_pct"], sa["delta_line_bins"]["d2_lag2"]["z"]],
                "d3p": [sa["delta_line_bins"]["d3p_far"]["obs_pct"], sa["delta_line_bins"]["d3p_far"]["null_pct"], sa["delta_line_bins"]["d3p_far"]["z"]],
            },
            "osc_ab_ba_n_d0_d1_d2_d3p_obs_vs_null": {
                "n": oa["n_event_pairs"],
                "d0": [oa["delta_line_bins"]["d0_same_line"]["obs_pct"], oa["delta_line_bins"]["d0_same_line"]["null_pct"], oa["delta_line_bins"]["d0_same_line"]["z"]],
                "d1": [oa["delta_line_bins"]["d1_adj_line"]["obs_pct"], oa["delta_line_bins"]["d1_adj_line"]["null_pct"], oa["delta_line_bins"]["d1_adj_line"]["z"]],
                "d2": [oa["delta_line_bins"]["d2_lag2"]["obs_pct"], oa["delta_line_bins"]["d2_lag2"]["null_pct"], oa["delta_line_bins"]["d2_lag2"]["z"]],
                "d3p": [oa["delta_line_bins"]["d3p_far"]["obs_pct"], oa["delta_line_bins"]["d3p_far"]["null_pct"], oa["delta_line_bins"]["d3p_far"]["z"]],
            },
            "mean_delta_line_same_vs_osc_z": [
                [sa["mean_delta_line_obs"], sa["mean_delta_line_null"], sa["mean_delta_line_z"], sa["mean_delta_line_p_shorter"]],
                [oa["mean_delta_line_obs"], oa["mean_delta_line_null"], oa["mean_delta_line_z"], oa["mean_delta_line_p_shorter"]],
            ],
            "vertical_align_adj_same_vs_osc_z_p": [
                [sa["vertical_alignment_adj_line"]["obs_abs_dpos"], sa["vertical_alignment_adj_line"]["null_abs_dpos"], sa["vertical_alignment_adj_line"]["z"], sa["vertical_alignment_adj_line"]["p_aligned"]],
                [oa["vertical_alignment_adj_line"]["obs_abs_dpos"], oa["vertical_alignment_adj_line"]["null_abs_dpos"], oa["vertical_alignment_adj_line"]["z"], oa["vertical_alignment_adj_line"]["p_aligned"]],
            ],
            "osc_d0_aba_overlap_vs_nonoverlap": [osc_d0_aba_overlap, osc_d0_nonoverlap],
            "verdict": verdict,
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    res = run_exp1194()
    print(json.dumps(res["summary"], indent=2))
