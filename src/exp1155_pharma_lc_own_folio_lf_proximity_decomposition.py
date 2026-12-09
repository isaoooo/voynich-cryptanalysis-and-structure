#!/usr/bin/env python3
"""Exp1155 (v15.251.0): Precision Decomposition of Pharma @Lc <-> Own-Folio @Lf
Borderline Proximity (Exp1152 uncorrected p=0.04695) — Controlling for Folio @P Prose
Dialect, Prefix (o-/ok-/ot-), Peeled Stem, Suffix & Character Bigram Channels.

In Exp1152, Pharma @Lc jar labels (40 labels across 12 folios) showed NULL coupling to
verified 150-dpi jar visuals (p=0.9955), vertical shelf-row position (p=0.5154), and
within-folio @Lc clustering (p=0.5684), leaving only a borderline uncorrected proximity
between @Lc and own-folio @Lf plant-part labels (min norm Lev 0.3933 vs shuffled-folio
null 0.4240, z=+1.715, p=0.04695).

This experiment decomposes that borderline proximity across all 12 @Lc folios into:
  1. Full raw EVA min norm Lev (@Lc -> own-folio @Lf vs 1,000x folio shuffle) + LOFO
     jackknife across the 12 folios (testing single-folio outlier sensitivity).
  2. Prefix-stripped decomposition:
     - Stripping o-/ok-/ot- prefixes only
     - Stripping full canonical prefixes (qo/ch/sh/ok/ot/o/d/s/y/ol/or/al/ar) -> stem-only
     - Prefix-class exact agreement (o-/ok-/ot-/other) between @Lc and own-folio @Lf
  3. Character 2-gram Jaccard & JSD between @Lc and own-folio @Lf (1,000x folio shuffle).
  4. Own-folio @P prose dialect/vocabulary control:
     - Does @Lc also sit closer to own-folio @P prose than other-folio @P prose?
     - Controlling for own-folio @P bigram & prefix profile (partial residualized
       similarity between @Lc and @Lf across all 12x12 folio pairs, 1,000x Mantel/shuffle).
"""
from __future__ import annotations

import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp1149_diagram_label_reuse_network_and_prose_transfer import parse_all_loci

OUT_JSON = ROOT / "results" / "exp1155_pharma_lc_own_folio_lf_proximity_decomposition.json"

O_PREFIXES = ("ok", "ot", "ol", "or", "o")
FULL_PREFIXES = ("qok", "qot", "qo", "ch", "sh", "ok", "ot", "ol", "or", "al", "ar", "o", "d", "s", "y")


def norm_lev(a: str, b: str) -> float:
    if not a and not b:
        return 0.0
    m = max(len(a), len(b))
    la, lb = len(a), len(b)
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * lb
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[lb] / m


def strip_prefix(w: str, prefixes: tuple[str, ...]) -> tuple[str, str]:
    for p in prefixes:
        if w.startswith(p) and len(w) - len(p) >= 2:
            return p, w[len(p) :]
    return "", w


def o_prefix_class(w: str) -> str:
    if w.startswith("ok"):
        return "ok"
    if w.startswith("ot"):
        return "ot"
    if w.startswith("o"):
        return "o_other"
    return "non_o"


def char_bigrams(words: list[str]) -> Counter:
    c = Counter()
    for w in words:
        s = f"^{w}$"
        for i in range(len(s) - 1):
            c[s[i : i + 2]] += 1
    return c


def jsd_counters(c1: Counter, c2: Counter) -> float:
    t1 = sum(c1.values())
    t2 = sum(c2.values())
    if t1 == 0 or t2 == 0:
        return 1.0
    keys = set(c1.keys()) | set(c2.keys())
    jsd = 0.0
    for k in keys:
        p = c1.get(k, 0) / t1
        q = c2.get(k, 0) / t2
        m = 0.5 * (p + q)
        if p > 0:
            jsd += 0.5 * p * math.log2(p / m)
        if q > 0:
            jsd += 0.5 * q * math.log2(q / m)
    return jsd


def jaccard_counters(c1: Counter, c2: Counter) -> float:
    s1, s2 = set(c1.keys()), set(c2.keys())
    if not s1 or not s2:
        return 0.0
    return len(s1 & s2) / len(s1 | s2)


def min_dist_to_pool(w: str, pool: list[str]) -> float:
    if not pool:
        return 1.0
    return min(norm_lev(w, x) for x in pool)


def run_exp1155() -> dict:
    recs = parse_all_loci()

    lc_by_fol: dict[str, list[str]] = defaultdict(list)
    lf_by_fol: dict[str, list[str]] = defaultdict(list)
    p_by_fol: dict[str, list[str]] = defaultdict(list)

    for r in recs:
        if r["locus_type"] == "L":
            if r["sub_label"] == "Pharma_Lc_Jar":
                lc_by_fol[r["folio"]].append(r["word"])
            elif r["sub_label"] == "Pharma_Lf_Plant":
                lf_by_fol[r["folio"]].append(r["word"])
        elif r["locus_type"] == "P":
            p_by_fol[r["folio"]].append(r["word"])

    folios = sorted(lc_by_fol.keys())
    nf = len(folios)
    # Build label-level list (40 @Lc labels)
    lc_items = [(f, w) for f in folios for w in lc_by_fol[f]]

    # Helper for 1,000x folio-permutation test (higher_is_better controls tail direction)
    def perm_test_folio_metric(
        per_folio_fn,
        higher_is_better: bool = False,
        n_perm: int = 1000,
        seed: int = 115501,
    ) -> dict:
        obs_vals = [per_folio_fn(i, i) for i in range(nf)]
        obs_vals_clean = [x for x in obs_vals if x is not None]
        obs = float(np.mean(obs_vals_clean))
        rng = random.Random(seed)
        idx = list(range(nf))
        nulls = []
        for _ in range(n_perm):
            perm = idx[:]
            rng.shuffle(perm)
            vals = [per_folio_fn(i, perm[i]) for i in range(nf)]
            vals_c = [x for x in vals if x is not None]
            nulls.append(float(np.mean(vals_c)))
        nm = float(np.mean(nulls))
        nsd = float(np.std(nulls, ddof=1))
        if higher_is_better:
            z = (obs - nm) / max(1e-9, nsd)
            pv = float((1 + sum(1 for x in nulls if x >= obs)) / (n_perm + 1))
        else:
            z = (nm - obs) / max(1e-9, nsd)  # positive z means closer (smaller distance) than null
            pv = float((1 + sum(1 for x in nulls if x <= obs)) / (n_perm + 1))
        return {
            "obs": round(obs, 4),
            "null_mean": round(nm, 4),
            "null_sd": round(nsd, 4),
            "z_proximity_1000x": round(z, 3),
            "perm_p_1000x": round(pv, 5),
        }

    # Precompute label-weighted vs folio-weighted raw, o-stripped, full-prefix-stripped pools
    lf_raw = [sorted(set(lf_by_fol[f])) for f in folios]
    lf_no_o = [sorted({strip_prefix(w, O_PREFIXES)[1] for w in lf_by_fol[f]}) for f in folios]
    lf_stem = [sorted({strip_prefix(w, FULL_PREFIXES)[1] for w in lf_by_fol[f]}) for f in folios]
    lf_bg = [char_bigrams(lf_by_fol[f]) for f in folios]
    lf_pref_dist = [Counter(o_prefix_class(w) for w in lf_by_fol[f]) for f in folios]

    lc_raw = [lc_by_fol[f] for f in folios]
    lc_no_o = [[strip_prefix(w, O_PREFIXES)[1] for w in lc_by_fol[f]] for f in folios]
    lc_stem = [[strip_prefix(w, FULL_PREFIXES)[1] for w in lc_by_fol[f]] for f in folios]
    lc_bg = [char_bigrams(lc_by_fol[f]) for f in folios]
    lc_pref_dist = [Counter(o_prefix_class(w) for w in lc_by_fol[f]) for f in folios]

    p_raw = [sorted(set(p_by_fol[f])) for f in folios]
    p_bg = [char_bigrams(p_by_fol[f]) for f in folios]
    p_pref_dist = [Counter(o_prefix_class(w) for w in p_by_fol[f]) for f in folios]

    # Exact token-level (40 @Lc labels) permutation test matching Exp1152
    def token_level_perm(lc_pools, target_pools, seed: int) -> dict:
        valid_f = [i for i in range(nf) if target_pools[i]]
        obs_list = [min_dist_to_pool(w, target_pools[i]) for i in valid_f for w in lc_pools[i]]
        obs = float(np.mean(obs_list))
        rng = random.Random(seed)
        nulls = []
        for _ in range(1000):
            perm = valid_f[:]
            rng.shuffle(perm)
            m = {valid_f[k]: perm[k] for k in range(len(valid_f))}
            vals = [min_dist_to_pool(w, target_pools[m[i]]) for i in valid_f for w in lc_pools[i]]
            nulls.append(float(np.mean(vals)))
        nm = float(np.mean(nulls))
        nsd = float(np.std(nulls, ddof=1))
        z = (nm - obs) / max(1e-9, nsd)
        pv = float((1 + sum(1 for x in nulls if x <= obs)) / 1001.0)
        return {
            "n_valid_folios": len(valid_f),
            "n_lc_labels": len(obs_list),
            "obs_min_norm_lev": round(obs, 4),
            "null_mean": round(nm, 4),
            "z_proximity_1000x": round(z, 3),
            "perm_p_1000x": round(pv, 5),
        }

    ch1_raw_lf = token_level_perm(lc_raw, lf_raw, seed=115501)
    ch2_no_o_lf = token_level_perm(lc_no_o, lf_no_o, seed=115502)
    ch3_stem_lf = token_level_perm(lc_stem, lf_stem, seed=115503)

    # Channel 4: Prefix-class distribution JSD (o-/ok-/ot-/non_o) between @Lc and own-folio @Lf
    ch4_pref_jsd = perm_test_folio_metric(
        lambda i, j: jsd_counters(lc_pref_dist[i], lf_pref_dist[j]) if lf_raw[j] else None,
        higher_is_better=False,
        seed=115504,
    )
    # Channel 5: Character 2-gram JSD & Jaccard between @Lc and own-folio @Lf
    ch5_bg_jsd = perm_test_folio_metric(
        lambda i, j: jsd_counters(lc_bg[i], lf_bg[j]) if lf_raw[j] else None,
        higher_is_better=False,
        seed=115505,
    )
    ch5_bg_jacc = perm_test_folio_metric(
        lambda i, j: jaccard_counters(lc_bg[i], lf_bg[j]) if lf_raw[j] else None,
        higher_is_better=True,
        seed=115506,
    )

    # Channel 6: Own-folio @P prose controls (does @Lc match own-folio @P prose?)
    ch6_p_min_lev = token_level_perm(lc_raw, p_raw, seed=115507)
    ch6_p_bg_jsd = perm_test_folio_metric(
        lambda i, j: jsd_counters(lc_bg[i], p_bg[j]) if p_raw[j] else None,
        higher_is_better=False,
        seed=115508,
    )
    ch6_p_pref_jsd = perm_test_folio_metric(
        lambda i, j: jsd_counters(lc_pref_dist[i], p_pref_dist[j]) if p_raw[j] else None,
        higher_is_better=False,
        seed=115509,
    )

    # Channel 7: Partial / residualized @Lc <-> @Lf proximity controlling for own-folio @P prose!
    # For each pair of folios (i, j) with both @Lf and @P present, compute:
    #   d_Lc_Lf(i, j) = mean min_norm_lev(Lc_i, Lf_j)
    #   d_Lc_P(i, j)  = mean min_norm_lev(Lc_i, P_j)
    # Regress d_Lc_Lf on d_Lc_P across all pairs, take residuals, and test diagonal (i==j) vs 1,000x permutation!
    valid_both = [i for i in range(nf) if lf_raw[i] and p_raw[i]]
    nv = len(valid_both)
    D_lf = np.zeros((nv, nv), dtype=float)
    D_p = np.zeros((nv, nv), dtype=float)
    for a, i in enumerate(valid_both):
        for b, j in enumerate(valid_both):
            D_lf[a, b] = float(np.mean([min_dist_to_pool(w, lf_raw[j]) for w in lc_raw[i]]))
            D_p[a, b] = float(np.mean([min_dist_to_pool(w, p_raw[j]) for w in lc_raw[i]]))

    x_flat = D_p.ravel()
    y_flat = D_lf.ravel()
    slope, intercept = np.polyfit(x_flat, y_flat, 1)
    R_mat = D_lf - (slope * D_p + intercept)
    obs_res_diag = float(np.mean(np.diag(R_mat)))
    rng = np.random.default_rng(115510)
    null_res = np.empty(1000, dtype=float)
    for k in range(1000):
        perm = rng.permutation(nv)
        null_res[k] = float(np.mean(R_mat[np.arange(nv), perm]))
    res_z = (float(null_res.mean()) - obs_res_diag) / max(1e-9, float(null_res.std(ddof=1)))
    res_p = float((1 + np.sum(null_res <= obs_res_diag)) / 1001.0)

    # Leave-one-folio-out (LOFO) jackknife on raw @Lc <-> @Lf min norm Lev
    lofo_rows = []
    valid_lf = [i for i in range(nf) if lf_raw[i]]
    for drop_i in valid_lf:
        keep = [i for i in valid_lf if i != drop_i]
        obs_l = float(np.mean([min_dist_to_pool(w, lf_raw[i]) for i in keep for w in lc_raw[i]]))
        rng_j = random.Random(115520 + drop_i)
        ns = []
        for _ in range(500):
            perm = keep[:]
            rng_j.shuffle(perm)
            m = {keep[k]: perm[k] for k in range(len(keep))}
            ns.append(float(np.mean([min_dist_to_pool(w, lf_raw[m[i]]) for i in keep for w in lc_raw[i]])))
        nm_j = float(np.mean(ns))
        nsd_j = float(np.std(ns, ddof=1))
        zj = (nm_j - obs_l) / max(1e-9, nsd_j)
        pj = float((1 + sum(1 for x in ns if x <= obs_l)) / 501.0)
        lofo_rows.append(
            {
                "dropped_folio": folios[drop_i],
                "n_lc_dropped": len(lc_raw[drop_i]),
                "n_lf_dropped": len(lf_raw[drop_i]),
                "remaining_obs": round(obs_l, 4),
                "remaining_z": round(zj, 3),
                "remaining_p": round(pj, 4),
            }
        )
    lofo_sig_count = sum(1 for r in lofo_rows if r["remaining_p"] < 0.05)

    # Per-folio detail table
    per_folio_table = []
    for i, f in enumerate(folios):
        own_d = float(np.mean([min_dist_to_pool(w, lf_raw[i]) for w in lc_raw[i]])) if lf_raw[i] else None
        oth_d = float(
            np.mean([min_dist_to_pool(w, lf_raw[j]) for j in valid_lf if j != i for w in lc_raw[i]])
        )
        per_folio_table.append(
            {
                "folio": f,
                "n_lc": len(lc_raw[i]),
                "n_lf_types": len(lf_raw[i]),
                "n_p_types": len(p_raw[i]),
                "lc_o_prefix_pct": round(100.0 * sum(1 for w in lc_raw[i] if w.startswith("o")) / len(lc_raw[i]), 1),
                "lf_o_prefix_pct": round(100.0 * sum(1 for w in lf_by_fol[f] if w.startswith("o")) / max(1, len(lf_by_fol[f])), 1)
                if lf_by_fol[f]
                else None,
                "own_lf_min_lev": round(own_d, 4) if own_d is not None else None,
                "other_lf_min_lev": round(oth_d, 4),
                "delta_other_minus_own": round(oth_d - own_d, 4) if own_d is not None else None,
            }
        )

    # Verdict
    if ch3_stem_lf["perm_p_1000x"] < 0.05 and res_p < 0.05 and lofo_sig_count >= len(lofo_rows) - 2:
        verdict = "GENUINE_STEM_LEVEL_LC_LF_LOCAL_COUPLING_SURVIVES_CONTROLS"
    elif ch1_raw_lf["perm_p_1000x"] < 0.05 and ch3_stem_lf["perm_p_1000x"] >= 0.05:
        verdict = "BORDERLINE_PROXIMITY_DRIVEN_BY_SHARED_PREFIX_OR_FOLIO_ARTIFACT_STEM_NULL"
    else:
        verdict = "LC_LF_LOCAL_PROXIMITY_FRAGILE_OR_NULL_UNDER_CONTROLS"

    out = {
        "experiment": "Exp1155",
        "title": "Precision Decomposition of Pharma @Lc <-> Own-Folio @Lf Borderline Proximity: Prefix, Stem, Bigram, @P Prose Control & LOFO Jackknife",
        "data_provenance": {"ms408": "[REAL-MS408] ZL3b-n.txt all 12 Pharma @Lc folios (40 @Lc, @Lf, @P)"},
        "channels": {
            "ch1_raw_eva_lc_to_lf": ch1_raw_lf,
            "ch2_o_prefix_stripped_lc_to_lf": ch2_no_o_lf,
            "ch3_full_prefix_stripped_stem_lc_to_lf": ch3_stem_lf,
            "ch4_o_prefix_class_jsd_lc_to_lf": ch4_pref_jsd,
            "ch5_char_bigram_jsd_lc_to_lf": ch5_bg_jsd,
            "ch5_char_bigram_jaccard_lc_to_lf": ch5_bg_jacc,
            "ch6_own_folio_prose_P_min_lev": ch6_p_min_lev,
            "ch6_own_folio_prose_P_bigram_jsd": ch6_p_bg_jsd,
            "ch6_own_folio_prose_P_prefix_jsd": ch6_p_pref_jsd,
            "ch7_prose_P_residualized_lc_to_lf": {
                "n_folios_with_both_lf_and_p": nv,
                "regression_slope_lf_on_p": round(float(slope), 4),
                "obs_residual_diag": round(obs_res_diag, 4),
                "null_residual_mean": round(float(null_res.mean()), 4),
                "z_proximity_1000x": round(res_z, 3),
                "perm_p_1000x": round(res_p, 5),
            },
        },
        "lofo_jackknife": {
            "n_folios_tested": len(lofo_rows),
            "n_lofo_p_lt_005": lofo_sig_count,
            "rows": lofo_rows,
        },
        "per_folio_table": per_folio_table,
        "summary": {
            "ch1_raw_lc_lf_z_p": [ch1_raw_lf["z_proximity_1000x"], ch1_raw_lf["perm_p_1000x"]],
            "ch2_o_stripped_lc_lf_z_p": [ch2_no_o_lf["z_proximity_1000x"], ch2_no_o_lf["perm_p_1000x"]],
            "ch3_stem_only_lc_lf_z_p": [ch3_stem_lf["z_proximity_1000x"], ch3_stem_lf["perm_p_1000x"]],
            "ch4_prefix_jsd_z_p": [ch4_pref_jsd["z_proximity_1000x"], ch4_pref_jsd["perm_p_1000x"]],
            "ch5_bigram_jsd_and_jacc_p": [ch5_bg_jsd["perm_p_1000x"], ch5_bg_jacc["perm_p_1000x"]],
            "ch6_own_prose_P_min_lev_z_p": [ch6_p_min_lev["z_proximity_1000x"], ch6_p_min_lev["perm_p_1000x"]],
            "ch7_prose_residualized_lc_lf_z_p": [round(res_z, 3), round(res_p, 5)],
            "lofo_sig_count_of_total": [lofo_sig_count, len(lofo_rows)],
            "verdict": verdict,
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    res = run_exp1155()
    print(json.dumps(res["summary"], indent=2, ensure_ascii=False))
