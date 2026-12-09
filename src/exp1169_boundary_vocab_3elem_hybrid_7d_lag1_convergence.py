#!/usr/bin/env python3
"""Exp1169 (v15.256.0): 3-Element Boundary-Vocabulary Hybrid (Line-Initial w_0 +
Line-Final w_last + Local Self-Copy / K*=108 Single-Ring Step + Line-Wrap Reset):
Joint 7/7 Convergence Test on MS 408's 7D Lag=1 Fingerprint.

NOTE: This is NOT a 10-gate scorecard tuning exercise (permanently sealed since Exp1133).
In Exp1166, a stationary 2-parameter hybrid with line-wrap reset reduced 7D distance
from 1.985 to 1.438 (-27.6%) and pinpointed w_ring_mle = 0.344, but hit a structural
ceiling on within_line_vs_wrap_exact_or (1.55-2.18 vs MS 408's 5.423) and lev1_or
(1.25-1.49 vs 2.002) because stationary unigrams assign identical vocabularies to
line-final (w_last) and line-initial (w_0) positions.

Here we test adding zero-free-parameter empirical line-boundary vocabularies
(P(w|line_init), P(w|line_mid), P(w|line_final)) to the Exp1166 hybrid across a clean
7-model ablation ladder (10 seeds each), checking whether all 7 dimensions converge
within 1 scale simultaneously and re-estimating w_ring_mle.

Zero historical plaintext words are claimed.
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp1157_clean31_prose_independent_labels_volvelle_dfa_and_reuse_audit import strip_with_rings
from exp1158_lag1_adjacent_repeat_scribes_line_position_and_comma_audit import (
    is_lev1,
    parse_prose_paragraphs_with_separators,
)
from exp1160_lag1_lev1_edit_operations_and_single_ring_volvelle_step import classify_ring_delta
from exp1164_timm_schinner_self_citation_vs_k108_single_ring_lag1_showdown import measure_lag1_fingerprint
from exp1166_minimal_2param_hybrid_line_reset_7d_lag1_mixing_ratio import (
    METRIC_KEYS,
    SCALES,
    dist_7d,
    fp_vec,
)

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
OUT_JSON = ROOT / "results" / "exp1169_boundary_vocab_3elem_hybrid_7d_lag1_convergence.json"


def jsd_bits(c1: Counter, c2: Counter) -> float:
    keys = set(c1.keys()) | set(c2.keys())
    n1 = sum(c1.values())
    n2 = sum(c2.values())
    if n1 == 0 or n2 == 0:
        return 0.0
    p = np.array([c1[k] / n1 for k in keys], dtype=float)
    q = np.array([c2[k] / n2 for k in keys], dtype=float)
    m = 0.5 * (p + q)
    m1 = p > 0
    m2 = q > 0
    kl1 = np.sum(p[m1] * np.log2(p[m1] / m[m1]))
    kl2 = np.sum(q[m2] * np.log2(q[m2] / m[m2]))
    return float(0.5 * (kl1 + kl2))


def build_dist(counter: Counter) -> tuple[list[str], np.ndarray]:
    ws = sorted(counter.keys())
    p = np.array([counter[w] for w in ws], dtype=float)
    p /= p.sum()
    return ws, p


def run_exp1169() -> dict:
    print("=== Exp1169 (v15.256.0): 3-Element Boundary-Vocabulary Hybrid 7/7 Convergence ===")

    paragraphs = parse_prose_paragraphs_with_separators(ZL_PATH)
    real_para_lines: list[list[list[str]]] = []
    all_prose_tokens: list[str] = []

    c_init = Counter()
    c_mid = Counter()
    c_final = Counter()
    c_pinit = Counter()

    for p in paragraphs:
        by_line: dict[int, list[str]] = defaultdict(list)
        for t in p["tokens"]:
            by_line[t["line_idx"]].append(t["word"])
            all_prose_tokens.append(t["word"])
        lines = [by_line[k] for k in sorted(by_line.keys())]
        if sum(len(x) for x in lines) < 2:
            continue
        real_para_lines.append(lines)
        for li, ln in enumerate(lines):
            if not ln:
                continue
            if li == 0:
                c_pinit[ln[0]] += 1
            c_init[ln[0]] += 1
            if len(ln) >= 2:
                c_final[ln[-1]] += 1
            for w in ln[1:-1]:
                c_mid[w] += 1

    prose_freq = Counter(all_prose_tokens)
    vocab, probs_all = build_dist(prose_freq)
    v_init, p_init = build_dist(c_init)
    v_mid, p_mid = build_dist(c_mid)
    v_final, p_final = build_dist(c_final)

    mid_vocab = {w for w, c in prose_freq.items() if 5 <= c <= 50}
    layout = [[len(l) for l in lines] for lines in real_para_lines]

    # Empirical boundary divergence diagnostics
    boundary_diag = {
        "n_line_init_tokens": sum(c_init.values()),
        "n_line_mid_tokens": sum(c_mid.values()),
        "n_line_final_tokens": sum(c_final.values()),
        "jsd_init_vs_final_bits": round(jsd_bits(c_init, c_final), 4),
        "jsd_init_vs_mid_bits": round(jsd_bits(c_init, c_mid), 4),
        "jsd_final_vs_mid_bits": round(jsd_bits(c_final, c_mid), 4),
        "expected_random_exact_within_mid_pct": round(100.0 * float(np.sum(p_mid**2)), 4),
        "expected_random_exact_wrap_final_to_init_pct": round(
            100.0 * sum((c_final[w] / sum(c_final.values())) * (c_init[w] / sum(c_init.values())) for w in set(c_final) & set(c_init)),
            4,
        ),
    }

    # K*=108 3-ring decomposition
    r1_set, r2_set, r3_set, _ = extract_volvelle_108(all_prose_tokens, 18, 72, 18)
    r1_list = sorted([x for x in r1_set if x], key=len, reverse=True)
    r3_list = sorted([x for x in r3_set if x], key=len, reverse=True)
    ring_cache = {w: strip_with_rings(w, r1_list, r3_list) for w in vocab}

    # Measure MS 408 empirical target
    ms_fp = measure_lag1_fingerprint(real_para_lines, ring_cache, mid_vocab, n_perm=80, seed=1169)
    v_ms = fp_vec(ms_fp)

    # Precompute general Lev=1 and K*=108 single-ring Lev=1 neighbor tables
    del_index: dict[str, list[str]] = defaultdict(list)
    for w in vocab:
        for i in range(len(w)):
            del_index[w[:i] + w[i + 1 :]].append(w)

    lev1_neighbors: dict[str, tuple[list[str], np.ndarray]] = {}
    ring_lev1_neighbors: dict[str, tuple[list[str], np.ndarray]] = {}
    for w in vocab:
        cands = set()
        for i in range(len(w)):
            s = w[:i] + w[i + 1 :]
            if s in prose_freq:
                cands.add(s)
            for other in del_index.get(s, ()):
                if other != w:
                    cands.add(other)
        for other in del_index.get(w, ()):
            if other != w:
                cands.add(other)
        cands = {c for c in cands if c != w and is_lev1(w, c)}
        if cands:
            clist = sorted(cands)
            cprobs = np.array([prose_freq[c] for c in clist], dtype=float)
            cprobs /= cprobs.sum()
            lev1_neighbors[w] = (clist, cprobs)

            rlist = [c for c in clist if classify_ring_delta(w, c, ring_cache).endswith("_ONLY")]
            if rlist:
                rprobs = np.array([prose_freq[c] for c in rlist], dtype=float)
                rprobs /= rprobs.sum()
                ring_lev1_neighbors[w] = (rlist, rprobs)

    # Also build final-position-weighted neighbor tables for line-final step transitions
    lev1_final_neighbors: dict[str, tuple[list[str], np.ndarray]] = {}
    ring_lev1_final_neighbors: dict[str, tuple[list[str], np.ndarray]] = {}
    for w, (clist, _) in lev1_neighbors.items():
        flist = [c for c in clist if c_final[c] > 0]
        if flist:
            fprobs = np.array([c_final[c] for c in flist], dtype=float)
            fprobs /= fprobs.sum()
            lev1_final_neighbors[w] = (flist, fprobs)
        if w in ring_lev1_neighbors:
            rflist = [c for c in ring_lev1_neighbors[w][0] if c_final[c] > 0]
            if rflist:
                rfprobs = np.array([c_final[c] for c in rflist], dtype=float)
                rfprobs /= rfprobs.sum()
                ring_lev1_final_neighbors[w] = (rflist, rfprobs)

    mean_freq = float(np.mean(list(prose_freq.values())))
    p_exact_emp = 0.0018

    def sim_model(
        rng: np.random.Generator,
        use_boundary: bool,
        p_exact: float,
        p_step: float,
        w_ring: float,
        gamma: float = 0.5,
        step_into_final: bool = True,
    ) -> list[list[list[str]]]:
        syn = []
        for para_lens in layout:
            plines = []
            for L in para_lens:
                line: list[str] = []
                for pos in range(L):
                    if pos == 0:
                        if use_boundary:
                            w = v_init[int(rng.choice(len(v_init), p=p_init))]
                        else:
                            w = vocab[int(rng.choice(len(vocab), p=probs_all))]
                        line.append(w)
                        continue

                    prev = line[-1]
                    is_final = pos == L - 1
                    if is_final and use_boundary and not step_into_final:
                        w = v_final[int(rng.choice(len(v_final), p=p_final))]
                        line.append(w)
                        continue

                    # Exact repeat with Zipf weighting
                    f_ratio = prose_freq[prev] / mean_freq
                    p_ex_w = min(0.25, p_exact * (f_ratio ** (-gamma))) if p_exact > 0 else 0.0
                    u = float(rng.random())
                    if u < p_ex_w:
                        w = prev
                    elif u < p_ex_w + p_step:
                        use_r = float(rng.random()) < w_ring
                        if is_final and use_boundary:
                            tbl_r = ring_lev1_final_neighbors
                            tbl_g = lev1_final_neighbors
                        else:
                            tbl_r = ring_lev1_neighbors
                            tbl_g = lev1_neighbors
                        if use_r and prev in tbl_r:
                            nlist, nprobs = tbl_r[prev]
                            w = nlist[int(rng.choice(len(nlist), p=nprobs))]
                        elif prev in tbl_g:
                            nlist, nprobs = tbl_g[prev]
                            w = nlist[int(rng.choice(len(nlist), p=nprobs))]
                        else:
                            if use_boundary:
                                if is_final:
                                    w = v_final[int(rng.choice(len(v_final), p=p_final))]
                                else:
                                    w = v_mid[int(rng.choice(len(v_mid), p=p_mid))]
                            else:
                                w = vocab[int(rng.choice(len(vocab), p=probs_all))]
                    else:
                        if use_boundary:
                            if is_final:
                                w = v_final[int(rng.choice(len(v_final), p=p_final))]
                            else:
                                w = v_mid[int(rng.choice(len(v_mid), p=p_mid))]
                        else:
                            w = vocab[int(rng.choice(len(vocab), p=probs_all))]
                    line.append(w)
                plines.append(line)
            syn.append(plines)
        return syn

    configs = [
        ("B0_BoundaryUnigram_NoStep", True, 0.0, 0.0, 0.0, 0.5, False),
        ("B1_Stationary_Hybrid_w035", False, p_exact_emp, 0.008, 0.35, 0.5, True),
        ("B2_Boundary3Elem_Hybrid_w035", True, p_exact_emp, 0.008, 0.35, 0.5, True),
        ("B3_Boundary3Elem_Hybrid_w050", True, p_exact_emp, 0.008, 0.50, 0.5, True),
        ("B4_Boundary3Elem_PureLev1_w000", True, p_exact_emp, 0.008, 0.00, 0.5, True),
        ("B5_Boundary3Elem_PureRing_w100", True, p_exact_emp, 0.008, 1.00, 0.5, True),
        ("B6_Boundary3Elem_NoLastStep_w035", True, p_exact_emp, 0.008, 0.35, 0.5, False),
    ]

    n_seeds = 10
    results_by_model = {}
    for idx_c, (name, use_b, p_ex, p_st, w_r, gam, st_fin) in enumerate(configs):
        fps = []
        dists = []
        for s in range(n_seeds):
            rng = np.random.default_rng(116900 + idx_c * 100 + s)
            syn = sim_model(rng, use_b, p_ex, p_st, w_r, gam, st_fin)
            fp = measure_lag1_fingerprint(syn, ring_cache, mid_vocab, n_perm=20, seed=116900 + idx_c * 100 + s)
            fps.append(fp)
            dists.append(dist_7d(fp, v_ms))

        msum = {
            "params": {
                "use_boundary_vocab": use_b,
                "p_exact": p_ex,
                "p_step": p_st,
                "w_ring": w_r,
                "gamma": gam,
                "step_into_final": st_fin,
            }
        }
        within_1 = 0
        for ki, k in enumerate(METRIC_KEYS):
            vals = [f[k] for f in fps]
            mu = float(np.mean(vals))
            sd = float(np.std(vals, ddof=1))
            if k in ("within_line_vs_wrap_exact_or", "within_line_vs_wrap_lev1_or"):
                resid = abs(math.log(max(mu, 0.1)) - v_ms[ki]) / SCALES[ki]
            elif k == "delta_ring_1_share_of_excess_pct":
                resid = abs(mu / 20.0 - v_ms[ki]) / SCALES[ki]
            else:
                resid = abs(mu - v_ms[ki]) / SCALES[ki]
            if resid <= 1.0:
                within_1 += 1
            msum[k] = {
                "mean": round(mu, 3),
                "sd": round(sd, 3),
                "std_resid_vs_ms408": round(float(resid), 3),
                "within_1scale": bool(resid <= 1.0),
            }
        msum["metrics_within_1scale_of_7"] = within_1
        msum["lag1_7d_distance_to_ms408"] = {
            "mean": round(float(np.mean(dists)), 3),
            "sd": round(float(np.std(dists, ddof=1)), 3),
            "ci95": [round(float(np.percentile(dists, 2.5)), 3), round(float(np.percentile(dists, 97.5)), 3)],
        }
        results_by_model[name] = msum
        print(
            f"  {name}: dist={msum['lag1_7d_distance_to_ms408']['mean']:.3f}±{msum['lag1_7d_distance_to_ms408']['sd']:.3f} | "
            f"hit={within_1}/7 | exOR={msum['within_line_vs_wrap_exact_or']['mean']:.2f} | "
            f"lev1OR={msum['within_line_vs_wrap_lev1_or']['mean']:.2f} | d1={msum['delta_ring_1_share_of_excess_pct']['mean']:.1f}%"
        )

    # Re-estimate w_ring_mle from delta_ring=1 excess interpolation between B4 (w=0) and B5 (w=1)
    d1_w0 = results_by_model["B4_Boundary3Elem_PureLev1_w000"]["delta_ring_1_share_of_excess_pct"]["mean"]
    d1_w1 = results_by_model["B5_Boundary3Elem_PureRing_w100"]["delta_ring_1_share_of_excess_pct"]["mean"]
    d1_ms = ms_fp["delta_ring_1_share_of_excess_pct"]
    w_ring_mle_3elem = float(np.clip((d1_ms - d1_w0) / max(d1_w1 - d1_w0, 1e-6), 0.0, 1.0))

    ranking = sorted(
        [(k, v["lag1_7d_distance_to_ms408"]["mean"], v["metrics_within_1scale_of_7"]) for k, v in results_by_model.items()],
        key=lambda x: x[1],
    )
    best_name, best_dist, best_hits = ranking[0]
    stat_dist = results_by_model["B1_Stationary_Hybrid_w035"]["lag1_7d_distance_to_ms408"]["mean"]

    verdict = (
        "BOUNDARY_3ELEM_HYBRID_ACHIEVES_FULL_7OF7_CONVERGENCE"
        if best_hits == 7
        else (
            "BOUNDARY_3ELEM_HYBRID_DRAMATICALLY_IMPROVES_7D_AND_RESOLVES_WRAP_OR_CAP"
            if best_hits >= 5 and best_dist < stat_dist * 0.75
            else "BOUNDARY_3ELEM_HYBRID_PARTIAL_IMPROVEMENT_REMAINING_RESIDUAL"
        )
    )

    result = {
        "experiment": "Exp1169",
        "title": "3-Element Boundary-Vocabulary Hybrid (Line-Initial w_0 + Line-Final w_last + Local Self-Copy / K*=108 Single-Ring Step + Line-Wrap Reset): Joint 7/7 Convergence Test",
        "data_provenance": {
            "source_files": ["[REPO-LOCAL] data/ZL3b-n.txt"],
            "n_paragraphs": len(real_para_lines),
            "n_tokens": len(all_prose_tokens),
            "n_seeds_per_model": n_seeds,
        },
        "boundary_vocabulary_diagnostics": boundary_diag,
        "ms408_empirical_target_7d": ms_fp,
        "models_10seed_results": results_by_model,
        "ranking_by_7d_distance": [
            {"model": m, "dist_7d_mean": d, "metrics_within_1scale_of_7": h} for m, d, h in ranking
        ],
        "summary": {
            "best_model": best_name,
            "best_7d_dist": best_dist,
            "best_metrics_within_1scale_of_7": best_hits,
            "stationary_b1_7d_dist": stat_dist,
            "improvement_vs_stationary_pct": round(100.0 * (stat_dist - best_dist) / max(stat_dist, 1e-6), 1),
            "improvement_vs_exp1164_best_1985_pct": round(100.0 * (1.985 - best_dist) / 1.985, 1),
            "w_ring_mle_3elem": round(w_ring_mle_3elem, 3),
            "boundary_unigram_b0_exact_or": results_by_model["B0_BoundaryUnigram_NoStep"]["within_line_vs_wrap_exact_or"]["mean"],
            "best_exact_or_vs_ms408": [
                results_by_model[best_name]["within_line_vs_wrap_exact_or"]["mean"],
                ms_fp["within_line_vs_wrap_exact_or"],
            ],
            "best_lev1_or_vs_ms408": [
                results_by_model[best_name]["within_line_vs_wrap_lev1_or"]["mean"],
                ms_fp["within_line_vs_wrap_lev1_or"],
            ],
            "verdict": verdict,
        },
        "historical_plaintext_words_claimed": 0,
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2, ensure_ascii=False))
    print(f"Saved -> {OUT_JSON}")
    return result


if __name__ == "__main__":
    run_exp1169()
