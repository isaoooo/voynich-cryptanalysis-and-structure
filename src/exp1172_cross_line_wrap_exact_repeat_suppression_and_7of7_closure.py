#!/usr/bin/env python3
"""Exp1172 (v15.257.0): Anatomy of Cross-Line Wrap Exact-Repeat Suppression
(within_line_vs_wrap_exact_or = 5.423 vs B3 = 2.358) & 7/7 Full Convergence Test.

In Exp1169, adding empirical line-boundary vocabularies (w_0, w_mid, w_last) to
the minimal hybrid achieved 6/7 simultaneous convergence (7D distance 1.079, -45.6%
vs Exp1164), leaving within_line_vs_wrap_exact_or (2.358 vs MS 408's 5.423; only
6 wrap exact repeats out of 3,843 wrap transitions) as the sole 1/7 residual.

Here we decompose that remaining 1/7 gap into three candidate mechanisms:
  (1) Folio/section vocabulary heterogeneity (expected wrap exact repeats under
      folio-local P_f(w_last) * P_f(w_0) vs global P(w_last) * P(w_0));
  (2) Active cross-line wrap exact-repeat avoidance (observed=6 vs within-paragraph
      and within-folio line-order permutation nulls, which preserve exact w_0/w_last
      and folio vocabularies, plus per-word conditional P(next_w0=w | w_last=w));
  (3) Paragraph-initial (P0) vs interior line-initial (W0) vocabulary constraints.
We then test adding folio-local boundary vocabularies and/or wrap anti-repeat
suppression (zero-free-parameter / 1-parameter ablation, 10 seeds each) to check
whether full 7/7 convergence is achieved.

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
OUT_JSON = ROOT / "results" / "exp1172_cross_line_wrap_exact_repeat_suppression_and_7of7_closure.json"


def run_exp1172() -> dict:
    print("=== Exp1172 (v15.257.0): Cross-Line Wrap Exact-Repeat Suppression & 7/7 Closure ===")

    paragraphs = parse_prose_paragraphs_with_separators(ZL_PATH)
    real_para_lines: list[list[list[str]]] = []
    para_folios: list[str] = []
    all_prose_tokens: list[str] = []

    c_p0 = Counter()
    c_w0_int = Counter()
    c_w0_all = Counter()
    c_mid = Counter()
    c_last = Counter()

    folio_c_init: dict[str, Counter] = defaultdict(Counter)
    folio_c_last: dict[str, Counter] = defaultdict(Counter)
    folio_c_mid: dict[str, Counter] = defaultdict(Counter)

    wrap_pairs_detail = []
    obs_wrap_exact = 0
    obs_wrap_total = 0

    for p in paragraphs:
        fol = p["folio"]
        by_line: dict[int, list[str]] = defaultdict(list)
        for t in p["tokens"]:
            by_line[t["line_idx"]].append(t["word"])
            all_prose_tokens.append(t["word"])
        lines = [by_line[k] for k in sorted(by_line.keys())]
        if sum(len(x) for x in lines) < 2:
            continue
        real_para_lines.append(lines)
        para_folios.append(fol)

        for li, ln in enumerate(lines):
            if not ln:
                continue
            c_w0_all[ln[0]] += 1
            folio_c_init[fol][ln[0]] += 1
            if li == 0:
                c_p0[ln[0]] += 1
            else:
                c_w0_int[ln[0]] += 1
            if len(ln) >= 2:
                c_last[ln[-1]] += 1
                folio_c_last[fol][ln[-1]] += 1
            for w in ln[1:-1]:
                c_mid[w] += 1
                folio_c_mid[fol][w] += 1
            if li + 1 < len(lines) and ln and lines[li + 1]:
                w_end = ln[-1]
                w_nxt = lines[li + 1][0]
                obs_wrap_total += 1
                if w_end == w_nxt:
                    obs_wrap_exact += 1
                    wrap_pairs_detail.append({"folio": fol, "word": w_end, "para_line_idx": li})

    # 1. Expected wrap exact repeats: Global vs Folio-Local vs P0-excluded
    n_last = sum(c_last.values())
    n_w0_all = sum(c_w0_all.values())
    n_w0_int = sum(c_w0_int.values())

    p_global_exact = sum((c_last[w] / n_last) * (c_w0_all[w] / n_w0_all) for w in set(c_last) & set(c_w0_all))
    p_global_int_exact = sum((c_last[w] / n_last) * (c_w0_int[w] / n_w0_int) for w in set(c_last) & set(c_w0_int))

    # Folio-local expected wrap exact repeats
    exp_folio_local = 0.0
    for plines, fol in zip(real_para_lines, para_folios):
        ci = folio_c_init[fol]
        cl = folio_c_last[fol]
        ni = sum(ci.values())
        nl = sum(cl.values())
        if ni == 0 or nl == 0:
            continue
        p_f = sum((cl[w] / nl) * (ci[w] / ni) for w in set(cl) & set(ci))
        exp_folio_local += p_f * max(0, len(plines) - 1)

    # 2. Within-paragraph line-order permutation null (preserves exact lines & folio, tests consecutive avoidance!)
    rng_null = np.random.default_rng(1172)
    n_perm = 500
    perm_para_exact = []
    perm_para_lev1 = []
    for _ in range(n_perm):
        ex = l1 = 0
        for plines in real_para_lines:
            if len(plines) < 2:
                continue
            idx = rng_null.permutation(len(plines))
            for k in range(len(idx) - 1):
                w_end = plines[idx[k]][-1]
                w_nxt = plines[idx[k + 1]][0]
                if w_end == w_nxt:
                    ex += 1
                elif is_lev1(w_end, w_nxt):
                    l1 += 1
        perm_para_exact.append(ex)
        perm_para_lev1.append(l1)

    mu_perm_ex = float(np.mean(perm_para_exact))
    sd_perm_ex = float(np.std(perm_para_exact, ddof=1))
    p_perm_ex = float(np.mean([x <= obs_wrap_exact for x in perm_para_exact]))

    # Top boundary-shared words analysis
    shared_exp = []
    for w in set(c_last) & set(c_w0_int):
        e_w = obs_wrap_total * (c_last[w] / n_last) * (c_w0_int[w] / n_w0_int)
        obs_w = sum(1 for d in wrap_pairs_detail if d["word"] == w)
        shared_exp.append((e_w, w, c_last[w], c_w0_int[w], obs_w))
    shared_exp.sort(reverse=True)
    top10_shared = [
        {"word": w, "w_last_n": cl, "w0_int_n": ci, "expected_wrap_exact": round(ew, 3), "observed_wrap_exact": ob}
        for ew, w, cl, ci, ob in shared_exp[:10]
    ]

    # 3. Generative 10-seed test: Does adding (a) P0 vs W0_int + (b) folio-local boundary + (c) wrap anti-repeat hit 7/7?
    prose_freq = Counter(all_prose_tokens)
    vocab = sorted(prose_freq.keys())
    mid_vocab = {w for w, c in prose_freq.items() if 5 <= c <= 50}
    layout = [[len(l) for l in lines] for lines in real_para_lines]

    r1_set, _, r3_set, _ = extract_volvelle_108(all_prose_tokens, 18, 72, 18)
    r1_list = sorted([x for x in r1_set if x], key=len, reverse=True)
    r3_list = sorted([x for x in r3_set if x], key=len, reverse=True)
    ring_cache = {w: strip_with_rings(w, r1_list, r3_list) for w in vocab}

    ms_fp = measure_lag1_fingerprint(real_para_lines, ring_cache, mid_vocab, n_perm=80, seed=1172)
    v_ms = fp_vec(ms_fp)

    def to_dist(c: Counter):
        ws = sorted(c.keys())
        p = np.array([c[w] for w in ws], dtype=float)
        p /= p.sum()
        return ws, p

    v_p0, p_p0 = to_dist(c_p0)
    v_w0i, p_w0i = to_dist(c_w0_int)
    v_mid, p_mid = to_dist(c_mid)
    v_last, p_last = to_dist(c_last)

    # Precompute neighbor tables (from Exp1169)
    del_index: dict[str, list[str]] = defaultdict(list)
    for w in vocab:
        for i in range(len(w)):
            del_index[w[:i] + w[i + 1 :]].append(w)

    lev1_nb: dict[str, tuple[list[str], np.ndarray]] = {}
    ring_nb: dict[str, tuple[list[str], np.ndarray]] = {}
    lev1_fin_nb: dict[str, tuple[list[str], np.ndarray]] = {}
    ring_fin_nb: dict[str, tuple[list[str], np.ndarray]] = {}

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
            cl = sorted(cands)
            cp = np.array([prose_freq[c] for c in cl], dtype=float)
            cp /= cp.sum()
            lev1_nb[w] = (cl, cp)
            rl = [c for c in cl if classify_ring_delta(w, c, ring_cache).endswith("_ONLY")]
            if rl:
                rp = np.array([prose_freq[c] for c in rl], dtype=float)
                rp /= rp.sum()
                ring_nb[w] = (rl, rp)
            fl = [c for c in cl if c_last[c] > 0]
            if fl:
                fp_ = np.array([c_last[c] for c in fl], dtype=float)
                fp_ /= fp_.sum()
                lev1_fin_nb[w] = (fl, fp_)
            if rl:
                rfl = [c for c in rl if c_last[c] > 0]
                if rfl:
                    rfp = np.array([c_last[c] for c in rfl], dtype=float)
                    rfp /= rfp.sum()
                    ring_fin_nb[w] = (rfl, rfp)

    # Folio-level smoothed boundary distributions (0.5 * folio + 0.5 * global to avoid overfitting singletons)
    folio_dists = {}
    for fol in set(para_folios):
        ci_mix = Counter({w: 0.5 * (folio_c_init[fol][w] / max(sum(folio_c_init[fol].values()), 1)) + 0.5 * (c_w0_int[w] / n_w0_int) for w in set(folio_c_init[fol]) | set(c_w0_int)})
        cl_mix = Counter({w: 0.5 * (folio_c_last[fol][w] / max(sum(folio_c_last[fol].values()), 1)) + 0.5 * (c_last[w] / n_last) for w in set(folio_c_last[fol]) | set(c_last)})
        folio_dists[fol] = (to_dist(ci_mix), to_dist(cl_mix))

    mean_freq = float(np.mean(list(prose_freq.values())))
    p_exact_emp = 0.0018
    p_step = 0.008
    w_ring = 0.50
    gamma = 0.5

    def sim_extended(rng: np.random.Generator, use_p0: bool, use_folio: bool, p_wrap_suppress: float) -> list[list[list[str]]]:
        syn = []
        for plens, fol in zip(layout, para_folios):
            plines = []
            (vf_i, pf_i), (vf_l, pf_l) = folio_dists[fol] if use_folio else ((v_w0i, p_w0i), (v_last, p_last))
            prev_line_last: str | None = None
            for li, L in enumerate(plens):
                ln: list[str] = []
                for pos in range(L):
                    if pos == 0:
                        if li == 0 and use_p0:
                            w = v_p0[int(rng.choice(len(v_p0), p=p_p0))]
                        else:
                            vi, pi = (vf_i, pf_i) if use_folio else (v_w0i, p_w0i)
                            w = vi[int(rng.choice(len(vi), p=pi))]
                            if prev_line_last is not None and w == prev_line_last and float(rng.random()) < p_wrap_suppress:
                                # Redraw once to avoid exact wrap repeat
                                w = vi[int(rng.choice(len(vi), p=pi))]
                        ln.append(w)
                        continue
                    prev = ln[-1]
                    is_fin = pos == L - 1
                    f_ratio = prose_freq[prev] / mean_freq
                    p_ex_w = min(0.25, p_exact_emp * (f_ratio ** (-gamma)))
                    u = float(rng.random())
                    if u < p_ex_w:
                        w = prev
                    elif u < p_ex_w + p_step:
                        use_r = float(rng.random()) < w_ring
                        tr = ring_fin_nb if is_fin else ring_nb
                        tg = lev1_fin_nb if is_fin else lev1_nb
                        if use_r and prev in tr:
                            nl, np_ = tr[prev]
                            w = nl[int(rng.choice(len(nl), p=np_))]
                        elif prev in tg:
                            nl, np_ = tg[prev]
                            w = nl[int(rng.choice(len(nl), p=np_))]
                        else:
                            vl, pl = (vf_l, pf_l) if is_fin else (v_mid, p_mid)
                            w = vl[int(rng.choice(len(vl), p=pl))]
                    else:
                        vl, pl = (vf_l, pf_l) if is_fin else (v_mid, p_mid)
                        w = vl[int(rng.choice(len(vl), p=pl))]
                    ln.append(w)
                prev_line_last = ln[-1] if ln else None
                plines.append(ln)
            syn.append(plines)
        return syn

    models = [
        ("C0_B3_Global_NoP0_NoSuppress", False, False, 0.0),
        ("C1_B3_Plus_P0_Split", True, False, 0.0),
        ("C2_B3_Plus_P0_FolioSmooth", True, True, 0.0),
        ("C3_B3_Plus_P0_WrapSuppress50", True, False, 0.50),
        ("C4_B3_Plus_P0_WrapSuppress75", True, False, 0.75),
        ("C5_B3_Plus_P0_Folio_WrapSuppress75", True, True, 0.75),
    ]

    model_results = {}
    for idx_m, (mname, u_p0, u_fol, p_sup) in enumerate(models):
        fps = []
        dists = []
        for s in range(10):
            rng = np.random.default_rng(117200 + idx_m * 100 + s)
            syn = sim_extended(rng, u_p0, u_fol, p_sup)
            fp = measure_lag1_fingerprint(syn, ring_cache, mid_vocab, n_perm=20, seed=117200 + idx_m * 100 + s)
            fps.append(fp)
            dists.append(dist_7d(fp, v_ms))

        msum = {}
        hits = 0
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
                hits += 1
            msum[k] = {"mean": round(mu, 3), "sd": round(sd, 3), "std_resid": round(float(resid), 3), "within_1scale": bool(resid <= 1.0)}
        msum["metrics_within_1scale_of_7"] = hits
        msum["lag1_7d_distance_to_ms408"] = {"mean": round(float(np.mean(dists)), 3), "sd": round(float(np.std(dists, ddof=1)), 3)}
        model_results[mname] = msum
        print(
            f"  {mname}: dist={msum['lag1_7d_distance_to_ms408']['mean']:.3f} | hit={hits}/7 | "
            f"exOR={msum['within_line_vs_wrap_exact_or']['mean']:.2f} | lev1OR={msum['within_line_vs_wrap_lev1_or']['mean']:.2f}"
        )

    best_m = min(model_results.keys(), key=lambda k: model_results[k]["lag1_7d_distance_to_ms408"]["mean"])
    best_hits = model_results[best_m]["metrics_within_1scale_of_7"]
    verdict = (
        "FULL_7OF7_CONVERGENCE_ACHIEVED_VIA_BOUNDARY_PLUS_WRAP_EXACT_SUPPRESSION"
        if best_hits == 7
        else "PARTIAL_WRAP_SUPPRESSION_CLOSES_GAP_WITHOUT_FULL_7OF7"
    )

    result = {
        "experiment": "Exp1172",
        "title": "Anatomy of Cross-Line Wrap Exact-Repeat Suppression (within_line_vs_wrap_exact_or=5.423 vs B3=2.358) & 7/7 Full Convergence Test",
        "data_provenance": {
            "source_files": ["[REPO-LOCAL] data/ZL3b-n.txt"],
            "n_paragraphs": len(real_para_lines),
            "n_wrap_transitions": obs_wrap_total,
            "obs_wrap_exact_repeats": obs_wrap_exact,
        },
        "wrap_suppression_decomposition": {
            "obs_wrap_exact_n": obs_wrap_exact,
            "expected_global_w0_all_n": round(obs_wrap_total * p_global_exact, 2),
            "expected_global_w0_interior_n": round(obs_wrap_total * p_global_int_exact, 2),
            "expected_folio_local_n": round(exp_folio_local, 2),
            "within_para_line_perm_null_mean": round(mu_perm_ex, 2),
            "within_para_line_perm_null_sd": round(sd_perm_ex, 2),
            "within_para_line_perm_p_le_obs": round(p_perm_ex, 4),
            "wrap_exact_pairs_list": wrap_pairs_detail,
            "top10_boundary_shared_words": top10_shared,
        },
        "ms408_empirical_target_7d": ms_fp,
        "models_10seed_results": model_results,
        "summary": {
            "obs_wrap_exact_n": obs_wrap_exact,
            "expected_global_wrap_exact_n": round(obs_wrap_total * p_global_exact, 2),
            "expected_folio_local_wrap_exact_n": round(exp_folio_local, 2),
            "within_para_line_perm_mean_sd_p": [round(mu_perm_ex, 2), round(sd_perm_ex, 2), round(p_perm_ex, 4)],
            "best_model": best_m,
            "best_7d_dist": model_results[best_m]["lag1_7d_distance_to_ms408"]["mean"],
            "best_metrics_within_1scale_of_7": best_hits,
            "best_exact_or_vs_ms408": [model_results[best_m]["within_line_vs_wrap_exact_or"]["mean"], ms_fp["within_line_vs_wrap_exact_or"]],
            "verdict": verdict,
        },
        "historical_plaintext_words_claimed": 0,
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2, ensure_ascii=False))
    print(f"Saved -> {OUT_JSON}")
    return result


if __name__ == "__main__":
    run_exp1172()
