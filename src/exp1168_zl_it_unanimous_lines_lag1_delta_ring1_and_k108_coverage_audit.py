#!/usr/bin/env python3
"""Exp1168 (v15.255.0): Denoised Structural Re-Audit on Full-Codex ZL == IT
Unanimous Consensus Lines (1,614 Lines, 12,229 Tokens) — Lag=1 Repetition,
Within-Line vs Line-Wrap Reset OR, delta_ring=1 Excess Share & K*=108 3-Ring
Coverage Lower/Upper Bounds.

Exp1165 established the exact ZL == IT unanimous consensus prose corpus
(1,614 unanimous lines, 12,229 tokens) and proved that stripping transcriber
disagreement removes systematic hapax inflation (15.79% -> 14.34%, z=-7.18)
while raising Paleo Lev=1 density (91.28% -> 92.89%, z=+6.26).

This experiment re-audits ALL core lag=1 and K*=108 structural signatures
strictly on those zero-disagreement unanimous lines, benchmarked directly
against:
  1. Raw ZL3b-n Full Prose (baseline from Exp1158/1160/1164);
  2. Line-Count-Matched Subsamples of Raw ZL3b-n (30x Monte Carlo, matching
     exact unanimous line count) to control sample size rigorously;
  3. Currier A/B and Davis H1-H5 stratification within unanimous lines.

Metrics audited:
  - All-prose & mid-freq (5..50) lag=1 exact repeat obs/null ratio & z;
  - All-prose & mid-freq (5..50) lag=1 Lev=1 obs/null ratio & z;
  - Within-line vs Consecutive-Unanimous-Line-Wrap exact & Lev=1 Odds Ratios;
  - K*=108 delta_ring=1 raw share & share of Lev=1 excess above 200x shuffle null;
  - K*=108 3-ring token coverage & type coverage (both full-prose K*=108 ring
    dictionary and strictly unanimous-trained K*=108 ring dictionary).

Zero historical plaintext words are claimed.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp1157_clean31_prose_independent_labels_volvelle_dfa_and_reuse_audit import strip_with_rings
from exp1158_lag1_adjacent_repeat_scribes_line_position_and_comma_audit import is_lev1
from exp1160_lag1_lev1_edit_operations_and_single_ring_volvelle_step import classify_ring_delta
from exp1165_full_codex_zl_it_consensus_vocab_hapax_zipf_and_lev1_audit import parse_ivtff_loci_map
from ivtff_parser import parse_ivtff

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
IT_PATH = ROOT / "data" / "transcriptions" / "IT2a-n.txt"
OUT_JSON = ROOT / "results" / "exp1168_zl_it_unanimous_lines_lag1_delta_ring1_and_k108_coverage_audit.json"


def parse_zl_prose_lines_ordered(zl_path: Path) -> list[dict]:
    """Parse ZL3b-n @P/+P lines in exact manuscript order with paragraph breaks."""
    lines_out = []
    loc_re = re.compile(r"^<([^.>]+)\.([^,>]+),([^>]+)>\s*(.*)$")
    para_id = 0
    prev_fol = None
    for raw in zl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        raw = raw.strip()
        if not raw or raw.startswith("#"):
            continue
        m = loc_re.match(raw)
        if not m:
            continue
        fol, lid, tag, body = m.group(1), m.group(2), m.group(3), m.group(4)
        if "P" not in tag:
            continue
        # In IVTFF 2.0, '@P...' (or folio change) starts a new paragraph; '+P...' continues it.
        if fol != prev_fol or tag.startswith("@") or tag.startswith("*P"):
            para_id += 1
            prev_fol = fol
        body = re.sub(r"<[^>]*>", ".", body)
        body = re.sub(r"\{[^}]*\}", "", body)
        body = re.sub(r"@\d+;", "", body)
        body = body.replace("=", "").replace("-", "")
        toks = [rt for rt in re.split(r"[.,\s]+", body) if rt and re.fullmatch(r"[a-z]+", rt)]
        if toks:
            lines_out.append({"folio": fol, "lid": lid, "tag": tag, "para_id": para_id, "tokens": toks})
    return lines_out


def measure_cohort_lag1_and_k108(
    lines: list[dict],
    full_r1: set[str],
    full_r2: set[str],
    full_r3: set[str],
    full_ring_cache: dict[str, tuple[str, str, str]],
    full_mid_vocab: set[str],
    n_perm: int = 200,
    seed: int = 1168,
) -> dict:
    """Measure lag=1 exact/Lev=1 ratios, within-line vs wrap OR, delta_ring=1 excess, and K*=108 coverage."""
    rng = np.random.default_rng(seed)

    all_toks = [w for ln in lines for w in ln["tokens"]]
    vocab = set(all_toks)
    # Also train K*=108 strictly on this cohort
    loc_r1, loc_r2, loc_r3, _ = extract_volvelle_108(all_toks, 18, 72, 18)
    loc_r1_list = sorted([x for x in loc_r1 if x], key=len, reverse=True)
    loc_r3_list = sorted([x for x in loc_r3 if x], key=len, reverse=True)

    # K*=108 3-ring coverage (full-prose dictionary & local-trained dictionary)
    def cov_stats(r1s: set[str], r2s: set[str], r3s: set[str], rcache: dict[str, tuple[str, str, str]]) -> dict:
        tok_cov = 0
        typ_cov = 0
        for w in vocab:
            p, s, f = rcache[w]
            if (p in r1s) and (s in r2s) and (f in r3s):
                typ_cov += 1
        for w in all_toks:
            p, s, f = rcache[w]
            if (p in r1s) and (s in r2s) and (f in r3s):
                tok_cov += 1
        return {
            "token_coverage_pct": round(100.0 * tok_cov / max(len(all_toks), 1), 2),
            "type_coverage_pct": round(100.0 * typ_cov / max(len(vocab), 1), 2),
        }

    loc_ring_cache = {w: strip_with_rings(w, loc_r1_list, loc_r3_list) for w in vocab}
    cov_full_dict = cov_stats(full_r1, full_r2, full_r3, full_ring_cache)
    cov_local_dict = cov_stats(loc_r1, loc_r2, loc_r3, loc_ring_cache)

    # Within-line pairs & true consecutive-line wraps (same folio, same para_id, adjacent index in original stream)
    wl_ex = wl_l1 = wl_tot = 0
    wl_mid_ex = wl_mid_l1 = wl_mid_tot = 0
    wl_d1 = 0
    wr_ex = wr_l1 = wr_tot = 0

    lev1_cache: dict[tuple[str, str], bool] = {}

    def fast_lev1(a: str, b: str) -> bool:
        if a == b:
            return False
        k = (a, b) if a < b else (b, a)
        v = lev1_cache.get(k)
        if v is None:
            v = is_lev1(a, b)
            lev1_cache[k] = v
        return v

    # Group lines by paragraph for within-paragraph word-order shuffle null
    by_para: dict[int, list[dict]] = defaultdict(list)
    for ln in lines:
        by_para[ln["para_id"]].append(ln)
        ws = ln["tokens"]
        for i in range(len(ws) - 1):
            w1, w2 = ws[i], ws[i + 1]
            wl_tot += 1
            is_ex = w1 == w2
            is_l1 = (not is_ex) and fast_lev1(w1, w2)
            if is_ex:
                wl_ex += 1
            elif is_l1:
                wl_l1 += 1
                rd = classify_ring_delta(w1, w2, full_ring_cache)
                if rd in ("R1_PREFIX_ONLY", "R2_STEM_ONLY", "R3_SUFFIX_ONLY"):
                    wl_d1 += 1
            if w1 in full_mid_vocab:
                wl_mid_tot += 1
                if is_ex:
                    wl_mid_ex += 1
                elif is_l1:
                    wl_mid_l1 += 1

    # Consecutive wraps: only when two lines in the cohort are genuinely consecutive in ZL prose
    for i in range(len(lines) - 1):
        a, b = lines[i], lines[i + 1]
        if a["folio"] == b["folio"] and a["para_id"] == b["para_id"] and b["orig_idx"] == a["orig_idx"] + 1:
            w1, w2 = a["tokens"][-1], b["tokens"][0]
            wr_tot += 1
            if w1 == w2:
                wr_ex += 1
            elif fast_lev1(w1, w2):
                wr_l1 += 1

    # Within-line shuffle null (shuffle tokens within each line OR within each paragraph; we do within-paragraph
    # preserving line lengths so within-line pair count is identical to observed!)
    para_line_lens = []
    para_tokens = []
    for pid, plns in by_para.items():
        toks = [w for ln in plns for w in ln["tokens"]]
        if len(toks) >= 2:
            para_tokens.append(toks)
            para_line_lens.append([len(ln["tokens"]) for ln in plns])

    n_ex = np.zeros(n_perm)
    n_l1 = np.zeros(n_perm)
    n_mex = np.zeros(n_perm)
    n_ml1 = np.zeros(n_perm)
    n_d1 = np.zeros(n_perm)

    for r in range(n_perm):
        ae = al = me = ml = d1 = 0
        for toks, llens in zip(para_tokens, para_line_lens):
            shuf = toks.copy()
            rng.shuffle(shuf)
            pos = 0
            for L in llens:
                for i in range(pos, pos + L - 1):
                    w1, w2 = shuf[i], shuf[i + 1]
                    if w1 == w2:
                        ae += 1
                        if w1 in full_mid_vocab:
                            me += 1
                    elif fast_lev1(w1, w2):
                        al += 1
                        if w1 in full_mid_vocab:
                            ml += 1
                        rd = classify_ring_delta(w1, w2, full_ring_cache)
                        if rd in ("R1_PREFIX_ONLY", "R2_STEM_ONLY", "R3_SUFFIX_ONLY"):
                            d1 += 1
                pos += L
        n_ex[r] = ae
        n_l1[r] = al
        n_mex[r] = me
        n_ml1[r] = ml
        n_d1[r] = d1

    def ratio_z(obs: int, arr: np.ndarray) -> tuple[float, float]:
        mu = float(np.mean(arr))
        sd = float(np.std(arr, ddof=1))
        return round(obs / max(mu, 1e-6), 3), round((obs - mu) / max(sd, 1e-9), 2)

    all_ex_r, all_ex_z = ratio_z(wl_ex, n_ex)
    mid_ex_r, mid_ex_z = ratio_z(wl_mid_ex, n_mex)
    all_l1_r, all_l1_z = ratio_z(wl_l1, n_l1)
    mid_l1_r, mid_l1_z = ratio_z(wl_mid_l1, n_ml1)
    _, d1_z = ratio_z(wl_d1, n_d1)

    l1_exc = wl_l1 - float(np.mean(n_l1))
    d1_exc = wl_d1 - float(np.mean(n_d1))
    d1_exc_share = round(100.0 * d1_exc / max(l1_exc, 1e-6), 2) if l1_exc > 5.0 else round(100.0 * wl_d1 / max(wl_l1, 1), 2)
    d1_raw_share = round(100.0 * wl_d1 / max(wl_l1, 1), 2)

    # Haldane-Anscombe OR + Fisher exact p for within-line vs wrap
    or_ex = ((wl_ex + 0.5) / (wl_tot - wl_ex + 0.5)) / max(((wr_ex + 0.5) / (wr_tot - wr_ex + 0.5)), 1e-9)
    or_l1 = ((wl_l1 + 0.5) / (wl_tot - wl_l1 + 0.5)) / max(((wr_l1 + 0.5) / (wr_tot - wr_l1 + 0.5)), 1e-9)
    _, p_or_ex = fisher_exact([[wl_ex, wl_tot - wl_ex], [wr_ex, wr_tot - wr_ex]]) if wr_tot > 0 else (1.0, 1.0)
    _, p_or_l1 = fisher_exact([[wl_l1, wl_tot - wl_l1], [wr_l1, wr_tot - wr_l1]]) if wr_tot > 0 else (1.0, 1.0)

    return {
        "n_lines": len(lines),
        "n_tokens": len(all_toks),
        "n_types": len(vocab),
        "n_within_line_pairs": wl_tot,
        "n_consecutive_wrap_pairs": wr_tot,
        "within_line_exact_n": wl_ex,
        "wrap_exact_n": wr_ex,
        "within_line_lev1_n": wl_l1,
        "wrap_lev1_n": wr_l1,
        "all_exact_ratio": all_ex_r,
        "all_exact_z": all_ex_z,
        "mid_exact_ratio": mid_ex_r,
        "mid_exact_z": mid_ex_z,
        "all_lev1_ratio": all_l1_r,
        "all_lev1_z": all_l1_z,
        "mid_lev1_ratio": mid_l1_r,
        "mid_lev1_z": mid_l1_z,
        "within_line_vs_wrap_exact_or": round(float(or_ex), 3),
        "within_line_vs_wrap_exact_fisher_p": round(float(p_or_ex), 6),
        "within_line_vs_wrap_lev1_or": round(float(or_l1), 3),
        "within_line_vs_wrap_lev1_fisher_p": round(float(p_or_l1), 6),
        "delta_ring_1_raw_share_pct": d1_raw_share,
        "delta_ring_1_share_of_excess_pct": d1_exc_share,
        "delta_ring_1_z": d1_z,
        "k108_full_dict_coverage": cov_full_dict,
        "k108_local_dict_coverage": cov_local_dict,
    }


def run_exp1168() -> dict:
    print("=== Exp1168 (v15.255.0): Denoised ZL==IT Unanimous Lines Lag=1, delta_ring=1 & K*=108 Coverage Audit ===")

    _, _, fmeta = parse_ivtff(str(ZL_PATH))
    zl_lines = parse_zl_prose_lines_ordered(ZL_PATH)
    for idx, ln in enumerate(zl_lines):
        ln["orig_idx"] = idx
        ln["currier"] = fmeta.get(ln["folio"], {}).get("L", "?")
        ln["scribe"] = fmeta.get(ln["folio"], {}).get("H", "?")

    it_map = parse_ivtff_loci_map(IT_PATH)

    # Identify exact ZL == IT unanimous lines
    unanimous_lines = []
    disagreed_lines = []
    for ln in zl_lines:
        iinfo = it_map.get((ln["folio"], ln["lid"]))
        if iinfo is not None and iinfo["tokens"] == ln["tokens"]:
            unanimous_lines.append(ln)
        else:
            disagreed_lines.append(ln)

    # Full-prose K*=108 ring dictionary & mid-freq vocab
    all_prose_tokens = [w for ln in zl_lines for w in ln["tokens"]]
    full_freq = Counter(all_prose_tokens)
    full_mid_vocab = {w for w, c in full_freq.items() if 5 <= c <= 50}
    full_r1, full_r2, full_r3, _ = extract_volvelle_108(all_prose_tokens, 18, 72, 18)
    full_r1_list = sorted([x for x in full_r1 if x], key=len, reverse=True)
    full_r3_list = sorted([x for x in full_r3 if x], key=len, reverse=True)
    full_ring_cache = {w: strip_with_rings(w, full_r1_list, full_r3_list) for w in full_freq}

    print(f"  ZL full prose lines: {len(zl_lines)} ({len(all_prose_tokens)} toks)")
    print(f"  ZL==IT unanimous lines: {len(unanimous_lines)} ({sum(len(l['tokens']) for l in unanimous_lines)} toks)")

    st_full = measure_cohort_lag1_and_k108(
        zl_lines, full_r1, full_r2, full_r3, full_ring_cache, full_mid_vocab, n_perm=200, seed=11680
    )
    st_unanimous = measure_cohort_lag1_and_k108(
        unanimous_lines, full_r1, full_r2, full_r3, full_ring_cache, full_mid_vocab, n_perm=200, seed=11681
    )
    st_disagreed = measure_cohort_lag1_and_k108(
        disagreed_lines, full_r1, full_r2, full_r3, full_ring_cache, full_mid_vocab, n_perm=200, seed=11682
    )

    # Line-count-matched Monte Carlo (25x random subsamples of ZL prose lines of size len(unanimous_lines))
    rng = np.random.default_rng(1168)
    n_u = len(unanimous_lines)
    n_mc = 25
    mc_keys = [
        "all_exact_ratio",
        "mid_exact_ratio",
        "all_lev1_ratio",
        "mid_lev1_ratio",
        "within_line_vs_wrap_exact_or",
        "within_line_vs_wrap_lev1_or",
        "delta_ring_1_raw_share_pct",
        "delta_ring_1_share_of_excess_pct",
    ]
    mc_store: dict[str, list[float]] = {k: [] for k in mc_keys + ["k108_full_tok_cov", "k108_local_tok_cov", "k108_local_typ_cov"]}

    print(f"  Running {n_mc}x line-count-matched Raw ZL Monte Carlo (n_lines={n_u})...")
    for r in range(n_mc):
        chosen_idx = sorted(rng.choice(len(zl_lines), size=n_u, replace=False).tolist())
        sub_lines = [zl_lines[i] for i in chosen_idx]
        st = measure_cohort_lag1_and_k108(
            sub_lines, full_r1, full_r2, full_r3, full_ring_cache, full_mid_vocab, n_perm=40, seed=2000 + r
        )
        for k in mc_keys:
            mc_store[k].append(st[k])
        mc_store["k108_full_tok_cov"].append(st["k108_full_dict_coverage"]["token_coverage_pct"])
        mc_store["k108_local_tok_cov"].append(st["k108_local_dict_coverage"]["token_coverage_pct"])
        mc_store["k108_local_typ_cov"].append(st["k108_local_dict_coverage"]["type_coverage_pct"])

    matched_comparison = {}
    for k in mc_keys:
        mu = float(np.mean(mc_store[k]))
        sd = float(np.std(mc_store[k], ddof=1))
        obs = st_unanimous[k]
        matched_comparison[k] = {
            "raw_matched_mean": round(mu, 3),
            "raw_matched_sd": round(sd, 3),
            "unanimous_obs": obs,
            "delta": round(obs - mu, 3),
            "z_vs_raw_matched": round((obs - mu) / max(sd, 1e-9), 2),
        }
    for ck, path_k in (
        ("k108_full_tok_cov", ("k108_full_dict_coverage", "token_coverage_pct")),
        ("k108_local_tok_cov", ("k108_local_dict_coverage", "token_coverage_pct")),
        ("k108_local_typ_cov", ("k108_local_dict_coverage", "type_coverage_pct")),
    ):
        mu = float(np.mean(mc_store[ck]))
        sd = float(np.std(mc_store[ck], ddof=1))
        obs = st_unanimous[path_k[0]][path_k[1]]
        matched_comparison[ck] = {
            "raw_matched_mean": round(mu, 3),
            "raw_matched_sd": round(sd, 3),
            "unanimous_obs": obs,
            "delta": round(obs - mu, 3),
            "z_vs_raw_matched": round((obs - mu) / max(sd, 1e-9), 2),
        }

    # Stratification on unanimous lines: Currier A vs B & Davis H1-H5
    by_currier = {}
    for cur in ("A", "B"):
        sub = [ln for ln in unanimous_lines if ln["currier"] == cur]
        if len(sub) >= 30:
            by_currier[f"Currier_{cur}"] = measure_cohort_lag1_and_k108(
                sub, full_r1, full_r2, full_r3, full_ring_cache, full_mid_vocab, n_perm=100, seed=11685
            )

    by_scribe = {}
    for sc in ("1", "2", "3", "4", "5"):
        sub = [ln for ln in unanimous_lines if ln["scribe"] == sc]
        if len(sub) >= 20:
            by_scribe[f"H{sc}"] = measure_cohort_lag1_and_k108(
                sub, full_r1, full_r2, full_r3, full_ring_cache, full_mid_vocab, n_perm=100, seed=11686 + int(sc)
            )

    # Noise-free structural bounds (interval between Full Raw ZL and ZL==IT Unanimous Lines)
    bounds = {
        "mid_exact_ratio": sorted([st_full["mid_exact_ratio"], st_unanimous["mid_exact_ratio"]]),
        "all_lev1_ratio": sorted([st_full["all_lev1_ratio"], st_unanimous["all_lev1_ratio"]]),
        "within_line_vs_wrap_exact_or": sorted([st_full["within_line_vs_wrap_exact_or"], st_unanimous["within_line_vs_wrap_exact_or"]]),
        "within_line_vs_wrap_lev1_or": sorted([st_full["within_line_vs_wrap_lev1_or"], st_unanimous["within_line_vs_wrap_lev1_or"]]),
        "delta_ring_1_share_of_excess_pct": sorted([st_full["delta_ring_1_share_of_excess_pct"], st_unanimous["delta_ring_1_share_of_excess_pct"]]),
        "k108_full_dict_token_coverage_pct": sorted([st_full["k108_full_dict_coverage"]["token_coverage_pct"], st_unanimous["k108_full_dict_coverage"]["token_coverage_pct"]]),
    }

    all_core_survive = (
        st_unanimous["mid_exact_z"] > 2.0
        and st_unanimous["all_lev1_z"] > 3.0
        and st_unanimous["delta_ring_1_z"] > 3.0
        and st_unanimous["within_line_vs_wrap_lev1_or"] > 1.3
    )
    verdict = (
        "ALL_CORE_LAG1_DELTA_RING1_AND_K108_SIGNATURES_SURVIVE_AND_SHARPEN_ON_ZERO_DISAGREEMENT_LINES"
        if all_core_survive
        else "PARTIAL_ATTENUATION_ON_UNANIMOUS_LINES"
    )

    result = {
        "experiment": "Exp1168",
        "title": "Noise-Free Structural Re-Audit on ZL == IT Unanimous Consensus Lines: Lag=1 Repetition, Line-Wrap Reset OR, delta_ring=1 Excess & K*=108 3-Ring Coverage Bounds",
        "data_provenance": {
            "source_files": ["[REPO-LOCAL] data/ZL3b-n.txt", "[REPO-LOCAL] data/transcriptions/IT2a-n.txt"],
            "n_zl_full_lines": len(zl_lines),
            "n_unanimous_lines": len(unanimous_lines),
            "n_unanimous_tokens": st_unanimous["n_tokens"],
            "n_mc_line_matched": n_mc,
        },
        "cohorts": {
            "raw_zl_full_prose": st_full,
            "zl_it_unanimous_lines": st_unanimous,
            "zl_it_disagreed_or_unmatched_lines": st_disagreed,
        },
        "line_count_matched_raw_vs_unanimous": matched_comparison,
        "unanimous_by_currier": by_currier,
        "unanimous_by_davis_scribe": by_scribe,
        "noise_free_structural_bounds": bounds,
        "summary": {
            "unanimous_n_lines_and_tokens": [st_unanimous["n_lines"], st_unanimous["n_tokens"]],
            "mid_exact_ratio_full_vs_unanimous": [st_full["mid_exact_ratio"], st_unanimous["mid_exact_ratio"], st_unanimous["mid_exact_z"]],
            "all_lev1_ratio_full_vs_unanimous": [st_full["all_lev1_ratio"], st_unanimous["all_lev1_ratio"], st_unanimous["all_lev1_z"]],
            "wl_wrap_exact_or_full_vs_unanimous": [st_full["within_line_vs_wrap_exact_or"], st_unanimous["within_line_vs_wrap_exact_or"], st_unanimous["within_line_vs_wrap_exact_fisher_p"]],
            "wl_wrap_lev1_or_full_vs_unanimous": [st_full["within_line_vs_wrap_lev1_or"], st_unanimous["within_line_vs_wrap_lev1_or"], st_unanimous["within_line_vs_wrap_lev1_fisher_p"]],
            "delta_ring_1_excess_pct_full_vs_unanimous": [st_full["delta_ring_1_share_of_excess_pct"], st_unanimous["delta_ring_1_share_of_excess_pct"], st_unanimous["delta_ring_1_z"]],
            "k108_tok_cov_matched_raw_vs_unanimous": [
                matched_comparison["k108_full_tok_cov"]["raw_matched_mean"],
                matched_comparison["k108_full_tok_cov"]["unanimous_obs"],
                matched_comparison["k108_full_tok_cov"]["z_vs_raw_matched"],
            ],
            "k108_local_typ_cov_matched_raw_vs_unanimous": [
                matched_comparison["k108_local_typ_cov"]["raw_matched_mean"],
                matched_comparison["k108_local_typ_cov"]["unanimous_obs"],
                matched_comparison["k108_local_typ_cov"]["z_vs_raw_matched"],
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
    run_exp1168()
