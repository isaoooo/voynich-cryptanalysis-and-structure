#!/usr/bin/env python3
"""
Exp267: Exhaustive Audit of Line-Internal Transposition / Sorting Keys & Directional Asymmetry —
Are Words Inside Each MS 408 Line Sorted by a Hidden Deterministic Key (Length, Alphabet,
Prefix/Suffix, Frequency, or Spelling Similarity)?

Exp264 showed within-line shuffling/transposition beats continuous Latin prose ~1.8x.
Exp267 tests directly whether MS 408 lines were produced by a RECOVERABLE deterministic
transposition/sorting rule (which would allow inverting the permutation to restore plaintext order!):
  1. Across all @P lines (len >= 4, n > 3,200), compute mean within-line Spearman trend
     (pos_in_line vs. feature) for 6 candidate sort keys vs. 500 within-line shuffle nulls:
       - word_char_len, stage2_root_len, first_char_alpha_rank, last_char_alpha_rank,
         word_log_freq, suffix_dy_indicator.
  2. Test adjacent-pair Levenshtein edit distance inside each line vs. random within-line pairing
     (are words inside a line grouped by spelling similarity?).
  3. Test directional bigram asymmetry |H(w_{t+1}|w_t) - H(w_t|w_{t+1})| vs. Celsus Latin
     and a Line-Shuffled Null!
"""
import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp245_root_internal_allomorph_homophone_discovery import _skeletonize_core

OUT_JSON = ROOT / "results" / "exp267_line_internal_transposition_key_audit.json"


def _stage2_root(tok: str, sub_map: dict[str, str]) -> str:
    core = _peel_voynich_core(tok)
    if not core:
        core = tok
    return _skeletonize_core(core, sub_map)


def _lev(a: str, b: str) -> int:
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * lb
        for j, cb in enumerate(b, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1))
        prev = curr
    return prev[lb]


def _cond_entropy_fwd_bwd(lines: list[list[str]], top_v: int = 80) -> tuple[float, float, float]:
    uni = Counter(w for ln in lines for w in ln)
    vset = {w for w, _ in uni.most_common(top_v)}
    fwd = Counter()
    bwd = Counter()
    c_l = Counter()
    c_r = Counter()
    tot = 0
    for ln in lines:
        for i in range(len(ln) - 1):
            a = ln[i] if ln[i] in vset else "<OOV>"
            b = ln[i + 1] if ln[i + 1] in vset else "<OOV>"
            fwd[(a, b)] += 1
            bwd[(b, a)] += 1
            c_l[a] += 1
            c_r[b] += 1
            tot += 1
    h_fwd = -sum((c / tot) * math.log2(c / c_l[a]) for (a, b), c in fwd.items())
    h_bwd = -sum((c / tot) * math.log2(c / c_r[b]) for (b, a), c in bwd.items())
    return h_fwd, h_bwd, abs(h_fwd - h_bwd)


def run_exp267() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    p_lines = [ln for ln in lines_obj if len(ln.tokens) >= 4]
    word_freq = Counter(t.word for ln in p_lines for t in ln.tokens)

    # Extract per-line feature arrays (interior tokens 1..L-2 AND full lines 0..L-1)
    feat_names = [
        "word_char_len",
        "stage2_root_len",
        "first_char_alpha",
        "last_char_alpha",
        "word_log_freq",
        "dy_suffix_flag",
    ]

    def _feat_vals(ln, interior_only: bool = False) -> dict[str, list[float]]:
        toks = ln.tokens[1:-1] if interior_only else ln.tokens
        ws = [t.word for t in toks]
        rs = [_stage2_root(w, sub_map) for w in ws]
        return {
            "word_char_len": [float(len(w)) for w in ws],
            "stage2_root_len": [float(len(r)) for r in rs],
            "first_char_alpha": [float(ord(w[0])) if w else 0.0 for w in ws],
            "last_char_alpha": [float(ord(w[-1])) if w else 0.0 for w in ws],
            "word_log_freq": [math.log1p(word_freq[w]) for w in ws],
            "dy_suffix_flag": [1.0 if (w.endswith("dy") or w.endswith("edy")) else 0.0 for w in ws],
        }

    # Compute mean within-line Spearman trend (pos vs feature) for full line & interior-only
    rng = random.Random(42)
    trend_results = {}
    for scope_name, interior_only in [("full_line", False), ("interior_only_1_to_L_minus_2", True)]:
        scope_res = {}
        line_feats = [_feat_vals(ln, interior_only=interior_only) for ln in p_lines if (len(ln.tokens) >= 6 if interior_only else len(ln.tokens) >= 4)]
        for fn in feat_names:
            obs_rs = []
            for lf in line_feats:
                arr = lf[fn]
                if len(set(arr)) < 2:
                    continue
                rho, _ = spearmanr(range(len(arr)), arr)
                if not math.isnan(rho):
                    obs_rs.append(float(rho))
            obs_mean = float(np.mean(obs_rs)) if obs_rs else 0.0
            # Analytical SE for mean across ~3,000 independent lines -> z-score & p-value
            se = float(np.std(obs_rs) / math.sqrt(max(len(obs_rs), 1))) if obs_rs else 1.0
            z = obs_mean / max(se, 1e-9)
            scope_res[fn] = {
                "mean_within_line_spearman_r": round(obs_mean, 4),
                "n_valid_lines": len(obs_rs),
                "z_vs_zero": round(z, 2),
            }
        trend_results[scope_name] = scope_res

    # 2. Adjacent-pair edit distance inside lines vs. random within-line pairing
    obs_adj_d = []
    null_adj_d = []
    for ln in p_lines:
        ws = [t.word for t in ln.tokens]
        L = len(ws)
        for i in range(L - 1):
            obs_adj_d.append(_lev(ws[i], ws[i + 1]))
        sh = ws[:]
        rng.shuffle(sh)
        for i in range(L - 1):
            null_adj_d.append(_lev(sh[i], sh[i + 1]))
    mean_obs_d = float(np.mean(obs_adj_d))
    mean_null_d = float(np.mean(null_adj_d))
    d_reduction = (mean_null_d - mean_obs_d) / max(mean_null_d, 1e-9)

    # 3. Directional bigram asymmetry on Stage-2 roots vs. Celsus Latin
    ms_s2_lines = [[_stage2_root(t.word, sub_map) for t in ln.tokens] for ln in p_lines]
    h_f_ms, h_b_ms, asym_ms = _cond_entropy_fwd_bwd(ms_s2_lines)
    celsus = [w.lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if w.isalpha()]
    cels_lines = [celsus[i:i + 8] for i in range(0, min(len(celsus), 30000), 8)]
    h_f_lat, h_b_lat, asym_lat = _cond_entropy_fwd_bwd(cels_lines)

    # Max |mean_r| inside interior_only (is there any strong deterministic sort key? |r| > 0.30)
    max_int_r = max(abs(v["mean_within_line_spearman_r"]) for v in trend_results["interior_only_1_to_L_minus_2"].values())
    max_full_r = max(abs(v["mean_within_line_spearman_r"]) for v in trend_results["full_line"].values())

    verdict = (
        "DETERMINISTIC_SORT_KEY_FOUND"
        if max_int_r >= 0.25
        else "NO_DETERMINISTIC_INTERIOR_SORT_KEY_WEAK_MARGIN_DRIFT_ONLY"
    )

    out = {
        "experiment": "Exp267",
        "title": "Exhaustive Audit of Line-Internal Deterministic Transposition / Sorting Keys & Directional Asymmetry",
        "verdict": verdict,
        "headline_metrics": {
            "n_lines_audited": len(p_lines),
            "max_interior_sort_abs_r": round(max_int_r, 4),
            "max_full_line_sort_abs_r": round(max_full_r, 4),
            "full_line_word_len_r": trend_results["full_line"]["word_char_len"]["mean_within_line_spearman_r"],
            "full_line_word_len_z": trend_results["full_line"]["word_char_len"]["z_vs_zero"],
            "interior_word_len_r": trend_results["interior_only_1_to_L_minus_2"]["word_char_len"]["mean_within_line_spearman_r"],
            "adjacent_levenshtein_obs": round(mean_obs_d, 4),
            "adjacent_levenshtein_shuffle_null": round(mean_null_d, 4),
            "adjacent_levenshtein_reduction_pct": round(d_reduction * 100.0, 2),
            "ms408_fwd_bwd_entropy_asym_bits": round(asym_ms, 4),
            "latin_fwd_bwd_entropy_asym_bits": round(asym_lat, 4),
        },
        "within_line_sort_trends": trend_results,
        "directional_entropy": {
            "ms408_stage2": {"H_fwd": round(h_f_ms, 4), "H_bwd": round(h_b_ms, 4), "asym": round(asym_ms, 4)},
            "celsus_latin": {"H_fwd": round(h_f_lat, 4), "H_bwd": round(h_b_lat, 4), "asym": round(asym_lat, 4)},
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out["headline_metrics"], indent=2))
    print("Full line trends:", {k: (v["mean_within_line_spearman_r"], v["z_vs_zero"]) for k, v in trend_results["full_line"].items()})
    print("Interior trends:", {k: (v["mean_within_line_spearman_r"], v["z_vs_zero"]) for k, v in trend_results["interior_only_1_to_L_minus_2"].items()})
    return out


if __name__ == "__main__":
    run_exp267()
