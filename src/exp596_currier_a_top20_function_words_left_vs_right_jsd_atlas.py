#!/usr/bin/env python3
"""
Exp596: Currier-A Top-20 High-Frequency Function-Word Left vs Right JSD Asymmetry Atlas
& Cross-Dialect Currier-A vs Currier-B Comparison.

Prior-check context (src/check_prior_experiments.py):
  - Directly follows Exp594, which discovered that in Currier-B, 15/22 top function words
    are significantly LEFT_TRIGGERED (even `ol`, L/R=2.36x, boot p=0.000) and 0/22 are
    RIGHT_GOVERNING (blind Odd->Even r=+0.8922, p=2.43e-8; 6.57x above shuffled null).
  - Tests whether prefix-heavy Currier-A (Herbal-A & Pharma prose) shares the exact same
    "Zero Right-Governing, Left-Triggered Only" typological fingerprint:
      1. Automatically selects the Top-20 most frequent words in Currier-A prose (len>=3 lines).
      2. Evaluates each word's JSD_left vs JSD_right (2-char endings + LINE_START/LINE_END)
         against the Currier-A background (400x bootstrap).
      3. Tests Blind Odd->Even folio replication of Asym = JSD_L - JSD_R across all Top-20 words.
      4. Tests Cross-Dialect Currier-A vs Currier-B Asym correlation on shared words with Exp594.
      5. Includes within-line shuffled negative control.
"""
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering import _fnum

OUT_JSON = ROOT / "results" / "exp596_currier_a_top20_function_words_left_vs_right_jsd_atlas.json"


def _jsd_bits(c1: Counter, c2: Counter) -> float:
    keys = set(c1) | set(c2)
    t1, t2 = sum(c1.values()), sum(c2.values())
    if t1 == 0 or t2 == 0:
        return 0.0
    jsd = 0.0
    for k in keys:
        p = c1[k] / t1
        q = c2[k] / t2
        m = 0.5 * (p + q)
        if p > 0:
            jsd += 0.5 * p * math.log2(p / m)
        if q > 0:
            jsd += 0.5 * q * math.log2(q / m)
    return jsd


def _ending2(w: str) -> str:
    return w[-2:] if len(w) >= 2 else w


def _build_bg(lines: list[list[str]]) -> tuple[Counter, Counter]:
    bg_l, bg_r = Counter(), Counter()
    for ws in lines:
        L = len(ws)
        if L < 3:
            continue
        for i in range(L):
            bg_l["LINE_START" if i == 0 else _ending2(ws[i - 1])] += 1
            bg_r["LINE_END" if i + 1 >= L else _ending2(ws[i + 1])] += 1
    return bg_l, bg_r


def _eval_word_vs_bg(lines: list[list[str]], bg_l: Counter, bg_r: Counter, tok: str, n_boot: int = 400, seed: int = 42) -> dict:
    occ = []
    pos_list = []
    ls_cnt = 0
    le_cnt = 0
    for ws in lines:
        L = len(ws)
        if L < 3:
            continue
        for i, w in enumerate(ws):
            if w == tok:
                lcat = "LINE_START" if i == 0 else _ending2(ws[i - 1])
                rcat = "LINE_END" if i + 1 >= L else _ending2(ws[i + 1])
                occ.append((lcat, rcat))
                pos_list.append(i / max(L - 1, 1))
                if i == 0:
                    ls_cnt += 1
                if i + 1 >= L:
                    le_cnt += 1
    n = len(occ)
    if n < 15:
        return {"n": n, "jsd_l": 0.0, "jsd_r": 0.0, "asym_l_minus_r": 0.0, "ratio_lr": 1.0, "boot_p_l_gt_r": 1.0, "boot_p_r_gt_l": 1.0, "role": "UNDERPOWERED"}
    cl = Counter(o[0] for o in occ)
    cr = Counter(o[1] for o in occ)
    jl = _jsd_bits(cl, bg_l)
    jr = _jsd_bits(cr, bg_r)
    asym = jl - jr

    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        samp = rng.choices(occ, k=n)
        bl = Counter(o[0] for o in samp)
        br = Counter(o[1] for o in samp)
        boots.append(_jsd_bits(bl, bg_l) - _jsd_bits(br, bg_r))

    p_l_gt_r = float(np.mean([x <= 0.0 for x in boots]))
    p_r_gt_l = float(np.mean([x >= 0.0 for x in boots]))

    if p_l_gt_r < 0.05 and asym > 0.01:
        role = "LEFT_TRIGGERED"
    elif p_r_gt_l < 0.05 and asym < -0.01:
        role = "RIGHT_GOVERNING"
    else:
        role = "SYMMETRIC"

    return {
        "n": n,
        "jsd_l": round(jl, 4),
        "jsd_r": round(jr, 4),
        "asym_l_minus_r": round(asym, 4),
        "ratio_lr": round(jl / max(jr, 1e-4), 3),
        "boot_p_l_gt_r": round(p_l_gt_r, 4),
        "boot_p_r_gt_l": round(p_r_gt_l, 4),
        "line_start_pct": round(100.0 * ls_cnt / n, 2),
        "line_end_pct": round(100.0 * le_cnt / n, 2),
        "mean_pos": round(float(np.mean(pos_list)), 3),
        "top_left": cl.most_common(3),
        "top_right": cr.most_common(3),
        "role": role,
    }


def run_exp596() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    a_lines, a_odd, a_even = [], [], []
    word_counts = Counter()
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3:
            continue
        if str(ln.language) != "A":
            continue
        ws = [t.word for t in ln.tokens]
        a_lines.append(ws)
        word_counts.update(ws)
        if _fnum(ln.folio) % 2 == 1:
            a_odd.append(ws)
        else:
            a_even.append(ws)

    top20 = [w for w, _ in word_counts.most_common(20)]
    bg_l, bg_r = _build_bg(a_lines)
    bg_lo, bg_ro = _build_bg(a_odd)
    bg_le, bg_re = _build_bg(a_even)

    rng = random.Random(42)
    shuf_lines = [rng.sample(ws, len(ws)) for ws in a_lines]
    sbg_l, sbg_r = _build_bg(shuf_lines)

    atlas = []
    odd_a, even_a = [], []
    for w in top20:
        fr = _eval_word_vs_bg(a_lines, bg_l, bg_r, w, n_boot=400, seed=42)
        or_ = _eval_word_vs_bg(a_odd, bg_lo, bg_ro, w, n_boot=50, seed=43)
        er_ = _eval_word_vs_bg(a_even, bg_le, bg_re, w, n_boot=50, seed=44)
        sr_ = _eval_word_vs_bg(shuf_lines, sbg_l, sbg_r, w, n_boot=50, seed=45)
        fr["target"] = w
        fr["odd_asym"] = or_["asym_l_minus_r"]
        fr["even_asym"] = er_["asym_l_minus_r"]
        fr["shuf_negctrl_asym"] = sr_["asym_l_minus_r"]
        atlas.append(fr)
        if or_["n"] >= 15 and er_["n"] >= 15:
            odd_a.append(or_["asym_l_minus_r"])
            even_a.append(er_["asym_l_minus_r"])

    r_oe, p_oe = pearsonr(odd_a, even_a) if len(odd_a) >= 4 else (0.0, 1.0)
    rho_oe, prho_oe = spearmanr(odd_a, even_a) if len(odd_a) >= 4 else (0.0, 1.0)

    # Cross-dialect correlation on shared targets with Exp594 (Currier-B)
    r594 = json.loads((ROOT / "results/exp594_closed_class_function_words_left_vs_right_jsd_asymmetry_atlas.json").read_text())
    b_map = {x["target"]: x["asym_l_minus_r"] for x in r594["atlas_sorted_by_asym"] if x["n"] >= 15}
    a_map = {x["target"]: x["asym_l_minus_r"] for x in atlas if x["n"] >= 15}
    # Also evaluate any Exp594 single words that have n>=30 in Currier-A for a fuller cross-dialect overlap
    shared_pairs = []
    for w, b_val in b_map.items():
        if w.startswith("["):
            continue
        if w in a_map:
            shared_pairs.append((w, a_map[w], b_val))
        elif word_counts[w] >= 30:
            ev = _eval_word_vs_bg(a_lines, bg_l, bg_r, w, n_boot=100, seed=42)
            shared_pairs.append((w, ev["asym_l_minus_r"], b_val))

    if len(shared_pairs) >= 4:
        r_ab, p_ab = pearsonr([x[1] for x in shared_pairs], [x[2] for x in shared_pairs])
        rho_ab, prho_ab = spearmanr([x[1] for x in shared_pairs], [x[2] for x in shared_pairs])
    else:
        r_ab, p_ab, rho_ab, prho_ab = 0.0, 1.0, 0.0, 1.0

    atlas_sorted = sorted(atlas, key=lambda x: x["asym_l_minus_r"], reverse=True)
    role_counts = Counter(x["role"] for x in atlas)
    mean_real = float(np.mean([abs(x["asym_l_minus_r"]) for x in atlas]))
    mean_shuf = float(np.mean([abs(x["shuf_negctrl_asym"]) for x in atlas]))

    out = {
        "experiment": "Exp596: Currier-A Top-20 High-Frequency Function-Word Left vs Right JSD Asymmetry Atlas",
        "n_targets": len(atlas),
        "role_summary": dict(role_counts),
        "blind_odd_even_replication": {
            "n_replicated_targets": len(odd_a),
            "pearson_r": round(float(r_oe), 4),
            "pearson_p": float(f"{p_oe:.3e}"),
            "spearman_rho": round(float(rho_oe), 4),
            "spearman_p": float(f"{prho_oe:.3e}"),
        },
        "cross_dialect_currier_a_vs_b": {
            "n_shared_words": len(shared_pairs),
            "shared_words": [{"word": w, "curA_asym": a, "curB_asym": b} for w, a, b in shared_pairs],
            "pearson_r": round(float(r_ab), 4),
            "pearson_p": float(f"{p_ab:.3e}"),
            "spearman_rho": round(float(rho_ab), 4),
            "spearman_p": float(f"{prho_ab:.3e}"),
        },
        "shuffled_negative_control_summary": {
            "mean_abs_asym_real": round(mean_real, 4),
            "mean_abs_asym_shuf": round(mean_shuf, 4),
            "ratio_real_over_shuf": round(mean_real / max(mean_shuf, 1e-5), 2),
        },
        "atlas_sorted_by_asym": atlas_sorted,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp596()
