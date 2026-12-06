#!/usr/bin/env python3
"""
Exp594: Closed-Class Function-Word Inventory Atlas — Left vs Right Context JSD Asymmetry
Across All Top-20 High-Frequency Currier-B Function Words & Particle Pairs.

Prior-check context (src/check_prior_experiments.py):
  - Directly extends Exp592 (which discovered that `daiin` vs `[P+aiin]` exhibits strong
    Left>>Right JSD asymmetry: 0.217b vs 0.095b, L/R = 2.274x, boot p=0.000, matching
    Latin 2nd-position postpositives `autem/enim/vero`, NOT prepositions).
  - Applies exact JSD_left vs JSD_right (2-char endings + LINE_START/LINE_END) vs the
    Currier-B corpus background to ALL top-20 high-frequency closed-class words and key
    2-word particle pairs, classifying every closed-class element into:
      * LEFT_TRIGGERED (JSD_L > JSD_R, boot p < 0.05) — postpositive / clause-2nd-pos / phrase-closing
      * RIGHT_GOVERNING (JSD_R > JSD_L, boot p < 0.05) — preposition-like / prefix-head / clause-opening
      * SYMMETRIC / ANCHOR
  - Includes Blind Odd->Even folio replication of the entire 24-element Asymmetry (JSD_L - JSD_R)
    profile AND a within-line shuffled negative control.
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

OUT_JSON = ROOT / "results" / "exp594_closed_class_function_words_left_vs_right_jsd_asymmetry_atlas.json"
PARTICLES = {"or", "ar", "ol", "al", "s"}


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


def _eval_target_vs_bg(lines: list[list[str]], bg_l: Counter, bg_r: Counter, matcher, n_boot: int = 400, seed: int = 42) -> dict:
    occ = []
    pos_list = []
    ls_cnt = 0
    le_cnt = 0
    for ws in lines:
        L = len(ws)
        if L < 3:
            continue
        for i in range(L):
            sp = matcher(ws, i)
            if sp:
                lcat = "LINE_START" if i == 0 else _ending2(ws[i - 1])
                rcat = "LINE_END" if i + sp >= L else _ending2(ws[i + sp])
                occ.append((lcat, rcat))
                pos_list.append(i / max(L - 1, 1))
                if i == 0:
                    ls_cnt += 1
                if i + sp >= L:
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


def run_exp594() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    b_lines, b_odd, b_even = [], [], []
    for ln in lines_obj:
        if "P" not in str(ln.locus_type or "") or len(ln.tokens) < 3:
            continue
        if ln.section == "H" and str(ln.language) == "A":
            continue
        if str(ln.language) != "B":
            continue
        ws = [t.word for t in ln.tokens]
        b_lines.append(ws)
        if _fnum(ln.folio) % 2 == 1:
            b_odd.append(ws)
        else:
            b_even.append(ws)

    bg_l, bg_r = _build_bg(b_lines)
    bg_l_o, bg_r_o = _build_bg(b_odd)
    bg_l_e, bg_r_e = _build_bg(b_even)

    # Shuffled-line negative control
    rng = random.Random(42)
    shuf_lines = [rng.sample(ws, len(ws)) for ws in b_lines]
    sbg_l, sbg_r = _build_bg(shuf_lines)

    # Top-20 single closed-class / high-freq Currier-B tokens + 4 key 2-word pairs
    single_targets = [
        "daiin", "saiin", "aiin", "ol", "or", "ar", "al", "dar", "dal",
        "chedy", "shedy", "qokeedy", "qokeey", "qokain", "qokedy",
        "otaiin", "okaiin", "chol", "chey", "shey",
    ]
    targets = [(w, (lambda tok: (lambda ws, i: 1 if ws[i] == tok else 0))(w)) for w in single_targets]
    targets.extend([
        ("[P+aiin]", lambda ws, i: 2 if (i + 1 < len(ws) and ws[i] in PARTICLES and ws[i + 1] == "aiin") else 0),
        ("[ol+chedy/shedy]", lambda ws, i: 2 if (i + 1 < len(ws) and ws[i] == "ol" and ws[i + 1] in ("chedy", "shedy")) else 0),
        ("[ol+qo*]", lambda ws, i: 2 if (i + 1 < len(ws) and ws[i] == "ol" and ws[i + 1].startswith("qo")) else 0),
        ("[daiin+qo*]", lambda ws, i: 2 if (i + 1 < len(ws) and ws[i] == "daiin" and ws[i + 1].startswith("qo")) else 0),
    ])

    atlas = []
    odd_asyms, even_asyms, shuf_asyms = [], [], []
    for name, matcher in targets:
        full_r = _eval_target_vs_bg(b_lines, bg_l, bg_r, matcher, n_boot=400, seed=42)
        odd_r = _eval_target_vs_bg(b_odd, bg_l_o, bg_r_o, matcher, n_boot=50, seed=43)
        even_r = _eval_target_vs_bg(b_even, bg_l_e, bg_r_e, matcher, n_boot=50, seed=44)
        shuf_r = _eval_target_vs_bg(shuf_lines, sbg_l, sbg_r, matcher, n_boot=50, seed=45)
        full_r["target"] = name
        full_r["odd_asym"] = odd_r["asym_l_minus_r"]
        full_r["even_asym"] = even_r["asym_l_minus_r"]
        full_r["shuf_negctrl_asym"] = shuf_r["asym_l_minus_r"]
        atlas.append(full_r)
        if odd_r["n"] >= 15 and even_r["n"] >= 15:
            odd_asyms.append(odd_r["asym_l_minus_r"])
            even_asyms.append(even_r["asym_l_minus_r"])
            shuf_asyms.append(shuf_r["asym_l_minus_r"])

    atlas_sorted = sorted(atlas, key=lambda x: x["asym_l_minus_r"], reverse=True)
    r_oe, p_oe = pearsonr(odd_asyms, even_asyms)
    rho_oe, prho_oe = spearmanr(odd_asyms, even_asyms)

    role_counts = Counter(x["role"] for x in atlas)
    out = {
        "experiment": "Exp594: Currier-B Closed-Class Function-Word Left vs Right JSD Asymmetry Atlas",
        "n_targets": len(atlas),
        "role_summary": dict(role_counts),
        "blind_odd_even_replication": {
            "n_replicated_targets": len(odd_asyms),
            "pearson_r": round(float(r_oe), 4),
            "pearson_p": float(f"{p_oe:.3e}"),
            "spearman_rho": round(float(rho_oe), 4),
            "spearman_p": float(f"{prho_oe:.3e}"),
        },
        "shuffled_negative_control_summary": {
            "mean_abs_asym_real": round(float(np.mean([abs(x["asym_l_minus_r"]) for x in atlas])), 4),
            "mean_abs_asym_shuf": round(float(np.mean([abs(x["shuf_negctrl_asym"]) for x in atlas])), 4),
            "ratio_real_over_shuf": round(
                float(np.mean([abs(x["asym_l_minus_r"]) for x in atlas])) /
                max(float(np.mean([abs(x["shuf_negctrl_asym"]) for x in atlas])), 1e-5), 2
            ),
        },
        "atlas_sorted_by_asym": atlas_sorted,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    run_exp594()
